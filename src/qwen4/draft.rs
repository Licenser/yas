//! Decoding Qwen4 with its next-token layer's drafts, read in one pass, cut after the last kept.

use crate::deepseek41::model::draft::DraftCounts;
use crate::gpu::GpuError;
use crate::payoff::{Chooser, Phase, Plan, Step};
use crate::qwen4::model::{Model, Sequence};
use crate::qwen4::moe::FEW;
use crate::tokens::{Position, TokenCount, TokenId};
use std::time::{Duration, Instant};

/// A sequence decoded with the next-token layer's drafts.
#[derive(Clone, Debug)]
pub struct Drafting {
    /// The positions a sequence holds at most.
    context: TokenCount,
    chooser: Chooser,
    ahead: Option<Ahead>,
    counts: DraftCounts,
}

/// A step's pass: where it started, the tokens it read, the logits after each, and how many of
/// them the sampler took.
#[derive(Clone, Debug)]
struct Ahead {
    phase: Phase,
    /// The chance of each draft made that it and all before it hit, when the layer drafted.
    chances: Option<Vec<f32>>,
    /// From the token before to the logits.
    time: Duration,
    /// What making the drafts after the first took of it.
    further: Duration,
    at: Position,
    fed: Vec<TokenId>,
    logits: Vec<Vec<f32>>,
    taken: usize,
}

impl Drafting {
    /// Drafting by `chooser` for sequences of at most `context` positions.
    #[must_use]
    pub fn new(context: TokenCount, chooser: Chooser) -> Self {
        Self {
            context,
            chooser,
            ahead: None,
            counts: DraftCounts::default(),
        }
    }

    /// What picks the drafts the steps read.
    #[must_use]
    pub const fn chooser(&self) -> &Chooser {
        &self.chooser
    }

    #[must_use]
    pub const fn counts(&self) -> DraftCounts {
        self.counts
    }

    /// Feeds `tokens` of a prompt to `sequence` in `model` and gives the logits after the last.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn read(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
    ) -> Result<Vec<f32>, GpuError> {
        self.settle(model, sequence)?;
        model.forward(tokens, sequence)
    }

    /// Feeds the sampler's `token` of `phase` and gives the logits after it: from the step's pass
    /// where it was drafted, else from a new pass of it and its drafts.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn next(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        phase: Phase,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(ahead) = self.ahead.as_mut()
            && ahead.fed.get(ahead.taken) == Some(&token)
        {
            self.counts.kept += 1;
            return Ok(self.taken());
        }
        let began = Instant::now();
        if let Some(ahead) = self.cut_back(model, sequence)? {
            let step = Step {
                chances: ahead.chances.as_deref(),
                read: ahead.fed.len() - 1,
                kept: ahead.taken - 1,
                time: ahead.time + began.elapsed(),
                further: ahead.further,
            };
            self.chooser.push(ahead.phase, step);
        }
        let began = Instant::now();
        let at = sequence.next();
        let room = self.context.0.saturating_sub(at.0 + 1) as usize;
        let (most, read, make) = match self.chooser.plan(phase) {
            None => (0, 0.0, 0.0),
            Some(Plan::Count(n)) => (n, 0.0, 0.0),
            Some(Plan::Chances { read, make }) => (FEW - 1, read, make),
        };
        let most = most.min(FEW - 1).min(room);
        let (mut drafts, further) = model.draft(sequence, token, most, read.max(make))?;
        let mut all = 1.0;
        let chances: Vec<f32> = (drafts.iter())
            .map(|drafted| {
                all *= drafted.chance;
                all
            })
            .collect();
        drafts.truncate(chances.iter().take_while(|chance| **chance >= read).count());
        let fed: Vec<TokenId> = [token]
            .into_iter()
            .chain(drafts.iter().map(|drafted| drafted.token))
            .collect();
        let logits = model.forward_each(&fed, sequence)?;
        self.counts.steps += 1;
        self.counts.read += usize::from(fed.len() > 1);
        self.counts.drafted += fed.len() - 1;
        self.ahead = Some(Ahead {
            phase,
            chances: (most > 0).then_some(chances),
            time: began.elapsed(),
            further,
            at,
            fed,
            logits,
            taken: 0,
        });
        Ok(self.taken())
    }

    /// Takes the next fed token as picked and gives the logits after it.
    fn taken(&mut self) -> Vec<f32> {
        let ahead = self.ahead.as_mut().expect("a step's pass");
        ahead.taken += 1;
        std::mem::take(&mut ahead.logits[ahead.taken - 1])
    }

    /// Takes the drafts the sampler passed over out of `sequence` in `model`: the step's pass
    /// cut back after the tokens it picked.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the states back; the sequence is then of no
    /// use.
    ///
    /// # Panics
    ///
    /// When the sequence cannot be cut back there.
    pub fn settle(&mut self, model: &Model, sequence: &mut Sequence) -> Result<(), GpuError> {
        self.cut_back(model, sequence).map(drop)
    }

    /// Settles as `settle` does, and gives the step's pass.
    fn cut_back(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
    ) -> Result<Option<Ahead>, GpuError> {
        let Some(ahead) = self.ahead.take() else {
            return Ok(None);
        };
        if ahead.taken < ahead.fed.len() {
            let taken = u32::try_from(ahead.taken).expect("a step's tokens fit in u32");
            let cut = model.cut(sequence, Position(ahead.at.0 + taken))?;
            assert!(cut, "a step's pass taken back after the tokens picked");
        }
        Ok(Some(ahead))
    }
}
