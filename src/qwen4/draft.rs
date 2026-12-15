//! Decoding Qwen4 with its next-token layer's drafts, read in one pass, cut after the last kept.

use crate::deepseek41::model::draft::{DraftCounts, History, Verify};
use crate::gpu::GpuError;
use crate::qwen4::model::{Model, Sequence};
use crate::qwen4::moe::FEW;
use crate::tokens::{Position, TokenCount, TokenId};

/// The rule a server reads the next-token layer's drafts by when none is given.
pub const DEFAULT: &str = "fixed:1";

/// The most drafts a step reads by a chance: a second costs about what it keeps.
pub const SURE_MOST: usize = 1;

/// A sequence decoded with the next-token layer's drafts.
#[derive(Clone, Debug)]
pub struct Drafting {
    /// The positions a sequence holds at most.
    context: TokenCount,
    verify: Verify,
    ahead: Option<Ahead>,
    counts: DraftCounts,
    history: History,
}

/// A step's pass: where it started, the tokens it read, the logits after each, and how many of
/// them the sampler took.
#[derive(Clone, Debug)]
struct Ahead {
    at: Position,
    fed: Vec<TokenId>,
    logits: Vec<Vec<f32>>,
    taken: usize,
}

impl Drafting {
    /// Drafting by `verify` for sequences of at most `context` positions.
    #[must_use]
    pub fn new(context: TokenCount, verify: Verify) -> Self {
        Self {
            context,
            verify,
            ahead: None,
            counts: DraftCounts::default(),
            history: History::default(),
        }
    }

    /// The rule the steps read drafts by.
    #[must_use]
    pub const fn verify(&self) -> Verify {
        self.verify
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

    /// Feeds the sampler's `token` and gives the logits after it: from the step's pass where it
    /// was drafted, else from a new pass of it and its drafts.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn next(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(ahead) = self.ahead.as_mut()
            && ahead.fed.get(ahead.taken) == Some(&token)
        {
            self.counts.kept += 1;
            return Ok(self.taken());
        }
        self.settle(model, sequence)?;
        let at = sequence.next();
        let room = self.context.0.saturating_sub(at.0 + 1) as usize;
        let (most, least) = match self.verify {
            Verify::Fixed(n) => (n.min(FEW - 1), 0.0),
            Verify::Sure(sure) | Verify::Gated { sure, .. } => (SURE_MOST, sure),
        };
        let most = if self.history.drafts(self.verify) {
            most.min(room)
        } else {
            0
        };
        let drafts = model.draft(sequence, token, most, least)?;
        let fed: Vec<TokenId> = [token]
            .into_iter()
            .chain(drafts.iter().map(|drafted| drafted.token))
            .collect();
        let logits = model.forward_each(&fed, sequence)?;
        self.counts.steps += 1;
        self.counts.read += usize::from(fed.len() > 1);
        self.counts.drafted += fed.len() - 1;
        self.ahead = Some(Ahead {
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
        let Some(ahead) = self.ahead.take() else {
            return Ok(());
        };
        if ahead.fed.len() > 1 {
            self.history.push(ahead.taken - 1);
        }
        if ahead.taken < ahead.fed.len() {
            let taken = u32::try_from(ahead.taken).expect("a step's tokens fit in u32");
            let cut = model.cut(sequence, Position(ahead.at.0 + taken))?;
            assert!(cut, "a step's pass taken back after the tokens picked");
        }
        Ok(())
    }
}
