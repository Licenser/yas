//! Decoding with drafts: a pass reads the token the sampler picked and the drafts after it, and
//! serves the logits after each draft the sampler then picks.

#[cfg(test)]
mod tests;

use super::{DraftCounts, History};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::payoff::{Chooser, Phase, Plan, Step};
use crate::probes;
use crate::sequence::{Parts, Saved, Sequence};
use crate::tokens::{Position, TokenCount, TokenId};
use std::time::{Duration, Instant};

/// What makes drafts of the tokens to come for the sequences of a model.
pub trait Drafts: Copy {
    type Model<'m>;
    /// What a sequence of the model holds.
    type Held: Parts;
    /// What the drafter keeps of a sequence beside that.
    type Kept: Parts;
    /// What a step's pass gives: the logits after each token, and what the drafter reads of them.
    type Pass;

    /// What it keeps of a sequence that holds nothing yet.
    fn memory(&self) -> Sequence<Self::Kept>;

    /// The GPU that holds what it keeps, when one does.
    fn gpu(&self) -> Option<&Gpu>;

    /// Reads `tokens` in `sequence`, keeps in `memory` what it reads of them, and gives the logits
    /// after the last.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn read(
        &self,
        model: &Self::Model<'_>,
        sequence: &mut Sequence<Self::Held>,
        tokens: &[TokenId],
        memory: Option<&mut Sequence<Self::Kept>>,
    ) -> Result<Vec<f32>, GpuError>;

    /// The drafts of the tokens after `token`, which follows those of `sequence`, from what `memory`
    /// keeps of them: up to `most`, as far as `plan` goes, or `None` when it keeps nothing.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn draft(
        &self,
        model: &Self::Model<'_>,
        sequence: &mut Sequence<Self::Held>,
        token: TokenId,
        most: usize,
        plan: Plan,
        memory: &mut Sequence<Self::Kept>,
    ) -> Result<Option<Made>, GpuError>;

    /// Reads `tokens` in `sequence` in a pass that can be taken back inside.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn pass(
        &self,
        model: &Self::Model<'_>,
        sequence: &mut Sequence<Self::Held>,
        tokens: &[TokenId],
    ) -> Result<Self::Pass, GpuError>;

    /// Keeps in `memory` what it reads of a `pass`'s token `row`, which stays, and gives the logits
    /// after it. Each is taken once, in order.
    fn take(
        &self,
        pass: &mut Self::Pass,
        row: usize,
        memory: &mut Sequence<Self::Kept>,
    ) -> Vec<f32>;

    /// Takes `sequence` back to `to` inside its last pass, and says whether it stands there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy the states back; the sequence is then of no use.
    fn cut(
        &self,
        model: &Self::Model<'_>,
        sequence: &mut Sequence<Self::Held>,
        to: Position,
    ) -> Result<bool, GpuError>;
}

/// The drafts of a step.
#[derive(Clone, Debug)]
pub struct Made {
    pub tokens: Vec<TokenId>,
    /// The chance of each draft that it and all before it hit; a drafter that scores a draft before
    /// it makes it gives that of the first it did not make too.
    pub chances: Vec<f32>,
    /// What making the drafts after the first took, for a drafter that scores one once made: for
    /// another it belongs to reading them, as it makes those that are read.
    pub further: Duration,
}

/// A sequence decoded with the drafts of `D`.
pub struct Drafting<D: Drafts> {
    drafter: D,
    /// What picks the drafts its steps read.
    chooser: Chooser,
    /// The positions a sequence holds at most.
    context: TokenCount,
    /// What the drafter keeps of the sequence, marked where the sequence is, or `None` while it
    /// rests.
    pub(crate) memory: Option<Sequence<D::Kept>>,
    ahead: Option<Ahead<D::Pass>>,
    counts: DraftCounts,
}

/// A step's pass: the tokens it read past those the sampler has picked.
struct Ahead<P> {
    phase: Phase,
    /// The chance of each draft made that it and all before it hit, when the drafter ran.
    chances: Option<Vec<f32>>,
    /// From the token before to the logits.
    time: Duration,
    /// What making the drafts after the first took of it.
    further: Duration,
    /// The position of the sampled token that starts the step.
    at: Position,
    /// The sampled token, then the drafts.
    fed: Vec<TokenId>,
    pass: P,
    /// How many fed tokens the sampler has picked.
    taken: usize,
}

/// A drafting in host memory.
pub struct SavedDrafting<D: Drafts> {
    drafter: D,
    chooser: Chooser,
    context: TokenCount,
    memory: Option<Saved<<D::Kept as Parts>::Notes>>,
    counts: DraftCounts,
}

impl<D: Drafts> SavedDrafting<D> {
    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        self.memory.as_ref().map_or(Bytes(0), Saved::bytes)
    }

    /// The drafting it holds, what the drafter keeps back on its GPU where it has one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(self) -> Result<Drafting<D>, GpuError> {
        let load = |saved| {
            let mut memory = self.drafter.memory();
            memory.load(self.drafter.gpu(), saved).map(|()| memory)
        };
        Ok(Drafting {
            memory: self.memory.map(load).transpose()?,
            counts: self.counts,
            ..Drafting::new(self.drafter, self.chooser, self.context)
        })
    }
}

impl<D: Drafts> Drafting<D> {
    /// Decoding with the drafts of `drafter`, as many a step as `chooser` picks, within `context`.
    #[must_use]
    pub fn new(drafter: D, chooser: impl Into<Chooser>, context: TokenCount) -> Self {
        Self {
            chooser: chooser.into(),
            context,
            memory: Some(drafter.memory()),
            drafter,
            ahead: None,
            counts: DraftCounts::default(),
        }
    }

    /// A drafting by the same rule, of a sequence that holds nothing yet.
    #[must_use]
    pub fn fresh(&self) -> Self {
        Self::new(self.drafter, self.chooser.clone(), self.context)
    }

    /// Has the drafter rest, keeping nothing of the sequence, or draft: after a rest from what it
    /// reads from then on, its drafts weighed anew by a gated rule.
    pub fn rest(&mut self, rests: bool) {
        if rests {
            self.memory = None;
        } else if self.memory.is_none() {
            self.memory = Some(self.drafter.memory());
            if let Chooser::Set(_, history) = &mut self.chooser {
                *history = History::default();
            }
        }
    }

    /// Whether the drafts that `counts` counts, those of an answer, paid, where the rule can tell.
    #[must_use]
    pub fn pays(&self, counts: DraftCounts) -> Option<bool> {
        self.chooser.pays(counts)
    }

    /// Has the rule of it and of every drafting like it weigh drafts anew, for a drafter that
    /// returns from a rest.
    pub fn weigh_anew(&self) {
        self.chooser.measure_anew();
    }

    /// Marks what the drafter keeps where the sequence is marked, to go back to.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark; the drafter starts anew there.
    pub fn mark(&mut self) -> Result<(), GpuError> {
        if let Some(memory) = &mut self.memory {
            memory.mark(self.drafter.gpu())?;
        }
        Ok(())
    }

    /// Takes what the drafter keeps back to its mark at `to`, where the sequence went back to, or
    /// without one to what it starts with; the drafts read ahead are left behind.
    ///
    /// # Panics
    ///
    /// When the GPU cannot copy the mark back.
    pub fn rewind(&mut self, to: Position) {
        self.ahead = None;
        if let Some(memory) = &mut self.memory {
            let back = memory.rewind(self.drafter.gpu(), to);
            if back.expect("the GPU copies the mark back") != Some(to) {
                *memory = self.drafter.memory();
            }
        }
    }

    /// A copy of it in host memory, the drafts of its last step settled.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy what the drafter keeps.
    pub fn save(&mut self) -> Result<SavedDrafting<D>, GpuError> {
        let memory = (self.memory.as_mut()).map(|memory| memory.save(self.drafter.gpu()));
        Ok(SavedDrafting {
            drafter: self.drafter,
            chooser: self.chooser.clone(),
            context: self.context,
            memory: memory.transpose()?,
            counts: self.counts,
        })
    }

    /// The drafts read ahead that the sampler has yet to pick.
    #[must_use]
    pub fn ahead(&self) -> &[TokenId] {
        (self.ahead.as_ref()).map_or(&[], |ahead| &ahead.fed[ahead.taken..])
    }

    #[must_use]
    pub const fn counts(&self) -> DraftCounts {
        self.counts
    }

    /// Feeds `tokens` of a prompt to `sequence` in `model` and gives the logits after the last.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn read(
        &mut self,
        model: &D::Model<'_>,
        sequence: &mut Sequence<D::Held>,
        tokens: &[TokenId],
    ) -> Result<Vec<f32>, GpuError> {
        self.settle(model, sequence)?;
        (self.drafter).read(model, sequence, tokens, self.memory.as_mut())
    }

    /// Feeds `token` of `phase`, the one the sampler picked, to `sequence` in `model` and gives the
    /// logits after it: from the step's pass when it is the next draft read, else from a pass of it
    /// and the drafts made after it, or while the drafter rests of it alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn next(
        &mut self,
        model: &D::Model<'_>,
        sequence: &mut Sequence<D::Held>,
        token: TokenId,
        phase: Phase,
    ) -> Result<Vec<f32>, GpuError> {
        if self.ahead().first() == Some(&token) {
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
        self.counts.steps += 1;
        let Some(memory) = &mut self.memory else {
            return self.drafter.read(model, sequence, &[token], None);
        };
        let began = Instant::now();
        let at = sequence.next();
        let room = (self.context.0.saturating_sub(at.0 + 1)) as usize;
        let most = room.min(sequence.back() - 1);
        let plan = (most > 0).then(|| self.chooser.plan(phase)).flatten();
        let plan = plan.filter(|plan| *plan != Plan::Count(0));
        let mut fed = vec![token];
        let (mut chances, mut further) = (None, Duration::ZERO);
        if let Some(plan) = plan {
            probes::draft_start(at);
            let made = (self.drafter).draft(model, sequence, token, most, plan, memory)?;
            probes::draft_done(made.as_ref().map_or(0, |made| made.tokens.len()));
            if let Some(made) = made {
                fed.extend_from_slice(&made.tokens[..plan.reads(&made.chances).min(most)]);
                (chances, further) = (Some(made.chances), made.further);
            }
        }
        let pass = self.drafter.pass(model, sequence, &fed)?;
        self.counts.read += usize::from(fed.len() > 1);
        self.counts.drafted += fed.len() - 1;
        self.ahead = Some(Ahead {
            phase,
            chances,
            time: began.elapsed(),
            further,
            at,
            fed,
            pass,
            taken: 0,
        });
        Ok(self.taken())
    }

    /// Takes the next fed token as picked and gives the logits after it.
    fn taken(&mut self) -> Vec<f32> {
        let ahead = self.ahead.as_mut().expect("a step's pass");
        let memory = self
            .memory
            .as_mut()
            .expect("a step of a drafter that drafts");
        ahead.taken += 1;
        self.drafter.take(&mut ahead.pass, ahead.taken - 1, memory)
    }

    /// Takes the drafts the sampler passed over out of `sequence` in `model`: the step's pass cut
    /// back after the tokens it picked.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy the states back; the sequence is then of no use.
    pub fn settle(
        &mut self,
        model: &D::Model<'_>,
        sequence: &mut Sequence<D::Held>,
    ) -> Result<(), GpuError> {
        self.cut_back(model, sequence).map(drop)
    }

    /// Settles as `settle` does, and gives the step's pass.
    fn cut_back(
        &mut self,
        model: &D::Model<'_>,
        sequence: &mut Sequence<D::Held>,
    ) -> Result<Option<Ahead<D::Pass>>, GpuError> {
        let Some(ahead) = self.ahead.take() else {
            return Ok(None);
        };
        if ahead.taken < ahead.fed.len() {
            let taken = u32::try_from(ahead.taken).expect("a step's tokens fit in u32");
            let cut = (self.drafter).cut(model, sequence, Position(ahead.at.0 + taken))?;
            assert!(cut, "a step's pass taken back after the tokens picked");
        }
        Ok(Some(ahead))
    }
}
