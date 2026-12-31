//! Decoding with drafts: a pass reads the token the sampler picked and the drafts after it, and
//! serves the logits after each draft the sampler then picks.

#[cfg(test)]
mod tests;

use super::copied::Text;
use super::{DraftCounts, DraftTimes, DraftTook, Pass};
use crate::experts::STEP_TOKENS;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::grammar::Grammar;
use crate::logits::{Logits, Needs};
use crate::payoff::{Chooser, Copies, Phase, Plan, Step};
use crate::probes;
#[cfg(feature = "glados-program")]
use crate::program;
use crate::sequence::{Parts, Saved, Sequence};
use crate::tokens::{Position, TokenCount, TokenId};
use std::time::{Duration, Instant};
use yas_plan::drafting::StepCosts;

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

    /// What steps of `model` are expected to take with its experts where they lie, where it tells.
    fn foreseen(&self, model: &Self::Model<'_>) -> Option<StepCosts>;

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
        memory: &mut Sequence<Self::Kept>,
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
        plan: &Plan,
        memory: &mut Sequence<Self::Kept>,
    ) -> Result<Option<Made>, GpuError>;

    /// Reads `tokens` in `sequence` in a pass that can be taken back inside, and gives the logits as
    /// far as `needs` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn pass(
        &self,
        model: &Self::Model<'_>,
        sequence: &mut Sequence<Self::Held>,
        tokens: &[TokenId],
        needs: Needs,
    ) -> Result<Self::Pass, GpuError>;

    /// Keeps in `memory` what it reads of a `pass`'s token `row`, which stays, and gives the logits
    /// after it. Each is taken once, in order.
    fn take(&self, pass: &mut Self::Pass, row: usize, memory: &mut Sequence<Self::Kept>) -> Logits;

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
    /// What the drafter keeps of the sequence, marked where the sequence is.
    pub(crate) memory: Sequence<D::Kept>,
    /// The tokens read and picked so far.
    text: Text,
    ahead: Option<Ahead<D::Pass>>,
    counts: DraftCounts,
    times: DraftTimes,
}

/// A step's pass: the tokens it read past those the sampler has picked.
struct Ahead<P> {
    phase: Phase,
    /// How far it drafts, where the drafter ran.
    plan: Option<Plan>,
    /// The chance of each draft made that it and all before it hit, when the drafter ran.
    chances: Option<Vec<f32>>,
    /// The match that the copied drafts follow and how many of them it read, or one it read none of.
    copied: Option<Copies>,
    /// From the token before to the logits.
    time: Duration,
    /// What making the first draft took of it, and those after it.
    first: Duration,
    further: Duration,
    /// The position of the sampled token that starts the step.
    at: Position,
    /// The sampled token, then the drafts.
    fed: Vec<TokenId>,
    pass: P,
    /// How many fed tokens the sampler has picked.
    taken: usize,
    /// Whether it tells what steps take and save: one whose made drafts gave way to tokens that must follow does not.
    tells: bool,
}

/// A drafting in host memory.
pub struct SavedDrafting<D: Drafts> {
    drafter: D,
    chooser: Chooser,
    context: TokenCount,
    memory: Saved<<D::Kept as Parts>::Notes>,
    text: Text,
    counts: DraftCounts,
    times: DraftTimes,
}

impl<D: Drafts> SavedDrafting<D> {
    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        Bytes(self.memory.bytes().0 + self.text.bytes().0)
    }

    /// The drafting it holds, what the drafter keeps back on its GPU where it has one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(self) -> Result<Drafting<D>, GpuError> {
        let mut memory = self.drafter.memory();
        memory.load(self.drafter.gpu(), self.memory)?;
        Ok(Drafting {
            memory,
            text: self.text,
            counts: self.counts,
            times: self.times,
            ..Drafting::new(self.drafter, self.chooser, self.context)
        })
    }
}

impl<D: Drafts> Drafting<D> {
    /// Decoding with the drafts of `drafter`, as many a step as `chooser` picks, within `context`.
    #[must_use]
    pub fn new(drafter: D, chooser: Chooser, context: TokenCount) -> Self {
        Self {
            chooser,
            context,
            memory: drafter.memory(),
            drafter,
            text: Text::default(),
            ahead: None,
            counts: DraftCounts::default(),
            times: DraftTimes::default(),
        }
    }

    /// A drafting by the same rule, of a sequence that holds nothing yet.
    #[must_use]
    pub fn fresh(&self) -> Self {
        Self::new(self.drafter, self.chooser.clone(), self.context)
    }

    /// Marks what the drafter keeps where the sequence is marked, to go back to.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark; the drafter starts anew there.
    pub fn mark(&mut self) -> Result<(), GpuError> {
        self.memory.mark(self.drafter.gpu())?;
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
        self.text.go_back(to);
        let back = self.memory.rewind(self.drafter.gpu(), to);
        if back.expect("the GPU copies the mark back") != Some(to) {
            self.memory = self.drafter.memory();
        }
    }

    /// A copy of it in host memory, the drafts of its last step settled.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy what the drafter keeps.
    pub fn save(&mut self) -> Result<SavedDrafting<D>, GpuError> {
        Ok(SavedDrafting {
            drafter: self.drafter,
            chooser: self.chooser.clone(),
            context: self.context,
            memory: self.memory.save(self.drafter.gpu())?,
            text: self.text.bare(),
            counts: self.counts,
            times: self.times.clone(),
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

    /// The pass that gave the logits after the latest token, where the sampler picked that token.
    #[must_use]
    pub fn pass(&self) -> Option<Pass> {
        let ahead = self.ahead.as_ref()?;
        Some(Pass {
            chances: ahead.chances.clone().unwrap_or_default(),
            read: ahead.fed.len() - 1,
            copied: ahead.copied.map_or(0, |copied| copied.drafts),
            kept: ahead.taken - 1,
            time: ahead.time,
            first: ahead.first,
            further: ahead.further,
        })
    }

    /// What making its drafts took of late, once there were a few.
    #[must_use]
    pub fn took(&self) -> Option<DraftTook> {
        self.times.took()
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
        self.text.read(tokens);
        (self.drafter).read(model, sequence, tokens, &mut self.memory)
    }

    /// Feeds `token` of `phase`, the one the sampler picked, to `sequence` in `model` and gives the
    /// logits after it: from the step's pass when it is the next draft read, else from a pass of it
    /// and the drafts after it, made or copied from the text, whose logits are given as far as `needs` says.
    /// The drafts are those that `grammar`, which has taken `token`, lets follow, and tokens that must follow are
    /// read as drafts too.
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
        needs: Needs,
        mut grammar: Option<&mut Grammar>,
    ) -> Result<Logits, GpuError> {
        self.text.read(&[token]);
        if self.ahead().first() == Some(&token) {
            self.counts.kept += 1;
            return Ok(self.taken());
        }
        let began = Instant::now();
        if let Some(ahead) = self.cut_back(model, sequence)? {
            #[cfg(feature = "glados-program")]
            program::kept(ahead.taken - 1);
            self.learn(&ahead, began.elapsed());
        }
        self.counts.steps += 1;
        #[cfg(feature = "glados-program")]
        program::opens();
        let began = Instant::now();
        let at = sequence.next();
        let room = (self.context.0.saturating_sub(at.0 + 1)) as usize;
        let most = room.min(sequence.back() - 1);
        let foreseen = self.drafter.foreseen(model);
        let mut fed = vec![token];
        // TODO: copy further than STEP_TOKENS once longer steps are timed.
        let few = most.min(STEP_TOKENS - 1);
        let mut forced = (grammar.as_deref_mut()).map_or_else(Vec::new, Grammar::forced);
        forced.truncate(few);
        let mut copied = None;
        let found = self.text.after(&[], few);
        if let Some(found) = found.and_then(|found| found.within(&mut grammar, &[])) {
            let read = (self.chooser).alone(phase, few, foreseen.as_ref(), found.all());
            fed.extend_from_slice(&found.tokens[..read]);
            copied = Some(found.first(read));
            #[cfg(feature = "glados-program")]
            if read > 0 {
                program::copied_drafts(few, read);
            }
        }
        // Tokens that must follow and fill the step leave nothing to draft.
        let open = forced.len() < few || forced.is_empty();
        let plan = (most > 0 && fed.len() == 1 && open)
            .then(|| self.chooser.plan(phase, most, foreseen.as_ref()))
            .flatten();
        let plan = plan.filter(|plan| *plan != Plan::Count(0));
        let (mut chances, mut first, mut further) = (None, Duration::ZERO, Duration::ZERO);
        if let Some(plan) = &plan {
            probes::draft_start(at);
            let drafting = Instant::now();
            let made =
                (self.drafter).draft(model, sequence, token, most, plan, &mut self.memory)?;
            probes::draft_done(made.as_ref().map_or(0, |made| made.tokens.len()));
            if let Some(mut made) = made {
                let took = drafting.elapsed();
                (self.times).push(made.tokens.len(), took, made.further);
                first = took.saturating_sub(made.further);
                for (token, chance) in made.tokens.iter().zip(&made.chances) {
                    probes::draft_made(*token, *chance);
                }
                let fit = (grammar.as_deref_mut())
                    .map_or(made.tokens.len(), |grammar| grammar.follows(&made.tokens));
                if fit < made.tokens.len() {
                    made.chances[fit..].fill(0.0);
                }
                let read = plan.reads(&made.chances).min(most).min(fit);
                fed.extend_from_slice(&made.tokens[..read]);
                let found = self.text.after(&fed[1..], few.saturating_sub(read));
                if let Some(found) = found.and_then(|found| found.within(&mut grammar, &fed[1..])) {
                    let on = plan.reads_on(read, &made.chances, found.all());
                    if on > 0 {
                        fed.extend_from_slice(&found.tokens[..on]);
                        copied = Some(found.first(on));
                    }
                }
                #[cfg(feature = "glados-program")]
                program::drafts(most, plan, &made.chances, fed.len() - 1);
                (chances, further) = (Some(made.chances), made.further);
            }
        }
        let mut tells = true;
        if !fed[1..].starts_with(&forced) {
            // TODO: go on after them with what followed them in the text before.
            tells = chances.is_none();
            copied = None;
            fed.truncate(1);
            fed.append(&mut forced);
        }
        let pass = self.drafter.pass(model, sequence, &fed, needs)?;
        self.counts.read += usize::from(fed.len() > 1);
        self.counts.drafted += fed.len() - 1;
        let time = began.elapsed();
        probes::step_done(time, further);
        self.ahead = Some(Ahead {
            phase,
            plan,
            chances,
            copied,
            time,
            first,
            further,
            at,
            fed,
            pass,
            taken: 0,
            tells,
        });
        Ok(self.taken())
    }

    /// Has the chooser learn from the step of `ahead`, whose drafts passed over took `cutting` to take back.
    fn learn(&mut self, ahead: &Ahead<D::Pass>, cutting: Duration) {
        if !ahead.tells {
            return;
        }
        let step = Step {
            plan: ahead.plan.as_ref(),
            chances: ahead.chances.as_deref(),
            read: ahead.fed.len() - 1,
            kept: ahead.taken - 1,
            copied: ahead.copied,
            time: ahead.time + cutting,
            first: ahead.first,
            further: ahead.further,
        };
        self.chooser.push(ahead.phase, step);
    }

    /// Takes the next fed token as picked and gives the logits after it.
    fn taken(&mut self) -> Logits {
        let ahead = self.ahead.as_mut().expect("a step's pass");
        ahead.taken += 1;
        self.drafter
            .take(&mut ahead.pass, ahead.taken - 1, &mut self.memory)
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
