//! Has GLADOS choose the drafts that steps read, by what it expects steps to take or, where it tells nothing, by
//! what they took.

mod measured;
#[cfg(test)]
mod tests;

use measured::{Costs, Measured};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
pub use yas_plan::drafting::Copies;
use yas_plan::drafting::{Choice, Drafting, StepCosts};
use yas_plan::machine::Drafter;
use yas_plan::units::{Belief, Seconds};

/// What a step's first token belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Thinking,
    Answer,
}

/// The tuned rule of each phase: their drafts hit differently.
#[derive(Clone, Debug, Default)]
pub struct Tuners {
    thinking: Payoff,
    answer: Payoff,
}

impl Tuners {
    /// The rule of `phase`.
    pub fn of(&mut self, phase: Phase) -> &mut Payoff {
        // TODO: start the answer's from how the reply's thinking drafted: 0.1% less time a token at most on DeepSeek (A40, replay).
        match phase {
            Phase::Thinking => &mut self.thinking,
            Phase::Answer => &mut self.answer,
        }
    }
}

/// How far a step drafts.
#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    /// It makes and reads this many drafts.
    Count(usize),
    /// It reads the drafts whose chance, that they and all before them hit, is at least `read`, and
    /// makes a further one after a draft whose chance is at least `make`.
    Chances { read: f32, make: f32 },
    /// It makes and reads those that save the most time.
    Chosen(Choice),
}

impl Plan {
    /// How many of the drafts made with `chances` it reads.
    #[must_use]
    pub fn reads(&self, chances: &[f32]) -> usize {
        match self {
            Self::Count(n) => chances.len().min(*n),
            Self::Chances { read, .. } => {
                chances.iter().take_while(|chance| *chance >= read).count()
            }
            Self::Chosen(choice) => choice.reads(chances.iter().copied().map(belief)),
        }
    }

    /// How many of the drafts `copied` it reads after the `read` it reads of those made with `chances`.
    #[must_use]
    pub fn reads_on(&self, read: usize, chances: &[f32], copied: Copies) -> usize {
        let Self::Chosen(choice) = self else {
            return 0;
        };
        let chances: Vec<Belief> = chances.iter().copied().map(belief).collect();
        choice.reads_on(read, &chances, copied)
    }

    /// Whether a drafter that scores a draft once made makes another after `made` of them, with the
    /// `chance` that they all hit.
    #[must_use]
    pub fn goes_on(&self, made: usize, chance: f32) -> bool {
        match self {
            Self::Count(n) => made < *n,
            Self::Chances { read, make } => chance >= read.max(*make),
            Self::Chosen(choice) => choice.goes_on(made, belief(chance)),
        }
    }
}

/// Picks the drafts a conversation's steps read, by what steps cost and drafts save, learned apart for thinking
/// and for answers.
#[derive(Clone, Debug)]
pub enum Chooser {
    /// Learns with every clone, so what one conversation teaches serves the others.
    Tuned(Rc<RefCell<Tuners>>),
    /// Drafts as far at every step.
    Always(Plan),
}

impl Default for Chooser {
    fn default() -> Self {
        Self::Tuned(Rc::default())
    }
}

impl Chooser {
    /// How far the next step, of `phase`, drafts where it reads `most` drafts at most, or `None` where it goes
    /// without the drafter; `foreseen` is what steps are expected to take, where that is told.
    pub fn plan(
        &mut self,
        phase: Phase,
        most: usize,
        foreseen: Option<&StepCosts>,
    ) -> Option<Plan> {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).plan(most, foreseen),
            Self::Always(plan) => Some(plan.clone()),
        }
    }

    /// How many of the drafts `copied` the next step, of `phase`, reads without the drafter; it reads `most` drafts at
    /// most, and `foreseen` is as for [`Chooser::plan`].
    pub fn alone(
        &mut self,
        phase: Phase,
        most: usize,
        foreseen: Option<&StepCosts>,
        copied: Copies,
    ) -> usize {
        match self {
            Self::Tuned(tuners) => (tuners.borrow_mut().of(phase)).alone(most, foreseen, copied),
            Self::Always(_) => 0,
        }
    }

    /// Learns from a step of `phase`.
    pub fn push(&mut self, phase: Phase, step: Step) {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).push(step),
            Self::Always(_) => {}
        }
    }
}

/// A step that was decoded.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    /// How far it drafted, where the drafter ran.
    pub plan: Option<&'a Plan>,
    /// The chance the drafter gave each draft made that it and all before it hit, or `None` when
    /// the drafter did not run.
    pub chances: Option<&'a [f32]>,
    /// The drafts read: the first of those made, then the copied ones.
    pub read: usize,
    /// The drafts the sampler picked.
    pub kept: usize,
    /// The match that the copied drafts follow and how many of them it read, or one it read none of.
    pub copied: Option<Copies>,
    /// From the token before to the logits of all it read.
    pub time: Duration,
    /// What making the first draft took of it.
    pub first: Duration,
    /// What making the drafts after the first took of it.
    pub further: Duration,
}

/// Decides from the steps before whether the next one drafts, and which drafts it reads.
#[derive(Clone, Debug, Default)]
pub struct Payoff {
    measured: Measured,
    drafting: Drafting,
}

impl Payoff {
    /// How far the next step drafts where it reads `most` drafts at most, or `None` where it goes without the
    /// drafter: by what steps take as `foreseen`, or else as measured.
    #[must_use]
    pub fn plan(&self, most: usize, foreseen: Option<&StepCosts>) -> Option<Plan> {
        // TODO: find what moves the drafts an answer between starts: Qwen4-35B drafts 478 or 514 tokens for an answer of 512 in two starts of one build, 4.47 and 4.38 ms a token (A40); 374 for 384 with its streams in kernels of their own, 6.38 ms for 6.33 at the same time a step (RTX 2080 Ti).
        if foreseen.is_none() && self.measured.checks() {
            return None;
        }
        if let Some((costs, drafter)) = self.costs(most, foreseen) {
            return self.drafting.choose(costs, drafter).map(Plan::Chosen);
        }
        let measured = &self.measured;
        if foreseen.is_some() {
            return Some(Plan::Count(1));
        }
        measured.plain().map(|_| Plan::Count(measured.tries()))
    }

    /// How many of the drafts `copied` the next step reads without the drafter, where it reads `most` at most: by what
    /// steps take as `foreseen`, or else as last measured; none until that is known.
    #[must_use]
    pub fn alone(&self, most: usize, foreseen: Option<&StepCosts>, copied: Copies) -> usize {
        let last = || self.measured.last();
        let costs = (self.costs(most, foreseen))
            .or_else(|| last().map(|(plain, costs)| of_steps(plain, costs, most)));
        costs.map_or(0, |(costs, drafter)| {
            let costs = match foreseen {
                Some(_) => costs,
                None => costs.but(|drafts| self.measured.copied(drafts)),
            };
            self.drafting.alone(&costs, drafter, copied)
        })
    }

    /// What steps of up to `most` drafts take, as `foreseen` or else as measured, and what the drafter does.
    fn costs(&self, most: usize, foreseen: Option<&StepCosts>) -> Option<(StepCosts, Drafter)> {
        let measured = &self.measured;
        // TODO: correct each by its steps' times: Flash-Next 1% sooner behind a long prompt, 2% later behind a short one (A40).
        // TODO: go by the drafted steps' times once known: 1.1 to 1.7% more tok/s on Flash-Next, -0.1 to 1.2% on DeepSeek (replay).
        if let Some(foreseen) = foreseen {
            return Some((foreseen.up_to(most), measured.drafter()?));
        }
        Some(of_steps(measured.plain()?, measured.costs()?, most))
    }

    /// Learns from a step.
    pub fn push(&mut self, step: Step) {
        let made = step.read - step.copied.map_or(0, |copied| copied.drafts);
        if let Some(Copies { matched, drafts }) = step.copied
            && (drafts == 0 || step.kept >= made)
        {
            let kept = step.kept.saturating_sub(made);
            self.drafting.copied(matched, drafts, kept);
        }
        if let Some(chances) = step.chances {
            let chances: Vec<Belief> = chances.iter().copied().map(belief).collect();
            let choice = match step.plan {
                Some(Plan::Chosen(choice)) => Some(choice),
                _ => None,
            };
            (self.drafting).drafted(choice, &chances, made, step.kept.min(made));
        } else {
            self.drafting.rested(Seconds(step.time.as_secs_f64()));
        }
        let drafting = &self.drafting;
        self.measured.push(step, |plain, costs| {
            let (costs, drafter) = of_steps(plain, costs, drafting.most_read());
            let token = drafting.token(&costs, drafter);
            token.map_or(plain, |token| token.0.min(plain))
        });
    }
}

/// What steps of up to `most` drafts take, and what the drafter does, by a step without it of `plain` seconds and
/// the `costs` of those with it.
fn of_steps(plain: f64, costs: Costs, most: usize) -> (StepCosts, Drafter) {
    let drafter = Drafter {
        first: Seconds(costs.run - plain),
        further: Seconds(costs.make),
    };
    let steps = StepCosts::line(Seconds(plain), Seconds(costs.read), most);
    (steps, drafter)
}

fn belief(chance: f32) -> Belief {
    Belief(f64::from(chance))
}
