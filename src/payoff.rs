//! Reads drafts while they pay, by what steps cost and drafts save as measured while decoding.

mod measured;
#[cfg(test)]
mod tests;

use crate::timings::{SPENT, count};
use measured::{Measured, SPANS};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

/// Of so many drafted steps one makes further drafts wherever a certain one would pay, to find
/// where they pay by now.
const TRIES: usize = 64;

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
        match phase {
            Phase::Thinking => &mut self.thinking,
            Phase::Answer => &mut self.answer,
        }
    }
}

/// How far a step drafts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan {
    /// It makes and reads this many drafts.
    Count(usize),
    /// It reads the drafts whose chance, that they and all before them hit, is at least `read`, and
    /// makes a further one after a draft whose chance is at least `make`.
    Chances { read: f32, make: f32 },
}

impl Plan {
    /// How many of the drafts made with `chances` it reads.
    #[must_use]
    pub fn reads(self, chances: &[f32]) -> usize {
        match self {
            Self::Count(n) => n.min(chances.len()),
            Self::Chances { read, .. } => {
                chances.iter().take_while(|chance| **chance >= read).count()
            }
        }
    }

    /// Whether a drafter that scores a draft once made makes another after `made` of them, with the
    /// `chance` that they all hit.
    #[must_use]
    pub fn goes_on(self, made: usize, chance: f32) -> bool {
        match self {
            Self::Count(n) => made < n,
            Self::Chances { read, make } => chance >= read.max(make),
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
    #[cfg(test)]
    Always(Plan),
}

impl Default for Chooser {
    fn default() -> Self {
        Self::Tuned(Rc::default())
    }
}

impl Chooser {
    /// How far the next step, of `phase`, drafts, or `None` where it goes without the drafter.
    pub fn plan(&mut self, phase: Phase) -> Option<Plan> {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).plan(),
            #[cfg(test)]
            Self::Always(plan) => Some(*plan),
        }
    }

    /// Learns from a step of `phase`.
    pub fn push(&mut self, phase: Phase, step: Step) {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).push(step),
            #[cfg(test)]
            Self::Always(_) => {}
        }
    }
}

/// A step that was decoded.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    /// The chance the drafter gave each draft made that it and all before it hit, or `None` when
    /// the drafter did not run.
    pub chances: Option<&'a [f32]>,
    /// The drafts read, the first of those made.
    pub read: usize,
    /// The drafts the sampler picked.
    pub kept: usize,
    /// From the token before to the logits of all it read.
    pub time: Duration,
    /// What making the drafts after the first took of it.
    pub further: Duration,
}

/// Decides from the steps before whether the next one drafts, and which drafts it reads.
#[derive(Clone, Debug, Default)]
pub struct Payoff {
    measured: Measured,
}

impl Payoff {
    /// How far the next step drafts, or `None` where it goes without the drafter.
    #[must_use]
    pub fn plan(&self) -> Option<Plan> {
        let measured = &self.measured;
        let plain = measured.plain()?;
        let Some(costs) = measured.costs() else {
            return Some(Plan::Count(measured.tries()));
        };
        let drafted = measured.drafted(costs);
        let lost = (drafted - plain) * measured.tokens();
        if lost > measured.since_drafted() * plain * SPENT {
            return None;
        }
        // A draft pays where the time it saves, by its chance, is more than its reading.
        let token = plain.min(drafted);
        let (read, make) = (costs.read / token, costs.make / token);
        Some(Plan::Chances {
            read: narrow(measured.said(read)),
            make: narrow(self.makes(read, make)),
        })
    }

    /// The lowest chance the drafter gives from which on a further draft pays, where one pays to
    /// read from the worth `read` on and takes as long to make as `make` tokens.
    fn makes(&self, read: f64, make: f64) -> f64 {
        let measured = &self.measured;
        // No further draft has a better chance than the one before it.
        let certain = measured.said(read + make);
        if measured.steps().is_multiple_of(TRIES) {
            return certain;
        }
        let pays = |span: &usize| {
            let middle = (count(*span) + 0.5) / count(SPANS);
            let above = middle * measured.worth(*span) - read;
            measured.gain(*span, above.max(0.0)) >= make
        };
        let paying = (0..SPANS).rev().take_while(pays).count();
        if paying == 0 {
            return f64::INFINITY;
        }
        certain.max(count(SPANS - paying) / count(SPANS))
    }

    /// Learns from a step.
    pub fn push(&mut self, step: Step) {
        self.measured.push(step);
    }
}

/// A chance in the precision the drafters give theirs in.
#[allow(clippy::cast_possible_truncation)]
fn narrow(chance: f64) -> f32 {
    chance as f32
}
