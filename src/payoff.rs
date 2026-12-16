//! Reads drafts while they pay, by what steps cost and drafts save as measured while decoding.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::draft::{History, Verify, VerifyError};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::mem;
use std::rc::Rc;
use std::str::FromStr;
use std::time::Duration;

/// The drafts that steps read in turn while the costs of drafting are measured.
const MEASURING: [Verify; 2] = [Verify::Fixed(1), Verify::Fixed(3)];

/// The share of the time that may be lost to measuring the costs anew, and as much again to trying
/// drafts where they did not pay.
const SPENT: f64 = 0.01;

/// The weight a drafted step loses with each later one, in what drafts save.
const FADES: f64 = 1.0 / 16.0;

/// The weight a draft loses with each later one, in what the drafter's chances are worth.
const TRUST_FADES: f64 = 1.0 / 64.0;

/// Drafts of each span that hit as often as the drafter said, taken for seen before the first.
const TRUSTED: f64 = 4.0;

/// The spans of chances whose worth is learned apart: a drafter may overstate some the most.
const SPANS: usize = 10;

/// How the drafts that steps read are picked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// By what steps cost and drafts save, learned apart for thinking and for answers.
    Tuned,
    /// By a rule set by hand.
    Set(Verify),
}

impl Rule {
    /// The name of the tuned rule.
    pub const TUNED: &'static str = "tuned";
}

/// A rule that is neither `tuned` nor one set by hand.
#[derive(Debug, thiserror::Error)]
#[error("{0}, nor {tuned}", tuned = Rule::TUNED)]
pub struct RuleError(#[from] VerifyError);

impl FromStr for Rule {
    type Err = RuleError;

    fn from_str(rule: &str) -> Result<Self, Self::Err> {
        if rule == Self::TUNED {
            return Ok(Self::Tuned);
        }
        Ok(Self::Set(rule.parse()?))
    }
}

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

/// Picks the drafts a conversation's steps read.
#[derive(Clone, Debug)]
pub enum Chooser {
    /// Learns with every clone, so what one conversation teaches serves the others.
    Tuned(Rc<RefCell<Tuners>>),
    Set(Verify, History),
}

impl From<Rule> for Chooser {
    fn from(rule: Rule) -> Self {
        match rule {
            Rule::Tuned => Self::Tuned(Rc::default()),
            Rule::Set(verify) => Self::Set(verify, History::default()),
        }
    }
}

impl Chooser {
    /// The rule the next step, of `phase`, reads drafts by, or `None` where it goes without the
    /// drafter.
    pub fn plan(&mut self, phase: Phase) -> Option<Verify> {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).plan(),
            Self::Set(verify, history) => history.drafts(*verify).then_some(*verify),
        }
    }

    /// Learns from a step of `phase`.
    pub fn push(&mut self, phase: Phase, step: Step) {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).push(step),
            Self::Set(_, history) => {
                if step.chances.is_some_and(|chances| !chances.is_empty()) {
                    history.push(step.kept);
                }
            }
        }
    }
}

/// A step that was decoded.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    /// The chance the drafter gave each draft read that it and all before it hit, or `None` when
    /// the drafter did not run.
    pub chances: Option<&'a [f32]>,
    /// The drafts the sampler picked.
    pub kept: usize,
    /// From the token before to the logits of all it read.
    pub time: Duration,
}

/// Decides from the steps before whether the next one drafts, and which drafts it reads.
#[derive(Clone, Debug, Default)]
pub struct Payoff {
    /// The times of steps without the drafter.
    plain: Timings,
    /// The times of steps with the drafter, by how many drafts they read.
    drafted: Vec<Timings>,
    latest: Latest,
    /// What the drafter's chances are worth, by their span, the lowest first.
    trust: [Trust; SPANS],
    /// Whether the latest step drafted.
    drafting: bool,
    measuring: Measuring,
    /// The time since the costs were measured, in steps without the drafter.
    since_measured: f64,
    /// The time since a step drafted, in steps without the drafter.
    since_drafted: f64,
}

/// The steps that measured the costs the last time.
#[derive(Clone, Copy, Debug, Default)]
struct Measuring {
    steps: usize,
    seconds: f64,
    tokens: f64,
    /// What they took beyond the faster way, in steps without the drafter.
    lost: f64,
}

/// What the latest drafted steps read and gave, the later the more weight.
#[derive(Clone, Copy, Debug, Default)]
struct Latest {
    steps: f64,
    drafts: f64,
    /// The tokens they give on average, by what the chances of their drafts are worth: steadier
    /// than those they gave.
    tokens: f64,
}

/// How many drafts of a span of chances hit, of how many by those chances.
#[derive(Clone, Copy, Debug, Default)]
struct Trust {
    hit: f64,
    said: f64,
}

/// Seconds a step with the drafter takes: `run` without a draft read, and `read` more for each.
#[derive(Clone, Copy, Debug)]
struct Costs {
    run: f64,
    read: f64,
}

/// The latest times of steps alike, in seconds.
#[derive(Clone, Debug, Default)]
struct Timings(VecDeque<f64>);

impl Timings {
    /// The times it holds, of which two may be outliers.
    const ENOUGH: usize = 5;

    fn push(&mut self, seconds: f64) {
        if self.0.len() == Self::ENOUGH {
            self.0.pop_front();
        }
        self.0.push_back(seconds);
    }

    /// Their median, once it holds enough.
    fn typical(&self) -> Option<f64> {
        if self.0.len() < Self::ENOUGH {
            return None;
        }
        let mut sorted: Vec<f64> = self.0.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        Some(sorted[sorted.len() / 2])
    }
}

impl Payoff {
    /// The rule the next step reads drafts by, or `None` where it goes without the drafter.
    #[must_use]
    pub fn plan(&self) -> Option<Verify> {
        let plain = self.plain.typical()?;
        let Some(costs) = self.costs() else {
            return Some(MEASURING[self.measuring.steps % MEASURING.len()]);
        };
        let drafted = self.latest.seconds(costs) / self.latest.tokens;
        let lost = (drafted - plain) * self.latest.tokens / self.latest.steps;
        // A further draft pays where the time it saves, by its chance, is more than its reading.
        let least = self.said(costs.read / plain.min(drafted));
        (lost <= self.since_drafted * plain * SPENT).then_some(Verify::Sure(narrow(least)))
    }

    /// The lowest chance from which on every one the drafter gives is worth `chance`.
    fn said(&self, chance: f64) -> f64 {
        let mut least = 1.0;
        for (span, trust) in self.trust.iter().enumerate().rev() {
            let lowest = count(span) / count(SPANS);
            let said = chance / trust.worth(span);
            if said > lowest {
                return said.min(least);
            }
            least = lowest;
        }
        least
    }

    /// Learns from a step.
    pub fn push(&mut self, step: Step) {
        let seconds = step.time.as_secs_f64();
        let measuring = self.known().is_none();
        // A drafted step slows the next, so one without drafts is typical only after another.
        let slowed = mem::replace(&mut self.drafting, step.chances.is_some());
        match step.chances {
            None if slowed => {}
            None => self.plain.push(seconds),
            Some(chances) => {
                let drafts = chances.len();
                if self.drafted.len() <= drafts {
                    self.drafted.resize_with(drafts + 1, Timings::default);
                }
                self.drafted[drafts].push(seconds);
                let mut kept = 0.0;
                for (i, chance) in chances.iter().enumerate() {
                    let chance = f64::from(*chance);
                    let span = span(chance);
                    kept += chance * self.trust[span].worth(span);
                    self.trust[span].push(chance, i < step.kept);
                }
                self.latest.push(drafts, kept);
            }
        }
        if measuring {
            self.measuring.steps += 1;
            self.measuring.seconds += seconds;
            self.measuring.tokens += count(1 + step.kept);
        }
        let Some((plain, costs)) = self.known() else {
            return;
        };
        if measuring {
            let drafted = self.latest.seconds(costs) / self.latest.tokens;
            let least = self.measuring.tokens * plain.min(drafted);
            self.measuring.lost = (self.measuring.seconds - least) / plain;
            self.since_measured = 0.0;
        }
        self.since_measured += seconds / plain;
        self.since_drafted = match step.chances {
            None => self.since_drafted + seconds / plain,
            Some(_) => 0.0,
        };
        if self.measuring.lost.max(1.0) <= self.since_measured * SPENT {
            self.plain = Timings::default();
            self.drafted.clear();
            self.measuring = Measuring::default();
        }
    }

    /// The seconds of a step without the drafter and the costs of one with it, once measured.
    fn known(&self) -> Option<(f64, Costs)> {
        self.plain.typical().zip(self.costs())
    }

    /// The line through the typical times of drafted steps over their drafts, or `None` until two
    /// counts of drafts have one.
    fn costs(&self) -> Option<Costs> {
        let typical: Vec<(f64, f64)> = (self.drafted.iter().enumerate())
            .filter_map(|(drafts, timings)| Some((count(drafts), timings.typical()?)))
            .collect();
        let points = count(typical.len());
        let drafts = typical.iter().map(|(n, _)| n).sum::<f64>() / points;
        let time = typical.iter().map(|(_, t)| t).sum::<f64>() / points;
        let spread: f64 = typical.iter().map(|(n, _)| (n - drafts).powi(2)).sum();
        let rise: f64 = (typical.iter())
            .map(|(n, t)| (n - drafts) * (t - time))
            .sum();
        (spread > 0.0).then(|| {
            let read = (rise / spread).max(0.0);
            Costs {
                run: time - read * drafts,
                read,
            }
        })
    }
}

impl Latest {
    fn push(&mut self, drafts: usize, kept: f64) {
        let add = |sum: &mut f64, n| *sum = *sum * (1.0 - FADES) + n;
        add(&mut self.steps, 1.0);
        add(&mut self.drafts, count(drafts));
        add(&mut self.tokens, 1.0 + kept);
    }

    /// The time they take by `costs`.
    fn seconds(&self, costs: Costs) -> f64 {
        costs.run * self.steps + costs.read * self.drafts
    }
}

impl Trust {
    fn push(&mut self, chance: f64, hit: bool) {
        self.hit = self.hit * (1.0 - TRUST_FADES) + f64::from(u8::from(hit));
        self.said = self.said * (1.0 - TRUST_FADES) + chance;
    }

    /// How often a draft of `span`, whose trust it is, hits for each time the drafter says it does.
    fn worth(&self, span: usize) -> f64 {
        let trusted = TRUSTED * (count(span) + 0.5) / count(SPANS);
        (self.hit + trusted) / (self.said + trusted)
    }
}

/// The span of chances that holds `chance`.
fn span(chance: f64) -> usize {
    let above = |span: &usize| chance * count(SPANS) >= count(*span);
    (1..SPANS).take_while(above).count()
}

/// A number of drafts or tokens of a step, or of times held.
fn count(n: usize) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

/// A chance in the precision the drafters give theirs in.
#[allow(clippy::cast_possible_truncation)]
fn narrow(chance: f64) -> f32 {
    chance as f32
}
