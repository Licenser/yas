//! Reads drafts while they pay, by what steps cost and drafts save as measured while decoding.

#[cfg(test)]
mod tests;

use crate::drafting::{DraftCounts, History, Verify, VerifyError};
use crate::timings::{Line, SPENT, Timings, count};
use std::cell::RefCell;
use std::mem;
use std::rc::Rc;
use std::str::FromStr;
use std::time::Duration;

/// The drafts that steps read in turn while the costs of drafting are measured.
const MEASURING: [usize; 2] = [1, 3];

/// The steps of each kind that measuring the costs takes.
const ENOUGH: usize = 5;

/// The most one step strays from the costs, in steps without the drafter: one alone tells little.
const STRAYS: f64 = 0.5;

/// The weight a drafted step loses with each later one, in what drafts save.
const FADES: f64 = 1.0 / 16.0;

/// The weight a draft loses with each later one, in what the drafter's chances are worth.
const TRUST_FADES: f64 = 1.0 / 64.0;

/// Drafts of each span that hit as often as the drafter said, taken for seen before the first, and
/// further drafts as good as certain.
const TRUSTED: f64 = 4.0;

/// Of so many drafted steps one makes further drafts wherever a certain one would pay, to find
/// where they pay by now.
const TRIES: usize = 64;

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

    /// Whether it can tell if the drafts of an answer paid.
    #[must_use]
    pub const fn judges(self) -> bool {
        matches!(self, Self::Tuned | Self::Set(Verify::Gated { .. }))
    }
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

    /// Whether drafting pays in a phase, where one of them tells.
    fn pays(&self) -> Option<bool> {
        let each = [self.thinking.pays(), self.answer.pays()];
        each.into_iter().flatten().reduce(|one, other| one || other)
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

impl From<Verify> for Plan {
    fn from(verify: Verify) -> Self {
        match verify {
            Verify::Fixed(n) => Self::Count(n),
            Verify::Sure(read) | Verify::Gated { sure: read, .. } => {
                Self::Chances { read, make: 0.0 }
            }
        }
    }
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
            Rule::Set(verify) => verify.into(),
        }
    }
}

impl From<Verify> for Chooser {
    fn from(verify: Verify) -> Self {
        Self::Set(verify, History::default())
    }
}

impl Chooser {
    /// How far the next step, of `phase`, drafts, or `None` where it goes without the drafter.
    pub fn plan(&mut self, phase: Phase) -> Option<Plan> {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).plan(),
            Self::Set(verify, history) => history.drafts(*verify).then_some((*verify).into()),
        }
    }

    /// Whether the drafts that `counts` counts, those of an answer, paid, where the rule can tell:
    /// the tuned one by the time they saved, a gated one by what its steps that read drafts kept.
    #[must_use]
    pub fn pays(&self, counts: DraftCounts) -> Option<bool> {
        match self {
            Self::Tuned(tuners) => tuners.borrow().pays(),
            Self::Set(Verify::Gated { least, .. }, _) => {
                let least = f64::from(*least) * count(counts.read);
                Some(counts.read > 0 && count(counts.kept) >= least)
            }
            Self::Set(..) => None,
        }
    }

    /// Has the tuned rule measure anew what steps cost and drafts save, after a time without the
    /// drafter.
    pub fn measure_anew(&self) {
        if let Self::Tuned(tuners) = self {
            let Tuners { thinking, answer } = &mut *tuners.borrow_mut();
            for payoff in [thinking, answer] {
                payoff.measure_anew();
                payoff.latest = Latest::default();
                payoff.stand = None;
            }
        }
    }

    /// Learns from a step of `phase`.
    pub fn push(&mut self, phase: Phase, step: Step) {
        match self {
            Self::Tuned(tuners) => tuners.borrow_mut().of(phase).push(step),
            Self::Set(_, history) => {
                if step.read > 0 {
                    history.push(step.kept);
                }
            }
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
    /// The times of steps without the drafter.
    plain: Times,
    /// The times of steps with the drafter less those of making further drafts, by how many drafts
    /// they read.
    drafted: Vec<Times>,
    /// The times of making a further draft.
    further: Times,
    latest: Latest,
    /// What the drafter's chances are worth, by their span, the lowest first.
    trust: [Trust; SPANS],
    /// What making a further draft gave, by the span of the chance of the one before.
    gains: [Gain; SPANS],
    /// The steps that drafted since the costs were first measured.
    steps: usize,
    /// Whether the latest step drafted.
    drafting: bool,
    measuring: Measuring,
    /// The time since the costs were measured, in steps without the drafter.
    since_measured: f64,
    /// The longest the costs stand, in the same steps: at first as long as they took to measure, as
    /// those steps may have waited for experts to arrive, then twice as long as before.
    stand: Option<f64>,
    /// The seconds of a step without the drafter and the costs of one with it, as last measured
    /// together: those in use follow the kinds of steps that go on.
    together: Option<(f64, Costs)>,
    /// How much longer steps took than `together` tells, in steps without the drafter.
    strayed: f64,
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
    /// The drafts made after each step's first.
    further: f64,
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

/// How far above the least chance worth reading the drafts made after those of a span were.
#[derive(Clone, Copy, Debug, Default)]
struct Gain {
    above: f64,
    made: f64,
}

/// Seconds a step with the drafter takes: `run` with one draft made and none read, `make` more for
/// each further one made and `read` for each one read.
#[derive(Clone, Copy, Debug)]
struct Costs {
    run: f64,
    make: f64,
    read: f64,
}

/// The latest times of steps alike: of the fewest with a median two may be outliers.
type Times = Timings<ENOUGH, 31>;

impl Payoff {
    /// How far the next step drafts, or `None` where it goes without the drafter.
    #[must_use]
    pub fn plan(&self) -> Option<Plan> {
        let plain = self.plain.typical()?;
        let Some(costs) = self.costs() else {
            let drafts = MEASURING[self.measuring.steps % MEASURING.len()];
            return Some(Plan::Count(drafts));
        };
        let drafted = self.latest.token(costs);
        let lost = (drafted - plain) * self.latest.tokens / self.latest.steps;
        if lost > self.since_drafted * plain * SPENT {
            return None;
        }
        // A draft pays where the time it saves, by its chance, is more than its reading.
        let token = plain.min(drafted);
        let (read, make) = (costs.read / token, costs.make / token);
        Some(Plan::Chances {
            read: narrow(self.said(read)),
            make: narrow(self.makes(read, make)),
        })
    }

    /// Whether a token of the latest drafted steps took no longer than one without the drafter, once
    /// both are measured.
    fn pays(&self) -> Option<bool> {
        let (plain, costs) = self.known()?;
        Some(self.latest.token(costs) <= plain)
    }

    fn measure_anew(&mut self) {
        self.plain = Timings::default();
        self.drafted.clear();
        self.measuring = Measuring::default();
        self.together = None;
        self.strayed = 0.0;
    }

    /// The lowest chance the drafter gives from which on a further draft pays, where one pays to
    /// read from the worth `read` on and takes as long to make as `make` tokens.
    fn makes(&self, read: f64, make: f64) -> f64 {
        // No further draft has a better chance than the one before it.
        let certain = self.said(read + make);
        if self.steps.is_multiple_of(TRIES) {
            return certain;
        }
        let pays = |span: &usize| {
            let middle = (count(*span) + 0.5) / count(SPANS);
            let above = middle * self.trust[*span].worth(*span) - read;
            self.gains[*span].typical(above.max(0.0)) >= make
        };
        let paying = (0..SPANS).rev().take_while(pays).count();
        if paying == 0 {
            return f64::INFINITY;
        }
        certain.max(count(SPANS - paying) / count(SPANS))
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
                let further = chances.len().saturating_sub(1);
                let making = step.further.as_secs_f64();
                if further > 0 {
                    self.further.push(making / count(further));
                }
                if self.drafted.len() <= step.read {
                    self.drafted.resize_with(step.read + 1, Times::default);
                }
                self.drafted[step.read].push(seconds - making);
                self.judge(chances, step);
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
            let drafted = self.latest.token(costs);
            let least = self.measuring.tokens * plain.min(drafted);
            self.measuring.lost = (self.measuring.seconds - least) / plain;
            self.since_measured = 0.0;
            let first = count(self.measuring.steps);
            self.stand = Some(self.stand.map_or(first, |before| 2.0 * before));
            self.together = Some((plain, costs));
        } else if !(slowed && step.chances.is_none()) {
            self.stray(step);
        }
        self.since_measured += seconds / plain;
        self.since_drafted = match step.chances {
            None => self.since_drafted + seconds / plain,
            Some(_) => 0.0,
        };
        let affordable = self.measuring.lost.max(1.0) / SPENT;
        let stand = self.stand.map_or(affordable, |stand| stand.min(affordable));
        if self.since_measured >= stand || self.strayed.abs() >= self.measuring_takes() {
            self.measure_anew();
        }
    }

    /// Adds how far `step` strays from the costs measured together.
    fn stray(&mut self, step: Step) {
        let Some((plain, costs)) = self.together else {
            return;
        };
        let told = step.chances.map_or(plain, |chances| {
            let further = count(chances.len().saturating_sub(1));
            costs.run + costs.make * further + costs.read * count(step.read)
        });
        let strayed = (step.time.as_secs_f64() - told) / plain;
        self.strayed += strayed.clamp(-STRAYS, STRAYS);
    }

    /// What measuring the costs takes beyond the faster way by those measured together, at least
    /// one step, in steps without the drafter.
    fn measuring_takes(&self) -> f64 {
        let Some((plain, costs)) = self.together else {
            return f64::INFINITY;
        };
        let token = plain.min(self.latest.token(costs));
        let drafted = MEASURING.map(|drafts| costs.run + costs.read * count(drafts));
        let beyond = |step: f64| (step - token).max(0.0);
        let beyond = beyond(plain) + drafted.into_iter().map(beyond).sum::<f64>();
        (count(ENOUGH) * beyond / plain).max(1.0)
    }

    /// Learns what the `chances` of a step's drafts are worth and what making further ones gave.
    fn judge(&mut self, chances: &[f32], step: Step) {
        let worth = |trust: &[Trust; SPANS], chance: f32| {
            let chance = f64::from(chance);
            chance * trust[span(chance)].worth(span(chance))
        };
        if let Some((plain, costs)) = self.known() {
            self.steps += 1;
            let drafted = self.latest.token(costs);
            let least = costs.read / plain.min(drafted);
            for pair in chances.windows(2) {
                let above = worth(&self.trust, pair[1]) - least;
                self.gains[span(f64::from(pair[0]))].push(above.max(0.0));
            }
        }
        let read = &chances[..step.read];
        let kept = read.iter().map(|chance| worth(&self.trust, *chance)).sum();
        for (i, chance) in read.iter().enumerate() {
            let chance = f64::from(*chance);
            self.trust[span(chance)].push(chance, i < step.kept);
        }
        let further = chances.len().saturating_sub(1);
        self.latest.push(step.read, further, kept);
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
        Line::through(&typical).map(|Line { start, rise }| Costs {
            run: start,
            make: self.further.typical().unwrap_or(0.0),
            read: rise,
        })
    }
}

impl Latest {
    fn push(&mut self, drafts: usize, further: usize, kept: f64) {
        let add = |sum: &mut f64, n| *sum = *sum * (1.0 - FADES) + n;
        add(&mut self.steps, 1.0);
        add(&mut self.drafts, count(drafts));
        add(&mut self.further, count(further));
        add(&mut self.tokens, 1.0 + kept);
    }

    /// The time a token of theirs takes by `costs`.
    fn token(&self, costs: Costs) -> f64 {
        let seconds = costs.run * self.steps + costs.make * self.further + costs.read * self.drafts;
        seconds / self.tokens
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

impl Gain {
    fn push(&mut self, above: f64) {
        self.above = self.above * (1.0 - TRUST_FADES) + above;
        self.made = self.made * (1.0 - TRUST_FADES) + 1.0;
    }

    /// Their average, with that of `certain` drafts taken for seen before the first.
    fn typical(&self, certain: f64) -> f64 {
        (self.above + TRUSTED * certain) / (self.made + TRUSTED)
    }
}

/// The span of chances that holds `chance`.
fn span(chance: f64) -> usize {
    let above = |span: &usize| chance * count(SPANS) >= count(*span);
    (1..SPANS).take_while(above).count()
}

/// A chance in the precision the drafters give theirs in.
#[allow(clippy::cast_possible_truncation)]
fn narrow(chance: f64) -> f32 {
    chance as f32
}
