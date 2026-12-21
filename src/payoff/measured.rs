//! What steps cost and drafts save, measured while decoding.

use super::Step;
use crate::timings::{Line, SPENT, Timings, count};
use std::mem;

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

/// The spans of chances whose worth is learned apart: a drafter may overstate some the most.
pub(super) const SPANS: usize = 10;

/// The times of steps and their parts, what the drafter's chances are worth, and when to measure again.
#[derive(Clone, Debug, Default)]
pub(super) struct Measured {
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
    stood: f64,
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
pub(super) struct Costs {
    pub run: f64,
    pub make: f64,
    pub read: f64,
}

/// The latest times of steps alike: of the fewest with a median two may be outliers.
type Times = Timings<ENOUGH, 31>;

impl Measured {
    /// The seconds of a step without the drafter, once measured.
    pub fn plain(&self) -> Option<f64> {
        self.plain.typical()
    }

    /// The drafts that the next step reads to measure the costs.
    pub fn tries(&self) -> usize {
        MEASURING[self.measuring.steps % MEASURING.len()]
    }

    /// The seconds a token of the latest drafted steps takes by `costs`.
    pub fn drafted(&self, costs: Costs) -> f64 {
        self.latest.token(costs)
    }

    /// The tokens the latest drafted steps give on average.
    pub fn tokens(&self) -> f64 {
        self.latest.tokens / self.latest.steps
    }

    /// The time since a step drafted, in steps without the drafter.
    pub fn since_drafted(&self) -> f64 {
        self.since_drafted
    }

    /// The steps that drafted since the costs were first measured.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// How often a draft of `span` hits for each time the drafter says it does.
    pub fn worth(&self, span: usize) -> f64 {
        self.trust[span].worth(span)
    }

    /// How far above the least chance worth reading a draft made after one of `span` is, as far as `certain` ones
    /// before any was made.
    pub fn gain(&self, span: usize, certain: f64) -> f64 {
        self.gains[span].typical(certain)
    }

    /// The lowest chance from which on every one the drafter gives is worth `chance`.
    pub fn said(&self, chance: f64) -> f64 {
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
            self.stood = 0.0;
            let first = count(self.measuring.steps);
            self.stand = Some(self.stand.map_or(first, |before| 2.0 * before));
            self.together = Some((plain, costs));
        } else if !(slowed && step.chances.is_none()) {
            self.stray(step);
        }
        self.stood += seconds / plain;
        self.since_drafted = match step.chances {
            None => self.since_drafted + seconds / plain,
            Some(_) => 0.0,
        };
        let affordable = self.measuring.lost.max(1.0) / SPENT;
        let stand = self.stand.map_or(affordable, |stand| stand.min(affordable));
        if self.stood >= stand || self.strayed.abs() >= self.measuring_takes() {
            self.measure_anew();
        }
    }

    fn measure_anew(&mut self) {
        self.plain = Timings::default();
        self.drafted.clear();
        self.measuring = Measuring::default();
        self.together = None;
        self.strayed = 0.0;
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
    pub fn costs(&self) -> Option<Costs> {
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
