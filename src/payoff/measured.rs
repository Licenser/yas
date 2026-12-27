//! What steps cost, measured while decoding.

use super::Step;
use crate::timings::{Line, SPENT, Timings, count};
use std::mem;
use yas_plan::machine::Drafter;
use yas_plan::units::Seconds;

/// The drafts that steps read in turn while the costs of drafting are measured.
const MEASURING: [usize; 2] = [1, 3];

/// The steps of each kind that measuring the costs takes.
const ENOUGH: usize = 5;

/// The most one step strays from the costs, in steps without the drafter: one alone tells little.
const STRAYS: f64 = 0.5;

/// The checks that costs pass before all are measured anew: a check times only a step without the drafter.
const CHECKS: i32 = 6;

/// The times of steps and their parts, and when to measure again.
#[derive(Clone, Debug, Default)]
pub(super) struct Measured {
    /// The times of steps without the drafter.
    plain: Times,
    /// The times of steps with the drafter less those of making further drafts, by how many drafts
    /// they read.
    drafted: Vec<Times>,
    /// The times of steps on copied drafts alone, by how many they read.
    copied: Vec<Times>,
    /// The times of making a further draft.
    further: Times,
    /// The times until the first draft is made.
    first: Times,
    /// Whether the latest step read or made drafts.
    drafting: bool,
    measuring: Measuring,
    /// The time since the costs were measured or passed a check, in steps without the drafter.
    stood: f64,
    /// How long the costs stand before their first check, in the same steps: at first as long as they took to
    /// measure, as those steps may have waited for experts to arrive, then twice as long as before.
    stand: Option<f64>,
    /// The seconds of a step without the drafter and the costs of one with it, as last measured or
    /// checked together: those in use follow the kinds of steps that go on.
    together: Option<(f64, Costs)>,
    /// How much longer steps took than `together` tells, in steps without the drafter.
    strayed: f64,
    /// Whether the costs stood their time and the next typical step without the drafter checks them.
    checking: bool,
    /// The checks the costs passed since they were measured: each has them stand twice as long.
    passed: i32,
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

    /// Whether the next step goes without the drafter to check the costs.
    pub fn checks(&self) -> bool {
        self.checking
    }

    /// The time of a step that reads `drafts` copied drafts alone, once measured.
    pub fn copied(&self, drafts: usize) -> Option<Seconds> {
        self.copied.get(drafts)?.typical().map(Seconds)
    }

    /// The seconds of a step without the drafter and the costs of one with it, as last measured or checked together.
    pub fn last(&self) -> Option<(f64, Costs)> {
        self.together
    }

    /// The drafts that the next step reads to measure the costs.
    pub fn tries(&self) -> usize {
        MEASURING[self.measuring.steps % MEASURING.len()]
    }

    /// What making drafts takes until the first and for each after it, once measured.
    pub fn drafter(&self) -> Option<Drafter> {
        Some(Drafter {
            first: Seconds(self.first.typical()?),
            further: Seconds(self.further.typical().unwrap_or(0.0)),
        })
    }

    /// Learns from a step, where the faster way takes `token` seconds a token by a step without the drafter and
    /// the costs of one with it.
    pub fn push(&mut self, step: Step, token: impl Fn(f64, Costs) -> f64) {
        let seconds = step.time.as_secs_f64();
        let measuring = self.known().is_none();
        let copied = step.chances.is_none() && step.read > 0;
        // A step with drafts slows the next, so one without is typical only after another.
        let slowed = mem::replace(&mut self.drafting, copied || step.chances.is_some());
        let typical = step.chances.is_some() || !(copied || slowed);
        match step.chances {
            None if copied => {
                if self.copied.len() <= step.read {
                    self.copied.resize_with(step.read + 1, Times::default);
                }
                self.copied[step.read].push(seconds);
            }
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
                self.first.push(step.first.as_secs_f64());
            }
        }
        if measuring && !copied {
            self.measuring.steps += 1;
            self.measuring.seconds += seconds;
            self.measuring.tokens += count(1 + step.kept);
        }
        let Some((plain, costs)) = self.known() else {
            return;
        };
        if measuring {
            let least = self.measuring.tokens * token(plain, costs);
            self.measuring.lost = (self.measuring.seconds - least) / plain;
            self.stood = 0.0;
            let first = count(self.measuring.steps);
            self.stand = Some(self.stand.map_or(first, |before| 2.0 * before));
            self.together = Some((plain, costs));
        } else if typical {
            self.stray(step);
        }
        self.stood += seconds / plain;
        if self.checking && step.chances.is_none() && typical {
            self.checked(seconds > token(plain, costs));
            return;
        }
        let pays = token(plain, costs) < plain;
        let affordable = self.measuring.lost.max(1.0) / SPENT;
        let first = self.stand.map_or(affordable, |stand| stand.min(affordable));
        let checked = first * 2.0_f64.powi(self.passed);
        let stand = if pays {
            checked
        } else {
            checked.min(affordable)
        };
        if self.strayed.abs() >= self.measuring_takes(&token) {
            self.measure_anew();
        } else if self.stood >= stand {
            // Where drafting pays, a step without the drafter tells whether it still does.
            self.checking = pays && self.passed < CHECKS;
            if !self.checking {
                self.measure_anew();
            }
        }
    }

    /// Ends a check: costs that `hold` stand twice as long and are what steps stray from; others are measured anew.
    fn checked(&mut self, hold: bool) {
        self.checking = false;
        if hold {
            self.stood = 0.0;
            self.passed += 1;
            self.together = self.known();
            self.strayed = 0.0;
        } else {
            self.measure_anew();
        }
    }

    fn measure_anew(&mut self) {
        // TODO: let new times push the old out: 0.5% less of DeepSeek's thinking time, 0.8% more after a sudden change (replay).
        self.plain = Timings::default();
        self.drafted.clear();
        self.measuring = Measuring::default();
        self.strayed = 0.0;
        self.checking = false;
        self.passed = 0;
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
    fn measuring_takes(&self, token: impl Fn(f64, Costs) -> f64) -> f64 {
        let Some((plain, costs)) = self.together else {
            return f64::INFINITY;
        };
        let token = token(plain, costs);
        let drafted = MEASURING.map(|drafts| costs.run + costs.read * count(drafts));
        let beyond = |step: f64| (step - token).max(0.0);
        let beyond = beyond(plain) + drafted.into_iter().map(beyond).sum::<f64>();
        (count(ENOUGH) * beyond / plain).max(1.0)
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
