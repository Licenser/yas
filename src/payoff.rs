//! Reads drafts while they pay, by what steps cost and drafts save as measured while decoding.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::draft::Verify;
use std::collections::VecDeque;
use std::time::Duration;

/// What steps read in turn while the costs are measured.
const MEASURING: [Option<Verify>; 3] = [None, Some(Verify::Fixed(1)), Some(Verify::Fixed(3))];

/// The share of the time that may be lost to measuring the costs anew, and as much again to trying
/// drafts where they did not pay.
const SPENT: f64 = 0.01;

/// The weight a drafted step loses with each later one, in what drafts save.
const FADES: f64 = 1.0 / 32.0;

/// The weight a drafted step loses with each later one, in what the drafter's chances are worth.
const TRUST_FADES: f64 = 1.0 / 16.0;

/// Drafts that hit as often as the drafter said, taken for seen before the first.
const TRUSTED: f64 = 4.0;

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
    trust: Trust,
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
    tokens: f64,
}

/// How many drafts hit, of how many by the drafter's chances.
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
        let Some((plain, costs)) = self.known() else {
            return MEASURING[self.measuring.steps % MEASURING.len()];
        };
        let drafted = self.latest.seconds(costs) / self.latest.tokens;
        let lost = (drafted - plain) * self.latest.tokens / self.latest.steps;
        // A further draft pays where the time it saves, by its chance, is more than its reading.
        let least = costs.read / plain.min(drafted) / self.trust.worth();
        (lost <= self.since_drafted * plain * SPENT).then_some(Verify::Sure(narrow(least.min(1.0))))
    }

    /// Learns from a step.
    pub fn push(&mut self, step: Step) {
        let seconds = step.time.as_secs_f64();
        let measuring = self.known().is_none();
        match step.chances {
            None => self.plain.push(seconds),
            Some(chances) => {
                let drafts = chances.len();
                if self.drafted.len() <= drafts {
                    self.drafted.resize_with(drafts + 1, Timings::default);
                }
                self.drafted[drafts].push(seconds);
                self.latest.push(drafts, step.kept);
                self.trust.push(chances, step.kept);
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
    fn push(&mut self, drafts: usize, kept: usize) {
        let add = |sum: &mut f64, n| *sum = *sum * (1.0 - FADES) + n;
        add(&mut self.steps, 1.0);
        add(&mut self.drafts, count(drafts));
        add(&mut self.tokens, count(1 + kept));
    }

    /// The time they take by `costs`.
    fn seconds(&self, costs: Costs) -> f64 {
        costs.run * self.steps + costs.read * self.drafts
    }
}

impl Trust {
    fn push(&mut self, chances: &[f32], kept: usize) {
        let said: f64 = chances.iter().copied().map(f64::from).sum();
        self.hit = self.hit * (1.0 - TRUST_FADES) + count(kept);
        self.said = self.said * (1.0 - TRUST_FADES) + said;
    }

    /// How often a draft hits for each time the drafter says it does.
    fn worth(&self) -> f64 {
        (self.hit + TRUSTED) / (self.said + TRUSTED)
    }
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
