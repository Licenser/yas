//! What is typical of times that stray, for what yas measures while it runs.

#[cfg(test)]
mod tests;

use crate::stats::{Milliseconds, Speed, Took};
use std::collections::VecDeque;
use std::time::Instant;

/// The share of the time that may be lost to one kind of measuring.
pub const SPENT: f64 = 0.01;

/// The latest times of work alike, in seconds, at most `HELD`: slow ones come in runs, which are at most half
/// of as many. They have a median from `ENOUGH` on, the quicker of the middle two of an even number.
#[derive(Clone, Debug, Default)]
pub struct Timings<const ENOUGH: usize, const HELD: usize>(VecDeque<f64>);

impl<const ENOUGH: usize, const HELD: usize> Timings<ENOUGH, HELD> {
    /// Adds the latest time, which takes the place of the oldest once `HELD` are there.
    pub fn push(&mut self, seconds: f64) {
        if self.0.len() == HELD {
            self.0.pop_front();
        }
        self.0.push_back(seconds);
    }

    /// Their median, once there are enough.
    #[must_use]
    pub fn typical(&self) -> Option<f64> {
        if self.0.len() < ENOUGH {
            return None;
        }
        let mut sorted: Vec<f64> = self.0.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len().checked_sub(1)? / 2).copied()
    }

    /// Their median, the slower of the middle two of an even number, once there are enough: for choices that a single
    /// quick time must not sway.
    #[must_use]
    pub fn cautious(&self) -> Option<f64> {
        if self.0.len() < ENOUGH {
            return None;
        }
        let mut sorted: Vec<f64> = self.0.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len() / 2).copied()
    }

    /// How many there are.
    #[must_use]
    pub fn held(&self) -> usize {
        self.0.len()
    }

    /// Each of them, the oldest first.
    pub fn each(&self) -> impl Iterator<Item = Milliseconds> {
        self.0.iter().map(|seconds| Milliseconds(seconds * 1e3))
    }

    /// The least of them.
    #[must_use]
    pub fn least(&self) -> Option<f64> {
        self.0.iter().copied().min_by(f64::total_cmp)
    }
}

/// The latest times of work alike, in seconds or seconds for each byte, and when the last was taken.
#[derive(Clone, Debug, Default)]
pub struct Rate<const ENOUGH: usize, const HELD: usize> {
    times: Timings<ENOUGH, HELD>,
    last: Option<Instant>,
}

impl<const ENOUGH: usize, const HELD: usize> Rate<ENOUGH, HELD> {
    /// Adds the latest time.
    pub fn push(&mut self, seconds: f64) {
        self.times.push(seconds);
        self.last = Some(Instant::now());
    }

    /// Their median, once there are enough.
    #[must_use]
    pub fn typical(&self) -> Option<f64> {
        self.times.typical()
    }

    /// Their median as [`Timings::cautious`] tells it.
    #[must_use]
    pub fn cautious(&self) -> Option<f64> {
        self.times.cautious()
    }

    /// When the last was taken.
    #[must_use]
    pub fn last(&self) -> Option<Instant> {
        self.last
    }

    /// How fast work goes whose times are for each byte, as old as its last time.
    #[must_use]
    pub fn speed(&self) -> Option<Speed> {
        Speed::of(self.typical()?, self.last?)
    }

    /// The time work takes whose times are in seconds, as old as its last.
    #[must_use]
    pub fn took(&self) -> Option<Took> {
        Some(Took {
            milliseconds: Milliseconds(self.typical()? * 1e3),
            timed: self.last?,
        })
    }

    /// Whether they have no median yet, or the last was taken before `since`.
    #[must_use]
    pub fn stale(&self, since: Instant) -> bool {
        self.typical().is_none() || self.last.is_none_or(|last| last < since)
    }

    /// How many times are kept.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.times.held()
    }
}

/// A line over a count: what none of it takes, and how much more each takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub start: f64,
    pub rise: f64,
}

impl Line {
    /// The line nearest to `points`, each a count and its time, that does not fall; `None` until
    /// two counts differ.
    #[must_use]
    pub fn through(points: &[(f64, f64)]) -> Option<Self> {
        let all = count(points.len());
        let counts = points.iter().map(|(n, _)| n).sum::<f64>() / all;
        let time = points.iter().map(|(_, t)| t).sum::<f64>() / all;
        let spread: f64 = points.iter().map(|(n, _)| (n - counts).powi(2)).sum();
        let rise: f64 = (points.iter())
            .map(|(n, t)| (n - counts) * (t - time))
            .sum();
        (spread > 0.0).then(|| {
            let rise = (rise / spread).max(0.0);
            Self {
                start: time - rise * counts,
                rise,
            }
        })
    }
}

/// `n` to calculate with.
#[must_use]
pub fn count(n: usize) -> f64 {
    let half = |n: usize| f64::from(u32::try_from(n & 0xffff_ffff).unwrap_or(u32::MAX));
    half(n) + half(n >> 32) * 2.0_f64.powi(32)
}
