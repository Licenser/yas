//! Finds the quickest of several ways of the same work by runs in turn, between which other work may come.

#[cfg(test)]
mod tests;

use crate::stats::Milliseconds;
use crate::timings::Timings;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::time::Duration;

/// How often each way is timed, in turn with the others: at least, and at most where work is short.
pub(crate) const TURNS: usize = 7;
pub(crate) const MOST_TURNS: usize = 31;

/// Of two ways that take the same, the second takes the first's place by luck no more often than once in so many times.
const LUCK: u32 = 16;

/// The ways of some work, by their places among them, as they are timed.
#[derive(Clone, Debug)]
pub(crate) struct Turns {
    timed: Vec<Timed>,
    /// The ways that may still be the quickest, in the order of a turn, and whether each turn goes backwards: about
    /// half do, so that a machine that gets slower favours no way.
    order: Vec<usize>,
    backwards: Vec<bool>,
    /// The turns in which a way takes less time than the first, for it to take that one's place.
    clear: usize,
    /// The turns done, and the runs of the one under way.
    turn: usize,
    runs: usize,
}

/// What was timed of a way.
#[derive(Clone, Debug, Default)]
struct Timed {
    times: Timings<1, MOST_TURNS>,
    /// Its time in the turn under way.
    last: Duration,
    /// The turns in which it took less than the first.
    less: usize,
}

impl Timed {
    fn typical(&self) -> f64 {
        self.times.typical().unwrap_or(f64::INFINITY)
    }
}

/// The least of `turns` turns that a way must win for its place not to be [`LUCK`]: six of seven, 21 of 31.
fn clear_of(turns: usize) -> usize {
    // How many of all outcomes have so many wins, and so many or more.
    let (mut outcomes, mut more) = (1_u64, 0_u64);
    for wins in (0..=turns).rev() {
        more += outcomes;
        if more * u64::from(LUCK) > 1 << turns {
            return wins + 1;
        }
        outcomes = outcomes * wins as u64 / (turns - wins + 1) as u64;
    }
    0
}

impl Turns {
    /// Of `ways` ways, the first of which keeps its place unless another is clearly quicker, in an order by `seed`.
    pub(crate) fn new(ways: usize, seed: u64) -> Self {
        Self::of(ways, TURNS, seed)
    }

    /// As [`Turns::new`], in `turns` turns, [`MOST_TURNS`] at most.
    pub(crate) fn of(ways: usize, turns: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut order: Vec<usize> = (0..ways).collect();
        order.shuffle(&mut rng);
        let most = rng.random_bool(0.5);
        let turns = turns.min(MOST_TURNS);
        let mut backwards: Vec<bool> = (0..turns).map(|turn| (turn % 2 == 0) == most).collect();
        backwards.shuffle(&mut rng);
        Self {
            timed: vec![Timed::default(); ways],
            order,
            backwards,
            clear: clear_of(turns),
            turn: 0,
            runs: 0,
        }
    }

    /// The way to run next, none once the quickest is known.
    pub(crate) fn next(&self) -> Option<usize> {
        if self.turn == self.backwards.len() || self.order.len() < 2 {
            return None;
        }
        let at = if self.backwards[self.turn] {
            self.order.len() - 1 - self.runs
        } else {
            self.runs
        };
        Some(self.order[at])
    }

    /// Whether the next run belongs to the same turn as the one before.
    pub(crate) const fn goes_on(&self) -> bool {
        self.runs > 0
    }

    /// Learns that the next way took `time`.
    pub(crate) fn learn(&mut self, time: Duration) {
        let Some(place) = self.next() else {
            return;
        };
        self.timed[place].times.push(time.as_secs_f64());
        self.timed[place].last = time;
        self.runs += 1;
        if self.runs < self.order.len() {
            return;
        }
        (self.turn, self.runs) = (self.turn + 1, 0);
        let first = self.timed[0].last;
        for &place in &self.order {
            let timed = &mut self.timed[place];
            timed.less += usize::from(timed.last < first);
        }
        let (lost, timed) = (self.backwards.len() - self.clear, &self.timed);
        let turn = self.turn;
        (self.order).retain(|&place| place == 0 || turn - timed[place].less <= lost);
    }

    /// The ways from the quickest on, those that are not clearly quicker than the first after it.
    pub(crate) fn ranked(&self) -> Vec<usize> {
        let mut ranked: Vec<usize> = (0..self.timed.len()).collect();
        let class = |place: usize| match place {
            0 => 1,
            _ if self.timed[place].less >= self.clear => 0,
            _ => 2,
        };
        ranked.sort_by(|&a, &b| {
            let typical = |place: usize| self.timed[place].typical();
            (class(a).cmp(&class(b))).then(typical(a).total_cmp(&typical(b)))
        });
        ranked
    }

    /// The turns done, and those in which the way at `place` took less than the first.
    pub(crate) fn won(&self, place: usize) -> (usize, usize) {
        (self.turn, self.timed[place].less)
    }

    /// What the way at `place` typically took.
    pub(crate) fn typical(&self, place: usize) -> Milliseconds {
        Milliseconds(self.timed[place].typical() * 1e3)
    }

    /// What the way at `place` took in each turn.
    pub(crate) fn times(&self, place: usize) -> impl Iterator<Item = Milliseconds> {
        self.timed[place].times.each()
    }
}
