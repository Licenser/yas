//! Learns, while yas runs, which of several ways of doing the same work is the quickest at a size.

pub(crate) mod host;
#[cfg(test)]
mod tests;
pub(crate) mod turns;

use crate::instructions::Runnable;
use crate::stats::Milliseconds;
use crate::timings::{SPENT, Timings, count};
use host::HostKernel;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Display;
use std::time::{Duration, Instant};

/// The share of the time that may be lost to trying the other ways, less than a speed told by a
/// watch strays by.
const LOST: f64 = SPENT / 4.0;

/// What timing a run is taken to cost, as a share of its time.
const TIMING: f64 = 0.1;

/// The times of a way that settle whether it is the quickest, of which one may be an outlier.
const ENOUGH: usize = 3;

/// How many times as long as usual an outlier may take.
const OUTLIER: f64 = 10.0;

/// The gain, as a share of the time, from which on a way is worth another look at once.
const GAIN: f64 = 1.0 / 8.0;

/// How far a way may be behind the quickest, as a share of its time, and still be near it.
const NEAR: f64 = 1.0;

/// Which of `WAYS` ways of doing the same work is the quickest, learned apart for sizes less than a
/// quarter apart. Work goes the way that was the quickest lately; another is tried the more seldom
/// the more time that loses. The ways must give the same bits, as timing decides which one is taken.
#[derive(Clone, Debug)]
pub struct Quickest<const WAYS: usize> {
    /// The sizes that came, by their [`class`].
    classes: BTreeMap<usize, Class<WAYS>>,
}

/// Which way a piece of work goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct Run {
    pub way: usize,
    /// Whether [`Quickest::learn`] wants to know the time it took.
    pub timed: bool,
    class: usize,
}

/// What the ways of doing the work `of` took, of which yas picks the quickest.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Compared<O, W> {
    #[serde(flatten)]
    pub of: O,
    pub ways: Vec<WayTimes<W>>,
}

/// What a way took each time it was timed, the oldest first.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WayTimes<W> {
    pub way: W,
    pub milliseconds: Vec<Milliseconds>,
}

/// What is known of sizes alike.
#[derive(Clone, Debug)]
struct Class<const WAYS: usize> {
    /// The first of its sizes that came.
    size: usize,
    runs: usize,
    ways: [Way; WAYS],
    quickest: usize,
    /// The way to time next, and at which run.
    next: (usize, usize),
}

#[derive(Clone, Debug, Default)]
struct Way {
    times: Timings<1, 5>,
    /// The least and the most time it may take by what the nearest sizes did, until it is timed.
    guess: Option<[f64; 2]>,
    /// How many of its runs were to be timed, and the latest of them.
    asked: usize,
    at: usize,
    /// Whether something speaks against what is known of it, and no time was asked for since.
    doubted: bool,
}

impl<const WAYS: usize> Default for Quickest<WAYS> {
    fn default() -> Self {
        Self {
            classes: BTreeMap::new(),
        }
    }
}

impl<const WAYS: usize> Quickest<WAYS> {
    /// The way work of `size` goes now.
    pub fn pick(&mut self, size: usize) -> Run {
        let index = class(size);
        let judged = (self.classes.get(&index)).is_some_and(Class::judged);
        let guesses = (!judged).then(|| std::array::from_fn(|way| self.guess(index, size, way)));
        let class = (self.classes.entry(index)).or_insert_with(|| Class::new(size));
        if let Some(guesses) = guesses {
            class.judge(guesses);
        }
        class.runs += 1;
        let (way, at) = class.next;
        let timed = class.runs >= at;
        if timed {
            let asked = &mut class.ways[way];
            asked.asked += 1;
            asked.at = class.runs;
            asked.doubted = false;
            class.settle();
        }
        Run {
            way: if timed { way } else { class.quickest },
            timed,
            class: index,
        }
    }

    /// The way that is the quickest for work of `size`, once each was timed or is so far behind by the
    /// times of sizes near it that the latest pick timed none.
    #[must_use]
    pub fn quickest(&self, size: usize) -> Option<usize> {
        let class = self.classes.get(&class(size))?;
        (class.timed() || class.runs < class.next.1).then_some(class.quickest)
    }

    /// Learns that `run` took `time`.
    pub fn learn(&mut self, run: Run, time: Duration) {
        let Some(class) = self.classes.get_mut(&run.class) else {
            return;
        };
        let before = class.quickest;
        class.learn(run.way, time.as_secs_f64());
        let quickest = class.quickest;
        if quickest == before {
            return;
        }
        // What changed for one size has likely changed for those next to it.
        let below = self.classes.range(..run.class).next_back();
        let above = self.classes.range(run.class + 1..).next();
        let beside = [below, above].map(|class| class.map(|(index, _)| *index));
        for index in beside.into_iter().flatten() {
            if let Some(class) = self.classes.get_mut(&index) {
                class.doubt(quickest);
            }
        }
    }

    /// The latest times of the ways, which `names` names, for each size that was timed: the first that came of
    /// those alike, which `of` says what it is of.
    pub fn compared<O, W: Copy>(
        &self,
        names: [W; WAYS],
        of: impl Fn(usize) -> O,
    ) -> impl Iterator<Item = Compared<O, W>> {
        let compared = move |class: &Class<WAYS>| Compared {
            of: of(class.size),
            ways: (names.into_iter().zip(&class.ways))
                .map(|(way, known)| WayTimes {
                    way,
                    milliseconds: known.times.each().collect(),
                })
                .filter(|times| !times.milliseconds.is_empty())
                .collect(),
        };
        (self.classes.values().map(compared)).filter(|compared| !compared.ways.is_empty())
    }

    /// The least and the most time that `way` may take for work of `size`, of class `index`, by what it
    /// took for the sizes nearest to it.
    fn guess(&self, index: usize, size: usize, way: usize) -> Option<[f64; 2]> {
        let timed = (self.classes.iter()).filter(|(_, class)| class.ways[way].times.held() > 0);
        let (_, nearest) = timed.min_by_key(|(at, _)| at.abs_diff(index))?;
        let known = &nearest.ways[way];
        // More work takes longer, yet no more so than it is more.
        let more = count(size.max(1)) / count(nearest.size.max(1));
        Some([
            known.least()? * more.min(1.0),
            known.typical()? * more.max(1.0),
        ])
    }
}

impl<const WAYS: usize> Class<WAYS> {
    /// Sizes like `size`, of which nothing is known yet.
    fn new(size: usize) -> Self {
        Self {
            size,
            // Ways that may be near the quickest are due at once.
            runs: wait(0.0, WAYS),
            ways: std::array::from_fn(|_| Way::default()),
            quickest: 0,
            next: (0, 0),
        }
    }

    /// Whether something is known of each way.
    fn judged(&self) -> bool {
        self.ways.iter().all(|way| way.typical().is_some())
    }

    /// Judges the ways of which nothing is known by `guesses`.
    fn judge(&mut self, guesses: [Option<[f64; 2]>; WAYS]) {
        for (way, guess) in self.ways.iter_mut().zip(guesses) {
            if way.typical().is_none() {
                way.guess = guess;
            }
        }
        self.settle();
    }

    /// Whether each way was timed.
    fn timed(&self) -> bool {
        self.ways.iter().all(|way| way.times.held() > 0)
    }

    /// Has the next run try `way`, unless it is the quickest.
    fn doubt(&mut self, way: usize) {
        self.ways[way].doubted |= way != self.quickest;
        self.settle();
    }

    fn learn(&mut self, way: usize, seconds: f64) {
        let others = (self.ways.iter().enumerate()).filter(|(other, _)| *other != way);
        let least = (others.filter_map(|(_, other)| other.typical())).min_by(f64::total_cmp);
        let quickest = way == self.quickest;
        self.ways[way].doubted = least.is_some_and(|least| {
            let (now, then) = if quickest {
                (least, seconds)
            } else {
                (seconds, least)
            };
            now < then * (1.0 - GAIN)
        });
        self.ways[way].times.push(seconds);
        self.settle();
    }

    /// Finds the quickest way and the one to time next.
    fn settle(&mut self) {
        let typical =
            (self.ways.iter().enumerate()).filter_map(|(way, known)| Some((way, known.typical()?)));
        let quickest = typical.min_by(|(_, a), (_, b)| a.total_cmp(b));
        self.quickest = quickest.map_or(0, |(way, _)| way);
        let due = |way: &Way| {
            // By its least time, as a slow run may be an outlier.
            let least = way.least().zip(quickest);
            let behind = least.map_or(0.0, |(time, (_, quickest))| time / quickest - 1.0);
            let unsettled = way.asked < ENOUGH && behind < NEAR;
            if unsettled || way.doubted {
                return 0;
            }
            way.at + wait(behind, WAYS)
        };
        let next = (self.ways.iter().enumerate())
            .map(|(at, way)| (due(way), way.asked, way.typical().is_some(), at))
            .min();
        self.next = next.map_or((0, usize::MAX), |(due, .., way)| (way, due));
    }
}

impl Way {
    fn typical(&self) -> Option<f64> {
        self.times.typical().or(self.guess.map(|[_, most]| most))
    }

    /// The least it usually takes, as far as known: a single time may be an outlier.
    fn least(&self) -> Option<f64> {
        let guess = self.guess.map(|[least, _]| least);
        match self.times.least() {
            Some(time) if self.times.held() > 1 => Some(time),
            Some(time) => Some(guess.unwrap_or(0.0).max(time / OUTLIER).min(time)),
            None => guess,
        }
    }
}

/// How many runs go before the next timed one by one of `ways` ways that is `behind` the quickest
/// by this share of its time, so that all lose no more than [`LOST`].
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn wait(behind: f64, ways: usize) -> usize {
    ((behind.max(0.0) + TIMING) * count(ways) / LOST).min(f64::from(u32::MAX)) as usize
}

/// The class of `size`: four for each power of two, from 4 on.
fn class(size: usize) -> usize {
    match size.checked_ilog2() {
        Some(power @ 2..) => 4 * (power as usize - 2) + (size >> (power - 2)),
        _ => size,
    }
}

/// How often a way of a [`Race`] goes at its turn before it is timed, which has its code and its memory in the cache.
const BEFORE: usize = 3;

/// How often the ways of a [`Race`] take turns, and how often each is timed at its turn.
const TURNS: usize = 2;
const TIMED: usize = 3;

/// Which of several ways of doing the same work is the quickest, by times taken at once.
#[derive(Clone, Debug)]
pub(crate) struct Race {
    pub(crate) quickest: usize,
    /// What each way took, unless it is the only one.
    pub(crate) times: Vec<Timings<1, { TURNS * TIMED }>>,
}

impl Race {
    /// Has each of `ways` ways do the work by `run`, forward and backward in turn, so that none gains by its place.
    /// Each goes for `settled` before it is timed.
    pub(crate) fn of(ways: usize, settled: Duration, mut run: impl FnMut(usize)) -> Self {
        let mut times = vec![Timings::default(); ways];
        if ways < 2 {
            return Self { quickest: 0, times };
        }
        for turn in 0..TURNS {
            for place in 0..ways {
                let way = if turn % 2 == 0 {
                    place
                } else {
                    ways - 1 - place
                };
                (0..BEFORE).for_each(|_| run(way));
                let started = Instant::now();
                while started.elapsed() < settled {
                    run(way);
                }
                for _ in 0..TIMED {
                    let started = Instant::now();
                    run(way);
                    times[way].push(started.elapsed().as_secs_f64());
                }
            }
        }
        let typical = |way: &usize| times[*way].typical().unwrap_or(f64::INFINITY);
        let quickest = (0..ways).min_by(|a, b| typical(a).total_cmp(&typical(b)));
        Self {
            quickest: quickest.unwrap_or(0),
            times,
        }
    }

    /// Logs what the ways, which `names` names, took for `work`.
    pub(crate) fn tell(&self, work: &str, names: impl IntoIterator<Item = impl Display>) {
        let ways = names.into_iter().zip(&self.times);
        let took = ways.filter_map(|(name, times)| {
            let microseconds = times.typical()? * 1e6;
            Some(format!("{name} {microseconds:.2} µs"))
        });
        let took: Vec<_> = took.collect();
        if !took.is_empty() {
            tracing::debug!("{work}: {}", took.join(", "));
        }
    }
}

/// The quickest of `forms` of `kernel`, each with its name, by a [`Race`] of `run` with each. They must give the same
/// bits.
///
/// # Panics
///
/// When there is no form.
pub(crate) fn raced<K: Copy>(
    kernel: HostKernel,
    forms: &[(impl Display, K)],
    mut run: impl FnMut(K),
) -> K {
    let race = Race::of(forms.len(), Runnable::settled(), |way| run(forms[way].1));
    let names: Vec<_> = forms.iter().map(|(name, _)| name.to_string()).collect();
    race.tell(&kernel.to_string(), &names);
    host::keep(kernel, names, &race);
    forms[race.quickest].1
}
