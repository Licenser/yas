//! Finds, while the files are read, how long the reads are to be and how many are made at once.

#[cfg(test)]
mod tests;

use super::cursor::Sizes;
use crate::progress::ReadSpeed;
use crate::stats::Speed;
use crate::timings::{Line, Rate, SPENT, count};
use std::collections::BTreeMap;

/// The share of its time that a read may lose to its start, while others go on.
const START: usize = 8;

/// The reads that tell what one takes by its length, and of how many one is as short as can be.
const READS: usize = 32;
const SHORT: usize = 8;

/// Reads of each reader that tell how fast so many readers are, and how many tell that they are
/// far too slow.
const ROUND: usize = 6;
const SOON: usize = 2;

/// How much slower than the quickest is far too slow.
const SLOW: f64 = 0.25;

/// The gain in speed that is worth a further reader.
const GAIN: f64 = 0.05;

/// How the files are read so that it suits the disk: in reads long enough that their starts cost
/// little, through the gaps that take less than a start, as many at once as it answers the fastest.
#[derive(Clone, Debug)]
pub struct Pace {
    sizes: Sizes,
    /// What the lengths of the reads are whole multiples of.
    align: usize,
    /// Bytes that the buffers may take together.
    most: usize,
    /// The reads since the sizes were last looked at.
    reads: Vec<Took>,
    readers: usize,
    /// Seconds a byte took, by how many were read at once.
    speeds: BTreeMap<usize, Rate<1, 5>>,
    /// How fast they were in the shorter reads before.
    shorter: BTreeMap<usize, Speed>,
    round: Round,
    /// Rounds since a number of readers other than the quickest was tried.
    settled: usize,
}

/// What a read of `len` bytes took, in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Took {
    pub len: usize,
    /// Bytes of the pieces it brought.
    pub brought: usize,
    pub read: f64,
}

/// The reads that time a number of readers.
#[derive(Clone, Copy, Debug)]
struct Round {
    /// Reads yet to end that began before it.
    before: usize,
    began: f64,
    bytes: usize,
}

impl Pace {
    /// The pace of a load whose first reads have the sizes `first` and are made by `readers` at
    /// once, in whole `align` bytes into buffers of up to `most` bytes together.
    #[must_use]
    pub fn new(first: Sizes, readers: usize, most: usize, align: usize) -> Self {
        Self {
            sizes: Sizes {
                chunk: first.chunk.next_multiple_of(align),
                ..first
            },
            align,
            most,
            reads: Vec::new(),
            readers,
            speeds: BTreeMap::new(),
            shorter: BTreeMap::new(),
            round: Round::after(1),
            settled: 0,
        }
    }

    /// How many reads are to be made at once.
    #[must_use]
    pub fn readers(&self) -> usize {
        self.readers
    }

    /// Bytes that the buffers may take together.
    #[must_use]
    pub fn most(&self) -> usize {
        self.most
    }

    /// How fast each number of readers tried read, in the longest reads it made, the fewest first.
    #[must_use]
    pub fn speeds(&self) -> Vec<ReadSpeed> {
        let speeds = self.known().into_iter();
        let speed = |(readers, speed)| ReadSpeed { readers, speed };
        speeds.map(speed).collect()
    }

    /// [`Pace::speeds`] by the number of readers.
    fn known(&self) -> BTreeMap<usize, Speed> {
        let mut known = self.shorter.clone();
        let latest = self.speeds.iter();
        known.extend(latest.filter_map(|(&readers, rate)| Some((readers, rate.speed()?))));
        known
    }

    /// The longest of the reads to come, as far as known.
    #[must_use]
    pub fn chunk(&self) -> usize {
        self.sizes.chunk
    }

    /// The sizes of the next read: now and then as short a one as can be, which tells what starting
    /// one takes.
    #[must_use]
    pub fn next(&self) -> Sizes {
        let short = self.reads.iter().filter(|took| took.len == self.align);
        let shorten = short.count() * SHORT < self.reads.len();
        Sizes {
            chunk: if shorten {
                self.align
            } else {
                self.sizes.chunk
            },
            ..self.sizes
        }
    }

    /// Learns what a read that ended at `now` took, in seconds from the load's start.
    pub fn learn(&mut self, took: Took, now: f64) {
        self.reads.push(took);
        if self.reads.len() == READS {
            self.measure();
            self.reads.clear();
        }
        if self.round.before > 0 {
            self.round.before -= 1;
            self.round.began = now;
            return;
        }
        self.round.bytes += took.brought;
        let speed = (now - self.round.began) / count(self.round.bytes.max(1));
        let done = self.round.bytes / (self.readers * self.sizes.chunk);
        let slow = self
            .least()
            .is_some_and(|least| speed > least * (1.0 + SLOW));
        if done >= ROUND || slow && done >= SOON {
            self.speeds.entry(self.readers).or_default().push(speed);
            self.turn();
        }
    }

    /// Sets the sizes by what the latest reads took.
    fn measure(&mut self) {
        let took = self.reads.iter().map(|took| (took.len, took.read));
        let Some(line) = typical(&took.collect::<Vec<_>>()) else {
            return;
        };
        let start = starting(line);
        self.sizes.gap = start.min(self.sizes.chunk);
        let wanted = start.saturating_mul(START);
        // A read longer than it must be costs nothing but memory, so they only grow.
        let longer = self.sizes.chunk * if wanted >= self.sizes.chunk * 4 { 4 } else { 2 };
        let best = self.best().map_or(self.readers, |(readers, _)| readers);
        if wanted >= longer && longer * best <= self.most {
            self.sizes.chunk = longer;
            self.shorter = self.known();
            self.speeds.clear();
            self.set(best);
        }
    }

    /// Chooses how many read in the next round: the best number, or now and then half or twice it.
    fn turn(&mut self) {
        let Some((best, quickest)) = self.best() else {
            return;
        };
        self.settled += 1;
        let fits = |readers: &usize| *readers > 0 && readers * self.sizes.chunk <= self.most;
        let due = [best / 2, best * 2]
            .into_iter()
            .filter(fits)
            .find(|beside| {
                let speed = self.speeds.get(beside).and_then(Rate::cautious);
                speed.is_none_or(|speed| {
                    let behind = (speed / quickest - 1.0).max(GAIN);
                    count(self.settled) * SPENT >= behind
                })
            });
        if due.is_some() {
            self.settled = 0;
        }
        self.set(due.unwrap_or(best));
    }

    /// Starts a round of `readers` at once.
    fn set(&mut self, readers: usize) {
        self.round = Round::after(readers.max(self.readers));
        if readers != self.readers {
            self.readers = readers;
            self.reads.clear();
        }
    }

    /// The fewest readers that are about the quickest, and what a byte took with them.
    fn best(&self) -> Option<(usize, f64)> {
        let most = self.least()? * (1.0 + GAIN);
        let speeds = self.speeds.iter();
        let mut speeds = speeds.filter_map(|(&readers, times)| Some((readers, times.cautious()?)));
        speeds.find(|(_, speed)| *speed <= most)
    }

    /// The least that a byte took with any number of readers.
    fn least(&self) -> Option<f64> {
        (self.speeds.values().filter_map(Rate::cautious)).min_by(f64::total_cmp)
    }
}

impl Round {
    /// A round that starts once the reads that `readers` make at once are done.
    fn after(readers: usize) -> Self {
        Self {
            before: readers,
            began: 0.0,
            bytes: 0,
        }
    }
}

/// The line that most of `points`, each a length and its time, lie near, whatever the others are;
/// `None` when all have one length.
fn typical(points: &[(usize, f64)]) -> Option<Line> {
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    };
    let pairs = (points.iter().enumerate())
        .flat_map(|(i, &from)| points[i + 1..].iter().map(move |&to| (from, to)));
    let rises = (pairs.filter(|((a, _), (b, _))| a != b))
        .map(|((a, then), (b, time))| (time - then) / (count(b) - count(a)));
    let rise = median(rises.collect())?.max(0.0);
    let starts = points.iter().map(|&(len, time)| time - rise * count(len));
    let start = median(starts.collect())?;
    Some(Line { start, rise })
}

/// The bytes that take as long as a start does, by `line`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn starting(line: Line) -> usize {
    // A start that hides what the bytes take is worth any number of them.
    (line.start.max(0.0) / line.rise.max(f64::MIN_POSITIVE)) as usize
}
