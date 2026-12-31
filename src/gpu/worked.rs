//! What a GPU's work took, summed by what it was.

#[cfg(test)]
mod tests;

use super::{Bytes, Timing};
use crate::probes;
use crate::stats::Milliseconds;
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// What the pieces of work of one name took together.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Worked {
    /// The kernel, or what was copied where.
    pub name: String,
    pub count: usize,
    /// What they read or wrote, where they tell it; a matrix that several tokens share a read of counts once.
    pub bytes: Bytes,
    pub milliseconds: Milliseconds,
}

/// What the work of a GPU's two streams took, the longest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Streams {
    /// The kernels, and the copies in turn with them.
    pub work: Vec<Worked>,
    /// The copies beside them.
    pub copies: Vec<Worked>,
}

/// The timed work of a stream.
#[derive(Default)]
pub(super) struct Timings {
    /// Whether the work queued from now on is timed though no tracer asks.
    wanted: AtomicBool,
    /// Whether the work queued now goes into a graph, which cannot hold the events that time work.
    captured: AtomicBool,
    pub(super) timing: Mutex<Timing>,
    pub(super) sums: Mutex<Sums>,
}

impl Timings {
    /// Whether work queued now is to be timed: a tracer may attach at any time, also amid a capture.
    pub(super) fn on(&self) -> bool {
        (probes::gpu_timing() || self.wanted()) && !self.captured.load(Ordering::Relaxed)
    }

    /// Notes whether the work queued from now on goes into a graph.
    pub(super) fn capture(&self, captured: bool) {
        self.captured.store(captured, Ordering::Relaxed);
    }

    /// Whether what is timed is summed, for who asked for it.
    pub(super) fn wanted(&self) -> bool {
        self.wanted.load(Ordering::Relaxed)
    }

    /// Has the work queued from now on timed and summed, or no more.
    pub(super) fn want(&self, wanted: bool) {
        self.wanted.store(wanted, Ordering::Relaxed);
    }
}

/// What work took by its name.
#[derive(Debug, Default)]
pub(super) struct Sums(BTreeMap<&'static CStr, Sum>);

#[derive(Debug, Default)]
struct Sum {
    count: usize,
    bytes: usize,
    time: Duration,
}

impl Sums {
    /// Adds a piece of work of `name` that moved `bytes` bytes in `time`.
    pub(super) fn add(&mut self, name: &'static CStr, bytes: usize, time: Duration) {
        let sum = self.0.entry(name).or_default();
        sum.count += 1;
        sum.bytes += bytes;
        sum.time += time;
    }

    /// Gives the sums, the longest first, and starts anew.
    pub(super) fn take(&mut self) -> Vec<Worked> {
        let mut sums: Vec<_> = std::mem::take(&mut self.0).into_iter().collect();
        sums.sort_by_key(|(_, sum)| Reverse(sum.time));
        let told = |(name, sum): (&CStr, Sum)| Worked {
            name: name.to_string_lossy().into_owned(),
            count: sum.count,
            bytes: Bytes(sum.bytes),
            milliseconds: sum.time.into(),
        };
        sums.into_iter().map(told).collect()
    }
}
