//! How far a model's load has come, told by the thread that loads it to any thread that watches.

use crate::gpu::Bytes;
use serde::Serialize;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// The steps of a model's load, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum Phase {
    /// Opening the model's files and the GPUs, and placing the weights.
    Opening,
    /// Reading the weights into memory and onto the GPUs.
    Reading,
    /// Locking the weights in memory for the GPUs to copy from.
    Locking,
    Ready,
    Failed,
}

impl Phase {
    const ALL: [Self; 5] = [
        Self::Opening,
        Self::Reading,
        Self::Locking,
        Self::Ready,
        Self::Failed,
    ];

    /// What the load is doing, as the console and the page say it.
    #[must_use]
    pub fn words(self) -> &'static str {
        match self {
            Self::Opening => "opening the model",
            Self::Reading => "reading the weights",
            Self::Locking => "locking the weights in memory",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

/// Bytes done of a total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally {
    pub done: Bytes,
    pub total: Bytes,
}

/// A load's progress as it stood at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub phase: Phase,
    /// The weights read into memory.
    pub memory: Tally,
    /// The weights copied onto the GPUs.
    pub gpus: Tally,
}

/// A load's progress, which the loading thread updates as it goes.
#[derive(Debug, Default)]
pub struct LoadProgress {
    phase: AtomicU8,
    memory: Counter,
    gpus: Counter,
}

/// Bytes done of a total, updated apart.
#[derive(Debug, Default)]
struct Counter {
    done: AtomicUsize,
    total: AtomicUsize,
}

impl LoadProgress {
    /// Moves the load on to `phase`.
    pub fn enter(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Release);
    }

    /// Counts the bytes one more read of the load puts into memory and onto the GPUs.
    pub fn expect(&self, memory: Bytes, gpus: Bytes) {
        self.memory.total.fetch_add(memory.0, Ordering::Release);
        self.gpus.total.fetch_add(gpus.0, Ordering::Release);
    }

    /// Counts `bytes` more read into memory.
    pub fn in_memory(&self, bytes: Bytes) {
        self.memory.done.fetch_add(bytes.0, Ordering::Release);
    }

    /// Counts `bytes` more copied onto the GPUs.
    pub fn on_gpus(&self, bytes: Bytes) {
        self.gpus.done.fetch_add(bytes.0, Ordering::Release);
    }

    /// The progress as it stands.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            phase: Phase::ALL[usize::from(self.phase.load(Ordering::Acquire))],
            memory: self.memory.tally(),
            gpus: self.gpus.tally(),
        }
    }
}

impl Counter {
    fn tally(&self) -> Tally {
        // Done is read first: a count it holds was made after the total it counts toward was told.
        let done = self.done.load(Ordering::Acquire);
        Tally {
            done: Bytes(done),
            total: Bytes(self.total.load(Ordering::Acquire)),
        }
    }
}
