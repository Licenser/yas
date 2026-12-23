//! How far a model's load has come, told by the thread that loads it to any thread that watches.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, Ordinal};
use crate::stats::Speed;
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub done: Bytes,
    pub total: Bytes,
}

/// A load's progress as it stood at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub phase: Phase,
    /// The weights read into memory.
    pub memory: Tally,
    /// The weights copied onto each GPU that the load places some on.
    pub gpus: BTreeMap<Ordinal, Tally>,
}

impl Snapshot {
    /// The weights copied onto the GPUs, all together.
    #[must_use]
    pub fn on_gpus(&self) -> Tally {
        let sum = |bytes: fn(&Tally) -> usize| Bytes(self.gpus.values().map(bytes).sum());
        Tally {
            done: sum(|tally| tally.done.0),
            total: sum(|tally| tally.total.0),
        }
    }
}

/// How fast a load read the model's files with so many reads at once.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ReadSpeed {
    pub readers: usize,
    #[serde(flatten)]
    pub speed: Speed,
}

/// A load's progress, which the loading thread updates as it goes.
#[derive(Debug, Default)]
pub struct LoadProgress {
    phase: AtomicU8,
    placed: Mutex<Placed>,
    /// How fast the reads went with each number of readers tried, the fewest first.
    reads: Mutex<Vec<ReadSpeed>>,
}

/// The weights placed on each side.
#[derive(Debug, Default)]
struct Placed {
    memory: Tally,
    gpus: BTreeMap<Ordinal, Tally>,
}

impl LoadProgress {
    /// Moves the load on to `phase`.
    pub fn enter(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Release);
    }

    /// Counts the bytes that one more read of the load puts into memory and onto the GPUs, each named as often as suits.
    pub fn expect(&self, memory: Bytes, gpus: impl IntoIterator<Item = (Ordinal, Bytes)>) {
        let mut placed = self.placed();
        placed.memory.total.0 += memory.0;
        for (gpu, bytes) in gpus {
            placed.gpus.entry(gpu).or_default().total.0 += bytes.0;
        }
    }

    /// Counts `bytes` more read into memory.
    pub fn in_memory(&self, bytes: Bytes) {
        self.placed().memory.done.0 += bytes.0;
    }

    /// Counts what more was copied onto `gpus`, each named as often as suits.
    pub fn on_gpus(&self, gpus: impl IntoIterator<Item = (Ordinal, Bytes)>) {
        let mut placed = self.placed();
        for (gpu, bytes) in gpus {
            placed.gpus.entry(gpu).or_default().done.0 += bytes.0;
        }
    }

    fn placed(&self) -> MutexGuard<'_, Placed> {
        self.placed.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes how fast the files were read with each number of readers of `speeds`, over what an
    /// earlier read of the load found of it.
    pub fn read_at(&self, speeds: impl IntoIterator<Item = ReadSpeed>) {
        let mut reads = self.reads.lock().unwrap_or_else(PoisonError::into_inner);
        for speed in speeds {
            reads.retain(|read| read.readers != speed.readers);
            reads.push(speed);
        }
        reads.sort_by_key(|read| read.readers);
    }

    /// How fast the files were read with each number of readers the load tried, the fewest first.
    #[must_use]
    pub fn reads(&self) -> Vec<ReadSpeed> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The progress as it stands.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let phase = Phase::ALL[usize::from(self.phase.load(Ordering::Acquire))];
        let placed = self.placed();
        Snapshot {
            phase,
            memory: placed.memory,
            gpus: placed.gpus.clone(),
        }
    }
}
