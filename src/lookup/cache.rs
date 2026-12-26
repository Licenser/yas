//! The rows of a table's n-grams that passes read again and again, in memory as the table stores them.
//!
//! An n-gram's rows lie side by side, as whatever reads one of them reads them all. New n-grams wait in a
//! tenth of the room, and only those read again take the rest, so text that is read once leaves the
//! others in place (S3-FIFO, Yang et al., SOSP 2023).

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::ngram::NgramKey;
use memmap2::MmapMut;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The parts of a cache, each locked on its own: far more than the threads that read at once.
const SHARDS: usize = 256;

/// The n-grams a shard takes memory for at a time, which the system gives page by page as they come.
const BLOCK: usize = 1024;

/// The share of its room that a shard keeps new n-grams in, as a divisor.
const NEW: usize = 10;

/// The most rows an n-gram may have, as [`Held::lacks`] has a bit for each.
pub(super) const MOST_ROWS: usize = u64::BITS as usize;

/// The most reads that count for an n-gram, each of which lets it stay another round.
const MOST_USES: u8 = 3;

/// What an n-gram takes beside its rows, in the maps and queues.
const BESIDE: usize = 128;

/// The n-grams reads were counted of between two lines in the log.
const TOLD: u64 = 1 << 16;

/// N-grams' rows of one table, in memory.
#[derive(Debug)]
pub(super) struct Cache {
    shards: Box<[Mutex<Shard>]>,
    /// The bytes of a row, and the rows of an n-gram.
    row: usize,
    rows: usize,
    /// How many n-grams were asked for, and how many of them it held.
    asked: AtomicU64,
    held: AtomicU64,
}

impl Cache {
    /// An empty one of n-grams of `rows` rows of `row` bytes, that grows to `room`.
    pub(super) fn new(row: usize, rows: usize, room: Bytes) -> Self {
        Self::of(SHARDS, row, rows, room.0 / (row * rows + BESIDE))
    }

    /// An empty one of `shards` shards for `most` n-grams.
    fn of(shards: usize, row: usize, rows: usize, most: usize) -> Self {
        let shard = || Mutex::new(Shard::new(row * rows, most / shards));
        Self {
            shards: (0..shards).map(|_| shard()).collect(),
            row,
            rows,
            asked: AtomicU64::new(0),
            held: AtomicU64::new(0),
        }
    }

    fn shard(&self, key: NgramKey) -> MutexGuard<'_, Shard> {
        // The low bits of a hash follow those of the token ids; a product's high bits follow all.
        let mixed = key.hash.cast_unsigned().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        let shard = &self.shards[mixed as usize % self.shards.len()];
        shard.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts a read of the n-gram of `key`, and makes room for one that it lacks; whether its rows
    /// are to be read from the table, for [`Cache::fill`].
    pub(super) fn claim(&self, key: NgramKey) -> bool {
        let lacks = self.shard(key).claim(key, self.rows);
        let held = self.held.fetch_add(u64::from(!lacks), Ordering::Relaxed) + u64::from(!lacks);
        let asked = self.asked.fetch_add(1, Ordering::Relaxed) + 1;
        if asked.is_multiple_of(TOLD) {
            tracing::debug!("{held} of {asked} n-grams' rows were in memory");
        }
        lacks
    }

    /// Takes in `bytes`, row `at` of the n-gram of `key`, if it still has room for that.
    pub(super) fn fill(&self, key: NgramKey, at: usize, bytes: &[u8]) {
        let mut shard = self.shard(key);
        let Some(&slot) = shard.slots.get(&key) else {
            return;
        };
        if shard.held[slot].lacks & (1 << at) != 0 {
            shard.rows_mut(slot)[at * self.row..][..self.row].copy_from_slice(bytes);
            shard.held[slot].lacks &= !(1 << at);
        }
    }

    /// Hands `read` the rows of the n-gram of `key` one after another, where it holds them all; whether
    /// it does.
    pub(super) fn read(&self, key: NgramKey, read: impl FnOnce(&[u8])) -> bool {
        let shard = self.shard(key);
        let slot = shard.slots.get(&key).copied();
        let slot = slot.filter(|&slot| shard.held[slot].lacks == 0);
        if let Some(slot) = slot {
            read(shard.rows(slot));
        }
        slot.is_some()
    }
}

/// Where a shard keeps an n-gram's rows, counted through its blocks.
type Slot = usize;

/// The n-grams of a cache whose keys fall to one lock.
#[derive(Debug)]
struct Shard {
    /// The bytes of an n-gram's rows, and the most n-grams it holds.
    entry: usize,
    most: usize,
    slots: HashMap<NgramKey, Slot>,
    /// By slot, the n-gram there.
    held: Vec<Held>,
    blocks: Vec<MmapMut>,
    /// Slots that hold no n-gram.
    free: Vec<Slot>,
    /// The n-grams not read again yet, and those that were, each from the next to go.
    new: VecDeque<Slot>,
    kept: VecDeque<Slot>,
    left: Left,
}

/// An n-gram in a slot.
#[derive(Clone, Copy, Debug)]
struct Held {
    key: NgramKey,
    /// Its reads since it came or was last passed over, up to [`MOST_USES`].
    uses: u8,
    /// A bit for each row that is yet to be read from the table.
    lacks: u64,
}

impl Shard {
    fn new(entry: usize, most: usize) -> Self {
        Self {
            entry,
            most,
            slots: HashMap::new(),
            held: Vec::new(),
            blocks: Vec::new(),
            free: Vec::new(),
            new: VecDeque::new(),
            kept: VecDeque::new(),
            left: Left::default(),
        }
    }

    fn rows(&self, slot: Slot) -> &[u8] {
        &self.blocks[slot / BLOCK][slot % BLOCK * self.entry..][..self.entry]
    }

    fn rows_mut(&mut self, slot: Slot) -> &mut [u8] {
        &mut self.blocks[slot / BLOCK][slot % BLOCK * self.entry..][..self.entry]
    }

    /// [`Cache::claim`] for n-grams of `rows` rows.
    fn claim(&mut self, key: NgramKey, rows: usize) -> bool {
        if let Some(&slot) = self.slots.get(&key) {
            let uses = &mut self.held[slot].uses;
            *uses = (*uses + 1).min(MOST_USES);
            return false;
        }
        if self.most == 0 {
            return true;
        }
        while self.slots.len() >= self.most {
            self.pass_over();
        }
        let held = Held {
            key,
            uses: 0,
            lacks: u64::MAX >> (MOST_ROWS - rows),
        };
        let slot = if let Some(slot) = self.free.pop() {
            self.held[slot] = held;
            slot
        } else {
            let slot = self.held.len();
            if slot / BLOCK == self.blocks.len() {
                let Ok(block) = MmapMut::map_anon(BLOCK * self.entry) else {
                    return true;
                };
                self.blocks.push(block);
            }
            self.held.push(held);
            slot
        };
        self.slots.insert(key, slot);
        if self.left.take(key) {
            self.kept.push_back(slot);
        } else {
            self.new.push_back(slot);
        }
        true
    }

    /// Has the next n-gram to go leave, or stay another round for a read of it.
    fn pass_over(&mut self) {
        let from_new = self.kept.is_empty() || self.new.len() > self.most / NEW;
        let queue = if from_new {
            &mut self.new
        } else {
            &mut self.kept
        };
        let Some(slot) = queue.pop_front() else {
            return;
        };
        let held = &mut self.held[slot];
        if held.uses > 0 {
            held.uses = if from_new { 0 } else { held.uses - 1 };
            self.kept.push_back(slot);
            return;
        }
        let key = held.key;
        self.slots.remove(&key);
        self.free.push(slot);
        if from_new {
            self.left.note(key, self.most);
        }
    }
}

/// The n-grams that lately left a shard without a second read, which stay for good if they are read
/// again soon.
#[derive(Debug, Default)]
struct Left {
    keys: HashSet<NgramKey>,
    order: VecDeque<NgramKey>,
}

impl Left {
    /// Notes `key`, and forgets the oldest beyond `most`.
    fn note(&mut self, key: NgramKey, most: usize) {
        self.keys.insert(key);
        self.order.push_back(key);
        while self.order.len() > most {
            if let Some(oldest) = self.order.pop_front() {
                self.keys.remove(&oldest);
            }
        }
    }

    /// Forgets `key`; whether it was there.
    fn take(&mut self, key: NgramKey) -> bool {
        self.keys.remove(&key)
    }
}
