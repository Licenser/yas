//! Which work may take memory freed during untracked passes, decided on sizes and addresses alone.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use std::collections::BTreeMap;
use std::{iter, mem};

/// GPU memory freed, by size.
pub(super) type Freed = BTreeMap<Bytes, Vec<u64>>;

/// Adds `freed` to the memory `kept`.
fn add(kept: &mut Freed, freed: Freed) {
    for (bytes, mut memory) in freed {
        kept.entry(bytes).or_default().append(&mut memory);
    }
}

/// Memory of `bytes` taken from `kept`.
fn pop(kept: &mut Freed, bytes: Bytes) -> Option<u64> {
    kept.get_mut(&bytes)?.pop()
}

/// Memory of the work's queue freed during untracked passes, for the allocations of the next.
#[derive(Debug, Default)]
pub(super) struct Kept {
    /// Freed in the running pass.
    now: Freed,
    /// Freed in the two passes before, the latest first, for the running pass to take: a model's passes
    /// and its drafts' take turns.
    before: [Freed; 2],
    /// Freed while work is captured, for the captured work alone until its launch.
    held: Option<Freed>,
    /// Freed while work runs beside other work, for the work queued after both.
    aside: Vec<Freed>,
    /// Freed since captured work was left that the rest of the capture does not wait for, for the work
    /// after the launch.
    left: Option<Freed>,
    /// Freed by the graph launched last and since, while work may run beside its end, for the work after both.
    running: Option<Freed>,
}

impl Kept {
    /// Starts a pass; gives what the two passes before went without.
    pub(super) fn turn(&mut self) -> Freed {
        let [latest, unused] = mem::take(&mut self.before);
        self.before = [mem::take(&mut self.now), latest];
        unused
    }

    /// Memory of `bytes` for the work queued or captured next.
    pub(super) fn take(&mut self, bytes: Bytes) -> Option<u64> {
        let held = self.held.as_mut().and_then(|held| pop(held, bytes));
        held.or_else(|| self.take_ahead(bytes))
    }

    /// [`Kept::take`], of memory the work captured has not used, which its uploads write first.
    pub(super) fn take_ahead(&mut self, bytes: Bytes) -> Option<u64> {
        let mut kept = iter::once(&mut self.now).chain(&mut self.before);
        kept.find_map(|kept| pop(kept, bytes))
    }

    /// Keeps the memory of `bytes` at `at`, which the work queued or captured last may still use.
    pub(super) fn keep(&mut self, bytes: Bytes, at: u64) {
        let kept = match (&mut self.left, self.aside.last_mut(), &mut self.held) {
            (Some(left), ..) => left,
            (None, Some(aside), _) => aside,
            (None, None, Some(held)) => held,
            (None, None, None) => self.running.as_mut().unwrap_or(&mut self.now),
        };
        kept.entry(bytes).or_default().push(at);
    }

    /// Keeps the memory freed from now on for the work captured, until [`Kept::held`].
    pub(super) fn hold(&mut self) {
        self.held = Some(Freed::new());
    }

    /// The memory freed since [`Kept::hold`], which the captured work may still read.
    pub(super) fn held(&mut self) -> Freed {
        let mut held = self.held.take().unwrap_or_default();
        add(&mut held, self.left.take().unwrap_or_default());
        held
    }

    /// Gives `freed` to the work queued from now on.
    pub(super) fn give(&mut self, freed: Freed) {
        add(&mut self.now, freed);
    }

    /// Keeps `freed`, which a launched graph may still read, and what is freed from now on from all work until
    /// [`Kept::ran`].
    pub(super) fn run(&mut self, freed: Freed) {
        self.ran();
        self.running = Some(freed);
    }

    /// Gives the memory kept since [`Kept::run`] to the work queued from now on.
    pub(super) fn ran(&mut self) {
        let freed = self.running.take().unwrap_or_default();
        self.give(freed);
    }

    /// Sets the memory freed from now on aside from all work, until [`Kept::rejoin`].
    pub(super) fn set_aside(&mut self) {
        self.aside.push(Freed::new());
    }

    /// Gives the memory last set aside to the work queued from now on, captured or not, or sets it
    /// aside with the memory around it.
    pub(super) fn rejoin(&mut self) {
        let freed = self.aside.pop().unwrap_or_default();
        let outer = self.aside.last_mut().or(self.held.as_mut());
        add(outer.unwrap_or(&mut self.now), freed);
    }

    /// Keeps the memory set aside and all freed from now on from the work captured, as work that none of
    /// it waits for may still read it.
    pub(super) fn leave(&mut self) {
        let left = self.left.get_or_insert_default();
        for aside in &mut self.aside {
            add(left, mem::take(aside));
        }
    }

    /// Takes all the memory that the next work may take.
    pub(super) fn drain(&mut self) -> [Freed; 3] {
        let [latest, earlier] = mem::take(&mut self.before);
        [mem::take(&mut self.now), latest, earlier]
    }

    /// Gives all the memory kept to the next work, whatever still runs beside other work or is captured.
    pub(super) fn end(&mut self) {
        while !self.aside.is_empty() {
            self.rejoin();
        }
        let held = self.held();
        self.give(held);
        self.ran();
    }

    /// The memory the next work may take.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> Bytes {
        let kept = iter::once(&self.now).chain(&self.before).flatten();
        Bytes(
            kept.map(|(Bytes(bytes), memory)| bytes * memory.len())
                .sum(),
        )
    }
}
