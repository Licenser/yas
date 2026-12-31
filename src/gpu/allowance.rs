//! The most of a GPU's memory that yas may use.

#[cfg(test)]
mod tests;

use super::{Bytes, Memory};
use std::sync::{Mutex, PoisonError};

/// A cap on what yas uses of a GPU's memory: all of it but `unused`, whatever other programs use.
#[derive(Debug)]
pub(super) struct Allowance {
    unused: Bytes,
    /// What yas used beside its buffers when that was last told, and what was used beside them in all.
    told: Mutex<Option<[Bytes; 2]>>,
}

impl Allowance {
    pub(super) fn all_but(unused: Bytes) -> Self {
        let told = Mutex::default();
        Self { unused, told }
    }

    /// The most that yas's buffers may take of `memory` while they take `held`. `own` tells what yas uses in all, and is
    /// asked where what is used beside the buffers has changed; the buffers alone count where it is not told.
    fn most(&self, memory: Memory, held: Bytes, own: impl FnOnce() -> Option<Bytes>) -> Bytes {
        let used = memory.total.0.saturating_sub(memory.free.0);
        let apart = Bytes(used.saturating_sub(held.0));
        let mut told = self.told.lock().unwrap_or_else(PoisonError::into_inner);
        let beside = match *told {
            Some([beside, before]) if before == apart => beside,
            _ => Bytes(own().map_or(0, |own| own.0.saturating_sub(held.0))).min(apart),
        };
        *told = Some([beside, apart]);
        Bytes((memory.total.0).saturating_sub(self.unused.0 + beside.0))
    }

    /// What buffers may still take of `memory` beside those `held`; `own` as in [`Self::most`].
    pub(super) fn free(
        &self,
        memory: Memory,
        held: Bytes,
        own: impl FnOnce() -> Option<Bytes>,
    ) -> Bytes {
        let most = self.most(memory, held, own);
        Bytes(most.0.saturating_sub(held.0)).min(memory.free)
    }

    /// How much more of `memory` than they may the buffers take that hold `held` and are to take `more`; `own` as in
    /// [`Self::most`].
    pub(super) fn over(
        &self,
        memory: Memory,
        held: Bytes,
        more: Bytes,
        own: impl FnOnce() -> Option<Bytes>,
    ) -> Bytes {
        let most = self.most(memory, held, own);
        Bytes((held.0 + more.0).saturating_sub(most.0))
    }
}
