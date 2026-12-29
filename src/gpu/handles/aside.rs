//! Which of a queue's streams takes each stretch of its work, and which waits for which.

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// One of a queue's streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lane(usize);

impl Lane {
    /// The queue's own stream.
    pub(crate) const OWN: Self = Self(0);

    /// Its place among the queue's streams.
    pub(crate) fn index(self) -> usize {
        self.0
    }
}

/// A stretch of a queue's work that runs aside.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stretch {
    lane: Lane,
    /// How many stretches the lane had taken with it.
    taken: usize,
    /// What took the queue's work before it.
    before: Lane,
}

/// What a queue's `N` streams run: its own first, then others that each take a stretch of its work at a time, beside
/// the work after it.
#[derive(Debug)]
pub(crate) struct Lanes<const N: usize> {
    /// The place of the lane that takes the work queued now.
    open: AtomicUsize,
    /// How many stretches each lane took.
    taken: [AtomicUsize; N],
    /// Whether the queue has yet to wait for the last stretch of each lane.
    apart: [AtomicBool; N],
    /// Whether every lane beside the queue's own takes stretches, or the first of them alone.
    all: AtomicBool,
}

impl<const N: usize> Lanes<N> {
    /// Lanes that run nothing, of which `all` take stretches or one beside the queue's own.
    pub(crate) fn new(all: bool) -> Self {
        Self {
            open: AtomicUsize::new(Lane::OWN.0),
            taken: std::array::from_fn(|_| AtomicUsize::new(0)),
            apart: std::array::from_fn(|_| AtomicBool::new(false)),
            all: AtomicBool::new(all),
        }
    }

    /// Has `all` lanes take stretches from now on or one beside the queue's own, and gives whether all did.
    pub(crate) fn take_all(&self, all: bool) -> bool {
        self.all.swap(all, Ordering::Relaxed)
    }

    /// The lane that takes the work queued now.
    pub(crate) fn now(&self) -> Lane {
        Lane(self.open.load(Ordering::Relaxed))
    }

    /// The lanes whose work the queue has yet to wait for.
    pub(crate) fn apart(&self) -> impl Iterator<Item = Lane> {
        (0..N).map(Lane).filter(|&lane| self.is_apart(lane))
    }

    fn is_apart(&self, lane: Lane) -> bool {
        self.apart[lane.0].load(Ordering::Relaxed)
    }

    /// Has a lane that runs nothing take the work queued from now on, after the work queued so far where that goes;
    /// the stretch it takes, if there is such a lane. `wait` has the first lane's later work wait for the second's so
    /// far.
    pub(crate) fn step_aside<E>(
        &self,
        wait: impl FnOnce(Lane, Lane) -> Result<(), E>,
    ) -> Result<Option<Stretch>, E> {
        let Some(lane) = self.free() else {
            return Ok(None);
        };
        wait(lane, self.now())?;
        Ok(Some(self.take(lane)))
    }

    /// As [`Lanes::step_aside`], waiting for none of the work queued so far, so it rejoins no stretch from before.
    pub(crate) fn step_beside(&self) -> Option<Stretch> {
        self.free().map(|lane| self.take(lane))
    }

    /// The first of the lanes that take stretches whose last the queue waits for.
    fn free(&self) -> Option<Lane> {
        let taking = if self.all.load(Ordering::Relaxed) {
            N
        } else {
            2
        };
        (1..taking).map(Lane).find(|&lane| !self.is_apart(lane))
    }

    /// Has `lane` take the work queued from now on, as a stretch.
    fn take(&self, lane: Lane) -> Stretch {
        let before = Lane(self.open.swap(lane.0, Ordering::Relaxed));
        self.apart[lane.0].store(true, Ordering::Relaxed);
        let taken = self.taken[lane.0].fetch_add(1, Ordering::Relaxed) + 1;
        Stretch {
            lane,
            taken,
            before,
        }
    }

    /// Has the work queued from now on go where it went before `stretch`, beside it.
    pub(crate) fn end(&self, stretch: Stretch) {
        self.open.store(stretch.before.0, Ordering::Relaxed);
    }

    /// Has the queue's own stream take the work queued from now on, beside all work aside.
    pub(crate) fn step_back(&self) {
        self.open.store(Lane::OWN.0, Ordering::Relaxed);
    }

    /// Makes the work queued from now on wait for `stretch`, by `wait` as in [`Lanes::step_aside`], unless the queue
    /// waits for it already.
    pub(crate) fn rejoin_stretch<E>(
        &self,
        stretch: Stretch,
        wait: impl FnOnce(Lane, Lane) -> Result<(), E>,
    ) -> Result<(), E> {
        let Stretch { lane, taken, .. } = stretch;
        if self.is_apart(lane) && self.taken[lane.0].load(Ordering::Relaxed) == taken {
            wait(self.now(), lane)?;
            self.apart[lane.0].store(false, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Makes the work queued from now on wait for all work aside, by `wait` as in [`Lanes::step_aside`].
    pub(crate) fn rejoin<E>(
        &self,
        mut wait: impl FnMut(Lane, Lane) -> Result<(), E>,
    ) -> Result<(), E> {
        let now = self.now();
        for lane in self.apart().filter(|&lane| lane != now) {
            wait(now, lane)?;
            // The queue's own stream has yet to wait where a stretch aside did.
            self.apart[lane.0].store(now != Lane::OWN, Ordering::Relaxed);
        }
        Ok(())
    }
}
