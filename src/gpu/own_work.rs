//! How long a GPU works in a pass, without the time that it stands still until the host or another GPU is done.

#[cfg(test)]
mod tests;

use super::{Event, Gpu, GpuError, TIMED};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The stretches in which a GPU has work, where they are timed.
#[derive(Default)]
pub(super) struct OwnWork {
    /// Whether they are timed now, for every other pass to go by a glance at it.
    timed: AtomicBool,
    now: Mutex<Timed>,
}

#[derive(Default)]
struct Timed {
    stretches: Stretches<Arc<Event>>,
    /// Events for the stretches' ends, and how many of them those of this pass took.
    events: Vec<Arc<Event>>,
    used: usize,
}

/// Stretches from one point of a GPU's work to another.
#[derive(Debug)]
struct Stretches<P> {
    /// The start of the one under way.
    open: Option<P>,
    done: Vec<[P; 2]>,
}

impl<P> Default for Stretches<P> {
    fn default() -> Self {
        Self {
            open: None,
            done: Vec::new(),
        }
    }
}

impl<P> Stretches<P> {
    /// One begins at the point that `mark` gives, unless one is under way.
    fn begin<E>(&mut self, mark: impl FnOnce() -> Result<P, E>) -> Result<(), E> {
        if self.open.is_none() {
            self.open = Some(mark()?);
        }
        Ok(())
    }

    /// The one under way, if any, ends at the point that `mark` gives.
    fn end<E>(&mut self, mark: impl FnOnce() -> Result<P, E>) -> Result<(), E> {
        if let Some(start) = self.open.take() {
            self.done.push([start, mark()?]);
        }
        Ok(())
    }
}

impl Gpu {
    /// Times the stretches in which the GPU has work from now on, up to [`Gpu::own_work`].
    pub(crate) fn time_own_work(&self) {
        let mut now = self.own_now();
        (now.stretches, now.used) = (Stretches::default(), 0);
        self.own_work.timed.store(true, Ordering::Relaxed);
    }

    /// How long the GPU worked since [`Gpu::time_own_work`], without the time in between that it waited for others.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU could not do the work.
    pub(crate) fn own_work(&self) -> Result<Duration, GpuError> {
        let ended = self.has_all_work();
        self.own_work.timed.store(false, Ordering::Relaxed);
        ended?;
        self.synchronize()?;
        let done = std::mem::take(&mut self.own_now().stretches.done);
        let each = done.iter().map(|[start, end]| start.elapsed_ms(end));
        let sum: f64 = each.map(|ms| ms.map(f64::from)).sum::<Result<_, _>>()?;
        Ok(Duration::from_secs_f64(sum / 1e3))
    }

    /// The GPU gets work from now on: a stretch of its own work begins, where these are timed.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it.
    pub(crate) fn gets_work(&self) -> Result<(), GpuError> {
        #[cfg(feature = "glados-program")]
        crate::program::queues(self);
        self.at_own_work(|stretches, mark| stretches.begin(mark))
    }

    /// The GPU has all the work that there is until the host or another GPU is done: the stretch under way ends with
    /// it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it.
    pub(crate) fn has_all_work(&self) -> Result<(), GpuError> {
        #[cfg(feature = "glados-program")]
        crate::program::queued(self);
        self.at_own_work(|stretches, mark| stretches.end(mark))
    }

    /// Runs `step` on the stretches with what marks the point after the work queued so far, where they are timed and
    /// the work is queued rather than captured.
    fn at_own_work(
        &self,
        step: impl FnOnce(
            &mut Stretches<Arc<Event>>,
            &mut dyn FnMut() -> Result<Arc<Event>, GpuError>,
        ) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        if !self.own_work.timed.load(Ordering::Relaxed) || self.is_capturing() {
            return Ok(());
        }
        let mut now = self.own_now();
        let Timed {
            stretches,
            events,
            used,
        } = &mut *now;
        step(stretches, &mut || {
            if *used == events.len() {
                events.push(Arc::new(self.stream.event(TIMED)?));
            }
            *used += 1;
            let event = Arc::clone(&events[*used - 1]);
            event.record(&self.stream)?;
            Ok(event)
        })
    }

    fn own_now(&self) -> MutexGuard<'_, Timed> {
        let now = self.own_work.now.lock();
        now.unwrap_or_else(PoisonError::into_inner)
    }
}
