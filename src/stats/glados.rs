//! What a page that watches GLADOS's work is shown: while one asks, the engine adds what moved and
//! ran, and each ask cuts what was added since the cut before into a scene.

#[cfg(test)]
mod tests;

use serde::Serialize;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};
use yas_plan::flow::{Flows, Now};
use yas_plan::machine::Machine;
use yas_plan::scene::{Names, Scene, scene};
use yas_plan::units::MoveCount;

/// What `/api/glados` gives.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Glados {
    /// GLADOS's machine and its work since the cut before, once GLADOS has a machine.
    scene: Option<Scene>,
}

/// The latest ask of a page.
#[derive(Clone, Copy, Debug)]
struct Asked {
    at: Instant,
    /// The span to the next ask: the gap to the ask before, or the page's period where that is longer.
    gap: Duration,
}

impl Asked {
    /// Whether no page asked for two gaps, so that none watches.
    fn lapsed(&self, at: Instant) -> bool {
        at.saturating_duration_since(self.at) > self.gap.saturating_mul(2)
    }
}

#[derive(Default)]
struct Shared {
    asked: Option<Asked>,
    machine: Option<(Arc<Machine>, Names)>,
    /// What moved and ran since the last cut.
    total: Flows,
    now: Option<Now>,
    /// The last cut, and when it was made.
    cut: Option<(Instant, Glados)>,
}

impl Shared {
    /// Lets go of what was counted for pages that no longer watch.
    fn forget(&mut self) {
        self.total = Flows::default();
        self.now = None;
        self.cut = None;
    }
}

/// Whether a page watches GLADOS's work, and what the engine has told of it; shared with the API.
#[derive(Default)]
pub struct Watch {
    /// Set while a page asks, so that the engine records only then.
    watched: AtomicBool,
    shared: Mutex<Shared>,
}

impl Watch {
    /// Whether a page watches, which the engine checks before it records anything.
    #[must_use]
    pub fn watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    fn shared(&self) -> MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether it knows GLADOS's machine.
    #[cfg(test)]
    pub(crate) fn knows_machine(&self) -> bool {
        self.shared().machine.is_some()
    }

    /// Takes `machine` as GLADOS's, with what the view calls its parts.
    pub fn machine(&self, machine: Arc<Machine>, names: Names) {
        self.shared().machine = Some((machine, names));
    }

    /// Adds `flows` to the next cut and takes `now` as where things stand at `at`, where it knows; while
    /// the API holds the watch, `flows` keeps its counts for the next try. A watch no page asked of for
    /// two gaps lapses.
    pub fn publish(&self, flows: &mut Flows, now: impl FnOnce() -> Option<Now>, at: Instant) {
        let mut shared = match self.shared.try_lock() {
            Ok(shared) => shared,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        let taken = mem::take(flows);
        if shared.asked.is_none_or(|asked| asked.lapsed(at)) {
            self.watched.store(false, Ordering::Relaxed);
            shared.forget();
            return;
        }
        shared.total += &taken;
        if let Some(now) = now() {
            shared.now = Some(now);
        }
    }

    /// What a page that asks at `at`, and again every `every`, is shown: the last cut if made within
    /// half a gap, else a cut of all added since. The engine records from now on.
    pub fn asked(&self, at: Instant, every: Duration) -> Glados {
        let mut shared = self.shared();
        let before = shared.asked.filter(|asked| !asked.lapsed(at));
        if before.is_none() {
            shared.forget();
        }
        let since = before.map(|before| at.saturating_duration_since(before.at));
        let gap = since.map_or(every, |since| since.max(every));
        shared.asked = Some(Asked { at, gap });
        self.watched.store(true, Ordering::Relaxed);
        if let Some((cut, glados)) = &shared.cut
            && at.saturating_duration_since(*cut) < gap / 2
        {
            return glados.clone();
        }
        let flows = mem::take(&mut shared.total);
        let quiet = Now {
            taken: Vec::new(),
            running: Vec::new(),
            reading: MoveCount(0),
        };
        let now = shared.now.as_ref().unwrap_or(&quiet);
        let shown =
            (shared.machine.as_ref()).map(|(machine, names)| scene(machine, names, &flows, now));
        let glados = Glados { scene: shown };
        shared.cut = Some((at, glados.clone()));
        glados
    }
}
