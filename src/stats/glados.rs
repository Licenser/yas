//! What a page that watches GLADOS's work is shown: while one asks, the engine adds what moved and
//! ran, and each ask draws what was added over the last while as a scene.

#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};
use yas_plan::flow::{Flows, Now};
use yas_plan::machine::Machine;
use yas_plan::scene::{Names, Scene, scene};

/// How far back a page is shown what moved and ran, however often it asks: long enough for steady figures.
const SPAN: Duration = Duration::from_secs(1);

/// What a page draws of GLADOS's work.
#[derive(Clone, Debug, PartialEq)]
pub struct Glados {
    /// GLADOS's machine and its work over the last while, once GLADOS has a machine and told where things stand.
    pub scene: Option<Scene>,
}

/// The latest ask of a page.
#[derive(Clone, Copy, Debug)]
struct Asked {
    at: Instant,
    /// The span to the next ask: the gap to the ask before, or the page's period where that is longer.
    gap: Duration,
}

impl Asked {
    /// Whether no page asked for two gaps, and two spans, so that none watches.
    fn lapsed(&self, at: Instant) -> bool {
        at.saturating_duration_since(self.at) > 2 * self.gap.max(SPAN)
    }
}

/// What moved and ran over the span before a moment, or since the cut before where that is longer ago, and where things
/// stood then.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cut {
    at: Instant,
    pub(crate) flows: Flows,
    pub(crate) now: Option<Now>,
    /// What a page is shown of it, drawn at its first ask.
    shown: Option<Glados>,
}

/// GLADOS's machine, and what the view calls its parts.
type Known = (Arc<Machine>, Names);

#[derive(Default)]
struct Shared {
    asked: Option<Asked>,
    machine: Option<Known>,
    /// What moved and ran since the last cut.
    total: Flows,
    now: Option<Now>,
    /// What each cut of the last span added, the oldest first, and when it was made.
    past: VecDeque<(Instant, Flows)>,
    /// Where things stood when the last answer's moves were done, watched or not.
    rest: Option<Now>,
    /// The last cut.
    cut: Option<Cut>,
}

impl Shared {
    /// Lets go of what was counted for pages that no longer watch.
    fn forget(&mut self) {
        self.total = Flows::default();
        self.now = None;
        self.past.clear();
        self.cut = None;
    }
}

/// Whether a page watches GLADOS's work, and what the engine has told of it; shared with the API.
#[derive(Default)]
pub struct Watch {
    /// Set while a page asks, so that the engine records only then.
    watched: AtomicBool,
    /// Whether the answer under way still reads its prompt.
    reading: AtomicBool,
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

    /// Takes whether the answer under way still reads its prompt.
    pub fn reads(&self, reading: bool) {
        self.reading.store(reading, Ordering::Relaxed);
    }

    /// Whether the answer under way still reads its prompt.
    pub(crate) fn reading(&self) -> bool {
        self.reading.load(Ordering::Relaxed)
    }

    /// Takes `now` as where things stand between answers, which a page is shown until a pass it watches tells.
    pub fn rests(&self, now: Now) {
        self.shared().rest = Some(now);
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

    /// Has the cut ready that a page asking at `at`, and again every `every`, is shown: the last if made
    /// within half a gap, else a new one; gives what `with` makes of it and of GLADOS's machine.
    /// The engine records from now on.
    fn ready<T>(
        &self,
        at: Instant,
        every: Duration,
        with: impl FnOnce(&mut Cut, Option<&Known>) -> T,
    ) -> T {
        let mut shared = self.shared();
        let before = shared.asked.filter(|asked| !asked.lapsed(at));
        if before.is_none() {
            shared.forget();
        }
        let since = before.map(|before| at.saturating_duration_since(before.at));
        let gap = since.map_or(every, |since| since.max(every));
        shared.asked = Some(Asked { at, gap });
        self.watched.store(true, Ordering::Relaxed);
        let Shared {
            machine,
            total,
            now,
            past,
            rest,
            cut,
            ..
        } = &mut *shared;
        cut.take_if(|cut| at.saturating_duration_since(cut.at) >= gap / 2);
        let cut = cut.get_or_insert_with(|| {
            past.retain(|(made, _)| at.saturating_duration_since(*made) < SPAN);
            past.push_back((at, mem::take(total)));
            let mut flows = Flows::default();
            for (_, added) in past.iter() {
                flows += added;
            }
            Cut {
                at,
                flows,
                now: now.as_ref().or(rest.as_ref()).cloned(),
                shown: None,
            }
        });
        with(cut, machine.as_ref())
    }

    /// The cut a page asking at `at`, and again every `every`, is shown, as [`Watch::ready`] has it.
    #[cfg(test)]
    pub(crate) fn cut(&self, at: Instant, every: Duration) -> Cut {
        self.ready(at, every, |cut, _| cut.clone())
    }

    /// What a page that asks at `at`, and again every `every`, is shown: the scene of the cut that
    /// [`Watch::ready`] has, drawn once for every page that shares it.
    pub fn asked(&self, at: Instant, every: Duration) -> Glados {
        let reading = self.reading();
        self.ready(at, every, |cut, machine| {
            let draw = || {
                let known = machine.zip(cut.now.as_ref());
                let drawn = known
                    .map(|((machine, names), now)| scene(machine, names, &cut.flows, now, reading));
                Glados { scene: drawn }
            };
            cut.shown.get_or_insert_with(draw).clone()
        })
    }
}
