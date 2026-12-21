//! What the passes through the layers come to while a page watches GLADOS's work, told to its watch at
//! each pass's end.

#[cfg(test)]
mod tests;

use super::{Places, State};
use crate::stats::glados::Watch;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{fmt, mem};
use yas_plan::flow::{Flows, Now};
use yas_plan::units::{MoveCount, Seconds};

/// The watch, and what the pass under way comes to where a page watched as it began.
#[derive(Default)]
pub(super) struct Watched {
    watch: Option<Arc<Watch>>,
    /// When the pass under way began, where a page watched then.
    began: Option<Instant>,
    /// What the pass under way waited for moves.
    waited: Duration,
    /// What the passes came to since the watch last took it.
    flows: Flows,
}

impl fmt::Debug for Watched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Watched")
            .field("began", &self.began)
            .field("flows", &self.flows)
            .finish_non_exhaustive()
    }
}

impl Watched {
    /// The watch, where the places have one.
    pub(super) fn shared(&self) -> Option<Arc<Watch>> {
        self.watch.clone()
    }

    /// Begins a pass, which counts what it comes to where a page watches.
    pub(super) fn begin(&mut self) {
        let watched = self.watch.as_deref().is_some_and(Watch::watched);
        self.began = watched.then(Instant::now);
    }

    /// Where the pass under way counts what it comes to, while a page watches.
    pub(super) fn counts(&mut self) -> Option<&mut Flows> {
        self.began.is_some().then_some(&mut self.flows)
    }

    /// Counts that the pass under way waited `took` for moves.
    pub(super) fn waited(&mut self, took: Duration) {
        if self.began.is_some() {
            self.waited += took;
        }
    }

    /// Ends the pass under way, a step where `step`, and tells the watch what it came to and where things
    /// stand as `now` says, where a page watched as it began.
    fn end(&mut self, step: bool, now: impl FnOnce() -> Option<Now>) {
        let (Some(began), Some(watch)) = (self.began.take(), &self.watch) else {
            return;
        };
        let time = Seconds(began.elapsed().as_secs_f64());
        let waited = Seconds(mem::take(&mut self.waited).as_secs_f64());
        if step {
            self.flows.stepped(time, waited);
        } else {
            self.flows.passed(time, waited);
        }
        watch.publish(&mut self.flows, now, Instant::now());
    }
}

impl Places<'_> {
    /// Tells `watch` what the passes come to while a page watches GLADOS's work.
    pub fn watch(&self, watch: Arc<Watch>) {
        self.state().watched.watch = Some(watch);
    }
}

impl State<'_> {
    /// Ends the pass under way, a step where `step`: tells the watch what it came to and where things
    /// stand by the plan, where steps go by one.
    pub(super) fn tell_watch(&mut self, step: bool) {
        let Self {
            watched,
            planned,
            disk,
            ..
        } = self;
        let reading = || MoveCount(disk.as_ref().map_or(0, |disk| disk.reading() as u64));
        watched.end(step, || Some(planned.as_ref()?.now(reading())));
    }
}
