//! What the engine does between answers: work in slices, none of which starts while a job waits.

#[cfg(test)]
mod tests;

use std::sync::mpsc::{Receiver, TryRecvError};

/// A kind of work for between answers, done `on` what the engine holds, a slice at a time.
pub(super) trait Work<On: ?Sized> {
    /// Does the next slice, when one is left, and gives whether it did. An answer may follow any
    /// slice, so each is short and leaves what it works on fit for one.
    fn slice(&mut self, on: &mut On) -> bool;

    /// Gives way to a job: drops what its answer puts out of date, and keeps what goes on after it.
    fn give_way(&mut self);
}

/// Work that may be switched off.
impl<On: ?Sized, W: Work<On>> Work<On> for Option<W> {
    fn slice(&mut self, on: &mut On) -> bool {
        self.as_mut().is_some_and(|work| work.slice(on))
    }

    fn give_way(&mut self) {
        if let Some(work) = self {
            work.give_way();
        }
    }
}

/// The next job of `queue`, `None` once every handle on the engine has gone. While no job waits,
/// `works` run `on` what the engine holds: each slice is of the first of them that has one left,
/// and once none has, the engine waits for a job. All of them give way to the job.
pub(super) fn next<Job, On: ?Sized>(
    queue: &Receiver<Job>,
    works: &mut [&mut dyn Work<On>],
    on: &mut On,
) -> Option<Job> {
    let job = loop {
        match queue.try_recv() {
            Ok(job) => break job,
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) => {}
        }
        if !works.iter_mut().any(|work| work.slice(on)) {
            break queue.recv().ok()?;
        }
    };
    for work in works {
        work.give_way();
    }
    Some(job)
}
