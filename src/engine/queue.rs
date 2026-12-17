//! The queue between the HTTP layer and the engine: jobs, and looks that wake an engine without one.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvError, SyncSender, TryRecvError, TrySendError, sync_channel};

/// What reaches the engine.
#[derive(Debug)]
enum Message<Job> {
    Job(Job),
    /// Somebody looks at what the engine tells, which may give its work between answers more to do.
    Look,
}

/// The way into an engine's queue.
#[derive(Debug)]
pub(super) struct Entry<Job> {
    messages: SyncSender<Message<Job>>,
    idle: Arc<AtomicBool>,
}

/// The jobs that wait for an engine, which takes them in turn.
#[derive(Debug)]
pub struct Queue<Job> {
    messages: Receiver<Message<Job>>,
    /// Whether the engine has no job, so that a look takes no job's place in the queue.
    idle: Arc<AtomicBool>,
}

/// A queue in which up to `depth` jobs wait, and the way into it.
pub(super) fn queue<Job>(depth: usize) -> (Entry<Job>, Queue<Job>) {
    let (sender, messages) = sync_channel(depth);
    let idle = Arc::new(AtomicBool::new(false));
    let entry = Entry {
        messages: sender,
        idle: Arc::clone(&idle),
    };
    (entry, Queue { messages, idle })
}

impl<Job> Entry<Job> {
    /// Queues `job` without waiting.
    ///
    /// # Errors
    ///
    /// [`TrySendError`] with the job when the queue is full or the engine has stopped.
    pub(super) fn offer(&self, job: Job) -> Result<(), TrySendError<Job>> {
        let back = |message| match message {
            Message::Job(job) => job,
            Message::Look => unreachable!("a job was offered"),
        };
        let sent = self.messages.try_send(Message::Job(job));
        sent.map_err(|err| match err {
            TrySendError::Full(message) => TrySendError::Full(back(message)),
            TrySendError::Disconnected(message) => TrySendError::Disconnected(back(message)),
        })
    }

    /// Has an engine without a job ask its work between answers again.
    pub(super) fn wake(&self) {
        if self.idle.load(Ordering::SeqCst) {
            // A queue that is full, or whose engine has stopped, needs no waking.
            let _ = self.messages.try_send(Message::Look);
        }
    }
}

impl<Job> Queue<Job> {
    /// The job that waits, if one does. While none does a look wakes the engine, so work asked
    /// after this misses none.
    ///
    /// # Errors
    ///
    /// [`RecvError`] once every way into the queue has gone.
    pub(crate) fn waiting(&self) -> Result<Option<Job>, RecvError> {
        loop {
            match self.messages.try_recv() {
                Ok(Message::Job(job)) => return Ok(Some(self.taken(job))),
                Ok(Message::Look) => {}
                Err(TryRecvError::Disconnected) => return Err(RecvError),
                Err(TryRecvError::Empty) => {
                    self.idle.store(true, Ordering::SeqCst);
                    return Ok(None);
                }
            }
        }
    }

    /// Waits for a job, or none where a look comes first.
    ///
    /// # Errors
    ///
    /// As [`Queue::waiting`].
    pub(crate) fn wait(&self) -> Result<Option<Job>, RecvError> {
        Ok(match self.messages.recv()? {
            Message::Job(job) => Some(self.taken(job)),
            Message::Look => None,
        })
    }

    /// `job`, which the engine has from now on.
    fn taken(&self, job: Job) -> Job {
        self.idle.store(false, Ordering::SeqCst);
        job
    }

    /// The next job, once one comes; `None` once every way into the queue has gone.
    #[cfg(test)]
    #[must_use]
    pub fn recv(&self) -> Option<Job> {
        loop {
            if let Some(job) = self.wait().ok()? {
                return Some(job);
            }
        }
    }
}
