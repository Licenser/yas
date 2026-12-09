//! The boundary between the HTTP layer and the engine thread.

use crate::openai::{ChatCompletionRequest, FinishReason, ModelId};
use crate::tokens::TokenCount;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// How many jobs may wait for the engine before new ones are turned away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDepth(pub usize);

/// What the engine produces for a job, in order: text, then one `Finish`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The next piece of the answer.
    Text(String),
    /// The answer is complete.
    Finish {
        reason: FinishReason,
        prompt: TokenCount,
        completion: TokenCount,
    },
}

/// A request for the engine, with the way back to its client.
#[derive(Debug)]
pub struct Job {
    pub request: ChatCompletionRequest,
    pub reply: Reply,
}

/// Carries a job's events to its client; sending never blocks the engine.
#[derive(Debug)]
pub struct Reply(UnboundedSender<Event>);

impl Reply {
    /// Sends `event`; `false` once the client has gone, so the engine can drop the job.
    #[must_use]
    pub fn send(&self, event: Event) -> bool {
        self.0.send(event).is_ok()
    }
}

/// Why the engine did not take a job.
#[derive(Debug, thiserror::Error)]
pub enum SubmitError {
    #[error("the server is busy, try again later")]
    Full,
    #[error("the engine has stopped")]
    Stopped,
}

/// The HTTP layer's handle on the engine.
#[derive(Debug)]
pub struct Engine {
    model: ModelId,
    jobs: SyncSender<Job>,
}

impl Engine {
    /// A handle on the engine serving `model`, and the queue the engine thread takes jobs from.
    #[must_use]
    pub fn new(model: ModelId, depth: QueueDepth) -> (Self, Receiver<Job>) {
        let (jobs, queue) = sync_channel(depth.0);
        (Self { model, jobs }, queue)
    }

    /// The model the engine has loaded.
    #[must_use]
    pub fn model(&self) -> &ModelId {
        &self.model
    }

    /// Queues `request` without waiting, and returns the receiver for its events.
    ///
    /// # Errors
    ///
    /// [`SubmitError::Full`] when the queue is full, [`SubmitError::Stopped`] when the engine has
    /// stopped taking jobs.
    pub fn submit(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<UnboundedReceiver<Event>, SubmitError> {
        let (reply, events) = unbounded_channel();
        self.jobs
            .try_send(Job {
                request,
                reply: Reply(reply),
            })
            .map_err(|err| match err {
                TrySendError::Full(_) => SubmitError::Full,
                TrySendError::Disconnected(_) => SubmitError::Stopped,
            })?;
        Ok(events)
    }
}
