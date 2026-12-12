//! The boundary between the HTTP layer and the engine thread.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::Model;
use crate::deepseek41::profile::Recording;
use crate::generate;
use crate::openai::{ChatCompletionRequest, FinishReason, ModelId};
use crate::prompt::{PromptError, Prompter};
use crate::tokenizer::Tokenizer;
use crate::tokens::{TokenCount, TokenId};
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
    /// The conversation's tokens, ending where the answer begins.
    pub prompt: Vec<TokenId>,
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
    #[error(transparent)]
    Prompt(#[from] PromptError),
    #[error("the server is busy, try again later")]
    Full,
    #[error("the engine has stopped")]
    Stopped,
}

/// The HTTP layer's handle on the engine.
pub struct Engine {
    model: ModelId,
    prompter: Prompter,
    jobs: SyncSender<Job>,
}

impl Engine {
    /// A handle on the engine serving `model`, whose conversations `prompter` turns into tokens,
    /// and the queue the engine thread takes jobs from.
    #[must_use]
    pub fn new(model: ModelId, prompter: Prompter, depth: QueueDepth) -> (Self, Receiver<Job>) {
        let (jobs, queue) = sync_channel(depth.0);
        let engine = Self {
            model,
            prompter,
            jobs,
        };
        (engine, queue)
    }

    /// The model the engine has loaded.
    #[must_use]
    pub fn model(&self) -> &ModelId {
        &self.model
    }

    /// Turns `request` into a job and queues it without waiting, and returns the receiver for its
    /// events.
    ///
    /// # Errors
    ///
    /// [`SubmitError::Prompt`] when the conversation cannot be given to the model,
    /// [`SubmitError::Full`] when the queue is full, [`SubmitError::Stopped`] when the engine has
    /// stopped taking jobs.
    pub fn submit(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<UnboundedReceiver<Event>, SubmitError> {
        let prompt = self.prompter.prompt(&request.messages)?;
        let (reply, events) = unbounded_channel();
        self.jobs
            .try_send(Job {
                request,
                prompt,
                reply: Reply(reply),
            })
            .map_err(|err| match err {
                TrySendError::Full(_) => SubmitError::Full,
                TrySendError::Disconnected(_) => SubmitError::Stopped,
            })?;
        Ok(events)
    }
}

/// Answers the jobs of `queue` in turn, each in a new sequence of `model`, until every handle on
/// the engine has gone; `context` bounds a job's prompt and answer together. After each job the
/// model's picks so far are written to `recording`.
pub fn serve(
    queue: Receiver<Job>,
    model: &Model,
    tokenizer: &Tokenizer,
    context: TokenCount,
    recording: Option<&Recording>,
) {
    for job in queue {
        let mut sequence = model.sequence();
        generate::answer(job, tokenizer, context, |tokens| {
            model.forward(tokens, &mut sequence)
        });
        if let Some(recording) = recording
            && let Err(err) = recording.write(&model.picks())
        {
            tracing::warn!("cannot write the expert profile: {err}");
        }
    }
}
