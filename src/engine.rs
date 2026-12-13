//! The boundary between the HTTP layer and the engine thread.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::{Model, Sequence};
use crate::deepseek41::moe::Picks;
use crate::deepseek41::profile::{Profile, ProfileError};
use crate::generate;
use crate::openai::{ChatCompletionRequest, FinishReason, ModelId};
use crate::prompt::{PromptError, Prompter};
use crate::tokenizer::Tokenizer;
use crate::tokens::{TokenCount, TokenId};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::{fs, io};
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

/// The most picks a shipped layer starts a learned profile with, those of about 1,000 tokens.
const START: Picks = Picks(1 << 13);

/// The profile the engine learns from its answers' picks, and the file it keeps it in.
pub struct Learned {
    profile: Profile,
    path: PathBuf,
}

/// Why a learned profile was not opened.
#[derive(Debug, thiserror::Error)]
pub enum LearnedError {
    #[error("cannot read the learned profile: {0}")]
    File(#[source] io::Error),
    #[error("the learned profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
}

impl Learned {
    /// Opens the profile learned in the file at `path`, and gives the profile that places the
    /// experts: the file's, or `shipped` when a new file starts from its counts within `START`.
    ///
    /// # Errors
    ///
    /// [`LearnedError::File`] when the file cannot be read, [`LearnedError::Profile`] when it
    /// holds no profile of layers of `experts` experts.
    pub fn open(
        path: &Path,
        shipped: Option<Profile>,
        experts: usize,
    ) -> Result<(Self, Option<Profile>), LearnedError> {
        let (profile, placing) = match fs::read(path) {
            Ok(bytes) => {
                let found = Profile::from_bytes(&bytes, experts)?;
                tracing::info!("the learned profile {} places the experts", path.display());
                (found.clone(), Some(found))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                tracing::info!("learning a new profile in {}", path.display());
                let start = match &shipped {
                    Some(shipped) => shipped.clone().within(START),
                    None => Profile::from_bytes(&[], experts)?,
                };
                (start, shipped)
            }
            Err(err) => return Err(LearnedError::File(err)),
        };
        let path = path.to_owned();
        Ok((Self { profile, path }, placing))
    }

    /// Adds the picks `model` made since the last call to the profile, writes it to its file, and
    /// has the model follow it.
    fn learn(&mut self, model: &mut Model) {
        for (layer, picks) in model.take_picks().iter().enumerate() {
            self.profile.add(layer, picks);
        }
        if let Err(err) = self.profile.write(&self.path) {
            let path = self.path.display();
            tracing::warn!("cannot write the learned profile {path}: {err}");
        }
        model.follow(&self.profile);
    }
}

/// The conversation the engine answered last, as the model holds it.
struct Conversation {
    sequence: Sequence,
    /// The tokens the sequence has read.
    read: Vec<TokenId>,
}

impl Conversation {
    /// A conversation `model` has read nothing of.
    fn new(model: &Model) -> Self {
        Self {
            sequence: model.sequence(),
            read: Vec::new(),
        }
    }

    /// Readies the sequence for `prompt` and gives how many of its tokens the sequence has read:
    /// all it holds when the prompt goes on after them, or none, in a new sequence of `model`.
    fn resume(&mut self, prompt: &[TokenId], model: &Model) -> TokenCount {
        if prompt.len() <= self.read.len() || !prompt.starts_with(&self.read) {
            *self = Self::new(model);
        }
        TokenCount(u32::try_from(self.read.len()).unwrap_or(u32::MAX))
    }
}

/// Answers the jobs of `queue` in turn until every handle on the engine has gone; `context` bounds
/// a job's prompt and answer together, and `learned` learns each answer's picks.
pub fn serve(
    queue: Receiver<Job>,
    model: &mut Model,
    tokenizer: &Tokenizer,
    context: TokenCount,
    mut learned: Option<Learned>,
) {
    let mut conversation = Conversation::new(model);
    for job in queue {
        let learned = learned.as_mut();
        answer(job, model, &mut conversation, tokenizer, context, learned);
    }
}

/// Answers `job` after what `conversation` holds of its prompt, in `model`, whose picks `learned`
/// then learns.
fn answer(
    job: Job,
    model: &mut Model,
    conversation: &mut Conversation,
    tokenizer: &Tokenizer,
    context: TokenCount,
    learned: Option<&mut Learned>,
) {
    let read = conversation.resume(&job.prompt, model);
    generate::answer(job, read, tokenizer, context, |tokens| {
        conversation.read.extend_from_slice(tokens);
        model.forward(tokens, &mut conversation.sequence)
    });
    if let Some(learned) = learned {
        learned.learn(model);
    }
}
