//! The boundary between the HTTP layer and the engine thread.

#[cfg(test)]
mod tests;

use crate::calls::{Call, CallLog};
use crate::deepseek41::model::draft::{Breaker, DraftCounts, Drafter, Drafting, Due, Trial};
use crate::experts::Picks;
use crate::experts::profile::{Profile, ProfileError};
use crate::generate::{self, Answered, Span};
use crate::gpu::Bytes;
use crate::model::{Model, Saved, Sequence};
use crate::openai::{
    ChatCompletionRequest, FinishReason, FunctionCall, ModelId, ReasoningEffort, Timings,
    TokenLogprob,
};
use crate::payoff::{Chooser, Phase, Rule};
use crate::prompt::{PromptError, Prompter};
use crate::qwen4;
use crate::stats::Board;
use crate::tokenizer::Tokenizer;
use crate::tokens::{Position, TokenCount, TokenId};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel};
use std::time::{Duration, Instant, SystemTime};
use std::{fmt, fs, io, mem};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// How many jobs may wait for the engine before new ones are turned away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDepth(pub usize);

/// How many conversations the engine keeps on the GPU at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slots(pub NonZeroUsize);

/// What the engine holds: up to `context` tokens a conversation, prompt and answer together, in up
/// to `slots` conversations on the GPU, and conversations that left the GPU in up to `saved` of
/// host memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holding {
    pub context: TokenCount,
    pub slots: Slots,
    pub saved: Bytes,
}

/// What the engine produces for a job, in order: reasoning, text and tool calls, then one `Finish`.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The next piece of the reasoning the model writes before its answer, when asked to think.
    Reasoning(String),
    /// The next piece of the answer.
    Text(String),
    /// The next piece of an answer whose request asks for log probabilities, with those of the
    /// tokens it is the first text of.
    Scored(String, Vec<TokenLogprob>),
    /// A call of one of the tools the request offers.
    Call(FunctionCall),
    /// The answer is complete.
    Finish {
        reason: FinishReason,
        prompt: TokenCount,
        /// How many of the prompt's tokens the model held when the job began.
        kept: TokenCount,
        completion: TokenCount,
        timings: Timings,
    },
}

/// A request for the engine, with the way back to its client.
#[derive(Debug)]
pub struct Job {
    pub request: ChatCompletionRequest,
    /// The conversation as the chat template wrote it, which `prompt` encodes.
    pub text: String,
    /// The conversation's tokens, ending where the answer begins.
    pub prompt: Vec<TokenId>,
    /// Where the prompt's user turns start, earliest first.
    pub users: Vec<Position>,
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

    /// Whether the client has gone.
    #[must_use]
    pub fn gone(&self) -> bool {
        self.0.is_closed()
    }
}

/// Why the engine did not take a job.
#[derive(Debug, thiserror::Error)]
pub enum SubmitError {
    #[error(transparent)]
    Prompt(#[from] PromptError),
    #[error("`logit_bias` names token {}, which the model's vocabulary does not hold", .0.0)]
    UnknownToken(TokenId),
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
    board: Arc<Board>,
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
            board: Arc::new(Board::new()),
        };
        (engine, queue)
    }

    /// Bounds a job's prompt and answer together to `context` tokens, where that is fewer.
    pub fn limit(&mut self, context: TokenCount) {
        self.prompter.limit(context);
    }

    /// The model the engine has loaded.
    #[must_use]
    pub fn model(&self) -> &ModelId {
        &self.model
    }

    /// The reasoning efforts the model tells apart, from the least up.
    #[must_use]
    pub fn efforts(&self) -> &[ReasoningEffort] {
        self.prompter.efforts()
    }

    /// What the engine counts and measures of its answers.
    #[must_use]
    pub fn board(&self) -> &Arc<Board> {
        &self.board
    }

    /// Turns `request` into a job and queues it without waiting, and returns the receiver for its
    /// events. The board counts the job as taken, or as turned away by a full queue.
    ///
    /// # Errors
    ///
    /// [`SubmitError::UnknownToken`] when the request biases a token the vocabulary does not hold,
    /// [`SubmitError::Prompt`] when the conversation cannot be given to the model,
    /// [`SubmitError::Full`] when the queue is full, [`SubmitError::Stopped`] when the engine has
    /// stopped taking jobs.
    pub fn submit(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<UnboundedReceiver<Event>, SubmitError> {
        let mut biased = request.logit_bias.iter().flatten().map(|(&token, _)| token);
        if let Some(token) = biased.find(|&token| !self.prompter.holds(token)) {
            return Err(SubmitError::UnknownToken(token));
        }
        let prompt =
            self.prompter
                .prompt(&request.messages, request.tools(), request.reasoning())?;
        let (reply, events) = unbounded_channel();
        let job = Job {
            request,
            text: prompt.text,
            prompt: prompt.tokens,
            users: prompt.users,
            reply: Reply(reply),
        };
        match self.jobs.try_send(job) {
            Ok(()) => {
                self.board.asked();
                Ok(events)
            }
            Err(TrySendError::Full(_)) => {
                self.board.turned_away();
                Err(SubmitError::Full)
            }
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Stopped),
        }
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
    /// has a model that places its experts by a profile follow it.
    fn learn(&mut self, model: &mut Model) {
        let picks = model.take_picks();
        if picks.is_empty() {
            return;
        }
        for (layer, picks) in picks.iter().enumerate() {
            self.profile.add(layer, picks);
        }
        if let Err(err) = self.profile.write(&self.path) {
            let path = self.path.display();
            tracing::warn!("cannot write the learned profile {path}: {err}");
        }
        if let Model::DeepSeek(model) = model {
            model.follow(&self.profile);
        }
    }
}

/// How many of the latest prompts a conversation keeps the logits at the end of.
const ENDS: usize = 3;

/// Where a conversation's prompts hold a trailer, the tail of each that the next goes on without:
/// from the control token that this many control tokens follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Trailer(usize);

impl Trailer {
    /// The trailer `prompt` went on without, having parted from `before` after `shared` tokens:
    /// the rest of `before` from the control token at or in front of there. It lies within one
    /// turn, the rest of `prompt` holds a turn's end, and `prompt` ends with its control tokens.
    fn taken(
        before: &[TokenId],
        shared: usize,
        prompt: &[TokenId],
        tokenizer: &Tokenizer,
    ) -> Option<Self> {
        let (reached, rest) = (before.get(..=shared)?, prompt.get(shared..)?);
        let ends = |tokens: &[TokenId]| tokens.contains(&tokenizer.eos());
        if ends(&before[shared..]) || !ends(rest) {
            return None;
        }
        let control = |token: &&TokenId| tokenizer.is_control(**token);
        let first = reached.iter().rposition(|token| control(&token))?;
        let trailer = before[first..].iter().filter(control);
        let count = trailer.clone().count();
        let last = prompt.iter().rev().filter(control).take(count);
        last.eq(trailer.rev()).then_some(Self(count - 1))
    }

    /// Where the trailer starts in `prompt`.
    fn start(self, prompt: &[TokenId], tokenizer: &Tokenizer) -> Option<usize> {
        let mut controls =
            (prompt.iter().enumerate().rev()).filter(|(_, token)| tokenizer.is_control(**token));
        controls.nth(self.0).map(|(at, _)| at)
    }
}

/// Where the read of a prompt marks its sequence.
#[derive(Clone, Debug)]
struct Marks {
    /// In front of the prompt's trailer, in a conversation whose prompts hold one.
    trailer: Option<Position>,
    /// In front of user turns, or where the read starts, earliest first.
    users: Vec<Position>,
    /// At the prompt's end.
    end: Position,
}

/// How a conversation marks a read in front of the user turns it reads. A mark stands between two
/// passes, and a pass costs about as much as reading a few hundred tokens more.
#[derive(Clone, Copy, Debug)]
struct Spacing {
    /// The fewest tokens in front of a turn worth a pass of their own; a turn closer to where the
    /// read starts is marked there.
    front: usize,
    /// The fewest tokens from the last turn to the prompt's end that earn it a mark, unless the
    /// conversation's prompts replace their last turn.
    rest: usize,
    /// The fewest tokens between marks in front of earlier turns.
    apart: usize,
}

/// How a conversation marks in front of user turns: a client's block of instructions as the last
/// turn runs to thousands of tokens.
const SPACING: Spacing = Spacing {
    front: 256,
    rest: 2048,
    apart: 8192,
};

impl Spacing {
    /// Where a read from `read` marks a prompt of `end` tokens in front of its user turns, which
    /// start at `users`: in front of the last it reads where that leaves `rest` tokens or the
    /// conversation's prompts replace it, or at `read` when the turn is closer than `front`; in
    /// front of earlier turns `apart` from the read's start, each other and the last, the latest
    /// `spare` of them.
    fn marks(
        self,
        users: &[Position],
        read: usize,
        end: usize,
        replaces: bool,
        spare: usize,
    ) -> Vec<Position> {
        let unread: Vec<usize> = (users.iter().map(|start| start.0 as usize))
            .filter(|start| (read..end).contains(start))
            .collect();
        let Some((&last, earlier)) = unread.split_last() else {
            return Vec::new();
        };
        let mut marks = Vec::new();
        let mut from = read;
        for &start in earlier {
            if start - from >= self.apart && last - start >= self.apart {
                marks.push(start);
                from = start;
            }
        }
        marks.drain(..marks.len().saturating_sub(spare));
        let from = marks.last().copied().unwrap_or(read);
        if last - from < self.front {
            // A mark where the read starts keeps the turn within a short read.
            if from == read && read > 0 {
                marks.push(read);
            }
        } else if end - last >= self.rest || replaces {
            marks.push(last);
        }
        marks.into_iter().map(position).collect()
    }
}

/// A conversation the engine answers in, as the model holds it: its sequence where the model runs
/// it, or saved to host memory.
struct Conversation<'d, 'a, S = Sequence> {
    sequence: S,
    /// A drafter and what decodes the answers with its drafts, when one does.
    drafts: Option<(&'d Drafter<'a>, Drafting)>,
    /// What decodes the answers with the drafts of the model's own next-token layer, when it
    /// loaded one.
    own: Option<qwen4::draft::Drafting>,
    /// The tokens the sequence has read.
    read: Vec<TokenId>,
    /// The logits at the ends of the latest prompts the sequence holds, by their positions,
    /// earliest first.
    marked: Vec<(Position, Vec<f32>)>,
    /// The trailer its prompts hold, as the last prompt to part within the one before it showed.
    trailer: Option<Trailer>,
    /// Where the last prompt's last user turn starts.
    last_user: Option<Position>,
    /// Whether another user turn stands in front of that one.
    several: bool,
    /// Whether its prompts replace their last user turn, as the last prompt to part within the one
    /// before it showed.
    replaces: bool,
    spacing: Spacing,
}

impl<'d, 'a> Conversation<'d, 'a> {
    /// A conversation `model` has read nothing of, its answers decoded by `drafts`, or by the
    /// drafts of its own next-token layer picked by `own` where it loaded one.
    fn new(
        model: &Model,
        drafts: Option<(&'d Drafter<'a>, Drafting)>,
        own: Option<Chooser>,
    ) -> Self {
        let own = match (model, own) {
            (Model::Qwen4(model), Some(chooser)) if model.drafts() => {
                Some(qwen4::draft::Drafting::new(model.context(), chooser))
            }
            _ => None,
        };
        Self {
            sequence: model.sequence(),
            drafts,
            own,
            read: Vec::new(),
            marked: Vec::new(),
            trailer: None,
            last_user: None,
            several: false,
            replaces: false,
            spacing: SPACING,
        }
    }

    /// Starts a new sequence of `model` for the conversation, whose ways stay known.
    fn restart(&mut self, model: &Model) {
        let mut drafts = self.drafts.take();
        if let Some((drafter, drafting)) = &mut drafts {
            drafting.restart(drafter);
        }
        let own = (self.own.as_ref()).map(|drafting| drafting.chooser().clone());
        *self = Self {
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
            ..Self::new(model, drafts, own)
        };
    }

    /// Learns from `prompt`, which shares `shared` tokens with the sequence, whether the
    /// conversation's prompts hold a trailer or replace their last user turn: where it parts
    /// within the prompt before it shows the trailer it went on without, or else whether it parts
    /// within that prompt's last user turn; going on after that prompt shows that they do neither.
    fn notice(&mut self, shared: usize, prompt: &[TokenId], tokenizer: &Tokenizer) {
        let Some(before) = self.before() else {
            return;
        };
        if shared < before {
            self.trailer = self.shown(shared, prompt, tokenizer);
            let within = (self.last_user).is_some_and(|start| start.0 as usize <= shared);
            self.replaces = self.trailer.is_none() && within;
        } else if prompt.len() > before {
            self.trailer = None;
            self.replaces = false;
        }
    }

    /// Readies the sequence for `prompt`, whose user turns start at `users`, and gives how many of
    /// its tokens the sequence has read, and where the read of the others marks it. It has read
    /// all it holds when the prompt goes on after them; else those up to its last mark among the
    /// tokens the prompt shares, all of the prompt only at a mark whose logits are kept; or none,
    /// in a new sequence of `model`.
    fn resume(
        &mut self,
        prompt: &[TokenId],
        users: &[Position],
        model: &Model,
        tokenizer: &Tokenizer,
    ) -> (TokenCount, Marks) {
        let shared = self.shared(prompt);
        self.notice(shared, prompt, tokenizer);
        if let Some(to) = self.reach(prompt, shared) {
            match model.rewind(&mut self.sequence, to) {
                Ok(Some(mark)) => {
                    self.read.truncate(mark.0 as usize);
                    self.marked.retain(|(at, _)| *at <= mark);
                    if let Some((drafter, drafting)) = &mut self.drafts {
                        drafting.rewind(drafter, mark);
                    }
                }
                Ok(None) => self.restart(model),
                Err(err) => {
                    tracing::warn!("cannot go back in the conversation: {err}");
                    self.restart(model);
                }
            }
        }
        let read = self.read.len();
        let trailer = (self.trailer).and_then(|trailer| trailer.start(prompt, tokenizer));
        // Room for the marks in front of the last turn, of the trailer and of the end.
        let spare = model.marks_kept().saturating_sub(3);
        let end = prompt.len();
        let marks = Marks {
            trailer: trailer.map(position),
            users: (self.spacing).marks(users, read, end, self.replaces, spare),
            end: position(end),
        };
        self.last_user = users.last().copied();
        self.several = users.len() > 1;
        (TokenCount(u32::try_from(read).unwrap_or(u32::MAX)), marks)
    }

    /// Feeds `tokens` to the sequence in `model` and gives the logits after the last of them, or
    /// of no tokens those kept at its end. It marks the sequence at the places of `marks` among
    /// the tokens: in front of user turns and of a trailer, the tokens in front of each read in a
    /// pass of their own, and at the end, where it keeps the logits. The drafts after a token the
    /// sampler picked are those of `phase`.
    ///
    /// # Panics
    ///
    /// When no tokens are fed where no logits are kept.
    fn feed(&mut self, tokens: &[TokenId], phase: Phase, model: &Model, marks: &Marks) -> Vec<f32> {
        let held = self.read.len();
        let reached = position(held + tokens.len());
        if tokens.is_empty() {
            let kept = self.marked.last().filter(|(at, _)| *at == reached);
            return kept
                .expect("the logits at the mark a prompt ends at")
                .1
                .clone();
        }
        self.read.extend_from_slice(tokens);
        // A token past the prompt's end is one the sampler picked.
        if let (Some((drafter, drafting)), [token]) = (&mut self.drafts, tokens)
            && held >= marks.end.0 as usize
            && let (Model::DeepSeek(model), Sequence::DeepSeek(sequence)) =
                (model, &mut self.sequence)
        {
            return drafting.next(drafter, model, sequence, *token, phase);
        }
        if let (Some(drafting), [token]) = (&mut self.own, tokens)
            && held >= marks.end.0 as usize
            && let (Model::Qwen4(model), Sequence::Qwen4(sequence)) = (model, &mut self.sequence)
        {
            return (drafting.next(model, sequence, *token, phase))
                .unwrap_or_else(|err| panic!("the GPU cannot run the pass: {err}"));
        }
        let mut from = 0;
        if position(held) < marks.end {
            // A mark stands between two passes, so the tokens in front of each are read first.
            let at = |start: Position| (start.0 as usize).checked_sub(held);
            let users = (marks.users.iter().copied().filter_map(at)).filter(|&f| f < tokens.len());
            let trailer = (marks.trailer.and_then(at)).filter(|f| (1..tokens.len()).contains(f));
            let mut cuts: Vec<usize> = users.chain(trailer).collect();
            cuts.sort_unstable();
            cuts.dedup();
            for cut in cuts {
                if cut > from {
                    self.read_part(&tokens[from..cut], model);
                    from = cut;
                }
                self.mark(model);
            }
        }
        let logits = self.read_part(&tokens[from..], model);
        if reached == marks.end && self.mark(model) {
            // The earliest leaves first, as the sequence's marks do.
            if self.marked.len() == ENDS {
                self.marked.remove(0);
            }
            self.marked.push((marks.end, logits.clone()));
        }
        logits
    }

    /// Feeds `tokens` of a prompt to the sequence in `model` and gives the logits after the last.
    fn read_part(&mut self, tokens: &[TokenId], model: &Model) -> Vec<f32> {
        match (&mut self.drafts, model, &mut self.sequence) {
            (Some((drafter, drafting)), Model::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                drafting.read(drafter, model, sequence, tokens)
            }
            (_, Model::Qwen4(model), Sequence::Qwen4(sequence)) if self.own.is_some() => {
                let drafting = self.own.as_mut().expect("checked above");
                (drafting.read(model, sequence, tokens))
                    .unwrap_or_else(|err| panic!("the GPU cannot run the pass: {err}"))
            }
            (_, model, sequence) => model.forward(tokens, sequence),
        }
    }

    /// Marks the sequence in `model` where it stands, and says whether it could.
    fn mark(&mut self, model: &Model) -> bool {
        let marked = model
            .mark(&mut self.sequence)
            .inspect_err(|err| tracing::warn!("cannot mark the conversation: {err}"))
            .is_ok();
        if let (Some((_, drafting)), Sequence::DeepSeek(sequence)) =
            (self.drafts.as_mut().filter(|_| marked), &self.sequence)
        {
            drafting.mark(sequence.next());
        }
        marked
    }

    /// Takes the drafts the answer passed over out of the sequence in `model`, and gives the
    /// drafts read and kept since the counts `before`.
    fn settle(&mut self, model: &Model, before: DraftCounts) -> DraftCounts {
        match (&mut self.drafts, &mut self.own, model, &mut self.sequence) {
            (Some((_, drafting)), _, Model::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                drafting.settle(model, sequence);
            }
            (_, Some(drafting), Model::Qwen4(model), Sequence::Qwen4(sequence)) => {
                (drafting.settle(model, sequence))
                    .unwrap_or_else(|err| panic!("the GPU cannot take the drafts back: {err}"));
            }
            _ => return DraftCounts::default(),
        }
        let now = self.counts();
        DraftCounts {
            steps: now.steps - before.steps,
            read: now.read - before.read,
            drafted: now.drafted - before.drafted,
            kept: now.kept - before.kept,
        }
    }

    /// The drafts read and kept so far.
    fn counts(&self) -> DraftCounts {
        let theirs = self.drafts.as_ref().map(|(_, drafting)| drafting.counts());
        let own = self.own.as_ref().map(qwen4::draft::Drafting::counts);
        theirs.or(own).unwrap_or_default()
    }
}

impl<'d, 'a, S> Conversation<'d, 'a, S> {
    /// The conversation with `sequence` in place of its own.
    fn with<T>(self, sequence: T) -> Conversation<'d, 'a, T> {
        Conversation {
            sequence,
            drafts: self.drafts,
            own: self.own,
            read: self.read,
            marked: self.marked,
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
        }
    }

    /// A copy of the conversation with `sequence` as its sequence.
    fn copied<T>(&self, sequence: T) -> Conversation<'d, 'a, T> {
        Conversation {
            sequence,
            drafts: self.drafts.clone(),
            own: self.own.clone(),
            read: self.read.clone(),
            marked: self.marked.clone(),
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
        }
    }

    /// How many tokens the sequence has read as `prompt` starts.
    fn shared(&self, prompt: &[TokenId]) -> usize {
        (self.read.iter().zip(prompt))
            .take_while(|(read, token)| read == token)
            .count()
    }

    /// Where the prompt before ends, whose logits are the latest kept.
    fn before(&self) -> Option<usize> {
        self.marked.last().map(|(at, _)| at.0 as usize)
    }

    /// The trailer of the prompt before that `prompt`, which shares `shared` tokens with the
    /// sequence, went on without, when it parts within that prompt and shows one.
    fn shown(&self, shared: usize, prompt: &[TokenId], tokenizer: &Tokenizer) -> Option<Trailer> {
        let before = self.before().filter(|&before| shared < before)?;
        Trailer::taken(&self.read[..before], shared, prompt, tokenizer)
    }

    /// Where the sequence goes back to for `prompt`, which shares `shared` tokens with it: the
    /// prompt's end where its logits are kept, else the last token it shares short of its end;
    /// `None` when the prompt goes on after all it has read.
    fn reach(&self, prompt: &[TokenId], shared: usize) -> Option<Position> {
        if shared < self.read.len() || shared == prompt.len() {
            let end = position(prompt.len());
            let whole = shared == prompt.len() && self.marked.iter().any(|(at, _)| *at == end);
            // A prompt whose end has no logits kept leaves a token to read.
            let last = position(shared.min(prompt.len().saturating_sub(1)));
            Some(if whole { end } else { last })
        } else {
            None
        }
    }

    /// What the conversation offers `prompt`, its sequence marked at `marks`: the tokens
    /// [`Conversation::resume`] would keep of it, those it holds, whether the prompt shows a trailer
    /// it went on without, and whether the prompt goes on in it: sharing the prompt before, all in
    /// front of its last user turn and that turn's start, or all in front of a later turn's trailer.
    fn offer(&self, prompt: &[TokenId], marks: &[Position], tokenizer: &Tokenizer) -> Offer {
        let shared = self.shared(prompt);
        let keeps = match self.reach(prompt, shared) {
            None => self.read.len(),
            Some(to) => (marks.iter().rev())
                .find(|at| **at <= to)
                .map_or(0, |at| at.0 as usize),
        };
        let before = self.before().unwrap_or(self.read.len());
        // What stands in front of the first user turn is alike in many conversations.
        let turn = self.last_user.filter(|_| self.several);
        let trailed = self.shown(shared, prompt, tokenizer).is_some();
        Offer {
            keeps,
            holds: self.read.len(),
            trailed,
            continues: shared >= before
                || turn.is_some_and(|start| trailed || (start.0 as usize) < shared),
        }
    }
}

/// The position of the token after `tokens` tokens.
fn position(tokens: usize) -> Position {
    Position(u32::try_from(tokens).unwrap_or(u32::MAX))
}

/// A drafter's breaker, which weighs its answers, and the test of the drafter at rest that runs
/// between jobs.
struct Rest {
    breaker: Breaker,
    test: Option<Test>,
}

/// A test of a drafter at rest, run a slice at a time.
struct Test {
    trial: Trial,
    /// The slices run so far.
    slices: usize,
    /// The longest of them.
    longest: Duration,
}

/// How a test ended.
#[derive(Debug)]
struct Tested {
    counts: DraftCounts,
    slices: usize,
    /// The longest slice.
    longest: Duration,
    /// Whether the drafter came back in.
    back: bool,
}

/// What the engine does next.
#[derive(Debug)]
enum Next {
    /// A job to answer.
    Job(Box<Job>),
    /// A slice of the running test.
    Slice,
    /// Nothing more: every handle on the engine has gone.
    Closed,
}

/// The tokens the ring of `drafter` at rest holds: a window before a test's first step, and the
/// tokens of a test's steps, each the token drafted after and a block.
fn room(drafter: &Drafter) -> TokenCount {
    let tokens = drafter.reads(usize::MAX) + Breaker::TEST * (drafter.settings().block + 1);
    TokenCount(u32::try_from(tokens).unwrap_or(u32::MAX))
}

impl Test {
    /// A test that runs `trial`.
    fn new(trial: Trial) -> Self {
        Self {
            trial,
            slices: 0,
            longest: Duration::ZERO,
        }
    }
}

impl Rest {
    /// Rests and tests a drafter by `breaker`, no test running.
    fn new(breaker: Breaker) -> Self {
        Self {
            breaker,
            test: None,
        }
    }

    /// Rests the drafting of `drafts` while the drafter is out, and wakes one at rest once it is
    /// back in: the drafter may have left or come back over another conversation's answers.
    fn align(&self, (drafter, drafting): &mut (&Drafter, Drafting)) {
        match (self.breaker.out(), drafting.ring().is_some()) {
            (true, false) => drafting.rest(room(drafter)),
            (false, true) => drafting.wake(drafter),
            _ => {}
        }
    }

    /// Weighs an answer of the drafter of `drafts`, when there is one, that began at `from` and
    /// decoded `tokens` tokens with the drafts `counts` counts: rests the drafting when the drafter
    /// leaves, and starts a test over its ring when one is due.
    fn answered(
        &mut self,
        drafts: Option<&mut (&Drafter, Drafting)>,
        counts: DraftCounts,
        tokens: TokenCount,
        from: Position,
    ) {
        let Some(drafts) = drafts else {
            return;
        };
        let (drafter, drafting) = drafts;
        match self.breaker.answered(counts, tokens) {
            Some(Due::Leave) => {
                drafting.rest(room(drafter));
                tracing::info!(
                    "the drafter rests: an answer of {} tokens kept {} of {} drafts read at {} of \
                     {} steps",
                    tokens.0,
                    counts.kept,
                    counts.drafted,
                    counts.read,
                    counts.steps
                );
            }
            Some(Due::Test) => {
                let test = drafting.ring().zip(drafting.verify());
                self.test =
                    test.map(|(ring, verify)| Test::new(Trial::new(drafter, verify, ring, from)));
            }
            None => {}
        }
    }

    /// Runs a slice of the running test over the ring of the drafting of `drafts`, in `model`. The
    /// test ends with the steps of a verdict or where the ring has no step left: the breaker weighs
    /// it, and one that pays wakes the drafting. Gives how an ended test went.
    fn slice(
        &mut self,
        model: &Model,
        drafts: Option<&mut (&Drafter, Drafting)>,
    ) -> Option<Tested> {
        let (Some(test), Some((drafter, drafting)), Model::DeepSeek(model)) =
            (self.test.as_mut(), drafts, model)
        else {
            return None;
        };
        let started = Instant::now();
        // A drafting awake holds no ring, which leaves its test no step.
        let left = (drafting.ring()).is_some_and(|ring| test.trial.slice(drafter, model, ring));
        test.slices += 1;
        test.longest = test.longest.max(started.elapsed());
        let counts = test.trial.counts();
        if left && counts.steps < Breaker::TEST {
            return None;
        }
        let Test {
            slices, longest, ..
        } = self.test.take()?;
        let back = self.breaker.tested(counts);
        if back {
            drafting.wake(drafter);
        }
        let tested = Tested {
            counts,
            slices,
            longest,
            back,
        };
        tracing::info!("{tested}");
        Some(tested)
    }
}

impl fmt::Display for Tested {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            counts,
            slices,
            longest,
            back,
        } = self;
        let ms = longest.as_secs_f64() * 1e3;
        let state = if *back { "back" } else { "at rest" };
        write!(
            f,
            "a test of the drafter: {} steps, {} of them read drafts, {} drafts read, {} kept; \
             {slices} slices, the longest {ms:.1} ms; the drafter is {state}",
            counts.steps, counts.read, counts.drafted, counts.kept
        )
    }
}

/// What the engine does next: the job that waits, else a slice of the test `rest` runs, else the
/// next job once one comes. A job taken drops the running test unweighed, so a test is due again
/// after the job's answer.
fn next(queue: &Receiver<Job>, rest: Option<&mut Rest>) -> Next {
    let Some(rest) = rest.filter(|rest| rest.test.is_some()) else {
        return queue
            .recv()
            .map_or(Next::Closed, |job| Next::Job(Box::new(job)));
    };
    match queue.try_recv() {
        Ok(job) => {
            if let Some(test) = rest.test.take() {
                let (slices, steps) = (test.slices, test.trial.counts().steps);
                tracing::debug!(
                    "a job drops the test of the drafter after {slices} slices, {steps} steps"
                );
            }
            Next::Job(Box::new(job))
        }
        Err(TryRecvError::Empty) => Next::Slice,
        Err(TryRecvError::Disconnected) => Next::Closed,
    }
}

/// What a kept conversation offers a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Offer {
    /// How many of the prompt's tokens it keeps.
    keeps: usize,
    /// How many tokens it holds.
    holds: usize,
    /// Whether the prompt went on without the trailer of the prompt before.
    trailed: bool,
    /// Whether the prompt goes on in it.
    continues: bool,
}

impl Offer {
    /// Whether the prompt goes on in the conversation, went on without its trailer, or keeps at
    /// least half of what it holds.
    fn home(self) -> bool {
        self.continues || self.trailed || self.keeps * 2 >= self.holds
    }
}

/// The kept conversation a prompt goes to, by their `offers`, least recently used first, with
/// `slots` conversations on the GPU at most; `None` for a new one in a free slot. Of those it is
/// at home in, the one that keeps the most; else a free slot; else the one that keeps the most, or
/// the least recently used.
fn chosen(offers: &[Offer], slots: usize) -> Option<usize> {
    if let Some(index) = best(offers) {
        return Some(index);
    }
    if offers.len() < slots {
        return None;
    }
    // The latest of those that keep as much: the most recently used.
    let most = (offers.iter().enumerate()).max_by_key(|(_, offer)| offer.keeps);
    match most {
        Some((index, offer)) if offer.keeps > 0 => Some(index),
        _ => Some(0),
    }
}

/// Of `offers`, least recently used first, the latest of the homes that keep the most.
fn best(offers: &[Offer]) -> Option<usize> {
    (offers.iter().enumerate())
        .filter(|(_, offer)| offer.home())
        .max_by_key(|(_, offer)| offer.keeps)
        .map(|(index, _)| index)
}

/// How many of the least recently used of conversations that hold `held` memory each, least
/// recently used first, leave so the others hold at most `room`.
fn leaving(held: &[Bytes], room: Bytes) -> usize {
    let mut holding: usize = held.iter().map(|bytes| bytes.0).sum();
    let mut leave = 0;
    for bytes in held {
        if holding <= room.0 {
            break;
        }
        holding -= bytes.0;
        leave += 1;
    }
    leave
}

/// The conversations the engine keeps beside the one it answers in, each least recently used
/// first: those on the GPU with the GPU memory each holds, and those saved to host memory, in up
/// to `room` of it, with the host memory each takes.
#[derive(Default)]
struct Idle<'d, 'a> {
    gpu: Vec<(Conversation<'d, 'a>, Bytes)>,
    host: Vec<(Conversation<'d, 'a, Saved>, Bytes)>,
    room: Bytes,
}

impl<'d, 'a> Idle<'d, 'a> {
    /// No conversations yet, those that leave the GPU saved in up to `room` of host memory.
    fn new(room: Bytes) -> Self {
        Self {
            room,
            ..Self::default()
        }
    }

    /// Takes the conversation `prompt` goes to, of `model`, out of those kept, with `slots` on
    /// the GPU at most: one saved to host memory back on the GPU where it keeps more of the prompt
    /// than the one on the GPU it would go to, a copy of that one saved first where the prompt
    /// does not go on in it, or `None` for a new one in a free slot.
    fn take(
        &mut self,
        prompt: &[TokenId],
        model: &Model,
        slots: Slots,
        tokenizer: &Tokenizer,
    ) -> Option<Conversation<'d, 'a>> {
        let offer = |conversation: &Conversation| {
            conversation.offer(prompt, &model.marks(&conversation.sequence), tokenizer)
        };
        let on_gpu: Vec<Offer> = self.gpu.iter().map(|(c, _)| offer(c)).collect();
        let choice = chosen(&on_gpu, slots.0.get());
        let here = choice.map_or(0, |index| on_gpu[index].keeps);
        let saved = |conversation: &Conversation<Saved>| {
            conversation.offer(prompt, &conversation.sequence.marks(), tokenizer)
        };
        let in_host: Vec<Offer> = self.host.iter().map(|(c, _)| saved(c)).collect();
        if let Some(index) = best(&in_host).filter(|&index| in_host[index].keeps > here) {
            let (conversation, _) = self.host.remove(index);
            if self.gpu.len() >= slots.0.get() {
                self.leave(model, 1);
            }
            let holds = TokenCount(u32::try_from(conversation.read.len()).unwrap_or(u32::MAX));
            self.fit(model, model.room(&model.sequence(), holds));
            let started = Instant::now();
            return match model.restore(&conversation.sequence) {
                Ok(sequence) => {
                    let (tokens, ms) = (conversation.read.len(), started.elapsed().as_millis());
                    tracing::info!(
                        "a conversation of {tokens} tokens is back on the GPU in {ms} ms"
                    );
                    Some(conversation.with(sequence))
                }
                Err(err) => {
                    tracing::warn!("cannot put a saved conversation back: {err}");
                    self.take(prompt, model, slots, tokenizer)
                }
            };
        }
        let index = choice?;
        let conversation = self.gpu.remove(index).0;
        if !on_gpu[index].continues {
            self.shelve(model, &conversation);
        }
        Some(conversation)
    }

    /// The conversation answered last.
    fn latest(&mut self) -> Option<&mut Conversation<'d, 'a>> {
        self.gpu.last_mut().map(|(conversation, _)| conversation)
    }

    /// Keeps `conversation` of `model` on the GPU as the most recently used.
    fn put(&mut self, conversation: Conversation<'d, 'a>, model: &Model) {
        let held = model.holds(&conversation.sequence);
        self.gpu.push((conversation, held));
        let mib = self.gpu.iter().map(|(_, held)| held.0).sum::<usize>() >> 20;
        tracing::debug!("{} conversations on the GPU hold {mib} MiB", self.gpu.len());
    }

    /// Lets the least recently used conversations leave the GPU until the others hold at most
    /// `room`, saved to host memory.
    fn fit(&mut self, model: &Model, room: Bytes) {
        if self.gpu.iter().map(|(_, held)| held.0).sum::<usize>() <= room.0 {
            return;
        }
        let held: Vec<Bytes> = self.gpu.iter().map(|(_, held)| *held).collect();
        self.leave(model, leaving(&held, room));
    }

    /// Lets the `count` least recently used conversations leave the GPU, saved to host memory.
    fn leave(&mut self, model: &Model, count: usize) {
        let leaving: Vec<_> = self.gpu.drain(..count).collect();
        for (conversation, held) in leaving {
            let (tokens, mib) = (conversation.read.len(), held.0 >> 20);
            tracing::info!("a conversation of {tokens} tokens leaves the GPU, {mib} MiB");
            self.shelve(model, &conversation);
        }
    }

    /// Saves a copy of `conversation` of `model` to host memory as the most recently used, where
    /// it fits; the least recently used saved ones leave to make room.
    fn shelve(&mut self, model: &Model, conversation: &Conversation<'d, 'a>) {
        if self.room.0 == 0 || conversation.read.is_empty() {
            return;
        }
        let started = Instant::now();
        let saved = match model.save(&conversation.sequence) {
            Ok(saved) => saved,
            Err(err) => {
                tracing::warn!("cannot save a conversation to host memory: {err}");
                return;
            }
        };
        let logits: usize = conversation.marked.iter().map(|(_, l)| l.len()).sum();
        let drafts = (conversation.drafts.as_ref()).map_or(0, |(_, drafting)| drafting.bytes());
        let bytes = saved.bytes().0
            + drafts
            + conversation.read.len() * size_of::<TokenId>()
            + logits * size_of::<f32>();
        let (mib, ms) = (bytes >> 20, started.elapsed().as_millis());
        tracing::debug!("a conversation is saved to host memory in {ms} ms, {mib} MiB");
        self.host.push((conversation.copied(saved), Bytes(bytes)));
        let held: Vec<Bytes> = self.host.iter().map(|(_, bytes)| *bytes).collect();
        self.host.drain(..leaving(&held, self.room));
    }
}

/// Answers the jobs of `queue` in turn until every handle on the engine has gone, in the
/// conversations `holding` says; `learned` learns each answer's picks, `log` gets a line for each
/// answer, `drafts` hold a drafter, what decodes a new conversation with its drafts and the
/// breaker that rests it, for a model that decodes with drafts, `own` the rule of the drafts of the
/// model's own next-token layer, and `watch` is told what each answer came to, with the model as
/// the answer left it. While the drafter rests, its tests run between jobs over the conversation
/// answered last, a slice at a time while no job waits.
#[expect(
    clippy::too_many_arguments,
    reason = "the jobs and the model, then what answers are read, learned, logged and drafted with"
)]
pub fn serve(
    queue: Receiver<Job>,
    model: &mut Model,
    tokenizer: &Tokenizer,
    holding: Holding,
    mut learned: Option<Learned>,
    mut log: Option<CallLog>,
    drafts: Option<(&Drafter, Drafting, Option<Breaker>)>,
    own: Option<Rule>,
    mut watch: impl FnMut(&Answered, &Model),
) {
    // DeepSeek's model alone decodes with drafts.
    let drafts = drafts.filter(|_| matches!(model, Model::DeepSeek(_)));
    let (drafts, breaker) = match drafts {
        Some((drafter, drafting, breaker)) => (Some((drafter, drafting)), breaker),
        None => (None, None),
    };
    let own = own.map(Chooser::from);
    let mut idle = Idle::new(holding.saved);
    let mut rest = breaker.map(Rest::new);
    loop {
        let mut job = match next(&queue, rest.as_mut()) {
            Next::Job(job) => *job,
            Next::Slice => {
                if let Some(rest) = &mut rest {
                    let latest = idle.latest().and_then(|latest| latest.drafts.as_mut());
                    rest.slice(model, latest);
                }
                continue;
            }
            Next::Closed => break,
        };
        let (at, prompt, length) = (
            SystemTime::now(),
            mem::take(&mut job.text),
            job.prompt.len(),
        );
        let mut conversation = (idle.take(&job.prompt, model, holding.slots, tokenizer))
            .unwrap_or_else(|| Conversation::new(model, drafts.clone(), own.clone()));
        let (learned, rest) = (learned.as_mut(), rest.as_mut());
        let answered = answer(
            job,
            model,
            &mut conversation,
            &mut idle,
            tokenizer,
            holding.context,
            learned,
            rest,
        );
        if let Some(log) = &mut log {
            let call = Call {
                at,
                prompt: &prompt,
                kept: answered.pace.kept,
                answer: conversation.read.get(length..).unwrap_or_default(),
                finish: answered.finish.map(|(reason, _)| reason),
                prefill: answered.pace.prefill.as_ref().map(Span::time),
                decode: answered.pace.decode.as_ref().map(Span::time),
            };
            if let Err(err) = log.record(&call, tokenizer) {
                tracing::warn!("cannot write to the call log: {err}");
            }
        }
        idle.put(conversation, model);
        watch(&answered, model);
    }
    // Serving takes the queue: the engine alone answers its jobs.
    drop(queue);
}

/// Answers `job` after what `conversation` holds of its prompt, in `model`, whose picks `learned`
/// then learns and whose drafter `rest` weighs, and gives what the answer came to; the `idle`
/// conversations leave the GPU as the answer needs its memory.
#[expect(
    clippy::too_many_arguments,
    reason = "a job and what it is read in, then what its answer is bounded, learned and weighed by"
)]
fn answer<'d, 'a>(
    job: Job,
    model: &mut Model,
    conversation: &mut Conversation<'d, 'a>,
    idle: &mut Idle<'d, 'a>,
    tokenizer: &Tokenizer,
    context: TokenCount,
    learned: Option<&mut Learned>,
    rest: Option<&mut Rest>,
) -> Answered {
    let (read, marks) = conversation.resume(&job.prompt, &job.users, model, tokenizer);
    if let (Some(rest), Some(drafts)) = (&rest, &mut conversation.drafts) {
        rest.align(drafts);
    }
    let before = conversation.counts();
    let mut answered = generate::answer(job, read, tokenizer, context, |tokens, phase| {
        let holds = conversation.read.len() + tokens.len();
        let holds = TokenCount(u32::try_from(holds).unwrap_or(u32::MAX));
        idle.fit(model, model.room(&conversation.sequence, holds));
        conversation.feed(tokens, phase, model, &marks)
    });
    let drafts = conversation.settle(model, before);
    answered.drafted = TokenCount(u32::try_from(drafts.drafted).unwrap_or(u32::MAX));
    answered.drafts_kept = TokenCount(u32::try_from(drafts.kept).unwrap_or(u32::MAX));
    if let Some(learned) = learned {
        learned.learn(model);
    }
    if let Some(rest) = rest {
        // The answer decoded the tokens the sequence read past the prompt's end.
        let decoded = conversation.read.len().saturating_sub(marks.end.0 as usize);
        let decoded = TokenCount(u32::try_from(decoded).unwrap_or(u32::MAX));
        rest.answered(conversation.drafts.as_mut(), drafts, decoded, marks.end);
    }
    answered
}
