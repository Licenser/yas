//! The boundary between the HTTP layer and the engine thread.

mod ahead;
mod between;
mod learned;
mod queue;
mod rest;
mod teller;
#[cfg(test)]
mod tests;

pub use learned::{Learned, LearnedError};
pub use queue::Queue;
pub use teller::Teller;

use crate::calls::{Call, CallLog};
use crate::deepseek41::model::draft::{Breaker, DraftCounts, Drafter, Drafting};
use crate::generate::{self, Answered, Span};
use crate::gpu::Bytes;
use crate::model::{Model, Saved, Saving, Sequence};
use crate::openai::{
    ChatCompletionRequest, FinishReason, FunctionCall, ModelId, Timings, TokenLogprob, Warning,
};
use crate::payoff::{Chooser, Phase, Rule};
use crate::prompt::form::{Answer, Form};
use crate::prompt::{PromptError, Prompter};
use crate::qwen4;
use crate::stats::{Board, Experts, Heat, Stats};
use crate::tokenizer::Tokenizer;
use crate::tokens::{Position, TokenCount, TokenId};
use ahead::{Ahead, Copying, Resting};
use between::{Work, next};
use queue::{Entry, queue};
use rest::Rest;
use std::mem;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc::TrySendError;
use std::time::{Instant, SystemTime};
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
    /// How the model writes its answer.
    pub form: Arc<Form>,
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

/// A job the engine took.
#[derive(Debug)]
pub struct Taken {
    pub events: UnboundedReceiver<Event>,
    /// What of its request has no effect.
    pub warnings: Vec<Warning>,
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
    jobs: Entry<Job>,
    board: Arc<Board>,
}

impl Engine {
    /// A handle on the engine serving `model`, whose conversations `prompter` turns into tokens,
    /// and the queue the engine thread takes jobs from.
    #[must_use]
    pub fn new(model: ModelId, prompter: Prompter, depth: QueueDepth) -> (Self, Queue<Job>) {
        let (jobs, queue) = queue(depth.0);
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

    /// What turns conversations into the model's tokens.
    #[must_use]
    pub fn prompter(&self) -> &Prompter {
        &self.prompter
    }

    /// What the engine counts and measures of its answers.
    #[must_use]
    pub fn board(&self) -> &Arc<Board> {
        &self.board
    }

    /// What the engine has counted and measured, the GPUs' memory as of the last answer once it has
    /// had a moment to look.
    #[must_use]
    pub fn stats(&self) -> Stats {
        let stats = self.board.stats();
        self.looked();
        stats
    }

    /// Where the engine's experts are and how hot, hottest first by `heat`, as of the last answer
    /// once it has had a moment to look.
    #[must_use]
    pub fn experts(&self, heat: Option<Heat>) -> Experts {
        let experts = self.board.experts(heat);
        self.looked();
        experts
    }

    /// Wakes the engine where somebody looks at what has changed since it told.
    fn looked(&self) {
        if self.board.wanted().is_some() {
            self.jobs.wake();
        }
    }

    /// Turns `request` into a job and queues it without waiting, and gives the receiver for its
    /// events and what of the request has no effect. The board counts the job as taken, or as
    /// turned away by a full queue.
    ///
    /// # Errors
    ///
    /// [`SubmitError::UnknownToken`] when the request biases a token the vocabulary does not hold,
    /// [`SubmitError::Prompt`] when the conversation cannot be given to the model,
    /// [`SubmitError::Full`] when the queue is full, [`SubmitError::Stopped`] when the engine has
    /// stopped taking jobs.
    pub fn submit(&self, request: ChatCompletionRequest) -> Result<Taken, SubmitError> {
        let mut biased = request.logit_bias.iter().flatten().map(|(&token, _)| token);
        if let Some(token) = biased.find(|&token| !self.prompter.holds(token)) {
            return Err(SubmitError::UnknownToken(token));
        }
        let prompt =
            self.prompter
                .prompt(&request.messages, request.tools(), request.reasoning())?;
        let form = self.prompter.form();
        let warnings = request.warnings(self.prompter.levels(), form.start(&prompt.tokens));
        let (reply, events) = unbounded_channel();
        let job = Job {
            request,
            text: prompt.text,
            prompt: prompt.tokens,
            users: prompt.users,
            form: Arc::clone(form),
            reply: Reply(reply),
        };
        match self.jobs.offer(job) {
            Ok(()) => {
                self.board.asked();
                Ok(Taken { events, warnings })
            }
            Err(TrySendError::Full(_)) => {
                self.board.turned_away();
                Err(SubmitError::Full)
            }
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Stopped),
        }
    }
}

/// How many of the latest prompts a conversation keeps the logits at the end of.
const ENDS: usize = 3;

/// Where a conversation's prompts hold a trailer, the tail of each that the next goes on without:
/// from the control token that this many control tokens follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Trailer(usize);

/// The most tokens the end of a message may split into where a trailer joined it: the two texts
/// share the tokens around where they meet.
const JOINT: usize = 4;

impl Trailer {
    /// The trailer `prompt` went on without, having parted from `before` after `shared` tokens:
    /// the rest of `before` from the control token at or in front of there. No answer ends in that
    /// rest. `prompt` goes on to its next answer as `before` ended, then through that answer's
    /// end, and ends with the trailer's control tokens.
    fn taken(before: &[TokenId], shared: usize, prompt: &[TokenId], form: &Form) -> Option<Self> {
        let reached = before.get(..=shared)?;
        let past = |answer: &Answer| answer.end.is_some_and(|end| end.0 as usize >= shared);
        let held = form.answers(before);
        let asked = &before[..held.last()?.start.0 as usize];
        if held.iter().any(past) {
            return None;
        }
        let next = form.answers(prompt).into_iter().find(past)?;
        let goes = prompt
            .get(shared..next.start.0 as usize)
            .unwrap_or_default();
        let control = |token: &&TokenId| form.is_control(**token);
        let joint = goes.iter().take_while(|token| !control(token)).count();
        if !(0..=joint.min(JOINT)).any(|split| asked.ends_with(&goes[split..])) {
            return None;
        }
        let first = reached.iter().rposition(|token| control(&token))?;
        let trailer = before[first..].iter().filter(control);
        let count = trailer.clone().count();
        let last = prompt.iter().rev().filter(control).take(count);
        last.eq(trailer.rev()).then_some(Self(count - 1))
    }

    /// Where the trailer starts in `prompt`.
    fn start(self, prompt: &[TokenId], form: &Form) -> Option<usize> {
        let mut controls =
            (prompt.iter().enumerate().rev()).filter(|(_, token)| form.is_control(**token));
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
    fn notice(&mut self, shared: usize, prompt: &[TokenId], form: &Form) {
        let Some(before) = self.before() else {
            return;
        };
        if shared < before {
            self.trailer = self.shown(shared, prompt, form);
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
        form: &Form,
    ) -> (TokenCount, Marks) {
        let shared = self.shared(prompt);
        self.notice(shared, prompt, form);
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
        let trailer = (self.trailer).and_then(|trailer| trailer.start(prompt, form));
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
    /// The conversation with `sequence` in place of its own, and its own.
    fn with<T>(self, sequence: T) -> (Conversation<'d, 'a, T>, S) {
        let conversation = Conversation {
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
        };
        (conversation, self.sequence)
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

    /// Host memory a copy of the conversation takes whose sequence takes `sequence`.
    fn bytes(&self, sequence: Bytes) -> Bytes {
        let logits: usize = self.marked.iter().map(|(_, l)| l.len()).sum();
        let drafts = (self.drafts.as_ref()).map_or(0, |(_, drafting)| drafting.bytes());
        let read = self.read.len() * size_of::<TokenId>();
        Bytes(sequence.0 + drafts + read + logits * size_of::<f32>())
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
    fn shown(&self, shared: usize, prompt: &[TokenId], form: &Form) -> Option<Trailer> {
        let before = self.before().filter(|&before| shared < before)?;
        Trailer::taken(&self.read[..before], shared, prompt, form)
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
    fn offer(&self, prompt: &[TokenId], marks: &[Position], form: &Form) -> Offer {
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
        let trailed = self.shown(shared, prompt, form).is_some();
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
/// first: those on the GPU, and those saved to host memory, with the host memory each takes.
#[derive(Default)]
struct Idle<'d, 'a> {
    gpu: Vec<Resting<'d, 'a>>,
    host: Vec<(Conversation<'d, 'a, Saved>, Bytes)>,
    /// Copies of conversations that have read on since, to be dropped between answers.
    outdated: Vec<Saving>,
    /// The host memory that the saved ones and all copies take at most.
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
        form: &Form,
    ) -> Option<Conversation<'d, 'a>> {
        let offer = |conversation: &Conversation| {
            conversation.offer(prompt, &model.marks(&conversation.sequence), form)
        };
        let on_gpu: Vec<Offer> = (self.gpu.iter())
            .map(|resting| offer(&resting.conversation))
            .collect();
        let choice = chosen(&on_gpu, slots.0.get());
        let here = choice.map_or(0, |index| on_gpu[index].keeps);
        let saved = |conversation: &Conversation<Saved>| {
            conversation.offer(prompt, &conversation.sequence.marks(), form)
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
                    let (conversation, saved) = conversation.with(sequence);
                    self.outdated.push(saved.into());
                    Some(conversation)
                }
                Err(err) => {
                    tracing::warn!("cannot put a saved conversation back: {err}");
                    self.take(prompt, model, slots, form)
                }
            };
        }
        let index = choice?;
        let Resting {
            conversation,
            ahead,
            ..
        } = self.gpu.remove(index);
        if !on_gpu[index].continues {
            self.shelve(model, &conversation, ahead);
        } else if let Ahead::Begun(copy) = ahead {
            self.outdated.push(copy);
        }
        Some(conversation)
    }

    /// The conversation answered last.
    fn latest(&mut self) -> Option<&mut Conversation<'d, 'a>> {
        self.gpu.last_mut().map(|resting| &mut resting.conversation)
    }

    /// Keeps `conversation` of `model` on the GPU as the most recently used.
    fn put(&mut self, conversation: Conversation<'d, 'a>, model: &Model) {
        let held = model.holds(&conversation.sequence);
        self.gpu.push(Resting::new(conversation, held));
        let mib = self.gpu.iter().map(|resting| resting.held.0).sum::<usize>() >> 20;
        tracing::debug!("{} conversations on the GPU hold {mib} MiB", self.gpu.len());
    }

    /// Lets the least recently used conversations leave the GPU until the others hold at most
    /// `room`, saved to host memory.
    fn fit(&mut self, model: &Model, room: Bytes) {
        if self.gpu.iter().map(|resting| resting.held.0).sum::<usize>() <= room.0 {
            return;
        }
        let held: Vec<Bytes> = self.gpu.iter().map(|resting| resting.held).collect();
        self.leave(model, leaving(&held, room));
    }

    /// Lets the `count` least recently used conversations leave the GPU, saved to host memory.
    fn leave(&mut self, model: &Model, count: usize) {
        let leaving: Vec<_> = self.gpu.drain(..count).collect();
        for resting in leaving {
            let Resting {
                conversation,
                held,
                ahead,
            } = resting;
            let (tokens, mib) = (conversation.read.len(), held.0 >> 20);
            tracing::info!("a conversation of {tokens} tokens leaves the GPU, {mib} MiB");
            self.shelve(model, &conversation, ahead);
        }
    }

    /// Saves a copy of `conversation` of `model` to host memory as the most recently used, where
    /// it fits, with the parts that the copy made `ahead` lacks; others leave to make room.
    fn shelve(&mut self, model: &Model, conversation: &Conversation<'d, 'a>, ahead: Ahead) {
        if self.room.0 == 0 || conversation.read.is_empty() {
            return;
        }
        let started = Instant::now();
        let sequence = &conversation.sequence;
        let saving = match ahead {
            Ahead::Begun(saving) => Ok(saving),
            Ahead::Due | Ahead::Off => model.saving(sequence),
        };
        let saved = match saving.and_then(|saving| model.saved(sequence, saving)) {
            Ok(saved) => saved,
            Err(err) => {
                tracing::warn!("cannot save a conversation to host memory: {err}");
                return;
            }
        };
        let bytes = conversation.bytes(saved.bytes());
        let (mib, ms) = (bytes.0 >> 20, started.elapsed().as_millis());
        tracing::debug!("a conversation is saved to host memory in {ms} ms, {mib} MiB");
        self.host.push((conversation.copied(saved), bytes));
        self.make_room();
    }

    /// The host memory the saved conversations and all copies take.
    fn taken(&self) -> Bytes {
        let ahead = self.gpu.iter().filter_map(|resting| match &resting.ahead {
            Ahead::Begun(copy) => Some(copy),
            Ahead::Due | Ahead::Off => None,
        });
        let copies = ahead.chain(&self.outdated).map(|copy| copy.bytes().0);
        let saved = self.host.iter().map(|(_, bytes)| bytes.0);
        Bytes(copies.chain(saved).sum())
    }

    /// Drops copies until they fit the room: the outdated, then those of conversations still on
    /// the GPU, then the least recently used saved ones.
    fn make_room(&mut self) {
        if self.taken() > self.room {
            self.outdated.clear();
        }
        if self.taken() > self.room {
            for resting in &mut self.gpu {
                if let Ahead::Begun(_) = resting.ahead {
                    resting.ahead = Ahead::Due;
                }
            }
        }
        if self.taken() > self.room {
            let held: Vec<Bytes> = self.host.iter().map(|(_, bytes)| *bytes).collect();
            self.host.drain(..leaving(&held, self.room));
        }
    }
}

/// What the work between answers runs on: the model, and the conversations it answers in.
struct Desk<'m, 'g, 'd, 'a> {
    model: &'m mut Model<'g>,
    idle: Idle<'d, 'a>,
}

/// Answers the jobs of `queue` in turn until every handle on the engine has gone, in the
/// conversations `holding` says; `learned` learns each answer's picks, `log` gets a line for each
/// answer, `drafts` hold a drafter, what decodes a new conversation with its drafts and the
/// breaker that rests it, for a model that decodes with drafts, `own` the rule of the drafts of the
/// model's own next-token layer, and `teller` the board that counts what each answer came to.
/// While no job waits it does the work between answers, in the order of its list: it learns the
/// picks, tells the board what somebody looks at, copies the conversations on the GPU to host
/// memory, and tests a drafter that rests.
#[expect(
    clippy::too_many_arguments,
    reason = "the jobs and the model, then what answers are read, learned, logged and drafted with"
)]
pub fn serve(
    queue: Queue<Job>,
    model: &mut Model,
    tokenizer: &Tokenizer,
    holding: Holding,
    mut learned: Option<Learned>,
    log: Option<CallLog>,
    drafts: Option<(&Drafter, Drafting, Option<Breaker>)>,
    own: Option<Rule>,
    mut teller: Teller,
) {
    // DeepSeek's model alone decodes with drafts.
    let drafts = drafts.filter(|_| matches!(model, Model::DeepSeek(_)));
    let (drafts, breaker) = match drafts {
        Some((drafter, drafting, breaker)) => (Some((drafter, drafting)), breaker),
        None => (None, None),
    };
    let own = own.map(Chooser::from);
    let mut rest = breaker.map(Rest::new);
    let idle = Idle::new(holding.saved);
    let mut desk = Desk { model, idle };
    loop {
        let works: &mut [&mut dyn Work<Desk>] =
            &mut [&mut learned, &mut teller, &mut Copying, &mut rest];
        let Some(mut job) = next(&queue, works, &mut desk) else {
            break;
        };
        let Desk { model, idle } = &mut desk;
        let (at, prompt, length) = (
            SystemTime::now(),
            mem::take(&mut job.text),
            job.prompt.len(),
        );
        let mut conversation = (idle.take(&job.prompt, model, holding.slots, &job.form))
            .unwrap_or_else(|| Conversation::new(model, drafts.clone(), own.clone()));
        let answered = answer(
            job,
            model,
            &mut conversation,
            idle,
            tokenizer,
            holding.context,
            rest.as_mut(),
        );
        if let Some(learned) = &mut learned {
            learned.answered();
        }
        if let Some(log) = &log {
            log.record(Call {
                at,
                prompt,
                kept: answered.pace.kept,
                answer: (conversation.read.get(length..).unwrap_or_default()).into(),
                finish: answered.finish.map(|(reason, _)| reason),
                prefill: answered.pace.prefill.as_ref().map(Span::time),
                decode: answered.pace.decode.as_ref().map(Span::time),
            });
        }
        idle.put(conversation, model);
        teller.board.record((&answered).into());
    }
    // The last answer's picks are learned, and the files written, before serving ends.
    learned.slice(&mut desk);
    drop((queue, log));
}

/// Answers `job` after what `conversation` holds of its prompt, in `model`, whose drafter `rest`
/// weighs, and gives what the answer came to; the `idle` conversations leave the GPU as the answer
/// needs its memory.
fn answer<'d, 'a>(
    job: Job,
    model: &mut Model,
    conversation: &mut Conversation<'d, 'a>,
    idle: &mut Idle<'d, 'a>,
    tokenizer: &Tokenizer,
    context: TokenCount,
    rest: Option<&mut Rest>,
) -> Answered {
    let (read, marks) = conversation.resume(&job.prompt, &job.users, model, &job.form);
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
    if let Some(rest) = rest {
        // The answer decoded the tokens the sequence read past the prompt's end.
        let decoded = conversation.read.len().saturating_sub(marks.end.0 as usize);
        let decoded = TokenCount(u32::try_from(decoded).unwrap_or(u32::MAX));
        rest.answered(conversation.drafts.as_mut(), drafts, decoded, marks.end);
    }
    answered
}
