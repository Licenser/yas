//! The boundary between the HTTP layer and the engine thread.

mod ahead;
mod between;
pub mod choices;
mod following;
pub(crate) mod learned;
mod pictures;
mod queue;
mod readying;
mod remembered;
mod scores;
mod teller;
#[cfg(test)]
mod tests;
mod tiles;
pub mod trial;
mod unused;

pub use learned::{Counted, Learned, LearnedError, name};
pub use pictures::{EncodeError, Encoding};
pub use queue::Queue;
pub use teller::Teller;

use crate::calls::{Call, CallLog};
use crate::chat::Asked;
use crate::drafting::{DraftCounts, DraftTook, Pass};
use crate::experts::limits::PREFETCH_TOKENS;
use crate::generate::{self, Answered, Full, Span};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::grammar::answer::{Constraint, Refused, demanded};
use crate::grammar::{Grammar, GrammarError};
use crate::host;
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::lookup::remembered::Remembered;
use crate::model::{Drafting, Model, Saved, SavedDrafting, Sequence};
use crate::openai::{
    ChatCompletionRequest, FinishReason, FunctionCall, ModelId, ResponseFormat, Timings,
    TokenLogprob, Warning,
};
use crate::payoff::Phase;
use crate::probes;
use crate::prompt::form::{Answer, Form};
use crate::prompt::pictures::{PictureId, Pictures, Shown};
use crate::prompt::{Prompt, PromptError, Prompter};
use crate::sampler::Recommended;
use crate::sequence::MARKS;
use crate::stats::glados::{Glados, Watch};
use crate::stats::{Board, ConversationCount, Conversations, Experts, Heat, Stats};
use crate::tokenizer::Tokenizer;
use crate::tokens::{Position, TokenCount, TokenId};
use ahead::{Copying, Resting};
use between::{Work, next};
use choices::Choices;
use following::{After, Following};
use queue::{Entry, queue};
use readying::Readying;
use scores::Scores;
use std::mem;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::TrySendError;
use std::time::{Duration, Instant, SystemTime};
use tiles::Tiles;
pub use tiles::{Store, Tuned, know as know_kernels, tune, tune_passes};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use unused::Unused;

/// The marks a sequence has for earlier user turns beside the three that each prompt leaves: in front
/// of its last user turn, in front of its trailer, and at its end.
const SPARE_MARKS: usize = MARKS - 3;

/// How many jobs may wait for the engine before new ones are turned away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDepth(pub usize);

/// How many conversations the engine keeps on the GPU at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slots(pub NonZeroUsize);

/// The host memory saved conversations may take where the model's files do not fit in memory beside
/// them: a prompt read again takes longer than the files' pages that they push out.
const ANYWAY: Bytes = Bytes::gib(8);

/// What the engine holds: up to `context` tokens a conversation, prompt and answer together, in up
/// to `slots` conversations on the GPU, and conversations that left the GPU in as much host memory as
/// they leave free, up to `saved` where it is set. The model reads `files` bytes in its files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holding {
    pub context: TokenCount,
    pub slots: Slots,
    pub saved: Option<Bytes>,
    pub files: Bytes,
}

/// What the engine produces for a job, in order: reasoning, text and tool calls, then one `Finish` or
/// `Stuck`; or `TooLong` alone.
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
    /// The GPUs have no memory for a conversation of the prompt's tokens, only for one of `context`.
    TooLong {
        prompt: TokenCount,
        context: TokenCount,
    },
    /// The answer ends without a finish: it cannot go on in the form its request demands.
    Stuck(GrammarError),
}

/// A request for the engine, with the way back to its client.
#[derive(Debug)]
pub struct Job {
    pub request: ChatCompletionRequest,
    /// The conversation, ending where the answer begins.
    pub prompt: Prompt,
    /// How the model writes its answer.
    pub form: Arc<Form>,
    /// What the answer is held to past its reasoning, where the request demands something.
    pub held: Option<Constraint>,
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
    #[error(transparent)]
    Form(#[from] Refused),
    #[error("the server is busy, try again later")]
    Full,
    #[error("the engine has stopped")]
    Stopped,
}

/// The HTTP layer's handle on the engine.
pub struct Engine {
    model: ModelId,
    prompter: Prompter,
    /// How the model's file says its tokens are best picked.
    recommended: Recommended,
    jobs: Entry<Job>,
    board: Arc<Board>,
    watch: Arc<Watch>,
}

impl Engine {
    /// A handle on the engine serving `model`, whose conversations `prompter` turns into tokens and
    /// whose tokens are picked as `recommended` where a request does not say, and the queue the
    /// engine thread takes jobs from.
    #[must_use]
    pub fn new(
        model: ModelId,
        prompter: Prompter,
        recommended: Recommended,
        depth: QueueDepth,
    ) -> (Self, Queue<Job>) {
        let (jobs, queue) = queue(depth.0);
        let engine = Self {
            model,
            prompter,
            recommended,
            jobs,
            board: Arc::new(Board::new()),
            watch: Arc::default(),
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

    /// Whether a page watches GLADOS's work, and what the engine tells it.
    #[must_use]
    pub fn watch(&self) -> &Arc<Watch> {
        &self.watch
    }

    /// GLADOS's work since the page that asks now, and again every `every`, last asked.
    #[must_use]
    pub fn glados(&self, every: Duration) -> Glados {
        self.watch.asked(Instant::now(), every)
    }

    /// What the engine has counted and measured, the GPUs' memory as of the last answer once it has
    /// had a moment to look.
    #[must_use]
    pub fn stats(&self) -> Stats {
        let stats = self.board.stats();
        self.looked();
        stats
    }

    /// Has the experts' totals in the stats told as of the last answer, once the engine has had a moment to look.
    pub fn look_at_experts(&self) {
        self.board.look_at_experts();
        self.looked();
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

    /// Turns `request`, completed by what the model's file recommends, into a job and queues it
    /// without waiting, and gives the receiver for its events and what of the request has no
    /// effect. The board counts the job as taken, or as turned away by a full queue.
    ///
    /// # Errors
    ///
    /// [`SubmitError::UnknownToken`] when the request biases a token the vocabulary does not hold,
    /// [`SubmitError::Prompt`] when the conversation cannot be given to the model,
    /// [`SubmitError::Form`] when the answer cannot be held to what the request demands,
    /// [`SubmitError::Full`] when the queue is full, [`SubmitError::Stopped`] when the engine has
    /// stopped taking jobs.
    pub fn submit(&self, mut request: ChatCompletionRequest) -> Result<Taken, SubmitError> {
        self.recommended.complete(&mut request);
        let mut biased = request.logit_bias.iter().flatten().map(|(&token, _)| token);
        if let Some(token) = biased.find(|&token| !self.prompter.holds(token)) {
            return Err(SubmitError::UnknownToken(token));
        }
        let schema = (request.response_format.as_ref()).and_then(ResponseFormat::schema);
        let asked = Asked {
            reasoning: request.reasoning(),
            schema: schema.as_deref(),
        };
        let prompt = (self.prompter).prompt(&request.messages, request.tools(), asked)?;
        let form = self.prompter.form();
        let (levels, turns_off) = (self.prompter.levels(), self.prompter.turns_off());
        let mut warnings = request.warnings(levels, turns_off, form.start(&prompt.tokens));
        let (held, unenforced) = demanded(&request, form)?;
        warnings.extend(unenforced);
        let (reply, events) = unbounded_channel();
        let job = Job {
            request,
            prompt,
            form: Arc::clone(form),
            held,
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
pub(crate) struct Marks {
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
        marks.into_iter().map(Position::after).collect()
    }
}

/// A conversation the engine answers in, as the model holds it: its sequence and its drafting where
/// the model runs them, or saved to host memory.
pub(crate) struct Held<S, D> {
    sequence: S,
    /// What decodes the answers with drafts, when something drafts for the model.
    drafts: Option<D>,
    /// The tokens the sequence has read.
    read: Vec<TokenId>,
    /// The pictures of the last prompt, those that the tokens read stand for among them.
    pictures: Pictures,
    /// The rows that each of them enters the model as.
    rows: Vec<(PictureId, Arc<[f32]>)>,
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
    /// before it showed, or for the first one another conversation that opens alike.
    replaces: bool,
    spacing: Spacing,
}

/// A conversation where the model runs it.
pub(crate) type Conversation<'d, 'a> = Held<Sequence, Drafting<'d, 'a>>;

impl<'d, 'a> Conversation<'d, 'a> {
    /// A conversation `model` has read nothing of, its answers decoded by `drafts`.
    pub(crate) fn new(model: &Model, drafts: Option<Drafting<'d, 'a>>) -> Self {
        Self {
            sequence: model.sequence(),
            drafts,
            read: Vec::new(),
            pictures: Pictures::default(),
            rows: Vec::new(),
            marked: Vec::new(),
            trailer: None,
            last_user: None,
            several: false,
            replaces: false,
            spacing: SPACING,
        }
    }

    /// Starts a new sequence of `model` for the conversation, whose ways and pictures stay known.
    fn restart(&mut self, model: &Model) {
        let drafts = self.drafts.as_ref().map(Drafting::fresh);
        let given = self.sequence.given().clone();
        *self = Self {
            pictures: mem::take(&mut self.pictures),
            rows: mem::take(&mut self.rows),
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
            ..Self::new(model, drafts)
        };
        self.sequence.give(given);
    }

    /// Learns from `prompt`, which shares `shared` tokens with the sequence, whether the
    /// conversation's prompts hold a trailer or replace their last user turn: where it parts
    /// within the prompt before it shows the trailer it went on without, or else whether it parts
    /// within that prompt's last user turn; going on after that prompt shows that they do neither.
    fn notice(&mut self, shared: usize, prompt: &Prompt, form: &Form) {
        let Some(before) = self.before() else {
            return;
        };
        if shared < before {
            self.trailer = self.shown(shared, prompt, form);
            let within = (self.last_user).is_some_and(|start| start.0 as usize <= shared);
            self.replaces = self.trailer.is_none() && within;
        } else if prompt.tokens.len() > before {
            self.trailer = None;
            self.replaces = false;
        }
    }

    /// Readies the sequence for `prompt`, and gives how many of its tokens the sequence has read, and
    /// where the read of the others marks it. It has read all it holds when the prompt goes on after
    /// them; else those up to its last mark among the tokens the prompt shares, all of the prompt only
    /// at a mark whose logits are kept; or none, in a new sequence of `model`.
    pub(crate) fn resume(
        &mut self,
        prompt: &Prompt,
        model: &Model,
        form: &Form,
    ) -> (TokenCount, Marks) {
        let shared = self.shared(prompt);
        self.notice(shared, prompt, form);
        if let Some(to) = self.reach(prompt, shared) {
            self.go_back(model, to);
        }
        self.pictures.clone_from(&prompt.pictures);
        let read = self.read.len();
        let trailer = (self.trailer).and_then(|trailer| trailer.start(&prompt.tokens, form));
        let (users, end) = (&prompt.users, prompt.tokens.len());
        let marks = Marks {
            trailer: trailer.map(Position::after),
            users: (self.spacing).marks(users, read, end, self.replaces, SPARE_MARKS),
            end: Position::after(end),
        };
        self.last_user = users.last().copied();
        self.several = users.len() > 1;
        (TokenCount(u32::try_from(read).unwrap_or(u32::MAX)), marks)
    }

    /// Takes the sequence in `model` back to its last mark at or before `to`, or starts a new one
    /// where it has none.
    fn go_back(&mut self, model: &Model, to: Position) {
        match model.rewind(&mut self.sequence, to) {
            Ok(Some(mark)) => {
                self.read.truncate(mark.0 as usize);
                self.marked.retain(|(at, _)| *at <= mark);
                if let Some(drafting) = &mut self.drafts {
                    drafting.rewind(mark);
                }
            }
            Ok(None) => self.restart(model),
            Err(err) => {
                tracing::warn!("cannot go back in the conversation: {err}");
                self.restart(model);
            }
        }
    }

    /// Takes the sequence in `model` back to its last mark, or starts a new one where it has none,
    /// and gives the tokens it had read from there on.
    fn undo(&mut self, model: &Model) -> Vec<TokenId> {
        let mut read = self.read.clone();
        self.go_back(model, Position::after(read.len()));
        read.split_off(self.read.len())
    }

    /// Feeds `tokens` to the sequence in `model` and gives the logits after the last of them, or
    /// of no tokens those kept at its end: after a token the sampler picked as far as `needs` says,
    /// else all. It marks the sequence at the places of `marks` among the tokens: in front of user
    /// turns and of a trailer, the tokens in front of each read in a pass of their own, and at the
    /// end, where it keeps the logits. The drafts after a token the sampler picked are those of
    /// `phase`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work; the conversation is then of no use.
    ///
    /// # Panics
    ///
    /// When no tokens are fed where no logits are kept.
    pub(crate) fn feed(
        &mut self,
        tokens: &[TokenId],
        phase: Phase,
        needs: Needs,
        model: &Model,
        marks: &Marks,
    ) -> Result<Logits, GpuError> {
        self.feed_within(tokens, phase, needs, model, marks, None)
    }

    /// As [`Self::feed`], the drafts after a token the sampler picked being those that `grammar`, which has taken
    /// that token, lets follow.
    fn feed_within(
        &mut self,
        tokens: &[TokenId],
        phase: Phase,
        needs: Needs,
        model: &Model,
        marks: &Marks,
        grammar: Option<&mut Grammar>,
    ) -> Result<Logits, GpuError> {
        let held = self.read.len();
        let reached = Position::after(held + tokens.len());
        if tokens.is_empty() {
            let kept = self.marked.last().filter(|(at, _)| *at == reached);
            let (_, logits) = kept.expect("the logits at the mark a prompt ends at");
            return Ok(Logits::All(logits.clone()));
        }
        self.read.extend_from_slice(tokens);
        // A token past the prompt's end is one the sampler picked.
        if let [token] = tokens
            && held >= marks.end.0 as usize
        {
            probes::token_next(*token, phase == Phase::Thinking);
            return match &mut self.drafts {
                Some(drafting) => {
                    drafting.next(model, &mut self.sequence, *token, phase, needs, grammar)
                }
                // TODO: read tokens that must follow ahead without a drafter too.
                None => model.forward_for(tokens, &mut self.sequence, needs),
            };
        }
        let mut from = 0;
        if Position::after(held) < marks.end {
            // A mark stands between two passes, so the tokens in front of each are read first.
            let at = |start: Position| (start.0 as usize).checked_sub(held);
            let users = (marks.users.iter().copied().filter_map(at)).filter(|&f| f < tokens.len());
            let trailer = (marks.trailer.and_then(at)).filter(|f| (1..tokens.len()).contains(f));
            let mut cuts: Vec<usize> = users.chain(trailer).collect();
            cuts.sort_unstable();
            cuts.dedup();
            for cut in cuts {
                if cut > from {
                    self.read_part(&tokens[from..cut], model)?;
                    from = cut;
                }
                self.mark(model);
            }
        }
        let logits = self.read_part(&tokens[from..], model)?;
        if reached == marks.end && self.mark(model) {
            // The earliest leaves first, as the sequence's marks do.
            if self.marked.len() == ENDS {
                self.marked.remove(0);
            }
            self.marked.push((marks.end, logits.clone()));
        }
        Ok(Logits::All(logits))
    }

    /// Feeds `tokens` of a prompt to the sequence in `model` and gives the logits after the last.
    fn read_part(&mut self, tokens: &[TokenId], model: &Model) -> Result<Vec<f32>, GpuError> {
        match &mut self.drafts {
            Some(drafting) => drafting.read(model, &mut self.sequence, tokens),
            None => model.forward(tokens, &mut self.sequence),
        }
    }

    /// Marks the sequence in `model` where it stands, and says whether it could.
    fn mark(&mut self, model: &Model) -> bool {
        let marked = model
            .mark(&mut self.sequence)
            .inspect_err(|err| tracing::warn!("cannot mark the conversation: {err}"))
            .is_ok();
        if let Some(drafting) = self.drafts.as_mut().filter(|_| marked)
            && let Err(err) = drafting.mark()
        {
            tracing::warn!("cannot mark what the drafter keeps: {err}");
        }
        marked
    }

    /// Takes the drafts the answer passed over out of the sequence in `model`, and gives the
    /// drafts read and kept since the counts `before`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work; the conversation is then of no use.
    pub(crate) fn settle(
        &mut self,
        model: &Model,
        before: DraftCounts,
    ) -> Result<DraftCounts, GpuError> {
        if let Some(drafting) = &mut self.drafts {
            drafting.settle(model, &mut self.sequence)?;
        }
        let now = self.counts();
        Ok(DraftCounts {
            steps: now.steps - before.steps,
            read: now.read - before.read,
            drafted: now.drafted - before.drafted,
            kept: now.kept - before.kept,
        })
    }

    /// The pass that gave the logits after the latest token of an answer with drafts.
    pub(crate) fn pass(&self) -> Option<Pass> {
        self.drafts.as_ref().and_then(Drafting::pass)
    }

    /// What making its drafts took of late, where there were a few.
    pub(crate) fn drafting(&self) -> Option<DraftTook> {
        self.drafts.as_ref().and_then(Drafting::took)
    }

    /// The drafts read and kept so far.
    fn counts(&self) -> DraftCounts {
        (self.drafts.as_ref()).map_or_else(DraftCounts::default, Drafting::counts)
    }

    /// A copy of the conversation in `model` in host memory, the parts copied since it last read a
    /// token among it.
    fn save(&mut self, model: &Model) -> Result<SavedConversation<'d, 'a>, GpuError> {
        let sequence = model.saved(&mut self.sequence)?;
        // TODO: copy the drafter's memory between answers too, once DeepSeek's `remember` calls `settle` on it.
        let drafts = self.drafts.as_mut().map(Drafting::save).transpose()?;
        Ok(Held {
            sequence,
            drafts,
            read: self.read.clone(),
            pictures: self.pictures.clone(),
            rows: self.rows.clone(),
            marked: self.marked.clone(),
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
        })
    }
}

/// A conversation in host memory.
type SavedConversation<'d, 'a> = Held<Saved, SavedDrafting<'d, 'a>>;

impl<'d, 'a> SavedConversation<'d, 'a> {
    /// The conversation back where `model` runs it.
    fn restore(self, model: &Model) -> Result<Conversation<'d, 'a>, GpuError> {
        let drafts = self.drafts.map(SavedDrafting::restore);
        Ok(Conversation {
            sequence: model.restore(self.sequence)?,
            drafts: drafts.transpose()?,
            read: self.read,
            pictures: self.pictures,
            rows: self.rows,
            marked: self.marked,
            trailer: self.trailer,
            last_user: self.last_user,
            several: self.several,
            replaces: self.replaces,
            spacing: self.spacing,
        })
    }

    /// Host memory it takes.
    fn bytes(&self) -> Bytes {
        let drafts = (self.drafts.as_ref()).map_or(0, |drafting| drafting.bytes().0);
        self.bytes_with(Bytes(self.sequence.bytes().0 + drafts))
    }
}

impl<S, D> Held<S, D> {
    /// Host memory a copy of the conversation takes whose sequence and drafts take `held`.
    fn bytes_with(&self, held: Bytes) -> Bytes {
        let logits: usize = self.marked.iter().map(|(_, l)| l.len()).sum();
        let rows: usize = self.rows.iter().map(|(_, rows)| rows.len()).sum();
        let read = self.read.len() * size_of::<TokenId>();
        Bytes(held.0 + read + (logits + rows) * size_of::<f32>())
    }

    /// How many tokens the sequence has read as `prompt` starts, those of a picture only where the prompt
    /// holds the same.
    fn shared(&self, prompt: &Prompt) -> usize {
        let tokens = (self.read.iter().zip(&prompt.tokens))
            .take_while(|(read, token)| read == token)
            .count();
        self.pictures.shared(&prompt.pictures, tokens)
    }

    /// Where the prompt before ends, whose logits are the latest kept.
    fn before(&self) -> Option<usize> {
        self.marked.last().map(|(at, _)| at.0 as usize)
    }

    /// The trailer of the prompt before that `prompt`, which shares `shared` tokens with the
    /// sequence, went on without, when it parts within that prompt and shows one.
    fn shown(&self, shared: usize, prompt: &Prompt, form: &Form) -> Option<Trailer> {
        let before = self.before().filter(|&before| shared < before)?;
        // A prompt that goes on with the same token holds another picture there.
        if prompt.tokens.get(shared) == Some(&self.read[shared]) {
            return None;
        }
        Trailer::taken(&self.read[..before], shared, &prompt.tokens, form)
    }

    /// Where the sequence goes back to for `prompt`, which shares `shared` tokens with it: the
    /// prompt's end where its logits are kept, else the last token it shares short of its end;
    /// `None` when the prompt goes on after all it has read.
    fn reach(&self, prompt: &Prompt, shared: usize) -> Option<Position> {
        let length = prompt.tokens.len();
        if shared < self.read.len() || shared == length {
            let end = Position::after(length);
            let whole = shared == length && self.marked.iter().any(|(at, _)| *at == end);
            // A prompt whose end has no logits kept leaves a token to read.
            let last = Position::after(shared.min(length.saturating_sub(1)));
            Some(if whole { end } else { last })
        } else {
            None
        }
    }

    /// What the conversation offers `prompt`, its sequence marked at `marks`: the tokens
    /// [`Conversation::resume`] would keep of it, those it holds, whether the prompt shows a trailer
    /// it went on without, and whether the prompt goes on in it: sharing the prompt before, all in
    /// front of its last user turn and that turn's start, or all in front of a later turn's trailer.
    fn offer(&self, prompt: &Prompt, marks: &[Position], form: &Form) -> Offer {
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

/// How many of the conversations that hold `held` memory each, least recently used first, leave to
/// free the memory that `lacks`, on a GPU or the host: all of them where they hold less.
fn leaving(held: &[Bytes], lacks: Bytes) -> usize {
    let mut freed = 0;
    let short = held.iter().take_while(|bytes| {
        let more = freed < lacks.0;
        freed += bytes.0;
        more
    });
    short.count()
}

/// The host memory that saved conversations, which take `taken` now and leave `free`, may take: up to
/// `most` where it is set, or else up to [`ANYWAY`], and more beside `files` bytes of the model's.
fn saved_room(taken: Bytes, free: Option<Bytes>, most: Option<Bytes>, files: Bytes) -> Bytes {
    if most.is_some() {
        return host::room(taken, free, most);
    }
    let beside = free.map(|free| Bytes((taken.0 + free.0).saturating_sub(files.0)));
    host::room(taken, free, Some(ANYWAY)).max(host::room(Bytes(0), beside, None))
}

/// The conversations the engine keeps beside the one it answers in, each least recently used
/// first: those on the GPU, and those saved to host memory, with the host memory each takes.
#[derive(Default)]
struct Idle<'d, 'a> {
    gpu: Vec<Resting<'d, 'a>>,
    host: Vec<(SavedConversation<'d, 'a>, Bytes)>,
    /// The host memory that the copy of the conversation being answered takes.
    answering: Bytes,
    /// The most host memory that the saved ones and all copies take, if any is set.
    most: Option<Bytes>,
    /// The bytes of the model's files that it reads there.
    files: Bytes,
    /// What encodes pictures for the model, whose memory goes before that of the conversations.
    encoding: Option<Encoding<'a>>,
}

impl<'d, 'a> Idle<'d, 'a> {
    /// No conversations yet, those that leave the GPU saved in the host memory `holding` gives them.
    fn new(holding: Holding) -> Self {
        Self {
            most: holding.saved,
            files: holding.files,
            ..Self::default()
        }
    }

    /// Has the tokens of the pictures in `prompt` enter `model` as their rows in `conversation`: those that it has
    /// from the prompt before, and new ones for the others.
    fn show(&mut self, conversation: &mut Conversation<'d, 'a>, prompt: &Prompt, model: &Model) {
        let before = mem::take(&mut conversation.rows);
        if prompt.shown.is_empty() && before.is_empty() {
            return;
        }
        let mut given = Given::default();
        for (shown, at) in prompt.shown.iter().zip(prompt.pictures.places()) {
            let mut known = before.iter().chain(&conversation.rows);
            let rows = match known.find(|(id, _)| *id == shown.id) {
                Some((_, rows)) => Arc::clone(rows),
                None => self.encode(shown, model),
            };
            given.give_in(shown.grid, at, Arc::clone(&rows));
            conversation.rows.push((shown.id, rows));
        }
        conversation.sequence.give(given);
    }

    /// The rows that the tokens of `shown` enter `model` as.
    fn encode(&mut self, shown: &Shown, model: &Model) -> Arc<[f32]> {
        let started = Instant::now();
        let mut encoding = self
            .encoding
            .take()
            .expect("an encoder for a prompt's pictures");
        let rows = encoding.rows(shown, |gpu, needs| self.clear(gpu, needs, model));
        self.encoding = Some(encoding);
        let rows = rows.unwrap_or_else(|err| panic!("cannot encode a picture: {err}"));
        let (tokens, ms) = (shown.grid.tokens(), started.elapsed().as_millis());
        tracing::debug!("a picture of {tokens} tokens is encoded in {ms} ms");
        rows.into()
    }

    /// Frees `needs` on `gpu`: the experts of `model` give back what they were lent, then the least recently used
    /// conversations leave.
    fn clear(&mut self, gpu: &Gpu, needs: Bytes, model: &Model) {
        let lacks = || loop {
            let lacks = gpu.lacks(needs)?;
            if lacks == Bytes(0) || !model.places().give_back(lacks)? {
                return Ok::<_, GpuError>(lacks);
            }
        };
        match lacks() {
            Ok(lacks) => self.leave_for(lacks, model),
            Err(err) => tracing::warn!("cannot free GPU memory for a picture: {err}"),
        }
    }

    /// Takes the conversation `prompt` goes to, of `model`, out of those kept, with `slots` on
    /// the GPU at most: one saved to host memory back on the GPU where it keeps more of the prompt
    /// than the one on the GPU it would go to, a copy of that one saved first where the prompt
    /// does not go on in it, or `None` for a new one in a free slot.
    fn take(
        &mut self,
        prompt: &Prompt,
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
        let saved = |conversation: &SavedConversation| {
            conversation.offer(prompt, &conversation.sequence.marks(), form)
        };
        let in_host: Vec<Offer> = self.host.iter().map(|(c, _)| saved(c)).collect();
        if let Some(index) = best(&in_host).filter(|&index| in_host[index].keeps > here) {
            let (conversation, _) = self.host.remove(index);
            if self.gpu.len() >= slots.0.get() {
                self.leave(model, 1);
            }
            let held = Position::after(conversation.read.len());
            self.fit(model, &mut model.sequence(), &(held..held));
            let started = Instant::now();
            return match conversation.restore(model) {
                Ok(conversation) => {
                    self.answering = conversation.sequence.copied();
                    let (tokens, ms) = (conversation.read.len(), started.elapsed().as_millis());
                    tracing::info!(
                        "a conversation of {tokens} tokens is back on the GPU in {ms} ms"
                    );
                    Some(conversation)
                }
                Err(err) => {
                    tracing::warn!("cannot put a saved conversation back: {err}");
                    self.take(prompt, model, slots, form)
                }
            };
        }
        let index = choice?;
        let mut conversation = self.gpu.remove(index).conversation;
        if !on_gpu[index].continues {
            // TODO: where the GPU has room, start the prompt beside this one and copy the rest of it after the answer.
            self.shelve(model, &mut conversation);
        }
        self.answering = conversation.sequence.copied();
        Some(conversation)
    }

    /// Whether a kept conversation opens with all that `prompt` holds in front of the last of its user turns.
    fn opens_as(&self, prompt: &Prompt) -> bool {
        let Some(last) = prompt.users.last() else {
            return false;
        };
        let on_gpu = (self.gpu.iter()).map(|resting| resting.conversation.shared(prompt));
        let in_host = (self.host.iter()).map(|(conversation, _)| conversation.shared(prompt));
        (on_gpu.chain(in_host)).any(|shared| last.0 as usize <= shared)
    }

    /// Keeps `conversation` of `model` on the GPU as the most recently used.
    fn put(&mut self, conversation: Conversation<'d, 'a>, model: &Model) {
        if let Some(encoding) = &mut self.encoding {
            encoding.answered();
        }
        let held = model.holds(&conversation.sequence);
        self.answering = Bytes(0);
        self.gpu.push(Resting::new(conversation, held));
        let mib = self.gpu.iter().map(|resting| resting.held.0).sum::<usize>() >> 20;
        tracing::debug!("{} conversations on the GPU hold {mib} MiB", self.gpu.len());
    }

    /// Lets the image encoder, then the least recently used conversations leave the GPU, these saved to host
    /// memory, where it lacks the memory for `sequence` to read the positions `reads`.
    fn fit(&mut self, model: &Model, sequence: &mut Sequence, reads: &Range<Position>) {
        let encodes = self.encoding.as_ref().is_some_and(Encoding::is_loaded);
        if self.gpu.is_empty() && !encodes {
            return;
        }
        let mut lacks = || {
            model.lacks(sequence, reads).unwrap_or_else(|err| {
                tracing::warn!("cannot tell how much memory the GPU has left: {err}");
                Bytes(0)
            })
        };
        let mut lacking = lacks();
        if lacking > Bytes(0) && self.encoding.as_mut().is_some_and(Encoding::leave) {
            lacking = lacks();
        }
        self.leave_for(lacking, model);
    }

    /// Frees some memory where a GPU was full: a part of what the experts of `model` were lent, or else the image
    /// encoder or the least recently used conversation leaves; gives whether any was freed.
    fn make_way(&mut self, model: &Model) -> bool {
        match model.places().make_way() {
            Ok(true) => return true,
            Ok(false) => {}
            Err(err) => {
                tracing::warn!("cannot take back the memory that experts were lent: {err}");
                return false;
            }
        }
        if self.encoding.as_mut().is_some_and(Encoding::leave) {
            return true;
        }
        let count = self.gpu.len().min(1);
        self.leave(model, count);
        count > 0
    }

    /// Lets as many of the least recently used conversations leave the GPU, saved to host memory, as hold the
    /// memory that it `lacks`.
    fn leave_for(&mut self, lacks: Bytes, model: &Model) {
        let held: Vec<Bytes> = self.gpu.iter().map(|resting| resting.held).collect();
        self.leave(model, leaving(&held, lacks));
    }

    /// Lets the `count` least recently used conversations leave the GPU, saved to host memory.
    fn leave(&mut self, model: &Model, count: usize) {
        let leaving: Vec<_> = self.gpu.drain(..count).collect();
        for resting in leaving {
            let Resting {
                mut conversation,
                held,
                ..
            } = resting;
            let (tokens, mib) = (conversation.read.len(), held.0 >> 20);
            tracing::info!("a conversation of {tokens} tokens leaves the GPU, {mib} MiB");
            self.shelve(model, &mut conversation);
        }
    }

    /// Saves a copy of `conversation` of `model` to host memory as the most recently used, where
    /// it fits; others leave to make room.
    fn shelve(&mut self, model: &Model, conversation: &mut Conversation<'d, 'a>) {
        if self.most == Some(Bytes(0)) || conversation.read.is_empty() {
            return;
        }
        let started = Instant::now();
        let saved = match conversation.save(model) {
            Ok(saved) => saved,
            Err(err) => {
                tracing::warn!("cannot save a conversation to host memory: {err}");
                return;
            }
        };
        let bytes = saved.bytes();
        let (mib, ms) = (bytes.0 >> 20, started.elapsed().as_millis());
        tracing::debug!("a conversation is saved to host memory in {ms} ms, {mib} MiB");
        self.host.push((saved, bytes));
        self.make_room();
    }

    /// The host memory the saved conversations and all copies take.
    fn taken(&self) -> Bytes {
        let copies = (self.gpu.iter()).map(|resting| resting.conversation.sequence.copied().0);
        let saved = self.host.iter().map(|(_, bytes)| bytes.0);
        Bytes(self.answering.0 + copies.chain(saved).sum::<usize>())
    }

    /// The host memory that the saved ones and all copies may take as things stand.
    fn room(&self) -> Bytes {
        saved_room(self.taken(), host::spare(), self.most, self.files)
    }

    /// The memory the conversations hold: those on the GPU there, the saved ones and the copies in
    /// host memory.
    fn held(&self) -> Conversations {
        Conversations {
            on_gpu: ConversationCount(self.gpu.len()),
            gpu: Bytes(self.gpu.iter().map(|resting| resting.held.0).sum()),
            saved: ConversationCount(self.host.len()),
            host: self.taken(),
            room: self.room(),
        }
    }

    /// Drops copies until the others fit the room: those of conversations still on the GPU, then
    /// the least recently used saved ones. That of the conversation being answered stays.
    fn make_room(&mut self) {
        let room = self.room();
        if self.taken() > room {
            for resting in &mut self.gpu {
                resting.conversation.sequence.drop_copy();
            }
        }
        let lacks = Bytes(self.taken().0.saturating_sub(room.0));
        let held: Vec<Bytes> = self.host.iter().map(|(_, bytes)| *bytes).collect();
        // TODO: write the next conversation into this memory: 690 MiB take 62 ms there, and 388 in new small pages.
        self.host.drain(..leaving(&held, lacks));
    }
}

/// What the work between answers runs on: the model, and the conversations it answers in.
struct Desk<'m, 'g, 'd, 'a> {
    model: &'m mut Model<'g>,
    idle: Idle<'d, 'a>,
}

/// Answers the jobs of `queue` in turn until every handle on the engine has gone, in the
/// conversations `holding` says; `learned` learns each answer's picks, `log` gets a line for each
/// answer, `drafts` decode a new conversation with drafts, where something drafts for the model,
/// `teller` the board that counts what each answer came to, and `cards` are all GPUs that work on
/// the answers. While no job waits it does the work between answers, in the order of its list: it
/// learns the picks, tells the board what somebody looks at, copies the conversations on the GPU to
/// host memory, reads the rows of the n-grams `remembered`, and times the forms of the GPUs' tiles,
/// the ways of their launches in passes of the model, and the ways experts go that the last answer
/// left unused. What it timed of the GPUs' kernels goes to `store`, and `encoding` encodes the pictures of prompts.
#[expect(
    clippy::too_many_arguments,
    reason = "the jobs and the model, then what answers are read, learned, logged and drafted with"
)]
pub fn serve<'a>(
    queue: Queue<Job>,
    model: &mut Model,
    tokenizer: &Tokenizer,
    holding: Holding,
    mut learned: Option<Learned>,
    mut remembered: Option<Remembered>,
    log: Option<CallLog>,
    drafts: Option<&Drafting<'_, 'a>>,
    mut teller: Teller,
    cards: &[Gpu],
    store: Option<Store>,
    encoding: Option<Encoding<'a>>,
) {
    let mut tiles = Tiles::new(cards, store.clone());
    let mut choices = Choices::new(cards, tokenizer, model.context(), store);
    let mut unused = Unused::new();
    let idle = Idle {
        encoding,
        ..Idle::new(holding)
    };
    let mut desk = Desk { model, idle };
    let long_reads = TokenCount::of(PREFETCH_TOKENS);
    let mut following = Following::new(Instant::now(), long_reads);
    let mut readying = Readying::new(long_reads);
    let mut copying = Copying::new();
    loop {
        let works: &mut [&mut dyn Work<Desk>] = &mut [
            &mut Scores,
            &mut readying,
            &mut learned,
            &mut teller,
            &mut copying,
            &mut remembered,
            &mut tiles,
            &mut choices,
            &mut unused,
        ];
        let Some(mut job) = next(&queue, works, &mut desk) else {
            break;
        };
        let began = following.began(Instant::now());
        let Desk { model, idle } = &mut desk;
        let (at, prompt, length) = (
            SystemTime::now(),
            mem::take(&mut job.prompt.text),
            job.prompt.tokens.len(),
        );
        let mut conversation = (idle.take(&job.prompt, model, holding.slots, &job.form))
            .unwrap_or_else(|| Conversation {
                replaces: idle.opens_as(&job.prompt),
                ..Conversation::new(model, drafts.map(Drafting::fresh))
            });
        let answered = answer(
            job,
            model,
            &mut conversation,
            idle,
            tokenizer,
            holding.context,
            &mut teller,
        );
        if let Some(learned) = &mut learned {
            learned.answered();
        }
        if let Some(remembered) = &remembered {
            remembered.answered();
        }
        model.places().end_read();
        let read = TokenCount(answered.prompt.0.saturating_sub(answered.pace.kept.0));
        let sampled = answered
            .finish
            .map_or(TokenCount(0), |(_, sampled)| sampled);
        let ended = After::of(answered.finish.map(|(reason, _)| reason));
        let (after, gap) = began;
        let so_far = following.ended(began, read, sampled, ended, Instant::now());
        tracing::debug!(
            "after {after} the next request came in {gap:?}, read {} and answered {} tokens; after it so far {so_far}",
            read.0,
            sampled.0
        );
        let took = |span: &Span| (span.tokens, span.time());
        let pace = &answered.pace;
        readying.took(
            pace.prefill.as_ref().map(took),
            pace.decode.as_ref().map(took),
        );
        readying.ended(
            ended,
            following.after(ended),
            following.long_may_follow(ended),
        );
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

/// Whether a step that failed with `err` is taken again: once where a read `gave_up` waiting, and on a full GPU as
/// long as `make_way` frees memory.
fn goes_again(err: &GpuError, gave_up: &mut bool, make_way: impl FnOnce() -> bool) -> bool {
    match err {
        GpuError::GaveUp => !mem::replace(gave_up, true),
        err => err.is_full() && make_way(),
    }
}

/// Answers `job` after what `conversation` holds of its prompt, in `model`, and gives what
/// the answer came to; the `idle` conversations leave the GPU as the answer needs its memory, and `teller` tells a
/// board that somebody looks at of its picks.
fn answer<'d, 'a>(
    job: Job,
    model: &mut Model,
    conversation: &mut Conversation<'d, 'a>,
    idle: &mut Idle<'d, 'a>,
    tokenizer: &Tokenizer,
    context: TokenCount,
    teller: &mut Teller,
) -> Answered {
    let (read, marks) = conversation.resume(&job.prompt, model, &job.form);
    idle.show(conversation, &job.prompt, model);
    (model.places()).answers();
    let mut before = conversation.counts();
    let mut gave: Option<Instant> = None;
    let mut answered = generate::answer(
        job,
        read,
        tokenizer,
        context,
        |tokens, phase, needs, mut grammar| {
            model.places().logits_given(gave);
            let mut feed = |idle: &mut Idle<'d, 'a>,
                            conversation: &mut Conversation<'d, 'a>,
                            tokens: &[TokenId]| {
                let held = conversation.read.len();
                let reads = Position::after(held)..Position::after(held + tokens.len());
                idle.fit(model, &mut conversation.sequence, &reads);
                let grammar = grammar.as_deref_mut();
                conversation.feed_within(tokens, phase, needs, model, &marks, grammar)
            };
            let mut logits = feed(idle, conversation, tokens);
            let mut gave_up = false;
            while let Err(err) = &logits
                && goes_again(err, &mut gave_up, || idle.make_way(model))
            {
                tracing::warn!("{err}; the conversation is read again from its last mark");
                let again = conversation.undo(model);
                before = conversation.counts();
                logits = feed(idle, conversation, &again);
            }
            let logits = match logits {
                Ok(logits) => logits,
                Err(err) if err.is_full() => {
                    let held = TokenCount(conversation.sequence.next().0);
                    tracing::warn!("{err}: the conversation ends after {} tokens", held.0);
                    conversation.restart(model);
                    before = conversation.counts();
                    return Err(Full(held));
                }
                Err(err) => panic!("the GPU cannot run the pass: {err}"),
            };
            let now = Instant::now();
            if let Some(before) = gave {
                model
                    .places()
                    .wrote(TokenCount::of(tokens.len()), now - before);
            }
            gave = Some(now);
            teller.during(model.places(), now);
            Ok(logits)
        },
    );
    let drafts = match conversation.settle(model, before) {
        Ok(drafts) => drafts,
        Err(err) if err.is_full() => {
            tracing::warn!("{err}: the conversation is not kept");
            conversation.restart(model);
            DraftCounts::default()
        }
        Err(err) => panic!("the GPU cannot take the drafts back: {err}"),
    };
    answered.drafted = TokenCount(u32::try_from(drafts.drafted).unwrap_or(u32::MAX));
    answered.drafts_kept = TokenCount(u32::try_from(drafts.kept).unwrap_or(u32::MAX));
    answered.drafting = conversation.drafting();
    answered
}
