//! What the engine counts and measures of its answers, for the stats page.

#[cfg(test)]
mod tests;

use crate::generate::{Answered, Span};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::openai::FinishReason;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How many of the latest answers the board keeps one by one.
const RECENT: usize = 120;

/// A number of answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AnswerCount(pub u64);

/// A number of tokens over many answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct TokenTotal(pub u64);

/// A speed in tokens a second.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct TokensPerSecond(pub f64);

/// The time a token takes, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct MsPerToken(pub f64);

/// A length of time in whole seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Seconds(pub u64);

/// A time on the wall clock, in milliseconds since 1970: the form a browser's clock takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct UnixMillis(pub u64);

impl UnixMillis {
    /// The wall clock's time now.
    fn now() -> Self {
        let since = SystemTime::now().duration_since(UNIX_EPOCH);
        let millis = since.unwrap_or_default().as_millis();
        Self(u64::try_from(millis).unwrap_or(u64::MAX))
    }
}

/// Tokens the model fed over a stretch of time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stretch {
    pub tokens: TokenCount,
    pub time: Duration,
}

/// What the board takes of an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measured {
    /// The prompt's tokens.
    pub prompt: TokenCount,
    /// How many of them the model held before the answer.
    pub kept: TokenCount,
    /// The read of the others.
    pub read: Option<Stretch>,
    /// The tokens the model went on from after the prompt.
    pub decode: Option<Stretch>,
    /// Why the answer ended and the tokens it sampled; none for an answer cut short.
    pub finish: Option<(FinishReason, TokenCount)>,
}

impl From<&Answered> for Measured {
    fn from(answered: &Answered) -> Self {
        let stretch = |span: &Span| Stretch {
            tokens: span.tokens,
            time: span.time(),
        };
        Self {
            prompt: answered.prompt,
            kept: answered.pace.kept,
            read: answered.pace.prefill.as_ref().map(stretch),
            decode: answered.pace.decode.as_ref().map(stretch),
            finish: answered.finish,
        }
    }
}

/// How fast prompts were read and answers decoded; a stretch without tokens or time has none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Speeds {
    #[serde(rename = "prompt_tokens_per_second")]
    prompt: Option<TokensPerSecond>,
    #[serde(rename = "decode_ms_per_token")]
    pace: Option<MsPerToken>,
    #[serde(rename = "decode_tokens_per_second")]
    decode: Option<TokensPerSecond>,
}

impl Speeds {
    /// The speeds of `read` tokens read in `reading` and `decoded` tokens decoded in `decoding`.
    fn of(read: u64, reading: Duration, decoded: u64, decoding: Duration) -> Self {
        let token = seconds_per_token(decoded, decoding);
        Self {
            prompt: seconds_per_token(read, reading).map(|token| TokensPerSecond(token.recip())),
            pace: token.map(|token| MsPerToken(token * 1e3)),
            decode: token.map(|token| TokensPerSecond(token.recip())),
        }
    }
}

/// The seconds a token took when `tokens` took `time`; none without tokens or time.
#[expect(
    clippy::cast_precision_loss,
    reason = "token totals stay far below 2^53"
)]
fn seconds_per_token(tokens: u64, time: Duration) -> Option<f64> {
    (tokens > 0 && !time.is_zero()).then(|| time.as_secs_f64() / tokens as f64)
}

/// One of the latest answers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sample {
    /// When the answer ended.
    #[serde(rename = "ended_unix_ms")]
    ended: UnixMillis,
    prompt: TokenCount,
    kept: TokenCount,
    read: TokenCount,
    /// The tokens the answer sampled, or of one cut short those the model went on from.
    answer: TokenCount,
    decoded: TokenCount,
    #[serde(flatten)]
    speeds: Speeds,
    /// Why the answer ended; none for one cut short.
    finish: Option<FinishReason>,
}

/// The jobs the engine's queue met, and what became of those it took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Answers {
    /// The jobs the queue took.
    asked: AnswerCount,
    /// The answers that came to their finish.
    finished: AnswerCount,
    /// The answers cut short.
    cut: AnswerCount,
    /// The jobs the full queue turned away.
    turned_away: AnswerCount,
    /// The jobs taken whose answers have yet to end.
    in_flight: AnswerCount,
}

/// The tokens of all answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Tokens {
    prompt: TokenTotal,
    /// The prompts' tokens the model held before their answers.
    kept: TokenTotal,
    /// The prompts' tokens the model read.
    read: TokenTotal,
    /// The tokens the answers sampled.
    answer: TokenTotal,
    /// The tokens the model went on from.
    decoded: TokenTotal,
}

/// A GPU's memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GpuMemory {
    /// The number CUDA gives the GPU.
    pub ordinal: usize,
    pub name: String,
    #[serde(rename = "used_bytes")]
    pub used: Bytes,
    #[serde(rename = "total_bytes")]
    pub total: Bytes,
}

impl GpuMemory {
    /// The memory of `gpu` as it stands.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn of(gpu: &Gpu) -> Result<Self, GpuError> {
        let memory = gpu.memory()?;
        Ok(Self {
            ordinal: gpu.ordinal(),
            name: gpu.name()?,
            used: Bytes(memory.total.0.saturating_sub(memory.free.0)),
            total: memory.total,
        })
    }
}

/// The host's memory: what the process holds of all there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct HostMemory {
    #[serde(rename = "resident_bytes")]
    resident: Bytes,
    #[serde(rename = "total_bytes")]
    total: Bytes,
}

/// The host's memory, where the system tells it.
fn host() -> Option<HostMemory> {
    let resident = field(&fs::read_to_string("/proc/self/status").ok()?, "VmRSS")?;
    let total = field(&fs::read_to_string("/proc/meminfo").ok()?, "MemTotal")?;
    Some(HostMemory { resident, total })
}

/// The amount in the line `name` of `text`, which `/proc` writes as `name:` and a count of kB.
fn field(text: &str, name: &str) -> Option<Bytes> {
    let mut lines = text.lines();
    let amount = lines.find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?;
    let kib: usize = amount.trim().strip_suffix("kB")?.trim_end().parse().ok()?;
    kib.checked_mul(1 << 10).map(Bytes)
}

/// What the board holds at one moment, as the page reads it.
#[derive(Debug, PartialEq, Serialize)]
pub struct Stats {
    /// How long ago the board started.
    #[serde(rename = "uptime_seconds")]
    uptime: Seconds,
    answers: Answers,
    tokens: Tokens,
    /// The speeds over all answers.
    #[serde(flatten)]
    speeds: Speeds,
    /// The latest answers, oldest first.
    recent: Vec<Sample>,
    gpus: Vec<GpuMemory>,
    host: Option<HostMemory>,
}

/// What a board counts.
#[derive(Default)]
struct State {
    answers: Answers,
    tokens: Tokens,
    /// How long the read tokens took.
    reading: Duration,
    /// How long the decoded tokens took.
    decoding: Duration,
    /// The latest answers, oldest first.
    recent: VecDeque<Sample>,
    gpus: Vec<GpuMemory>,
}

/// What the engine has counted and measured since it started, shared with the API.
pub struct Board {
    started: Instant,
    state: Mutex<State>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// A board that starts now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            state: Mutex::default(),
        }
    }

    /// The board's state, also after a thread panicked while it held it.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts a job the queue took.
    pub fn asked(&self) {
        self.state().answers.asked.0 += 1;
    }

    /// Counts a job the full queue turned away.
    pub fn turned_away(&self) {
        self.state().answers.turned_away.0 += 1;
    }

    /// Counts `answer`, which ends now, and keeps it among the latest.
    pub fn record(&self, answer: Measured) {
        let read = answer.read.unwrap_or_default();
        let decode = answer.decode.unwrap_or_default();
        let count = |tokens: TokenCount| u64::from(tokens.0);
        let own = answer.finish.map_or(decode.tokens, |(_, sampled)| sampled);
        let (reads, decodes) = (count(read.tokens), count(decode.tokens));
        let sample = Sample {
            ended: UnixMillis::now(),
            prompt: answer.prompt,
            kept: answer.kept,
            read: read.tokens,
            answer: own,
            decoded: decode.tokens,
            speeds: Speeds::of(reads, read.time, decodes, decode.time),
            finish: answer.finish.map(|(reason, _)| reason),
        };
        let mut state = self.state();
        match answer.finish {
            Some(_) => state.answers.finished.0 += 1,
            None => state.answers.cut.0 += 1,
        }
        state.tokens.prompt.0 += count(answer.prompt);
        state.tokens.kept.0 += count(answer.kept);
        state.tokens.read.0 += reads;
        state.tokens.answer.0 += count(own);
        state.tokens.decoded.0 += decodes;
        state.reading += read.time;
        state.decoding += decode.time;
        if state.recent.len() == RECENT {
            state.recent.pop_front();
        }
        state.recent.push_back(sample);
    }

    /// Tells the board the GPUs' memory as it stands.
    pub fn gpus(&self, memory: Vec<GpuMemory>) {
        self.state().gpus = memory;
    }

    /// What the board holds now.
    #[must_use]
    pub fn stats(&self) -> Stats {
        // Read before the state is held, which the engine waits for at an answer's end.
        let host = host();
        let state = self.state();
        let (answers, tokens) = (state.answers, state.tokens);
        let ended = answers.finished.0 + answers.cut.0;
        Stats {
            uptime: Seconds(self.started.elapsed().as_secs()),
            answers: Answers {
                in_flight: AnswerCount(answers.asked.0.saturating_sub(ended)),
                ..answers
            },
            tokens,
            speeds: Speeds::of(
                tokens.read.0,
                state.reading,
                tokens.decoded.0,
                state.decoding,
            ),
            recent: state.recent.iter().cloned().collect(),
            gpus: state.gpus.clone(),
            host,
        }
    }
}
