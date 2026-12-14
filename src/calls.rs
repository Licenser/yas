//! The call log: a line for each request the engine answers, to study how prompts reuse what the
//! model holds.

#[cfg(test)]
mod tests;

use crate::openai::FinishReason;
use crate::tokenizer::Tokenizer;
use crate::tokens::{TokenCount, TokenId};
use serde::{Serialize, Serializer};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, SystemTime};

/// A file the engine appends a line of JSON to for each request it answers.
pub struct CallLog {
    file: File,
    /// The line being written, its memory kept for the next.
    line: Vec<u8>,
}

/// A request the engine answered, as the log tells it.
pub struct Call<'a> {
    /// When the engine took the request.
    pub at: SystemTime,
    /// The prompt as the chat template wrote it.
    pub prompt: &'a str,
    /// How many of the prompt's tokens the model held before it.
    pub kept: TokenCount,
    /// The answer as the model holds it: every token it sampled but the last.
    pub answer: &'a [TokenId],
    /// Why the answer ended; none for an answer cut short.
    pub finish: Option<FinishReason>,
    /// How long the prompt's call took.
    pub prefill: Option<Duration>,
    /// How long the calls after it took.
    pub decode: Option<Duration>,
}

/// A call as its line holds it.
#[derive(Serialize)]
struct Line<'a> {
    /// Milliseconds since the Unix epoch.
    at: u128,
    prompt: &'a str,
    kept: TokenCount,
    answer: String,
    #[serde(serialize_with = "ids")]
    answer_ids: &'a [TokenId],
    finish: Option<FinishReason>,
    prefill_ms: Option<f64>,
    decode_ms: Option<f64>,
}

impl CallLog {
    /// Opens `path` to append to, creating it readable by its owner alone, as it holds every
    /// conversation.
    ///
    /// # Errors
    ///
    /// When the file cannot be opened for appending.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = (OpenOptions::new().create(true).append(true))
            .mode(0o600)
            .open(path)?;
        Ok(Self {
            file,
            line: Vec::new(),
        })
    }

    /// Appends `call` as one line, its answer's text decoded by `tokenizer`.
    ///
    /// # Errors
    ///
    /// When the line cannot be written.
    pub fn record(&mut self, call: &Call, tokenizer: &Tokenizer) -> io::Result<()> {
        let at = call.at.duration_since(SystemTime::UNIX_EPOCH);
        let line = Line {
            at: at.unwrap_or_default().as_millis(),
            prompt: call.prompt,
            kept: call.kept,
            answer: text(call.answer, tokenizer),
            answer_ids: call.answer,
            finish: call.finish,
            prefill_ms: call.prefill.map(millis),
            decode_ms: call.decode.map(millis),
        };
        self.line.clear();
        serde_json::to_writer(&mut self.line, &line)?;
        self.line.push(b'\n');
        self.file.write_all(&self.line)
    }
}

/// The text of `tokens`; an id outside the vocabulary shows as U+FFFD.
fn text(tokens: &[TokenId], tokenizer: &Tokenizer) -> String {
    let mut decoder = tokenizer.decoder();
    let pieces = (tokens.iter())
        .map(|&token| (decoder.push(token)).unwrap_or_else(|_| char::REPLACEMENT_CHARACTER.into()));
    let mut text: String = pieces.collect();
    text.push_str(&decoder.finish());
    text
}

/// `time` in milliseconds, to the microsecond.
#[expect(
    clippy::cast_precision_loss,
    reason = "durations in microseconds are far below 2^52"
)]
fn millis(time: Duration) -> f64 {
    time.as_micros() as f64 / 1000.0
}

/// Writes `tokens` as their ids.
fn ids<S: Serializer>(tokens: &&[TokenId], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(tokens.iter().map(|token| token.0))
}
