//! Answers a job on the engine thread: feeds its prompt to the model, then samples and decodes
//! tokens, and tells text from tool calls, until the answer ends.

#[cfg(test)]
mod tests;

use crate::engine::{Event, Job, Reply};
use crate::logprobs::Scores;
use crate::openai::{FinishReason, ReasoningBudget, Stop, Timings};
use crate::payoff::Phase;
use crate::probes;
use crate::prompt::form::{Form, Start};
use crate::sampler::{Sampler, Settings};
use crate::stats::Stretch;
use crate::stop::{Passed, StopFilter};
use crate::tokenizer::{Decoder, Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use crate::tools::{CallReader, Part};
use std::fmt;
use std::mem;
use std::time::{Duration, Instant};

/// What an answer came to.
#[derive(Debug)]
pub struct Answered {
    /// The prompt's tokens.
    pub prompt: TokenCount,
    pub pace: Pace,
    /// Why the answer ended and the tokens it sampled; none for an answer cut short.
    pub finish: Option<(FinishReason, TokenCount)>,
    /// The drafts the model read ahead of the sampler, and those of them the sampler picked.
    pub drafted: TokenCount,
    pub drafts_kept: TokenCount,
}

/// Answers `job` with the model behind `next`, which has read the prompt's first `read` tokens,
/// reads what follows, told its phase, and gives the logits after it; `context` bounds prompt and
/// answer together. Gives what the answer came to.
pub fn answer(
    job: Job,
    read: TokenCount,
    tokenizer: &Tokenizer,
    context: TokenCount,
    mut next: impl FnMut(&[TokenId], Phase) -> Vec<f32>,
) -> Answered {
    let Job {
        mut request,
        mut prompt,
        form,
        reply,
        ..
    } = job;
    let prompted = TokenCount(u32::try_from(prompt.len()).unwrap_or(u32::MAX));
    probes::answer_start(prompted);
    let room = TokenCount(context.0.saturating_sub(prompted.0));
    let stop = sequences(request.stop.take());
    let syntax = form.calls().filter(|_| !request.tools().is_empty());
    let generation = Generation {
        tokenizer,
        form: &form,
        reply: &reply,
        sampler: Sampler::new(Settings::from(&request), &prompt),
        decoder: tokenizer.decoder(),
        stage: match form.start(&prompt) {
            Start::Reasoning => Stage::Reasoning(TokenCount(0)),
            Start::Either => Stage::Begun,
            Start::Text => Stage::Text,
        },
        budget: (request.reasoning_budget_tokens).and_then(ReasoningBudget::get),
        calls: syntax.map(|syntax| CallReader::new(syntax, request.tools())),
        called: false,
        filter: StopFilter::new(stop),
        scores: (request.scored()).map(|top| Scores::new(tokenizer, top)),
        limit: request
            .max_completion_tokens
            .map_or(room, |max| max.min(room)),
        completion: TokenCount(0),
    };
    let unread = prompt.split_off(read.0 as usize);
    let mut pace = Pace {
        kept: read,
        ..Pace::default()
    };
    let ended = generation.run(unread, |tokens, phase| {
        pace.time(tokens, &mut |tokens: &[TokenId]| next(tokens, phase))
    });
    if pace.prefill.is_some() {
        tracing::info!("{pace}");
    }
    let finish = match ended {
        Ok((reason, completion)) => {
            // A client that has gone needs no finish.
            let _ = reply.send(Event::Finish {
                reason,
                prompt: prompted,
                kept: read,
                completion,
                timings: pace.timings(),
            });
            Some((reason, completion))
        }
        Err(Cut::Gone) => None,
        Err(Cut::Unknown(err)) => {
            tracing::error!("cannot decode the model's answer: {err}");
            None
        }
    };
    probes::answer_done();
    Answered {
        prompt: prompted,
        pace,
        finish,
        drafted: TokenCount(0),
        drafts_kept: TokenCount(0),
    }
}

/// How fast the model read an answer's prompt, and then decoded its tokens.
#[derive(Debug, Default)]
pub struct Pace {
    /// How many of the prompt's tokens the model held before it.
    pub kept: TokenCount,
    /// The prompt's call.
    pub prefill: Option<Span>,
    /// The calls after it, from the prompt's end.
    pub decode: Option<Span>,
}

impl Pace {
    /// Gives `next`'s logits for `tokens`, timing the call.
    fn time(
        &mut self,
        tokens: &[TokenId],
        next: &mut impl FnMut(&[TokenId]) -> Vec<f32>,
    ) -> Vec<f32> {
        let begun = Instant::now();
        let logits = next(tokens);
        let fed = TokenCount(u32::try_from(tokens.len()).unwrap_or(u32::MAX));
        self.record(fed, begun, Instant::now());
        logits
    }

    /// Counts a call that fed `tokens` from `begun` to `ended`.
    fn record(&mut self, tokens: TokenCount, begun: Instant, ended: Instant) {
        if let Some(prefill) = &self.prefill {
            let decode = self.decode.get_or_insert(Span {
                tokens: TokenCount(0),
                from: prefill.to,
                to: prefill.to,
            });
            decode.tokens.0 += tokens.0;
            decode.to = ended;
        } else {
            self.prefill = Some(Span {
                tokens,
                from: begun,
                to: ended,
            });
        }
    }

    /// The pace as a completion tells it.
    fn timings(&self) -> Timings {
        let stretch = |span: &Option<Span>| {
            (span.as_ref()).map_or_else(Stretch::default, |span| Stretch {
                tokens: span.tokens,
                time: span.time(),
            })
        };
        Timings::new(stretch(&self.prefill), stretch(&self.decode))
    }
}

impl fmt::Display for Pace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut between = "";
        if self.kept.0 > 0 {
            write!(f, "kept: {} tokens", self.kept.0)?;
            between = "; ";
        }
        // Only a prefill that read tokens has a speed.
        if let Some(prefill) = self.prefill.as_ref().filter(|span| span.tokens.0 > 0) {
            write!(f, "{between}prefill: {prefill}")?;
            between = "; ";
        }
        if let Some(decode) = &self.decode {
            write!(f, "{between}decode: {decode}")?;
        }
        Ok(())
    }
}

/// Tokens the model fed over a stretch of time.
#[derive(Debug)]
pub struct Span {
    pub tokens: TokenCount,
    from: Instant,
    to: Instant,
}

impl Span {
    /// How long the stretch took.
    #[must_use]
    pub fn time(&self) -> Duration {
        self.to - self.from
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rate = f64::from(self.tokens.0) / self.time().as_secs_f64();
        write!(f, "{} tokens at {rate:.1} tok/s", self.tokens.0)
    }
}

/// Why an answer ended before its finish.
enum Cut {
    /// The client has gone.
    Gone,
    /// The model gave a token the tokenizer does not know.
    Unknown(TokenizerError),
}

/// How far an answer has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// It has no token yet, and its first says whether it begins with reasoning.
    Begun,
    /// In its reasoning, which has this many tokens.
    Reasoning(TokenCount),
    /// In its text.
    Text,
}

/// One answer as it is generated.
struct Generation<'a> {
    tokenizer: &'a Tokenizer,
    form: &'a Form,
    reply: &'a Reply,
    sampler: Sampler,
    decoder: Decoder<'a>,
    stage: Stage,
    /// The most tokens the reasoning may take before the one that ends it.
    budget: Option<TokenCount>,
    /// Finds the calls in the answer's text, when the request offers tools.
    calls: Option<CallReader<'a>>,
    /// Whether the answer has called a tool.
    called: bool,
    filter: StopFilter,
    /// The log probabilities of the answer's tokens, when the request asks for them.
    scores: Option<Scores<'a>>,
    /// The most tokens the answer may take.
    limit: TokenCount,
    /// The tokens sampled so far.
    completion: TokenCount,
}

impl Generation<'_> {
    /// Feeds `unread`, the prompt's rest, and then each sampled token to `next`, and gives why the
    /// answer ended and its length.
    fn run(
        mut self,
        unread: Vec<TokenId>,
        mut next: impl FnMut(&[TokenId], Phase) -> Vec<f32>,
    ) -> Result<(FinishReason, TokenCount), Cut> {
        let mut fed = unread;
        loop {
            if self.completion == self.limit {
                return self.end(FinishReason::Length);
            }
            let phase = match self.stage {
                Stage::Reasoning(_) => Phase::Thinking,
                Stage::Begun | Stage::Text => Phase::Answer,
            };
            let mut logits = next(&fed, phase);
            // The sampler weighs the logits in place; the scores are of the model's own.
            let scoring = self.scores.is_some() && phase == Phase::Answer;
            let own = scoring.then(|| logits.clone());
            probes::sample_start();
            let token = match self.overdue() {
                Some(end) => {
                    self.sampler.take(end);
                    end
                }
                None => self.sampler.sample(&mut logits),
            };
            probes::sample_done(token);
            self.completion.0 += 1;
            if self.form.ends(token) {
                return self.end(FinishReason::Stop);
            }
            if !self.marks(token)? {
                let piece = self.decoder.push(token).map_err(Cut::Unknown)?;
                if let Stage::Reasoning(tokens) = &mut self.stage {
                    tokens.0 += 1;
                    send(self.reply, piece, Event::Reasoning)?;
                } else {
                    if let (Some(scores), Some(own)) = (&mut self.scores, own) {
                        scores.token(token, &own, piece.len());
                    }
                    let parts = self.parts(piece);
                    if self.pass(parts)? {
                        return Ok((self.reason(FinishReason::Stop), self.completion));
                    }
                }
            }
            fed.clear();
            fed.push(token);
        }
    }

    /// Whether `token` marks where the answer's reasoning begins or ends, the stage moving on.
    fn marks(&mut self, token: TokenId) -> Result<bool, Cut> {
        let marks = self.form.reasoning();
        match self.stage {
            Stage::Begun if marks.is_some_and(|marks| marks.open == token) => {
                self.stage = Stage::Reasoning(TokenCount(0));
            }
            Stage::Reasoning(_) if marks.is_some_and(|marks| marks.close == token) => {
                self.stage = Stage::Text;
                let rest = mem::replace(&mut self.decoder, self.tokenizer.decoder()).finish();
                send(self.reply, rest, Event::Reasoning)?;
            }
            Stage::Begun => {
                self.stage = Stage::Text;
                return Ok(false);
            }
            Stage::Reasoning(_) | Stage::Text => return Ok(false),
        }
        Ok(true)
    }

    /// The token that ends the reasoning, when the reasoning has taken its budget without it.
    fn overdue(&self) -> Option<TokenId> {
        match self.stage {
            Stage::Reasoning(tokens) if self.budget == Some(tokens) => {
                Some(self.form.reasoning()?.close)
            }
            _ => None,
        }
    }

    /// The parts of the answer that `piece` settles.
    fn parts(&mut self, piece: String) -> Vec<Part> {
        match &mut self.calls {
            Some(reader) => reader.push(&piece),
            None => vec![Part::Text(piece)],
        }
    }

    /// Sends `parts`, and says whether a stop sequence in their text ends the answer.
    fn pass(&mut self, parts: Vec<Part>) -> Result<bool, Cut> {
        for part in parts {
            match part {
                Part::Text(text) => {
                    if let Some(scores) = &mut self.scores {
                        scores.read(text.len());
                    }
                    match self.filter.push(&text) {
                        Passed::Text(text) => say(self.reply, &mut self.scores, text)?,
                        Passed::Stopped(text) => {
                            say(self.reply, &mut self.scores, text)?;
                            return Ok(true);
                        }
                    }
                }
                Part::Markup(bytes) => {
                    if let Some(scores) = &mut self.scores {
                        scores.skip(bytes);
                    }
                }
                Part::Call(call) => {
                    self.called = true;
                    // A client that has gone is found below.
                    let _ = self.reply.send(Event::Call(call));
                }
            }
        }
        // A call is held back until it is whole, which may take many tokens without a send.
        if self.reply.gone() {
            return Err(Cut::Gone);
        }
        Ok(false)
    }

    /// Why an answer that ends for `reason` ends to its client, who runs the calls it made.
    fn reason(&self, reason: FinishReason) -> FinishReason {
        match reason {
            FinishReason::Stop if self.called => FinishReason::ToolCalls,
            reason => reason,
        }
    }

    /// Lets through what is held back when the answer ends for `reason`.
    fn end(mut self, reason: FinishReason) -> Result<(FinishReason, TokenCount), Cut> {
        let rest = mem::replace(&mut self.decoder, self.tokenizer.decoder()).finish();
        if let Stage::Reasoning(_) = self.stage {
            send(self.reply, rest, Event::Reasoning)?;
            return Ok((reason, self.completion));
        }
        if let Some(scores) = &mut self.scores {
            scores.wrote(rest.len());
        }
        let mut parts = self.parts(rest);
        parts.extend(self.calls.take().into_iter().flat_map(CallReader::finish));
        let stopped = self.pass(parts)?;
        let ended = (self.reason(reason), self.completion);
        if !stopped {
            let (Passed::Text(rest) | Passed::Stopped(rest)) = self.filter.finish();
            say(self.reply, &mut self.scores, rest)?;
        }
        Ok(ended)
    }
}

/// Sends `text` of the answer, with the log probabilities `scores` tells for it.
fn say(reply: &Reply, scores: &mut Option<Scores<'_>>, text: String) -> Result<(), Cut> {
    match scores {
        Some(scores) => {
            let tokens = scores.tell(text.len());
            send(reply, text, |text| Event::Scored(text, tokens))
        }
        None => send(reply, text, Event::Text),
    }
}

/// Sends `text` as the event `kind` makes of it, unless it is empty.
fn send(reply: &Reply, text: String, kind: impl FnOnce(String) -> Event) -> Result<(), Cut> {
    if text.is_empty() || reply.send(kind(text)) {
        Ok(())
    } else {
        Err(Cut::Gone)
    }
}

/// The request's stop sequences.
fn sequences(stop: Option<Stop>) -> Vec<String> {
    match stop {
        None => Vec::new(),
        Some(Stop::One(sequence)) => vec![sequence],
        Some(Stop::Many(sequences)) => sequences,
    }
}
