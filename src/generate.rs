//! Answers a job on the engine thread: feeds its prompt to the model, then samples, decodes and
//! filters tokens until the answer ends.

#[cfg(test)]
mod tests;

use crate::engine::{Event, Job, Reply};
use crate::openai::{FinishReason, Stop};
use crate::probes;
use crate::sampler::Sampler;
use crate::stop::{Passed, StopFilter};
use crate::tokenizer::{Decoder, Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};

/// Answers `job` with the model behind `next`, which reads the tokens that follow those it has
/// read and gives the logits of the token after them; `context` bounds prompt and answer together.
pub fn answer(
    job: Job,
    tokenizer: &Tokenizer,
    context: TokenCount,
    next: impl FnMut(&[TokenId]) -> Vec<f32>,
) {
    let Job {
        request,
        prompt,
        reply,
    } = job;
    let prompted = TokenCount(u32::try_from(prompt.len()).unwrap_or(u32::MAX));
    probes::answer_start(prompted);
    let room = TokenCount(context.0.saturating_sub(prompted.0));
    let generation = Generation {
        tokenizer,
        reply: &reply,
        sampler: Sampler::new(
            request.temperature.unwrap_or_default(),
            request.top_p.unwrap_or_default(),
            request.seed,
        ),
        decoder: tokenizer.decoder(),
        filter: StopFilter::new(sequences(request.stop)),
        limit: request
            .max_completion_tokens
            .map_or(room, |max| max.min(room)),
        completion: TokenCount(0),
    };
    match generation.run(prompt, next) {
        Ok((reason, completion)) => {
            // A client that has gone needs no finish.
            let _ = reply.send(Event::Finish {
                reason,
                prompt: prompted,
                completion,
            });
        }
        Err(Cut::Gone) => {}
        Err(Cut::Unknown(err)) => tracing::error!("cannot decode the model's answer: {err}"),
    }
    probes::answer_done();
}

/// Why an answer ended before its finish.
enum Cut {
    /// The client has gone.
    Gone,
    /// The model gave a token the tokenizer does not know.
    Unknown(TokenizerError),
}

/// One answer as it is generated.
struct Generation<'a> {
    tokenizer: &'a Tokenizer,
    reply: &'a Reply,
    sampler: Sampler,
    decoder: Decoder<'a>,
    filter: StopFilter,
    /// The most tokens the answer may take.
    limit: TokenCount,
    /// The tokens sampled so far.
    completion: TokenCount,
}

impl Generation<'_> {
    /// Feeds `prompt` and then each sampled token to `next`, and gives why the answer ended and
    /// its length.
    fn run(
        mut self,
        prompt: Vec<TokenId>,
        mut next: impl FnMut(&[TokenId]) -> Vec<f32>,
    ) -> Result<(FinishReason, TokenCount), Cut> {
        let mut fed = prompt;
        loop {
            if self.completion == self.limit {
                return self.end(FinishReason::Length);
            }
            let logits = next(&fed);
            probes::sample_start();
            let token = self.sampler.sample(&logits);
            probes::sample_done(token);
            self.completion.0 += 1;
            if token == self.tokenizer.eos() {
                return self.end(FinishReason::Stop);
            }
            let piece = self.decoder.push(token).map_err(Cut::Unknown)?;
            match self.filter.push(&piece) {
                Passed::Text(text) => send(self.reply, text)?,
                Passed::Stopped(text) => {
                    send(self.reply, text)?;
                    return Ok((FinishReason::Stop, self.completion));
                }
            }
            fed.clear();
            fed.push(token);
        }
    }

    /// Lets through what the decoder and the filter hold back when the answer ends for `reason`.
    fn end(self, reason: FinishReason) -> Result<(FinishReason, TokenCount), Cut> {
        let Self {
            reply,
            decoder,
            mut filter,
            completion,
            ..
        } = self;
        let text = match filter.push(&decoder.finish()) {
            Passed::Text(text) => match filter.finish() {
                Passed::Text(rest) | Passed::Stopped(rest) => text + &rest,
            },
            Passed::Stopped(text) => text,
        };
        send(reply, text)?;
        Ok((reason, completion))
    }
}

/// Sends `text` unless it is empty.
fn send(reply: &Reply, text: String) -> Result<(), Cut> {
    if text.is_empty() || reply.send(Event::Text(text)) {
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
