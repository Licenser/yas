//! The log probabilities of an answer's tokens, told with the text each of them wrote.

#[cfg(test)]
mod tests;

use crate::openai::{Logprob, TokenLogprob, TopLogprobs};
use crate::sampler::{greedy, heavier, likeliest};
use crate::tokenizer::Tokenizer;
use crate::tokens::TokenId;
use std::collections::VecDeque;
use std::mem;

/// The lowest log probability told, which OpenAI's API gives for a token that is all but
/// impossible.
const LEAST: f32 = -9999.0;

/// Text the model wrote, and the tokens it is the first text of.
struct Stretch {
    bytes: usize,
    tokens: Vec<TokenLogprob>,
}

/// Scores an answer's tokens, and follows their text through what holds it back or leaves it out,
/// so that each token is told with the first of its text that reaches the client.
pub struct Scores<'a> {
    tokenizer: &'a Tokenizer,
    /// How many of the likeliest tokens are told in each token's place.
    top: TopLogprobs,
    candidates: Vec<(f32, u32)>,
    /// Tokens that have only begun a character.
    begun: Vec<TokenLogprob>,
    /// Text not yet told apart from calls, in the order the model wrote it.
    written: VecDeque<Stretch>,
    /// Text of the answer that is not sent yet, as a stop sequence may start in it.
    read: VecDeque<Stretch>,
}

impl<'a> Scores<'a> {
    /// Scores for an answer, with the `top` likeliest tokens in each place.
    #[must_use]
    pub fn new(tokenizer: &'a Tokenizer, top: TopLogprobs) -> Self {
        Self {
            tokenizer,
            top,
            candidates: Vec::new(),
            begun: Vec::new(),
            written: VecDeque::new(),
            read: VecDeque::new(),
        }
    }

    /// Scores `token`, picked where the model gave `logits`, whose decoding wrote `bytes` bytes.
    pub fn token(&mut self, token: TokenId, logits: &[f32], bytes: usize) {
        // A control token is no part of the text.
        if !self.tokenizer.is_control(token) {
            let scored = self.score(token, logits);
            self.begun.push(scored);
        }
        self.wrote(bytes);
    }

    /// Takes in that the tokens scored so far have written `bytes` more bytes.
    pub fn wrote(&mut self, bytes: usize) {
        if bytes > 0 {
            let tokens = mem::take(&mut self.begun);
            self.written.push_back(Stretch { bytes, tokens });
        }
    }

    /// Takes in that the next `bytes` bytes written are text of the answer.
    pub fn read(&mut self, bytes: usize) {
        let text = take(&mut self.written, bytes);
        self.read.extend(text);
    }

    /// Takes in that the next `bytes` bytes written are left out of the answer's text. A token
    /// that wrote on after them belongs to what follows.
    pub fn skip(&mut self, mut bytes: usize) {
        while let Some(first) = self.written.front_mut() {
            if first.bytes > bytes {
                first.bytes -= bytes;
                return;
            }
            bytes -= first.bytes;
            self.written.pop_front();
        }
    }

    /// The tokens to tell with the next `bytes` bytes of the answer's text.
    #[must_use]
    pub fn tell(&mut self, bytes: usize) -> Vec<TokenLogprob> {
        let text = take(&mut self.read, bytes).into_iter();
        text.flat_map(|stretch| stretch.tokens).collect()
    }

    /// The log probabilities of `token` and of the likeliest tokens where the model gave `logits`.
    fn score(&mut self, token: TokenId, logits: &[f32]) -> TokenLogprob {
        let max = logits[greedy(logits).0 as usize];
        let weights = logits.iter().map(|&logit| (logit - max).exp().max(0.0));
        let total: f64 = weights.map(f64::from).sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the logarithm of a vocabulary's size at most"
        )]
        let total = total.ln() as f32;
        let logprob = |logit: f32| (logit - max - total).max(LEAST);
        let top = self.top.get() as usize;
        self.candidates.clear();
        if top > 0 {
            likeliest(logits, f32::NEG_INFINITY, top, &mut self.candidates);
            self.candidates.sort_unstable_by(|a, b| heavier(*a, *b));
        }
        let likeliest = self.candidates.iter();
        TokenLogprob {
            token: named(self.tokenizer, token, logprob(logits[token.0 as usize])),
            top_logprobs: likeliest
                .map(|&(logit, id)| named(self.tokenizer, TokenId(id), logprob(logit)))
                .collect(),
        }
    }
}

/// Takes the first `bytes` bytes off `text`; a stretch's tokens go with its first byte.
fn take(text: &mut VecDeque<Stretch>, mut bytes: usize) -> Vec<Stretch> {
    let mut taken = Vec::new();
    while bytes > 0
        && let Some(first) = text.front_mut()
    {
        let part = first.bytes.min(bytes);
        taken.push(Stretch {
            bytes: part,
            tokens: mem::take(&mut first.tokens),
        });
        first.bytes -= part;
        bytes -= part;
        if first.bytes == 0 {
            text.pop_front();
        }
    }
    taken
}

/// `token` as the API writes it: a control token by its name, which no bytes of text stand for.
fn named(tokenizer: &Tokenizer, token: TokenId, logprob: f32) -> Logprob {
    let name = tokenizer.control_text(token);
    let bytes = match name {
        Some(_) => None,
        None => tokenizer.bytes(token).ok(),
    };
    let text = || String::from_utf8_lossy(bytes.unwrap_or_default()).into_owned();
    Logprob {
        token: name.unwrap_or_else(text),
        logprob,
        bytes: bytes.map(<[u8]>::to_vec),
    }
}
