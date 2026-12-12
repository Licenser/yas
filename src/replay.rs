//! A fixed answer fed through a model one token at a time, as decoding feeds it, and timed, so that
//! setups compared on it decode the same tokens.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::Model;
use crate::tokens::{TokenCount, TokenId};
use std::time::{Duration, Instant};

/// The times a replay of an answer took, and how often the model's own pick was the answer's.
#[derive(Clone, Debug)]
pub struct Replay {
    /// Reading the prompt, in one pass.
    pub prompt: Duration,
    /// Each answer token's pass.
    pub steps: Vec<Duration>,
    /// Steps whose greedy pick is the answer's token.
    pub agreed: TokenCount,
}

/// The model's greedy answer to `prompt`, `count` tokens long, past any end of text.
///
/// # Panics
///
/// As [`Model::forward`].
#[must_use]
pub fn greedy(model: &Model, prompt: &[TokenId], count: TokenCount) -> Vec<TokenId> {
    let mut sequence = model.sequence();
    let mut logits = model.forward(prompt, &mut sequence);
    let mut answer = Vec::new();
    while answer.len() < count.0 as usize {
        let token = best(&logits);
        answer.push(token);
        if answer.len() < count.0 as usize {
            logits = model.forward(&[token], &mut sequence);
        }
    }
    answer
}

/// Reads `prompt` in one pass, then feeds each token of `answer` alone, timing each.
///
/// # Panics
///
/// As [`Model::forward`].
#[must_use]
pub fn replay(model: &Model, prompt: &[TokenId], answer: &[TokenId]) -> Replay {
    let mut sequence = model.sequence();
    let start = Instant::now();
    let mut logits = model.forward(prompt, &mut sequence);
    let read = start.elapsed();
    let (mut steps, mut agreed) = (Vec::with_capacity(answer.len()), 0);
    for &token in answer {
        agreed += u32::from(best(&logits) == token);
        let start = Instant::now();
        logits = model.forward(&[token], &mut sequence);
        steps.push(start.elapsed());
    }
    Replay {
        prompt: read,
        steps,
        agreed: TokenCount(agreed),
    }
}

/// The token of the highest logit.
fn best(logits: &[f32]) -> TokenId {
    let (index, _) = (logits.iter().enumerate())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a logit a token");
    TokenId(u32::try_from(index).expect("the vocabulary fits in u32"))
}

/// `tokens` as bytes, each a little-endian u32.
#[must_use]
pub fn to_bytes(tokens: &[TokenId]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.0.to_le_bytes())
        .collect()
}

/// The tokens [`to_bytes`] wrote into `bytes`, none when they are not whole tokens.
#[must_use]
pub fn from_bytes(bytes: &[u8]) -> Option<Vec<TokenId>> {
    let (tokens, rest) = bytes.as_chunks::<4>();
    rest.is_empty().then(|| {
        (tokens.iter())
            .map(|token| TokenId(u32::from_le_bytes(*token)))
            .collect()
    })
}
