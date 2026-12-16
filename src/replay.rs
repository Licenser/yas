//! A fixed answer fed through a model one token at a time, as decoding feeds it, and timed, so that
//! setups compared on it decode the same tokens.

#[cfg(test)]
mod tests;

use crate::deepseek41::model::Model;
use crate::deepseek41::model::draft::{Drafter, Drafting};
use crate::gpu::{Gpu, GpuError};
use crate::payoff::Phase;
use crate::tokens::{TokenCount, TokenId};
use std::hash::{DefaultHasher, Hasher};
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
    /// When the replay hashed them, a hash of the logits after the prompt, then after each step.
    pub hashes: Vec<u64>,
}

/// Whether a replay hashes the logits, between the timed passes.
#[derive(Clone, Copy, Debug)]
pub enum Logits<'a> {
    /// Hashes them once these GPUs finished all their work, copies of experts included, so that
    /// where a step runs each expert does not hang on how fast its copies went.
    Hash(&'a [Gpu]),
    Skip,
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
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot finish its work for a hash.
///
/// # Panics
///
/// As [`Model::forward`].
pub fn replay(
    model: &Model,
    prompt: &[TokenId],
    answer: &[TokenId],
    logits: Logits,
) -> Result<Replay, GpuError> {
    let mut hashes = Vec::new();
    let mut note = |of: &[f32]| match logits {
        Logits::Hash(gpus) => {
            gpus.iter().try_for_each(Gpu::synchronize)?;
            hashes.push(hash(of));
            Ok(())
        }
        Logits::Skip => Ok::<_, GpuError>(()),
    };
    let mut sequence = model.sequence();
    let start = Instant::now();
    let mut last = model.forward(prompt, &mut sequence);
    let read = start.elapsed();
    note(&last)?;
    let (mut steps, mut agreed) = (Vec::with_capacity(answer.len()), 0);
    for &token in answer {
        agreed += u32::from(best(&last) == token);
        let start = Instant::now();
        last = model.forward(&[token], &mut sequence);
        steps.push(start.elapsed());
        note(&last)?;
    }
    Ok(Replay {
        prompt: read,
        steps,
        agreed: TokenCount(agreed),
        hashes,
    })
}

/// Reads `prompt` through `drafting` with `drafter`'s drafts, then feeds each token of `answer` as
/// a sampler that picks it would, timing each: the drafts that are the answer's tokens come from
/// their step's pass.
///
/// # Panics
///
/// As [`Drafting::next`].
pub fn replay_drafted(
    model: &Model,
    drafter: &Drafter,
    drafting: &mut Drafting,
    prompt: &[TokenId],
    answer: &[TokenId],
) -> Replay {
    let mut sequence = model.sequence();
    let start = Instant::now();
    let mut last = drafting.read(drafter, model, &mut sequence, prompt);
    let read = start.elapsed();
    let (mut steps, mut agreed) = (Vec::with_capacity(answer.len()), 0);
    for &token in answer {
        agreed += u32::from(best(&last) == token);
        let start = Instant::now();
        last = drafting.next(drafter, model, &mut sequence, token, Phase::Answer);
        steps.push(start.elapsed());
    }
    drafting.settle(model, &mut sequence);
    Replay {
        prompt: read,
        steps,
        agreed: TokenCount(agreed),
        hashes: Vec::new(),
    }
}

/// The greedy answer to `prompt` decoded through `drafting` with `drafter`'s drafts, `count`
/// tokens long.
///
/// # Panics
///
/// As [`Drafting::next`].
#[must_use]
pub fn greedy_drafted(
    model: &Model,
    drafter: &Drafter,
    drafting: &mut Drafting,
    prompt: &[TokenId],
    count: TokenCount,
) -> Vec<TokenId> {
    let mut sequence = model.sequence();
    let mut logits = drafting.read(drafter, model, &mut sequence, prompt);
    let mut answer = Vec::new();
    while answer.len() < count.0 as usize {
        let token = best(&logits);
        answer.push(token);
        if answer.len() < count.0 as usize {
            logits = drafting.next(drafter, model, &mut sequence, token, Phase::Answer);
        }
    }
    drafting.settle(model, &mut sequence);
    answer
}

/// A hash of every logit's bits, which tells apart runs that compute different logits.
fn hash(logits: &[f32]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for logit in logits {
        hasher.write_u32(logit.to_bits());
    }
    hasher.finish()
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
