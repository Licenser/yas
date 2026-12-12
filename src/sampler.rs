//! Picks the next token from a model's logits: the likeliest at temperature 0, else a draw from
//! the tempered softmax, cut to the top-p nucleus.

use crate::openai::{Seed, Temperature, TopP};
use crate::tokens::TokenId;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cmp::Ordering;

/// How many of the likeliest tokens the nucleus is first looked for in; doubled until it fits.
const FIRST_CANDIDATES: usize = 64;

/// Draws tokens for one generation.
pub struct Sampler {
    temperature: f32,
    top_p: f32,
    rng: StdRng,
    /// Each token's weight and id, kept between draws to reuse its allocation.
    candidates: Vec<(f32, u32)>,
}

impl Sampler {
    /// A sampler drawing from `seed`'s sequence, or from a fresh one without it.
    #[must_use]
    pub fn new(temperature: Temperature, top_p: TopP, seed: Option<Seed>) -> Self {
        Self {
            temperature: temperature.get(),
            top_p: top_p.get(),
            rng: seed.map_or_else(rand::make_rng, |seed| {
                StdRng::seed_from_u64(seed.0.cast_unsigned())
            }),
            candidates: Vec::new(),
        }
    }

    /// The next token, given one logit per token of the vocabulary.
    pub fn sample(&mut self, logits: &[f32]) -> TokenId {
        if self.temperature <= 0.0 {
            return greedy(logits);
        }
        let u = self.rng.random::<f64>();
        pick(
            logits,
            self.temperature,
            self.top_p,
            u,
            &mut self.candidates,
        )
    }
}

/// The likeliest token, the lowest id among equals; NaN never wins.
fn greedy(logits: &[f32]) -> TokenId {
    let mut best = (f32::NEG_INFINITY, 0);
    for (id, &logit) in (0..).zip(logits) {
        if logit > best.0 {
            best = (logit, id);
        }
    }
    TokenId(best.1)
}

/// The token draw `u`, uniform in [0, 1), lands on within the nucleus: the likeliest tokens,
/// each kept while the mass before it is below `top_p` of the whole.
fn pick(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    u: f64,
    candidates: &mut Vec<(f32, u32)>,
) -> TokenId {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return greedy(logits);
    }
    candidates.clear();
    candidates.extend(
        (0..)
            .zip(logits)
            .map(|(id, &logit)| (((logit - max) / temperature).exp().max(0.0), id)),
    );
    let total: f64 = candidates.iter().map(|&(w, _)| f64::from(w)).sum();
    if top_p >= 1.0 {
        return walk(candidates, u * total);
    }

    let (nucleus, kept) = nucleus(candidates, f64::from(top_p) * total);
    walk(&candidates[..nucleus], u * kept)
}

/// Sorts the heaviest `candidates` first and counts those kept while the mass before each is
/// below `mass`, with the mass they keep.
fn nucleus(candidates: &mut [(f32, u32)], mass: f64) -> (usize, f64) {
    let mut size = FIRST_CANDIDATES.min(candidates.len());
    loop {
        if size < candidates.len() {
            candidates.select_nth_unstable_by(size - 1, |a, b| heavier(*a, *b));
        }
        candidates[..size].sort_unstable_by(|a, b| heavier(*a, *b));
        let mut kept = 0.0;
        let mut nucleus = 0;
        for &(weight, _) in &candidates[..size] {
            if nucleus > 0 && kept >= mass {
                break;
            }
            kept += f64::from(weight);
            nucleus += 1;
        }
        if nucleus < size || kept >= mass || size == candidates.len() {
            return (nucleus, kept);
        }
        size = (2 * size).min(candidates.len());
    }
}

/// Heaviest first, the lower id first among equals.
fn heavier(a: (f32, u32), b: (f32, u32)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// The first candidate at which the running weight passes `target`; past the end through
/// rounding, the last one with weight.
fn walk(candidates: &[(f32, u32)], target: f64) -> TokenId {
    let mut sum = 0.0;
    for &(weight, id) in candidates {
        sum += f64::from(weight);
        if sum > target {
            return TokenId(id);
        }
    }
    candidates
        .iter()
        .rfind(|&&(weight, _)| weight > 0.0)
        .map_or(TokenId(0), |&(_, id)| TokenId(id))
}

#[cfg(test)]
mod tests;
