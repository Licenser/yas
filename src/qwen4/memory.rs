//! What a Qwen4 model's passes and sequences take of its GPU's memory beside the weights.

#[cfg(test)]
mod tests;

use super::config::{Config, Mixer};
use super::moe::FEW;
use crate::attention::listed_bytes;
use crate::experts;
use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::{Bytes, int8_row_bytes, product_bytes};
use crate::pass::length::Lengths;
use crate::sequence::MARKS;
use half::f16;
use std::ops::RangeInclusive;

/// The context a GPU keeps room for beside the experts it holds for good.
const LEAST_CONTEXT: usize = 32_768;

/// The passes that read such a context: each copies experts over, but longer ones leave fewer experts
/// on the GPU for good, which slows answers.
const READ_IN: usize = 2;

/// The trunk's rows of streams a sequence keeps for the next-token layer at most: fewer than a few
/// tokens' before the layer catches up, the one before them, and those of a pass of a few.
pub(super) const KEPT: usize = 2 * FEW;

/// The tokens of a pass that a GPU which runs the model `config` describes may have room for: from
/// those of the shortest that copies experts ahead.
pub(super) fn passes(config: &Config) -> RangeInclusive<usize> {
    let most = LEAST_CONTEXT.min(config.context).div_ceil(READ_IN);
    PREFETCH_TOKENS.min(most)..=most
}

/// How long passes are on a GPU that runs the model `config` describes, with its next-token layer
/// where `next`, in room for one of `pass` tokens.
pub(super) fn lengths(
    config: &Config,
    next: bool,
    pass: usize,
) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
    let (token, states) = (token_bytes(config, next), state_bytes(config, next));
    let row = config.row_bytes(next).0;
    Lengths::new(
        pass,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + states),
        move |held| Bytes(held * row),
    )
}

/// GPU memory a token of a pass takes: its streams, the input of a block and the projections that
/// weigh its output, and what the widest part of a layer holds beside them; with the `next`-token
/// layer the trunk's streams twice, and where it takes more, the product that makes its own.
fn token_bytes(config: &Config, next: bool) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    let (a, i, p, m) = (&config.attention, &config.indexer, &config.ple, &config.moe);
    let (dim, rank, copies) = (config.dim, config.hyper.rank, config.hyper.copies);
    let streams = copies * dim;
    let input = floats(dim + rank + copies) + int8_row_bytes(dim).max(dim * size_of::<f16>());
    // The normed streams, a row of the low rank, and the gates made of it.
    let read = floats(2 * streams + rank) + int8_row_bytes(streams) + int8_row_bytes(rank);
    // The looked-up rows, their keys and values, and the streams gated and normed.
    let ngrams = floats(p.buckets.len() * p.head_dim + 3 * streams + dim);
    // The queries in f32 and f16, their gates and outputs, the keys and values, and the index's, with
    // the blocks they pick.
    let heads = floats(3 * a.heads + 2 * a.kv_heads) + a.heads * size_of::<f16>();
    let index = floats(2 * i.heads * i.head_dim + i.top_k / i.ratio + 1);
    let attention = heads * a.head_dim + index + listed_bytes(i.top_k / i.ratio, i.ratio);
    // The outputs, and the tokens' rows and sums of the experts elsewhere.
    let moe = floats(3 * dim) + experts::token_bytes(dim, m.hidden, m.used);
    let parts = [read, ngrams, config.delta.token_bytes(), attention, moe];
    let layer = input + parts.into_iter().max().unwrap_or(0);
    if !next {
        return floats(streams) + layer;
    }
    // Each stream of a token beside its embedding.
    let pair = floats(2 * dim) + int8_row_bytes(2 * dim) + product_bytes(dim, 2 * dim);
    floats(3 * streams) + layer.max(floats(dim) + copies * pair)
}

/// GPU memory of the states a sequence carries and its marks keep, and with the `next`-token layer
/// the trunk's rows it reads later and the steps of a pass that can be taken back inside.
fn state_bytes(config: &Config, next: bool) -> usize {
    let count = |mixers: &mut dyn Iterator<Item = &Mixer>| {
        mixers.filter(|&&mixer| mixer == Mixer::Delta).count()
    };
    let trunk = count(&mut config.layers.iter());
    let drafting = count(&mut config.next.iter().filter(|_| next));
    let streams = config.hyper.copies * config.dim;
    let rows = history_rows(config) + if next { KEPT } else { 0 };
    let state = config.delta.state_bytes();
    let steps = if next {
        config.delta.steps_bytes(FEW)
    } else {
        0
    };
    (1 + MARKS) * ((trunk + drafting) * state + rows * streams * size_of::<f32>()) + trunk * steps
}

/// Rows of the streams' width that the per-layer embedding's convolution reads of earlier tokens.
pub(super) fn history_rows(config: &Config) -> usize {
    (config.ple.taps - 1) * config.ple.ngram
}
