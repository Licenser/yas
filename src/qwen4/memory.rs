//! What a Qwen4 model's passes and sequences take of its GPU's memory beside the weights.

#[cfg(test)]
mod tests;

use super::config::{Config, Mixer};
use super::moe::FEW;
use crate::attention::listed_bytes;
use crate::drafting::next_token::KEPT;
use crate::experts;
use crate::gpu::{Bytes, int8_row_bytes, product_bytes};
use crate::pass::length::{LEAST_CONTEXT, Lengths};
use crate::sequence::MARKS;
use half::f16;

/// What drafts for a model, as far as its passes and sequences leave it room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drafted {
    /// Nothing.
    No,
    /// The model's own next-token layer.
    Next,
    /// A network beside the model.
    Beside(Handed),
}

/// What a model hands a network that drafts beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handed {
    /// How many layers it hands out a row of for a token.
    pub layers: usize,
    /// The most tokens of a pass that it hands out rows of, the last ones.
    pub tokens: usize,
    /// What the network keeps of a sequence.
    pub kept: Bytes,
}

/// How long passes are on a GPU that runs the model `config` describes, with what is `drafted` for it, in room
/// for one of `pass` tokens.
pub(super) fn lengths(
    config: &Config,
    drafted: Drafted,
    pass: usize,
) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
    let next = drafted == Drafted::Next;
    let (token, states) = (token_bytes(config, next), state_bytes(config, drafted));
    let row = config.row_bytes(next).0;
    let row_of = config.dim * size_of::<f32>();
    let handed = move |tokens: usize| match drafted {
        // The rows it hands out, and those it makes in f32 for that.
        Drafted::Beside(to) => (tokens.min(to.tokens) * to.layers + tokens) * row_of,
        Drafted::No | Drafted::Next => 0,
    };
    Lengths::new(
        pass,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + handed(tokens) + states),
        move |held| Bytes(held * row),
    )
}

/// GPU memory a token of a pass takes: its streams, the input of a block and the projections that
/// weigh its output, and what the widest part of a layer holds beside them; with the `next`-token
/// layer, where that takes more, the trunk's streams twice, its own, and what it takes in of them or
/// the product that makes its own.
fn token_bytes(config: &Config, next: bool) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    let (a, i, p, m) = (&config.attention, &config.indexer, &config.ple, &config.moe);
    let (dim, rank, copies) = (config.dim, config.hyper.rank, config.hyper.copies);
    let streams = copies * dim;
    // TODO: add the f16 rows to the int8 ones, as a long read for experts writes both on Ampere.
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
    let moe = floats(3 * dim) + experts::token_bytes(dim, m.hidden, m.used, m.in_stq);
    let parts = [read, ngrams, config.delta.token_bytes(), attention, moe];
    let layer = input + parts.into_iter().max().unwrap_or(0) + config.dense_in_tiles;
    if !next {
        return floats(streams) + layer;
    }
    // Each stream of a token beside its embedding.
    let pair = floats(2 * dim) + int8_row_bytes(2 * dim) + product_bytes(dim, 2 * dim);
    let keys = floats(2 * a.kv_heads * a.head_dim + i.head_dim);
    let taken = input + read.max(config.delta.token_bytes()).max(keys);
    (floats(streams) + layer).max(floats(3 * streams) + taken.max(floats(dim) + copies * pair))
}

/// GPU memory of the states a sequence carries and its marks keep, and with what is `drafted` for it the steps of
/// a pass that can be taken back inside, and what the network that drafts keeps, or the trunk's rows it reads later.
fn state_bytes(config: &Config, drafted: Drafted) -> usize {
    let next = drafted == Drafted::Next;
    let count = |mixers: &mut dyn Iterator<Item = &Mixer>| {
        mixers.filter(|&&mixer| mixer == Mixer::Delta).count()
    };
    let trunk = count(&mut config.layers.iter());
    let drafting = count(&mut config.next.iter().filter(|_| next));
    let streams = config.hyper.copies * config.dim;
    let rows = history_rows(config) + if next { KEPT } else { 0 };
    let state = config.delta.state_bytes();
    let steps = if drafted == Drafted::No {
        0
    } else {
        config.delta.steps_bytes(FEW)
    };
    let beside = match drafted {
        Drafted::Beside(to) => (1 + MARKS) * to.kept.0,
        Drafted::No | Drafted::Next => 0,
    };
    beside
        + (1 + MARKS) * ((trunk + drafting) * state + rows * streams * size_of::<f32>())
        + trunk * steps
}

/// Rows of the streams' width that the per-layer embedding's convolution reads of earlier tokens.
pub(super) fn history_rows(config: &Config) -> usize {
    (config.ple.taps - 1) * config.ple.ngram
}
