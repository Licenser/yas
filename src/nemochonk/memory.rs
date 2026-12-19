//! What a Mistral 5 model's passes and sequences take of its GPU's memory beside the weights.

#[cfg(test)]
mod tests;

use super::config::{Config, Feed, Mixer};
use super::moe::FEW;
use crate::drafting::next_token::KEPT;
use crate::experts;
use crate::gpu::{Bytes, int8_row_bytes, product_bytes};
use crate::pass::length::Lengths;
use crate::sequence::MARKS;
use half::f16;

/// The tokens of a pass that a GPU keeps room for beside a context of [`LEAST_CONTEXT`].
pub(super) const PASS: usize = 2048;

/// The context a GPU without room for every expert keeps room for.
const LEAST_CONTEXT: usize = 32_768;

/// How long passes are on a GPU that runs the model `config` describes, with its next-token layer
/// where `next`.
pub(super) fn lengths(
    config: &Config,
    next: bool,
) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
    let (token, states) = (token_bytes(config, next), state_bytes(config, next));
    let row = config.row_bytes(next).0;
    Lengths::new(
        PASS,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + states),
        move |held| Bytes(held * row),
    )
}

/// GPU memory a token of a pass takes: its streams, the rows its routed experts run, and what the
/// widest part of a layer holds beside them; with the `next`-token layer also the trunk's row twice,
/// and the layer's own or, where it takes more, the product that makes it.
pub(super) fn token_bytes(config: &Config, next: bool) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    // Rows with their int8 rows, as reads and norms write them.
    let both = |count: usize| floats(count) + int8_row_bytes(count);
    let (dim, a, i, m) = (config.dim, config.attention, &config.indexer, &config.moe);
    // The query heads in f32 and f16 and their outputs, and the keys and values.
    let heads = floats(2 * a.queries + 2 * a.keys) + a.queries * size_of::<f16>();
    let picks = i.top_k * size_of::<u32>() + size_of::<i32>();
    let index = floats((i.heads + 1) * i.head_dim + i.heads) + both(dim) + picks;
    let attention = heads * a.dim + index;
    let mixer = both(dim) + config.delta.token_bytes().max(attention) + floats(dim);
    // A network's activations between its input and its output.
    let network = |hidden: usize| both(dim) + both(hidden) + floats(dim);
    let dense = config.layers.iter().filter_map(|layer| match layer.feed {
        Some(Feed::Dense { hidden }) => Some(network(hidden)),
        _ => None,
    });
    let routed =
        experts::token_bytes(m.latent, m.hidden, m.used) + both(2 * m.latent) + floats(dim);
    let experts = network(m.hidden).max(floats(dim) + routed);
    let streams = floats(config.streams * dim);
    let trunk = both(m.latent) + dense.chain([mixer, experts]).max().unwrap_or(0);
    if !next {
        return streams + trunk;
    }
    let pair = floats(dim) + both(2 * dim) + product_bytes(dim, 2 * dim);
    let layer = floats(dim) + both(m.latent) + mixer.max(experts);
    streams + trunk.max(floats(2 * dim) + layer.max(pair))
}

/// GPU memory of the states a sequence carries and its marks keep, and with the `next`-token layer
/// the trunk's rows it reads later and the steps of a pass that can be taken back inside.
pub(super) fn state_bytes(config: &Config, next: bool) -> usize {
    let nets = config.layers.iter().filter(|l| l.mixer == Mixer::Delta);
    let nets = nets.count();
    let states = nets * config.delta.state_bytes();
    if !next {
        return (1 + MARKS) * states;
    }
    let rows = KEPT * config.dim * size_of::<f32>();
    (1 + MARKS) * (states + rows) + nets * config.delta.steps_bytes(FEW)
}
