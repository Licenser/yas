//! What a conversation with Hy4.1 Flash keeps between its passes.

use super::config::{Config, Feed, Over};
use crate::attention::kept::{Form, KeepsRows, KeptRows};
use crate::experts;
use crate::gpu::{Bytes, GpuError, int8_row_bytes};
use crate::ngram::Lookback;
use crate::pass::length::{LEAST_CONTEXT, Lengths};
use crate::sequence::{self, MARKS, Part, Parts, STEP, Walk, window_slots};
use half::f16;

/// What a layer keeps of a conversation: the key of each token, which begins with its value.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a conversation has one a layer, and most of what each holds lies behind it"
)]
pub enum LayerRows {
    /// Of every token, and what the indexer picks among them by.
    Picked { keys: Part<f16>, index: Index },
    /// Of the last ones.
    Window(Part<f16>),
}

/// What a layer's indexer keeps.
#[derive(Debug)]
pub struct Index {
    /// The key of each whole group of tokens.
    pub groups: Part<f32>,
    /// What each token of the unfinished one brings to its key, and the scores that weigh it.
    pub parts: Part<f32>,
    pub scores: Part<f32>,
}

/// What a conversation keeps.
#[derive(Debug)]
pub struct Remembered {
    pub layers: Vec<LayerRows>,
    /// The tokens that the n-grams of the next ones begin with.
    pub lookback: Lookback,
}

/// A conversation's tokens as the model keeps them.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory, with its marks.
pub type Saved = sequence::Saved<Lookback>;

impl KeepsRows for Config {
    /// The key of each token and the key of each group, where a layer picks among them.
    fn kept(&self, _: bool) -> impl Iterator<Item = KeptRows> {
        let picking = self.layers.iter().filter(|layer| layer.over == Over::Picks);
        let row = |per, dim, form| KeptRows {
            per,
            heads: 1,
            dim,
            form,
        };
        let keys = row(1, self.attention.key(), Form::Halves);
        let groups = row(self.indexer.ratio, self.indexer.head_dim, Form::Floats);
        picking.flat_map(move |_| [keys, groups])
    }
}

/// How long passes are on a GPU that runs the model `config` describes, in room for one of `pass` tokens.
pub(super) fn lengths(
    config: &Config,
    pass: usize,
) -> Lengths<impl Fn(usize) -> Bytes + use<>, impl Fn(usize) -> Bytes + use<>> {
    let (token, states) = (token_bytes(config), state_bytes(config));
    let keeps = config.clone();
    Lengths::new(
        pass,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + states),
        move |held| keeps.kept_bytes(false, held),
    )
}

/// GPU memory a token of a pass takes: its streams, the rows its n-grams look up for a layer and the one after it, and
/// what the widest part of a layer holds beside them.
fn token_bytes(config: &Config) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    // Rows with their int8 rows, as reads and norms write them.
    let both = |count: usize| floats(count) + int8_row_bytes(count);
    let (dim, a, i, m) = (config.dim, &config.attention, &config.indexer, &config.moe);
    let most_heads = config.layers.iter().map(|layer| layer.heads).max();
    let heads = |width: usize| floats(most_heads.unwrap_or(0) * width);
    let rounded = |width: usize| int8_row_bytes(most_heads.unwrap_or(0) * width);
    // The picks of the tokens and the keys and heads they are picked by.
    let index = 4 * floats(i.head_dim) + 2 * floats(i.heads * i.head_dim) + floats(i.heads);
    let list = 2 * i.picked() * size_of::<u32>() + size_of::<i32>();
    // The gates lie beside each step from the queries to the output: their two parts and what those are made of, the
    // latents of the queries beside those of the sums, and the sums beside what they give.
    let queries = heads(a.query) + heads(a.turned) + heads(a.plain()) + rounded(a.plain());
    let sums = heads(a.turned) + 2 * heads(a.latent) + rounded(a.latent);
    let given = heads(a.latent) + 2 * heads(a.output) + rounded(a.output);
    let steps = queries.max(sums).max(given).max(index);
    let own = 2 * a.key() * size_of::<f16>();
    let attention = both(dim) + both(a.query_rank) + floats(a.key()) + own + heads(a.output);
    let network = |hidden: usize| both(dim) + 2 * both(hidden) + floats(dim);
    let dense = config.layers.iter().filter_map(|layer| match layer.feed {
        Feed::Dense { hidden } => Some(network(hidden)),
        Feed::Experts { .. } => None,
    });
    let experts = experts::token_bytes(m.latent, m.hidden, m.used, m.in_stq);
    let routed = both(dim) + both(m.latent) + 2 * floats(m.latent) + experts + 2 * floats(dim);
    let engram = both(config.engram.width()) + floats((config.hyper.copies + 1) * dim);
    let parts = [attention + steps + list, network(m.hidden), routed, engram];
    let widest = parts.into_iter().chain(dense).max().unwrap_or(0);
    let streams = config.hyper.copies * (floats(dim) + floats(2));
    streams + 2 * floats(config.engram.width()) + floats(dim) + widest + config.dense_in_tiles
}

/// GPU memory of the windows and the unfinished groups that a conversation carries and its marks keep.
fn state_bytes(config: &Config) -> usize {
    let i = &config.indexer;
    let window = window_slots(config.window.0 as usize) * config.attention.key();
    let bytes = |over: Over| match over {
        Over::Window => window * size_of::<f16>(),
        // As many positions as a group's rows have room for.
        Over::Picks => 2 * (i.ratio + 4 * STEP) * i.head_dim * size_of::<f32>(),
    };
    let layers = config.layers.iter().map(|layer| bytes(layer.over));
    (1 + MARKS) * layers.sum::<usize>()
}

impl Remembered {
    /// Of no tokens yet, for a model of `config`.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        let (key, i) = (config.attention.key(), config.indexer);
        let rows = |over: Over| match over {
            Over::Picks => LayerRows::Picked {
                keys: Part::rows(key, 1),
                index: Index {
                    groups: Part::rows(i.head_dim, i.ratio),
                    parts: Part::group(i.head_dim, i.ratio),
                    scores: Part::group(i.head_dim, i.ratio),
                },
            },
            Over::Window => LayerRows::Window(Part::window(key, config.window.0 as usize)),
        };
        Self {
            layers: config.layers.iter().map(|layer| rows(layer.over)).collect(),
            lookback: Lookback::default(),
        }
    }
}

impl Parts for Remembered {
    type Notes = Lookback;

    const BACK: usize = STEP;

    fn notes(&self) -> &Lookback {
        &self.lookback
    }

    fn notes_mut(&mut self) -> &mut Lookback {
        &mut self.lookback
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        for layer in &mut self.layers {
            match layer {
                LayerRows::Picked { keys, index } => {
                    walk.part(keys, next)?;
                    walk.part(&mut index.groups, next)?;
                    walk.part(&mut index.parts, next)?;
                    walk.part(&mut index.scores, next)?;
                }
                LayerRows::Window(keys) => walk.part(keys, next)?,
            }
        }
        Ok(())
    }
}
