//! What a conversation with GLM-5.4 keeps between its passes.

use super::config::{Config, Layer};
use crate::attention::kept::KeepsRows;
use crate::experts;
use crate::gpu::{Bytes, GpuError, int8_row_bytes};
use crate::pass::length::{LEAST_CONTEXT, Lengths};
use crate::sequence::{self, MARKS, Part, Parts, STEP, Walk, window_slots};
use half::f16;

/// What a layer keeps of a conversation.
#[derive(Debug)]
pub struct LayerRows {
    /// The key of each token, which begins with its value.
    pub keys: Part<f16>,
    /// The index key of each token, where the layer picks rows.
    pub index: Option<Part<f32>>,
    /// The latest keys of its second run in a pass, where it runs twice.
    pub again: Option<Part<f16>>,
}

/// What a conversation keeps.
#[derive(Debug)]
pub struct Remembered {
    pub layers: Vec<LayerRows>,
    /// What lies in host memory alone: nothing.
    pub notes: (),
}

/// A conversation's tokens as the model keeps them.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory, with its marks.
pub type Saved = sequence::Saved<()>;

/// How long passes are on a GPU that runs the model `config` describes, in room for one of `pass` tokens.
pub(super) fn lengths(
    config: &Config,
    pass: usize,
) -> Lengths<impl Fn(usize) -> Bytes + use<>, impl Fn(usize) -> Bytes + use<>> {
    let (token, states) = (token_bytes(config), state_bytes(config));
    let row = config.kept_bytes(false, 1).0;
    Lengths::new(
        pass,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + states),
        move |held| Bytes(held * row),
    )
}

/// GPU memory a token of a pass takes: its row, that before a round of layers, the lists of the layers whose picks a
/// second round reads, and what the widest part of a layer holds beside them.
fn token_bytes(config: &Config) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    // Rows with their int8 rows, as reads and norms write them.
    let both = |count: usize| floats(count) + int8_row_bytes(count);
    let (dim, a, i, m) = (config.dim, &config.attention, &config.indexer, &config.moe);
    let looped = config
        .looped
        .iter()
        .flat_map(|looped| looped.layers.clone());
    let lists = 1 + looped.filter(|&layer| config.layers[layer].indexes).count();
    let list = i.top_k * size_of::<u32>() + size_of::<i32>();
    let index = 2 * floats(i.heads * i.head_dim) + 2 * floats(i.head_dim) + floats(i.heads);
    let heads = |width: usize| floats(a.heads * width);
    // The queries with the two parts they are made into, and the latents of the queries beside those of the sums.
    let queries = heads(a.query) + heads(a.turned) + both(a.heads * a.plain());
    let sums = heads(a.turned) + 2 * heads(a.latent) + int8_row_bytes(a.heads * a.latent);
    let own = 2 * a.key() * size_of::<half::f16>();
    let attention = both(dim) + both(a.rank) + floats(a.key()) + own + queries.max(sums).max(index);
    let network = |hidden: usize| both(dim) + 2 * both(hidden) + floats(dim);
    let routed = experts::token_bytes(dim, m.hidden, m.used, m.in_stq) + both(dim) + floats(dim);
    let widest = [attention, network(config.dense), network(m.hidden), routed];
    let widest = widest.into_iter().max().unwrap_or(0);
    2 * floats(dim) + lists * list + widest + config.dense_in_tiles
}

/// GPU memory of the windows of second runs that a conversation carries and its marks keep.
fn state_bytes(config: &Config) -> usize {
    let looped = config.looped.as_ref();
    let windows = looped.map_or(0, |looped| {
        looped.layers.len() * window_slots(looped.window)
    });
    (1 + MARKS) * windows * config.attention.key() * size_of::<f16>()
}

impl Remembered {
    /// Of no tokens yet, for a model of `config`.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        let key = config.attention.key();
        let rows = |(layer, its): (usize, &Layer)| LayerRows {
            keys: Part::rows(key, 1),
            index: (its.indexes).then(|| Part::rows(config.indexer.head_dim, 1)),
            again: (config.looped.as_ref())
                .filter(|looped| looped.layers.contains(&layer))
                .map(|looped| Part::window(key, looped.window)),
        };
        Self {
            layers: config.layers.iter().enumerate().map(rows).collect(),
            notes: (),
        }
    }
}

impl Parts for Remembered {
    type Notes = ();

    const BACK: usize = STEP;

    fn notes(&self) -> &() {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut () {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        for layer in &mut self.layers {
            walk.part(&mut layer.keys, next)?;
            if let Some(index) = &mut layer.index {
                walk.part(index, next)?;
            }
            if let Some(again) = &mut layer.again {
                walk.part(again, next)?;
            }
        }
        Ok(())
    }
}
