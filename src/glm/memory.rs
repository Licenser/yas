//! What a conversation with GLM-5.4 keeps between its passes.

use super::config::{Config, Layer, NEXT};
use crate::attention::kept::KeepsRows;
use crate::drafting::next_token::{KEPT, NextNotes, NextRows};
use crate::experts;
use crate::gpu::{Bytes, GpuError, int8_row_bytes, product_bytes};
use crate::pass::length::{LEAST_CONTEXT, Lengths};
use crate::sequence::{self, MARKS, Part, Parts, Walk, window_slots};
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
pub struct Remembered {
    /// That of each layer, a next-token layer's the last.
    pub layers: Vec<LayerRows>,
    /// The trunk's rows that the next-token layer has yet to read, where the model has one.
    pub next: Option<NextRows>,
    pub notes: NextNotes,
}

/// A conversation's tokens as the model keeps them.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory, with its marks.
pub type Saved = sequence::Saved<NextNotes>;

/// How long passes are on a GPU that runs the model `config` describes, in room for one of `pass` tokens.
pub(super) fn lengths(
    config: &Config,
    pass: usize,
) -> Lengths<impl Fn(usize) -> Bytes + use<>, impl Fn(usize) -> Bytes + use<>> {
    let (token, states) = (token_bytes(config), state_bytes(config));
    let row = config.kept_bytes(config.next, 1).0;
    Lengths::new(
        pass,
        LEAST_CONTEXT.min(config.context),
        move |tokens| Bytes(tokens * token + states),
        move |held| Bytes(held * row),
    )
}

/// GPU memory a token of a pass takes: its row, that before a round of layers, the lists of the layers whose picks a
/// second round reads, and what the widest part of a layer holds beside them, or a next-token layer that takes in the
/// trunk's row.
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
    // The trunk's row twice, then the pair with the row made of it, or that row and its attention.
    let pair = floats(2 * dim) + both(2 * dim) + product_bytes(dim, 2 * dim);
    let next = if config.next {
        floats(2 * dim) + pair.max(floats(dim) + attention)
    } else {
        0
    };
    let widest = [
        attention,
        network(config.dense),
        network(m.hidden),
        routed,
        next,
    ];
    let widest = widest.into_iter().max().unwrap_or(0);
    2 * floats(dim) + lists * list + widest + config.dense_in_tiles
}

/// GPU memory of the windows of second runs that a conversation carries and its marks keep, and of the trunk's rows that
/// a next-token layer reads later.
fn state_bytes(config: &Config) -> usize {
    let looped = config.looped.as_ref();
    let windows = looped.map_or(0, |looped| {
        looped.layers.len() * window_slots(looped.window)
    });
    let windows = windows * config.attention.key() * size_of::<f16>();
    let next = usize::from(config.next) * KEPT * config.dim * size_of::<f32>();
    (1 + MARKS) * (windows + next)
}

impl Remembered {
    /// Of no tokens yet, for a model of `config`, whose drafts' heads go by `notes`.
    #[must_use]
    pub fn new(config: &Config, notes: NextNotes) -> Self {
        let key = config.attention.key();
        let rows = |(layer, its): (usize, Layer)| LayerRows {
            keys: Part::rows(key, 1),
            index: (its.indexes).then(|| Part::rows(config.indexer.head_dim, 1)),
            again: (config.looped.as_ref())
                .filter(|looped| looped.layers.contains(&layer))
                .map(|looped| Part::window(key, looped.window)),
        };
        let layers = config.layers.iter().copied();
        let layers = layers.chain(config.next.then_some(NEXT));
        Self {
            layers: layers.enumerate().map(rows).collect(),
            next: config.next.then(|| NextRows::new(config.dim)),
            notes,
        }
    }
}

impl Parts for Remembered {
    type Notes = NextNotes;

    const BACK: usize = experts::STEP_TOKENS;

    fn notes(&self) -> &NextNotes {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut NextNotes {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        let trunk = self.layers.len() - usize::from(self.next.is_some());
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let read = if l < trunk { next } else { self.notes.read() };
            walk.part(&mut layer.keys, read)?;
            if let Some(index) = &mut layer.index {
                walk.part(index, read)?;
            }
            if let Some(again) = &mut layer.again {
                walk.part(again, read)?;
            }
        }
        match &mut self.next {
            Some(rows) => rows.walk(next, walk),
            None => Ok(()),
        }
    }

    fn beside(&self) -> Bytes {
        self.next.as_ref().map_or(Bytes(0), NextRows::beside)
    }
}
