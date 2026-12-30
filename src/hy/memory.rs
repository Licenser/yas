//! What a conversation with Hy4.1 Flash keeps between its passes.

use super::config::{Config, Over};
use crate::gpu::GpuError;
use crate::ngram::Lookback;
use crate::sequence::{self, Part, Parts, STEP, Walk};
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
