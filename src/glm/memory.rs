//! What a conversation with GLM-5.4 keeps between its passes.

use super::config::{Config, Layer};
use crate::gpu::GpuError;
use crate::sequence::{self, Part, Parts, STEP, Walk};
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
