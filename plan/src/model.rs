//! A mixture-of-experts model as plans see it: its shape and how likely each expert is picked.

use crate::units::{Bytes, Chance, ExpertId, ExpertIndex, Experts, Layer, Layers, Picks};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The shape of a model's routed experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub layers: Layers,
    /// The experts of each layer.
    pub experts: Experts,
    /// The bytes of an expert of each layer.
    pub expert_bytes: Vec<Bytes>,
    /// The experts each token picks in each layer.
    pub picks: Picks,
    /// How likely each expert is picked against the others of its layer, layer by layer: made up.
    pub chances: Vec<Chance>,
}

/// What makes a model unusable.
#[derive(Debug, Error, PartialEq)]
pub enum ModelError {
    #[error("{got} pick chances for {want} experts")]
    Chances { got: usize, want: usize },
    #[error("layer {0:?} has a chance that is negative or not a number")]
    Chance(Layer),
    #[error("layer {0:?} has fewer experts with a chance than a token picks")]
    TooFew(Layer),
    #[error("{got} sizes of experts for {want} layers")]
    Sizes { got: usize, want: usize },
    #[error("an expert has no bytes")]
    Empty,
}

/// How many layers a model has, and how many experts each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub layers: Layers,
    pub experts: Experts,
}

impl Shape {
    /// How many experts there are, all layers together.
    pub fn count(self) -> usize {
        self.layers.0 as usize * self.experts.0 as usize
    }

    /// Whether `expert` is one of them.
    pub fn has(self, expert: ExpertId) -> bool {
        expert.layer.0 < self.layers.0 && expert.index.0 < self.experts.0
    }
}

impl Model {
    /// How many experts the model has, all layers together.
    pub fn count(&self) -> usize {
        self.shape().count()
    }

    /// The bytes of `expert`.
    pub fn bytes(&self, expert: ExpertId) -> Bytes {
        self.expert_bytes[expert.layer.0 as usize]
    }

    /// The chances of the experts of `layer`.
    pub fn chances(&self, layer: Layer) -> &[Chance] {
        let each = self.experts.0 as usize;
        let first = layer.0 as usize * each;
        &self.chances[first..first + each]
    }

    /// The experts of `layer`.
    pub fn experts_of(&self, layer: Layer) -> impl Iterator<Item = ExpertId> {
        (0..self.experts.0).map(move |index| ExpertId {
            layer,
            index: ExpertIndex(index),
        })
    }

    /// Every expert, layer by layer.
    pub fn every(&self) -> impl Iterator<Item = ExpertId> {
        self.layers.each().flat_map(|layer| self.experts_of(layer))
    }

    pub fn shape(&self) -> Shape {
        Shape {
            layers: self.layers,
            experts: self.experts,
        }
    }

    /// About how often a token picks `expert`: its share of its layer's chances, times the picks.
    pub fn heat(&self, expert: ExpertId) -> f64 {
        let chances = self.chances(expert.layer);
        let total: f64 = chances.iter().map(|chance| chance.0).sum();
        let own = chances[expert.index.0 as usize].0;
        f64::from(self.picks.0) * own / total
    }

    /// Fails unless every layer has a chance for each expert and enough experts to pick.
    pub fn check(&self) -> Result<(), ModelError> {
        if self.chances.len() != self.count() {
            let (got, want) = (self.chances.len(), self.count());
            return Err(ModelError::Chances { got, want });
        }
        let (got, want) = (self.expert_bytes.len(), self.layers.0 as usize);
        if got != want {
            return Err(ModelError::Sizes { got, want });
        }
        if self.expert_bytes.contains(&Bytes(0)) {
            return Err(ModelError::Empty);
        }
        for layer in self.layers.each() {
            let chances = self.chances(layer);
            let fair = |chance: &Chance| chance.0.is_finite() && chance.0 >= 0.0;
            if !chances.iter().all(fair) {
                return Err(ModelError::Chance(layer));
            }
            let some = chances.iter().filter(|chance| chance.0 > 0.0).count();
            if some < self.picks.0 as usize {
                return Err(ModelError::TooFew(layer));
            }
        }
        Ok(())
    }
}
