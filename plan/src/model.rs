//! A mixture-of-experts model as plans see it: its shape and how likely each expert is picked.

use crate::units::{Bytes, Chance, ExpertId, ExpertIndex, Experts, Layer, Layers, Picks};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(test)]
mod tests;

/// The shape of a model's routed experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub layers: Layers,
    /// The experts of the layer with the most.
    pub experts: Experts,
    /// The bytes of the largest expert of each layer.
    pub expert_bytes: Vec<Bytes>,
    /// The bytes of each expert, by `ExpertId::flat`; where none is listed, those of its layer's largest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_bytes: Vec<Bytes>,
    /// The experts each token picks in the layer where it picks the most.
    pub picks: Picks,
    /// How likely each expert is picked against the others of its layer, layer by layer: made up.
    pub chances: Vec<Chance>,
    /// How each layer runs, by `Layer`; where none is listed, each once a cycle.
    #[serde(default)]
    pub types: Vec<LayerType>,
    /// The experts and picks of each layer, by `Layer`; where none is listed, `experts` and `picks` each. An
    /// expert that a layer lacks has no chance.
    #[serde(default)]
    pub own: Vec<Own>,
}

/// The experts of one layer, and how many of them each token picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Own {
    pub experts: Experts,
    pub picks: Picks,
}

/// How a layer runs in a cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// Once, at its item.
    #[default]
    Once,
    /// At its item, and once more as often as it is asked to: a drafter's layer.
    Looped,
    /// Once, at its item, with the experts of that layer before it: one more run of it in the cycle.
    Repeats(Layer),
}

/// What makes a model unusable.
#[derive(Debug, Error, PartialEq)]
pub enum ModelError {
    #[error("{got} pick chances for {want} experts")]
    Chances { got: usize, want: usize },
    #[error("layer {0:?} has a chance that is negative or not a number")]
    Chance(Layer),
    #[error("{got} sizes of experts for {want} layers")]
    Sizes { got: usize, want: usize },
    #[error("{got} experts' own sizes for {want} experts")]
    OwnSizes { got: usize, want: usize },
    #[error("an expert has no bytes, or more than the largest of its layer")]
    Bytes,
    #[error("{got} layer types for {want} layers")]
    Types { got: usize, want: usize },
    #[error("{got} layers' own experts for {want} layers")]
    Own { got: usize, want: usize },
    #[error("layer {0:?} has more experts than any may, or a chance for one it lacks")]
    Lacks(Layer),
    #[error(
        "layer {0:?} repeats one that is not before it or runs otherwise than once, or has experts of its own"
    )]
    Repeats(Layer),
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

/// What each expert of a model of `shape` takes, and which layers run it.
#[derive(Clone, Debug)]
pub(crate) struct Sizes {
    shape: Shape,
    each: Vec<Bytes>,
    /// The layer whose experts each layer runs.
    owners: Vec<Layer>,
    /// The layers that run the experts of each layer, in a cycle's order.
    runs: Vec<Vec<Layer>>,
}

impl Sizes {
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The layer whose experts `layer` runs.
    pub fn owner(&self, layer: Layer) -> Layer {
        self.owners[layer.0 as usize]
    }

    /// The layers that run the experts of `owner`, in a cycle's order.
    pub fn runs(&self, owner: Layer) -> &[Layer] {
        &self.runs[owner.0 as usize]
    }

    /// The bytes of `expert`.
    pub fn of(&self, expert: ExpertId) -> Bytes {
        self.each[expert.flat(self.shape.experts)]
    }
}

impl Model {
    /// How many experts the model has room for, all layers together.
    pub fn count(&self) -> usize {
        self.shape().count()
    }

    /// The bytes of `expert`.
    pub fn bytes(&self, expert: ExpertId) -> Bytes {
        let own = self.own_bytes.get(expert.flat(self.experts)).copied();
        own.unwrap_or(self.expert_bytes[expert.layer.0 as usize])
    }

    /// The bytes of every expert.
    pub(crate) fn sizes(&self) -> Sizes {
        let every = (self.layers.each())
            .flat_map(|layer| (0..self.experts.0).map(move |id| ExpertId::new(layer.0, id)));
        let owners: Vec<Layer> = self.layers.each().map(|layer| self.owner(layer)).collect();
        let mut runs = vec![Vec::new(); owners.len()];
        for (layer, owner) in self.layers.each().zip(&owners) {
            runs[owner.0 as usize].push(layer);
        }
        Sizes {
            shape: self.shape(),
            each: every.map(|expert| self.bytes(expert)).collect(),
            owners,
            runs,
        }
    }

    /// The layer whose experts `layer` runs: the one it repeats, or itself.
    pub fn owner(&self, layer: Layer) -> Layer {
        match self.layer_type(layer) {
            LayerType::Repeats(owner) => owner,
            LayerType::Once | LayerType::Looped => layer,
        }
    }

    /// How many layers of a cycle run the experts of `owner`.
    pub fn runs(&self, owner: Layer) -> usize {
        let layers = self.layers.each();
        layers.filter(|&layer| self.owner(layer) == owner).count()
    }

    /// The chances of the experts of `layer`.
    pub fn chances(&self, layer: Layer) -> &[Chance] {
        let each = self.experts.0 as usize;
        let first = layer.0 as usize * each;
        &self.chances[first..first + each]
    }

    /// How many experts `layer` has, and how many each token picks there.
    pub fn own(&self, layer: Layer) -> Own {
        let own = self.own.get(layer.0 as usize).copied();
        own.unwrap_or(Own {
            experts: self.experts,
            picks: self.picks,
        })
    }

    /// Whether `expert` is one of the model's.
    pub fn has(&self, expert: ExpertId) -> bool {
        self.shape().has(expert) && expert.index.0 < self.own(expert.layer).experts.0
    }

    /// The experts of `layer`.
    pub fn experts_of(&self, layer: Layer) -> impl Iterator<Item = ExpertId> {
        (0..self.own(layer).experts.0).map(move |index| ExpertId {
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

    /// About how often a token picks `expert` each time its layer runs: its share of the layer's chances, times the
    /// picks.
    pub fn heat(&self, expert: ExpertId) -> f64 {
        let chances = self.chances(expert.layer);
        let total: f64 = chances.iter().map(|chance| chance.0).sum();
        let own = chances[expert.index.0 as usize].0;
        if total == 0.0 {
            return 0.0;
        }
        f64::from(self.own(expert.layer).picks.0) * own / total
    }

    /// How `layer` runs.
    pub fn layer_type(&self, layer: Layer) -> LayerType {
        let listed = self.types.get(layer.0 as usize);
        listed.copied().unwrap_or_default()
    }

    /// Fails unless every layer has a chance for each expert, of 0 at least, and a type, unless none has.
    pub fn check(&self) -> Result<(), ModelError> {
        if self.chances.len() != self.count() {
            let (got, want) = (self.chances.len(), self.count());
            return Err(ModelError::Chances { got, want });
        }
        let (got, want) = (self.expert_bytes.len(), self.layers.0 as usize);
        if got != want {
            return Err(ModelError::Sizes { got, want });
        }
        let (got, all) = (self.own_bytes.len(), self.count());
        if got != 0 && got != all {
            return Err(ModelError::OwnSizes { got, want: all });
        }
        let most = |expert: ExpertId| self.expert_bytes[expert.layer.0 as usize];
        let sized = |expert| (Bytes(1)..=most(expert)).contains(&self.bytes(expert));
        if self.expert_bytes.contains(&Bytes(0)) || !self.every().all(sized) {
            return Err(ModelError::Bytes);
        }
        let got = self.types.len();
        if got != 0 && got != want {
            return Err(ModelError::Types { got, want });
        }
        let got = self.own.len();
        if got != 0 && got != want {
            return Err(ModelError::Own { got, want });
        }
        for layer in self.layers.each() {
            let chances = self.chances(layer);
            let lacks = chances.iter().skip(self.own(layer).experts.0 as usize);
            if self.own(layer).experts > self.experts || lacks.into_iter().any(|own| own.0 != 0.0) {
                return Err(ModelError::Lacks(layer));
            }
            let fair = |chance: &Chance| chance.0.is_finite() && chance.0 >= 0.0;
            if !chances.iter().all(fair) {
                return Err(ModelError::Chance(layer));
            }
            if let LayerType::Repeats(owner) = self.layer_type(layer) {
                let once = owner < layer && self.layer_type(owner) == LayerType::Once;
                if !once || self.own(layer).experts.0 > 0 {
                    return Err(ModelError::Repeats(layer));
                }
            }
        }
        Ok(())
    }
}
