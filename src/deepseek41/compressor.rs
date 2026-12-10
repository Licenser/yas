//! The compressor: pools each group of `ratio` consecutive tokens into one key, which lets
//! attention reach back past the window.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, Config};
use crate::deepseek41::rope::Rope;
use crate::deepseek41::rounding;
use crate::ops::rms_norm;
use crate::tokens::Position;
use crate::weights::Weights;
use std::iter;

/// The weights of one layer's compressor.
#[derive(Debug)]
pub struct CompressorWeights<'a> {
    /// Projects a token to its part of the group's key.
    pub kv: Weights<'a>,
    /// Projects a token to the scores that weigh each value of its part; present when a group
    /// holds more than one token.
    pub gate: Option<Weights<'a>>,
    pub norm: Vec<f32>,
}

/// One layer's compressor.
#[derive(Debug)]
pub struct Compressor<'a> {
    weights: CompressorWeights<'a>,
    ratio: u32,
    rope: Rope,
    rope_dim: usize,
    norm_eps: f32,
}

/// The parts of a sequence's unfinished group at one layer, a slot per token.
#[derive(Clone, Debug)]
pub struct Pending {
    keys: Vec<f32>,
    scores: Vec<f32>,
    head_dim: usize,
}

/// A group's compressed key.
#[derive(Clone, Debug, PartialEq)]
pub struct Compressed {
    /// The pooled group, normalized, as the indexer reads it.
    pub latent: Vec<f32>,
    /// The latent rotated to the group's first position and rounded through fp4, as attention
    /// reads it.
    pub key: Vec<f32>,
}

impl Pending {
    #[must_use]
    pub fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            keys: vec![0.0; ratio * head_dim],
            scores: vec![0.0; ratio * head_dim],
            head_dim,
        }
    }
}

impl<'a> Compressor<'a> {
    /// Layer `layer`'s compressor.
    ///
    /// # Panics
    ///
    /// When the layer compresses no keys or the weights do not fit `config`'s sizes.
    #[must_use]
    pub fn new(weights: CompressorWeights<'a>, config: &Config, layer: usize) -> Self {
        let config::Attention::Compressed {
            ratio,
            compresses: true,
            ..
        } = config.layers[layer].attention
        else {
            panic!("layer {layer} compresses no keys");
        };
        let head_dim = config.attention.head_dim;
        let fits = |m: &Weights| m.cols() == config.dim && m.rows() == head_dim;
        assert!(fits(&weights.kv), "kv: {:?}", weights.kv);
        assert!(
            weights.gate.as_ref().is_some_and(fits) == (ratio > 1),
            "gate: {:?}",
            weights.gate
        );
        assert_eq!(weights.norm.len(), head_dim, "norm");
        let rope = &config.rope;
        Self {
            weights,
            ratio: u32::try_from(ratio).expect("ratios fit in u32"),
            rope: Rope::new(
                config.attention.rope_dim,
                rope.compressed_theta,
                Some(&rope.yarn),
            ),
            rope_dim: config.attention.rope_dim,
            norm_eps: config.norm_eps,
        }
    }

    /// The matrices the compressor multiplies with.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        iter::once(&mut self.weights.kv).chain(self.weights.gate.as_mut())
    }

    /// Feeds the tokens of `x`, at positions from `start` on, into the `pending` group; returns the
    /// keys of the groups they complete.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `pending` was made for other sizes.
    #[must_use]
    pub fn compress(&self, x: &[f32], start: Position, pending: &mut Pending) -> Vec<Compressed> {
        let (dim, head_dim) = (self.weights.kv.cols(), self.weights.kv.rows());
        assert!(x.len().is_multiple_of(dim), "whole tokens");
        assert_eq!(
            pending.keys.len(),
            self.ratio as usize * head_dim,
            "pending sizes"
        );
        let mut keys = vec![0.0; x.len() / dim * head_dim];
        self.weights.kv.apply(x, &mut keys);
        // A group of one token weighs it by exactly one, whatever its score.
        let mut scores = vec![0.0; keys.len()];
        if let Some(gate) = &self.weights.gate {
            gate.apply(x, &mut scores);
        }
        let tokens = keys
            .chunks_exact(head_dim)
            .zip(scores.chunks_exact(head_dim));
        let mut compressed = Vec::new();
        for (position, (key, score)) in (start.0..).zip(tokens) {
            let slot = (position % self.ratio) as usize * head_dim;
            pending.keys[slot..slot + head_dim].copy_from_slice(key);
            pending.scores[slot..slot + head_dim].copy_from_slice(score);
            if (position + 1).is_multiple_of(self.ratio) {
                compressed.push(self.finish(&pending.pool(), Position(position + 1 - self.ratio)));
            }
        }
        compressed
    }

    /// Normalizes a pooled group, and rotates and rounds the key of a group starting at `first`.
    fn finish(&self, pooled: &[f32], first: Position) -> Compressed {
        let mut latent = vec![0.0; pooled.len()];
        rms_norm(pooled, &self.weights.norm, self.norm_eps, &mut latent);
        let mut key = latent.clone();
        let tail = key.len() - self.rope_dim;
        self.rope.at(first).apply(&mut key[tail..]);
        rounding::fp4_fine(&mut key);
        Compressed { latent, key }
    }
}

impl Pending {
    /// Each value of the group's key: its slots' values weighed by a softmax of their scores.
    fn pool(&self) -> Vec<f32> {
        let slots = self.keys.len() / self.head_dim;
        (0..self.head_dim)
            .map(|d| {
                let scores = || (0..slots).map(|s| self.scores[s * self.head_dim + d]);
                let max = scores().fold(f32::NEG_INFINITY, f32::max);
                let total: f32 = scores().map(|s| (s - max).exp()).sum();
                let weights = scores().map(|s| (s - max).exp() / total);
                (0..slots)
                    .zip(weights)
                    .map(|(s, w)| self.keys[s * self.head_dim + d] * w)
                    .sum()
            })
            .collect()
    }
}
