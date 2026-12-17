//! The compressor: pools each group of `ratio` consecutive tokens into one key, which lets
//! attention reach back past the window.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, Config};
use crate::deepseek41::kernels::{Kernels, Turn};
use crate::deepseek41::rope::{GpuTables, Rope};
use crate::deepseek41::rounding;
use crate::gpu::{Buffer, GpuError, Tokens};
use crate::ops::rms_norm;
use crate::rows::Norm;
use crate::sequence::{Part, Walk};
use crate::tokens::Position;
use crate::weights::Weights;
use std::iter;
use std::sync::OnceLock;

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
    /// The norm on the GPU that runs the compressor, once it has run there.
    norm_on_gpu: OnceLock<Buffer<f32>>,
}

/// The groups a chunk completes on a GPU: their latents, as the indexer reads them, and their
/// keys, as attention reads them.
#[derive(Debug)]
pub struct GpuGroups {
    pub latents: Buffer<f32>,
    pub keys: Buffer<f32>,
    /// The group the first stands for.
    pub first: usize,
}

/// The keys and scores of the tokens of a sequence's unfinished group at one layer.
#[derive(Debug)]
pub struct Pending {
    keys: Part<f32>,
    scores: Part<f32>,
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
    /// An empty group of `ratio` tokens, whose keys are `head_dim` wide.
    #[must_use]
    pub fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            keys: Part::group(head_dim, ratio),
            scores: Part::group(head_dim, ratio),
        }
    }

    /// Shows its parts to `walk`, after `next` positions.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        walk.part(&mut self.keys, next)?;
        walk.part(&mut self.scores, next)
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
            norm_on_gpu: OnceLock::new(),
        }
    }

    /// The tokens of a group.
    #[must_use]
    pub fn ratio(&self) -> usize {
        self.ratio as usize
    }

    /// [`Compressor::compress`] for the tokens of `x` on the GPU of `kernels`; gives the groups
    /// they complete, when they complete any; the groups turn by `tables`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When groups of more than one token have no gate or no `pending`, or positions pass `u32`.
    pub fn compress_on_gpu(
        &self,
        kernels: &Kernels,
        x: Tokens,
        start: Position,
        pending: Option<&mut Pending>,
        tables: &mut GpuTables,
    ) -> Result<Option<GpuGroups>, GpuError> {
        let gpu = kernels.gpu;
        let (width, ratio) = (self.weights.kv.rows(), self.ratio());
        let keys = self.weights.kv.apply_on_gpu(gpu, x)?;
        let mut latents = if ratio == 1 {
            keys
        } else {
            let pending = pending.expect("a group of more than one token");
            let gate = (self.weights.gate.as_ref()).expect("a gate for its scores");
            let keys = pending.keys.joined_with(gpu, start, keys)?;
            let scores = gate.apply_on_gpu(gpu, x)?;
            let scores = pending.scores.joined_with(gpu, start, scores)?;
            let whole = keys.whole();
            let latents = (!whole.is_empty()).then(|| {
                let (keys, scores) = (keys.rows(whole.clone()), scores.rows(whole));
                kernels.pool_groups(&keys, &scores, width, ratio)
            });
            let latents = latents.transpose()?;
            keys.keep(gpu)?;
            scores.keep(gpu)?;
            let Some(latents) = latents else {
                return Ok(None);
            };
            latents
        };
        let groups = latents.len() / width;
        let norm = match self.norm_on_gpu.get() {
            Some(norm) => norm,
            None => self.norm_on_gpu.get_or_init(|| {
                gpu.upload(&self.weights.norm)
                    .expect("the GPU holds the norm")
            }),
        };
        let norm = Norm::as_host(norm, self.norm_eps);
        kernels.rows.norm_rows(&mut latents, &norm)?;
        let first = start.0 as usize / ratio;
        let mut keys = gpu.suffix(&latents, 0)?;
        let start = Position(u32::try_from(first * ratio).expect("positions fit in u32"));
        let rotations = tables.spaced(gpu, &self.rope, start, self.ratio, groups)?;
        kernels.rope_rows(&mut keys, &rotations, width, self.rope_dim, Turn::Forward)?;
        kernels.fp4_rows(&mut keys, true)?;
        Ok(Some(GpuGroups {
            latents,
            keys,
            first,
        }))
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
    /// When `x` is not whole tokens, or groups of more than one token have no `pending`.
    #[must_use]
    pub fn compress(
        &self,
        x: &[f32],
        start: Position,
        pending: Option<&mut Pending>,
    ) -> Vec<Compressed> {
        let (dim, head_dim) = (self.weights.kv.cols(), self.weights.kv.rows());
        assert!(x.len().is_multiple_of(dim), "whole tokens");
        let mut keys = vec![0.0; x.len() / dim * head_dim];
        self.weights.kv.apply(x, &mut keys);
        let firsts = (start.0 / self.ratio..).map(|group| Position(group * self.ratio));
        let Some(gate) = &self.weights.gate else {
            // A group of one token weighs it by exactly one, whatever its score.
            let groups = keys.chunks_exact(head_dim).zip(firsts);
            return groups.map(|(key, first)| self.finish(key, first)).collect();
        };
        let mut scores = vec![0.0; keys.len()];
        gate.apply(x, &mut scores);
        let pending = pending.expect("a group of more than one token");
        let tokens = x.len() / dim;
        let joined = [(&mut pending.keys, &keys), (&mut pending.scores, &scores)];
        let [keys, scores] = joined.map(|(part, new)| {
            let rows = part.joined_on_host(start, tokens);
            let held = rows.len() - new.len();
            rows[held..].copy_from_slice(new);
            &*rows
        });
        let group = self.ratio() * head_dim;
        let groups = keys.chunks_exact(group).zip(scores.chunks_exact(group));
        let compressed = (groups.zip(firsts))
            .map(|((keys, scores), first)| self.finish(&pool(keys, scores, head_dim), first))
            .collect();
        let end = Position(start.0 + u32::try_from(tokens).expect("chunks fit in u32"));
        pending.keys.leave_on_host(end);
        pending.scores.leave_on_host(end);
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

/// Each value of a group's key: its tokens' values of `keys`, each token `head_dim` of them,
/// weighed by a softmax of their `scores`.
fn pool(keys: &[f32], scores: &[f32], head_dim: usize) -> Vec<f32> {
    let slots = keys.len() / head_dim;
    (0..head_dim)
        .map(|d| {
            let scores = || (0..slots).map(|s| scores[s * head_dim + d]);
            let max = scores().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = scores().map(|s| (s - max).exp()).sum();
            let weights = scores().map(|s| (s - max).exp() / total);
            (0..slots)
                .zip(weights)
                .map(|(s, w)| keys[s * head_dim + d] * w)
                .sum()
        })
        .collect()
}
