//! The compressor: pools each group of `ratio` consecutive tokens into one key, which lets
//! attention reach back past the window.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, Config};
use crate::deepseek41::kernels::{Kernels, Turn};
use crate::deepseek41::rope::{GpuTables, Rope};
use crate::deepseek41::rounding;
use crate::gpu::{Buffer, Gpu, GpuError, Tokens};
use crate::ops::rms_norm;
use crate::rows::Norm;
use crate::tokens::Position;
use crate::weights::Weights;
use cudarc::driver::CudaSlice;
use std::iter;
use std::ops::Range;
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

/// The keys and scores of a sequence's unfinished group at one layer on a GPU, a row per token.
#[derive(Clone, Debug)]
pub struct GpuPending {
    keys: Buffer<f32>,
    scores: Buffer<f32>,
}

impl GpuPending {
    /// A copy of the group in memory of `gpu` that outlasts passes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy it.
    pub fn copy(&self, gpu: &Gpu) -> Result<Self, GpuError> {
        let kept = |values: &Buffer<f32>| {
            let mut kept = gpu.lasting_zeros(values.len())?;
            gpu.copy_into(&values.slice(..), &mut kept.slice_mut(..))?;
            Ok::<_, GpuError>(kept)
        };
        Ok(Self {
            keys: kept(&self.keys)?,
            scores: kept(&self.scores)?,
        })
    }

    /// A copy of the group in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn save(&self, gpu: &Gpu) -> Result<SavedPending, GpuError> {
        Ok(SavedPending {
            keys: gpu.download(&self.keys)?,
            scores: gpu.download(&self.scores)?,
        })
    }

    /// The group `saved` holds, in memory of `gpu` that outlasts passes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(gpu: &Gpu, saved: &SavedPending) -> Result<Self, GpuError> {
        let lasting = |values: &[f32]| gpu.lasting_upload(values, values.len());
        Ok(Self {
            keys: lasting(&saved.keys)?,
            scores: lasting(&saved.scores)?,
        })
    }

    /// Takes the values of `other`, a group of the same layer.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn copy_from(&mut self, gpu: &Gpu, other: &Self) -> Result<(), GpuError> {
        gpu.copy_into(&other.keys.slice(..), &mut self.keys.slice_mut(..))?;
        gpu.copy_into(&other.scores.slice(..), &mut self.scores.slice_mut(..))
    }
}

/// The rows of keys and scores a pass on a GPU joined to a layer's unfinished group, from the
/// group's first position on, kept to take the group back to any position of the pass.
#[derive(Clone, Debug)]
pub struct GpuRecent {
    from: Position,
    keys: Buffer<f32>,
    scores: Buffer<f32>,
}

impl GpuPending {
    /// Where in `recent`, the rows a layer's last pass joined to its groups of `ratio`, the
    /// group's rows before `to` lie, when they all do.
    fn rows_before(
        &self,
        recent: Option<&GpuRecent>,
        to: Position,
        ratio: usize,
    ) -> Option<Range<usize>> {
        let (held, width) = (to.0 as usize % ratio, self.keys.len() / ratio);
        let recent = recent?;
        let first = (to.0 as usize - held).checked_sub(recent.from.0 as usize)?;
        let rows = (first * width)..((first + held) * width);
        (rows.end <= recent.keys.len()).then_some(rows)
    }

    /// Whether [`GpuPending::take_back`] can take the group back to `to` from `recent`.
    #[must_use]
    pub fn can_take_back(&self, recent: Option<&GpuRecent>, to: Position, ratio: usize) -> bool {
        (to.0 as usize).is_multiple_of(ratio) || self.rows_before(recent, to, ratio).is_some()
    }

    /// Takes the group back to where it stood before `to`, from `recent`, the rows a layer's last
    /// pass joined to its groups of `ratio`; gives whether `recent` holds the group's rows before
    /// `to`, the group left as it is when it does not.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn take_back(
        &mut self,
        gpu: &Gpu,
        recent: Option<&GpuRecent>,
        to: Position,
        ratio: usize,
    ) -> Result<bool, GpuError> {
        if (to.0 as usize).is_multiple_of(ratio) {
            return Ok(true);
        }
        let (Some(rows), Some(recent)) = (self.rows_before(recent, to, ratio), recent) else {
            return Ok(false);
        };
        let held = 0..rows.len();
        gpu.copy_into(
            &recent.keys.slice(rows.clone()),
            &mut self.keys.slice_mut(held.clone()),
        )?;
        gpu.copy_into(&recent.scores.slice(rows), &mut self.scores.slice_mut(held))?;
        Ok(true)
    }
}

/// A sequence's unfinished group at one layer on a GPU, copied to host memory.
#[derive(Clone, Debug)]
pub struct SavedPending {
    keys: Vec<f32>,
    scores: Vec<f32>,
}

impl SavedPending {
    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        (self.keys.len() + self.scores.len()) * size_of::<f32>()
    }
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
            norm_on_gpu: OnceLock::new(),
        }
    }

    /// An empty unfinished group on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn pending_on(&self, gpu: &Gpu) -> Result<GpuPending, GpuError> {
        let len = self.ratio as usize * self.weights.kv.rows();
        Ok(GpuPending {
            keys: gpu.zeros(len)?,
            scores: gpu.zeros(len)?,
        })
    }

    /// [`Compressor::compress`] for the tokens of `x` on the GPU of `kernels`; gives the groups
    /// they complete, when they complete any, and, when `keep` asks and groups hold more than one
    /// token, the rows they joined to the unfinished group; the groups turn by `tables`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When groups of more than one token have no gate, or positions pass `u32`.
    pub fn compress_on_gpu(
        &self,
        kernels: &Kernels,
        x: Tokens,
        start: Position,
        pending: &mut GpuPending,
        tables: &mut GpuTables,
        keep: bool,
    ) -> Result<(Option<GpuGroups>, Option<GpuRecent>), GpuError> {
        let gpu = kernels.gpu;
        let (dim, width) = (self.weights.kv.cols(), self.weights.kv.rows());
        let ratio = self.ratio as usize;
        let held = start.0 as usize % ratio;
        let rows = held + x.len() / dim;
        let (groups, done) = (rows / ratio, rows / ratio * ratio);
        let keys = joined(
            gpu,
            &pending.keys,
            held * width,
            self.weights.kv.apply_on_gpu(gpu, x)?,
        )?;
        let scores = match &self.weights.gate {
            Some(gate) => Some(joined(
                gpu,
                &pending.scores,
                held * width,
                gate.apply_on_gpu(gpu, x)?,
            )?),
            None => None,
        };
        let left = (done * width)..(rows * width);
        if !left.is_empty() {
            gpu.copy_into(
                &keys.slice(left.clone()),
                &mut pending.keys.slice_mut(..left.len()),
            )?;
            if let Some(scores) = &scores {
                gpu.copy_into(
                    &scores.slice(left.clone()),
                    &mut pending.scores.slice_mut(..left.len()),
                )?;
            }
        }
        let from = Position(start.0 - u32::try_from(held).expect("groups fit in u32"));
        let recent = |keys, scores| (keep && ratio > 1).then_some(GpuRecent { from, keys, scores });
        if groups == 0 {
            let scores = scores.expect("a group of more than one token has scores");
            return Ok((None, recent(keys, scores)));
        }
        let (mut latents, recent) = match scores {
            Some(scores) => {
                let latents = kernels.pool_groups(
                    &keys.slice(..done * width),
                    &scores.slice(..done * width),
                    width,
                    ratio,
                )?;
                (latents, recent(keys, scores))
            }
            None if ratio == 1 => (keys, None),
            None => panic!("a group of more than one token has scores"),
        };
        let norm = match self.norm_on_gpu.get() {
            Some(norm) => norm,
            None => self.norm_on_gpu.get_or_init(|| {
                gpu.upload(&self.weights.norm)
                    .expect("the GPU holds the norm")
            }),
        };
        let norm = Norm::as_host(norm, self.norm_eps);
        kernels.rows.norm_rows(&mut latents, &norm)?;
        let first = (start.0 as usize - held) / ratio;
        let mut keys = gpu.suffix(&latents, 0)?;
        let start = Position(u32::try_from(first * ratio).expect("positions fit in u32"));
        let rotations = tables.spaced(gpu, &self.rope, start, self.ratio, groups)?;
        kernels.rope_rows(&mut keys, &rotations, width, self.rope_dim, Turn::Forward)?;
        kernels.fp4_rows(&mut keys, true)?;
        let groups = GpuGroups {
            latents,
            keys,
            first,
        };
        Ok((Some(groups), recent))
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

/// The first `held` floats of `pending`, then `new`, in one buffer on `gpu`.
fn joined(
    gpu: &Gpu,
    pending: &CudaSlice<f32>,
    held: usize,
    new: Buffer<f32>,
) -> Result<Buffer<f32>, GpuError> {
    if held == 0 {
        return Ok(new);
    }
    // SAFETY: the two copies below write each value.
    let mut joined = unsafe { gpu.unwritten(held + new.len()) }?;
    gpu.copy_into(&pending.slice(..held), &mut joined.slice_mut(..held))?;
    gpu.copy_into(&new.slice(..), &mut joined.slice_mut(held..))?;
    Ok(joined)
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
