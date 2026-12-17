//! The indexer: scores a token against one key per compressed position and picks the positions
//! its attention reaches.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, Config};
use crate::deepseek41::kernels::{Blocks, Kernels, Picked, Turn};
use crate::deepseek41::rope::Rope;
use crate::deepseek41::rounding;
use crate::gpu::{Buffer, Gpu, GpuError};
use crate::index::{Exact, IndexHeads, MOST_SCORES, Seen};
use crate::ops::{dot, rms_norm};
use crate::rows::Norm;
use crate::tokens::Position;
use crate::weights::Weights;
use cudarc::driver::CudaSlice;
use std::sync::OnceLock;

/// The weights that turn compressed latents into index keys.
#[derive(Debug)]
pub struct KeyWeights<'a> {
    pub project: Weights<'a>,
    pub norm: Vec<f32>,
}

/// The weights of one layer's indexer.
#[derive(Debug)]
pub struct IndexerWeights<'a> {
    /// Expands the attention's low-rank query to the indexer's heads.
    pub q_b: Weights<'a>,
    /// Projects the input to a weight per head.
    pub proj: Weights<'a>,
    /// Present at layers that compress, which write the index keys.
    pub keys: Option<KeyWeights<'a>>,
}

/// One layer's indexer.
#[derive(Debug)]
pub struct Indexer<'a> {
    weights: IndexerWeights<'a>,
    role: config::Indexer,
    candidates: Option<config::Candidates>,
    heads: usize,
    head_dim: usize,
    top_k: usize,
    ratio: u32,
    rope: Rope,
    rope_dim: usize,
    norm_eps: f32,
    scale: f32,
    /// The index keys' norm on the GPU that runs the indexer, once it has run there.
    norm_on_gpu: OnceLock<Buffer<f32>>,
}

/// Rows each token of a chunk holds on a GPU, `per_token` slots a token, and how many of them.
#[derive(Clone, Debug)]
pub struct GpuLists {
    pub rows: Buffer<u32>,
    pub counts: Buffer<i32>,
    pub per_token: usize,
}

impl GpuLists {
    /// Empty lists of `per_token` slots for `tokens` tokens on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn new(gpu: &Gpu, tokens: usize, per_token: usize) -> Result<Self, GpuError> {
        Ok(Self {
            rows: gpu.zeroed((tokens * per_token).max(1))?,
            counts: gpu.zeroed(tokens.max(1))?,
            per_token,
        })
    }

    /// Lists of `per_token` slots for `tokens` tokens on `gpu`, as they happen to be.
    ///
    /// # Safety
    ///
    /// The work queued next writes each token's count and the rows it counts.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    unsafe fn unwritten(gpu: &Gpu, tokens: usize, per_token: usize) -> Result<Self, GpuError> {
        // SAFETY: the caller writes the counts and the rows they count, the values read.
        unsafe {
            Ok(Self {
                rows: gpu.unwritten((tokens * per_token).max(1))?,
                counts: gpu.unwritten(tokens.max(1))?,
                per_token,
            })
        }
    }

    /// The lists as [`Kernels::key_lists`] reads picks.
    #[must_use]
    pub fn picked(&self) -> Picked<'_> {
        Picked {
            rows: &self.rows,
            counts: &self.counts,
            per_token: self.per_token,
        }
    }

    /// The lists of the last `tokens` tokens alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn keep_last(&mut self, gpu: &Gpu, tokens: usize) -> Result<(), GpuError> {
        let skip = self.counts.len() - tokens;
        self.rows = gpu.suffix(&self.rows, skip * self.per_token)?;
        self.counts = gpu.suffix(&self.counts, skip)?;
        Ok(())
    }

    /// Each token's rows, on the host.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hand them over.
    ///
    /// # Panics
    ///
    /// When a count is negative.
    pub fn download(&self, gpu: &Gpu) -> Result<Vec<Vec<usize>>, GpuError> {
        let (rows, counts) = (gpu.download(&self.rows)?, gpu.download(&self.counts)?);
        let lists = counts.iter().enumerate().map(|(t, &count)| {
            let count = usize::try_from(count).expect("counts are not negative");
            rows[t * self.per_token..][..count]
                .iter()
                .map(|&r| r as usize)
                .collect()
        });
        Ok(lists.collect())
    }
}

/// A chunk's queries to the indexer.
#[derive(Clone, Debug)]
pub struct Queries {
    /// Each token's heads, rotated and rounded through fp4.
    heads: Vec<f32>,
    /// Each token's weight per head.
    weights: Vec<f32>,
    /// Heads per token.
    count: usize,
    head_dim: usize,
}

impl Queries {
    /// Token `t`'s heads and weights.
    #[must_use]
    pub fn token(&self, t: usize) -> (&[f32], &[f32]) {
        let width = self.count * self.head_dim;
        let heads = &self.heads[t * width..(t + 1) * width];
        (heads, &self.weights[t * self.count..(t + 1) * self.count])
    }
}

impl<'a> Indexer<'a> {
    /// Layer `layer`'s indexer.
    ///
    /// # Panics
    ///
    /// When the layer does not index, or the weights do not fit `config`'s sizes and the layer's
    /// role.
    #[must_use]
    pub fn new(weights: IndexerWeights<'a>, config: &Config, layer: usize) -> Self {
        let config::Attention::Compressed {
            ratio,
            compresses,
            indexer: Some(role),
        } = config.layers[layer].attention
        else {
            panic!("layer {layer} does not index");
        };
        let sizes = &config.indexer;
        let fits = |m: &Weights, cols, rows| m.cols() == cols && m.rows() == rows;
        let q_rank = config.attention.q_rank;
        assert!(
            fits(&weights.q_b, q_rank, sizes.heads * sizes.head_dim),
            "q_b: {:?}",
            weights.q_b
        );
        assert!(
            fits(&weights.proj, config.dim, sizes.heads),
            "proj: {:?}",
            weights.proj
        );
        let keys = weights.keys.as_ref();
        let key_fits = |k: &KeyWeights| {
            fits(&k.project, config.attention.head_dim, sizes.head_dim)
                && k.norm.len() == sizes.head_dim
        };
        assert!(keys.is_some_and(key_fits) == compresses, "keys: {keys:?}");
        assert!(
            role == config::Indexer::Plain || sizes.candidates.is_some(),
            "candidates"
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "head counts and widths are small"
        )]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = ((sizes.head_dim as f64).powf(-0.5) * (sizes.heads as f64).powf(-0.5)) as f32;
        Self {
            weights,
            role,
            candidates: sizes.candidates,
            heads: sizes.heads,
            head_dim: sizes.head_dim,
            top_k: sizes.top_k,
            ratio: u32::try_from(ratio).expect("ratios fit in u32"),
            rope: Rope::new(
                config.attention.rope_dim,
                config.rope.compressed_theta,
                Some(&config.rope.yarn),
            ),
            rope_dim: config.attention.rope_dim,
            norm_eps: config.norm_eps,
            scale,
            norm_on_gpu: OnceLock::new(),
        }
    }

    /// [`Indexer::keys`] on the GPU of `kernels`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When this layer writes no index keys.
    pub fn keys_on_gpu(
        &self,
        kernels: &Kernels,
        latents: &CudaSlice<f32>,
        first: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let weights = self.weights.keys.as_ref().expect("a layer that compresses");
        let mut keys = weights.project.apply_on_gpu(gpu, latents)?;
        let norm = match self.norm_on_gpu.get() {
            Some(norm) => norm,
            None => self
                .norm_on_gpu
                .get_or_init(|| gpu.upload(&weights.norm).expect("the GPU holds the norm")),
        };
        let norm = Norm::as_host(norm, self.norm_eps);
        kernels.rows.norm_rows(&mut keys, &norm)?;
        let groups = keys.len() / self.head_dim;
        let ratio = self.ratio as usize;
        let positions = (first..first + groups)
            .map(|g| Position(u32::try_from(g * ratio).expect("positions fit in u32")));
        let rotations = gpu.upload(&self.rope.table_at(positions))?;
        kernels.rope_rows(
            &mut keys,
            &rotations,
            self.head_dim,
            self.rope_dim,
            Turn::Forward,
        )?;
        kernels.fp4_rows(&mut keys, false)?;
        Ok(keys)
    }

    /// [`Indexer::pick`] for the tokens of `x` on the GPU of `kernels`, the first at `start`,
    /// their attention's low-rank queries `low_rank` and their rotations `rotations`, among the
    /// first `count` rows of the index `keys`. A candidate source also gives the blocks it keeps;
    /// a candidate user picks from the `candidates` the source kept.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a candidate user is given no candidates.
    #[expect(
        clippy::too_many_arguments,
        reason = "the queries' inputs and the keys"
    )]
    pub fn pick_on_gpu(
        &self,
        kernels: &Kernels,
        low_rank: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        count: usize,
        start: Position,
        candidates: Option<&GpuLists>,
    ) -> Result<(GpuLists, Option<GpuLists>), GpuError> {
        let gpu = kernels.gpu;
        let tokens = x.len() / self.weights.proj.cols();
        let width = self.heads * self.head_dim;
        let mut heads = self.weights.q_b.apply_on_gpu(gpu, low_rank)?;
        kernels.rope_rows(
            &mut heads,
            rotations,
            self.head_dim,
            self.rope_dim,
            Turn::Forward,
        )?;
        kernels.fp4_rows(&mut heads, false)?;
        let weights = self.weights.proj.apply_on_gpu(gpu, x)?;
        let source = match (self.role, self.candidates) {
            (config::Indexer::CandidateSource, Some(c)) => Some(c),
            _ => None,
        };
        let users = match (self.role, self.candidates) {
            (config::Indexer::Candidates, Some(c)) => Some(c),
            _ => None,
        };
        if count == 0 {
            let kept = source.map(|c| GpuLists::new(gpu, tokens, c.blocks));
            return Ok((GpuLists::new(gpu, tokens, self.top_k)?, kept.transpose()?));
        }
        // SAFETY: the picks below write each token's count and the rows it counts, a launch for
        // each run of tokens, and so do the candidate blocks for the blocks kept.
        let (mut picks, mut kept) = unsafe {
            let kept = source.map(|c| GpuLists::unwritten(gpu, tokens, c.blocks));
            (
                GpuLists::unwritten(gpu, tokens, self.top_k)?,
                kept.transpose()?,
            )
        };
        let shape = IndexHeads {
            count: self.heads,
            dim: self.head_dim,
            scale: self.scale,
            // Both are e2m1 times powers of two.
            exact: Exact::InF16,
        };
        let each = (MOST_SCORES / count).clamp(1, tokens);
        for from in (0..tokens).step_by(each) {
            let to = (from + each).min(tokens);
            let seen = Seen {
                start: Position(start.0 + u32::try_from(from).expect("tokens fit in u32")),
                tokens: to - from,
                ratio: self.ratio as usize,
                keys: count,
            };
            let scores = kernels.index.scores(
                &heads.slice(from * width..to * width),
                &weights.slice(from * self.heads..to * self.heads),
                keys,
                shape,
                seen,
            )?;
            if let (Some(c), Some(kept)) = (source, kept.as_mut()) {
                let (list, counts) = (&mut kept.rows, &mut kept.counts);
                let mut list = list.slice_mut(from * c.blocks..to * c.blocks);
                let mut counts = counts.slice_mut(from..to);
                kernels.candidate_blocks(
                    &scores,
                    seen,
                    c.block_size,
                    c.blocks,
                    &mut list,
                    &mut counts,
                )?;
            }
            let (rows, counts) = (&mut picks.rows, &mut picks.counts);
            let mut rows = rows.slice_mut(from * self.top_k..to * self.top_k);
            let mut counts = counts.slice_mut(from..to);
            match users {
                Some(c) => {
                    let candidates = candidates.expect("the candidate source's blocks");
                    let list = candidates.rows.slice(from * c.blocks..to * c.blocks);
                    let held = candidates.counts.slice(from..to);
                    let blocks = Blocks {
                        list: &list,
                        counts: &held,
                        keep: c.blocks,
                        block: c.block_size,
                    };
                    kernels.index_pick(
                        &scores,
                        seen,
                        Some(blocks),
                        self.top_k,
                        &mut rows,
                        &mut counts,
                    )?;
                }
                None => {
                    kernels.index_pick(&scores, seen, None, self.top_k, &mut rows, &mut counts)?;
                }
            }
        }
        Ok((picks, kept))
    }

    /// The matrices the indexer multiplies with.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let weights = &mut self.weights;
        let keys = weights.keys.as_mut().map(|keys| &mut keys.project);
        [&mut weights.q_b, &mut weights.proj]
            .into_iter()
            .chain(keys)
    }

    /// The index keys of compressed `latents`, the first standing for group `first`: each
    /// normalized, rotated to its group's first position and rounded through fp4.
    ///
    /// # Panics
    ///
    /// When this layer writes no index keys or `latents` are not whole latents.
    #[must_use]
    pub fn keys(&self, latents: &[f32], first: usize) -> Vec<f32> {
        let weights = self.weights.keys.as_ref().expect("a layer that compresses");
        let width = weights.project.cols();
        assert!(latents.len().is_multiple_of(width), "whole latents");
        let mut raw = vec![0.0; latents.len() / width * self.head_dim];
        weights.project.apply(latents, &mut raw);
        let mut keys = vec![0.0; raw.len()];
        let rows = raw
            .chunks_exact(self.head_dim)
            .zip(keys.chunks_exact_mut(self.head_dim));
        for ((raw, key), group) in rows.zip(first..) {
            rms_norm(raw, &weights.norm, self.norm_eps, key);
            let group = u32::try_from(group).expect("positions fit in u32");
            self.rope
                .at(Position(group * self.ratio))
                .apply(&mut key[self.head_dim - self.rope_dim..]);
            rounding::fp4(key);
        }
        keys
    }

    /// The queries of the tokens of `x`, at positions from `start` on, whose attention's low-rank
    /// queries are `low_rank`.
    #[must_use]
    pub fn queries(&self, low_rank: &[f32], x: &[f32], start: Position) -> Queries {
        let tokens = x.len() / self.weights.proj.cols();
        let mut heads = vec![0.0; tokens * self.heads * self.head_dim];
        self.weights.q_b.apply(low_rank, &mut heads);
        for (position, query) in (start.0..).zip(heads.chunks_exact_mut(self.heads * self.head_dim))
        {
            let rotation = self.rope.at(Position(position));
            for head in query.chunks_exact_mut(self.head_dim) {
                rotation.apply(&mut head[self.head_dim - self.rope_dim..]);
            }
            rounding::fp4(query);
        }
        let mut weights = vec![0.0; tokens * self.heads];
        self.weights.proj.apply(x, &mut weights);
        for weight in &mut weights {
            *weight *= self.scale;
        }
        Queries {
            heads,
            weights,
            count: self.heads,
            head_dim: self.head_dim,
        }
    }

    /// The compressed positions, in order, that a token with `query` attends to among the first
    /// `visible` of the index `keys`. A candidate source writes the blocks it keeps to
    /// `candidates`; a candidate user picks from those blocks only.
    #[must_use]
    pub fn pick(
        &self,
        query: (&[f32], &[f32]),
        keys: &[f32],
        visible: usize,
        candidates: &mut Vec<usize>,
    ) -> Vec<usize> {
        let (heads, weights) = query;
        let scores: Vec<f32> = keys[..visible * self.head_dim]
            .chunks_exact(self.head_dim)
            .map(|key| {
                let per_head = heads.chunks_exact(self.head_dim).zip(weights);
                per_head
                    .map(|(head, weight)| dot(head, key).max(0.0) * weight)
                    .sum()
            })
            .collect();
        let allowed: Vec<usize> = match (self.role, self.candidates) {
            (config::Indexer::CandidateSource, Some(c)) => {
                *candidates = candidate_blocks(&scores, c.blocks, c.block_size);
                (0..visible).collect()
            }
            (config::Indexer::Candidates, Some(c)) => candidates
                .iter()
                .flat_map(|block| block * c.block_size..((block + 1) * c.block_size).min(visible))
                .collect(),
            _ => (0..visible).collect(),
        };
        top(&scores, allowed, self.top_k)
    }
}

/// The `keep` blocks of `block_size` scores a later indexer may pick from: the newest, which is
/// still filling, and those with the best scores.
fn candidate_blocks(scores: &[f32], keep: usize, block_size: usize) -> Vec<usize> {
    let blocks = scores.len().div_ceil(block_size);
    if blocks <= keep {
        return (0..blocks).collect();
    }
    let best: Vec<f32> = scores
        .chunks(block_size)
        .map(|block| block.iter().fold(f32::NEG_INFINITY, |max, s| max.max(*s)))
        .collect();
    let newest = blocks - 1;
    let mut kept: Vec<usize> = (0..newest).collect();
    if keep > 1 {
        kept.select_nth_unstable_by(keep - 2, |a, b| best[*b].total_cmp(&best[*a]));
    }
    kept.truncate(keep - 1);
    kept.push(newest);
    kept.sort_unstable();
    kept
}

/// The `k` positions of `allowed` with the highest `scores`, in position order.
fn top(scores: &[f32], mut allowed: Vec<usize>, k: usize) -> Vec<usize> {
    if k < allowed.len() {
        allowed.select_nth_unstable_by(k - 1, |a, b| scores[*b].total_cmp(&scores[*a]));
        allowed.truncate(k);
    }
    allowed.sort_unstable();
    allowed
}
