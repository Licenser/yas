//! The indexer: scores a token against one key per compressed position and picks the positions
//! its attention reaches.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, Config};
use crate::deepseek41::rope::Rope;
use crate::deepseek41::rounding;
use crate::ops::{dot, rms_norm};
use crate::tokens::Position;
use crate::weights::Weights;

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
        }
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
