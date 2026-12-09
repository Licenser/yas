//! Attention: every query head of a token attends over one shared key, which is also the value,
//! for each recent token in a sliding window.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{self, AttentionSizes, Config};
use crate::deepseek41::rope::{Rope, Rotation};
use crate::deepseek41::rounding;
use crate::matrix::Matrix;
use crate::ops::{dot, rms_norm};
use crate::tokens::Position;
use rayon::prelude::*;

/// The weights of one layer's attention.
#[derive(Debug)]
pub struct AttentionWeights<'a> {
    /// Projects the input to the low-rank query.
    pub q_a: Matrix<'a>,
    pub q_norm: Vec<f32>,
    /// Expands the low-rank query to every head.
    pub q_b: Matrix<'a>,
    /// Projects the input to the shared key.
    pub kv: Matrix<'a>,
    pub kv_norm: Vec<f32>,
    /// Projects each group of heads to its low-rank output.
    pub out_a: Vec<Matrix<'a>>,
    /// Projects the groups' outputs back to the model width.
    pub out_b: Matrix<'a>,
    /// A logit per head that takes a share of the attention and gives nothing back.
    pub sinks: Vec<f32>,
}

/// One layer's attention.
#[derive(Debug)]
pub struct Attention<'a> {
    weights: AttentionWeights<'a>,
    sizes: AttentionSizes,
    rope: Rope,
    norm_eps: f32,
    scale: f32,
}

/// The keys of a sequence's last `window` tokens at one layer, in a ring.
#[derive(Clone, Debug)]
pub struct Window {
    keys: Vec<f32>,
    head_dim: usize,
}

impl Window {
    #[must_use]
    pub fn new(sizes: &AttentionSizes) -> Self {
        Self {
            keys: vec![0.0; sizes.window * sizes.head_dim],
            head_dim: sizes.head_dim,
        }
    }

    fn slot(&mut self, position: usize) -> &mut [f32] {
        let slots = self.keys.len() / self.head_dim;
        let start = position % slots * self.head_dim;
        &mut self.keys[start..start + self.head_dim]
    }

    /// The keys a token at `position` attends to, oldest first, once its own is in.
    fn keys(&self, position: usize) -> impl Iterator<Item = &[f32]> {
        let slots = self.keys.len() / self.head_dim;
        let first = (position + 1).saturating_sub(slots);
        (first..=position).map(move |p| &self.keys[p % slots * self.head_dim..][..self.head_dim])
    }
}

impl<'a> Attention<'a> {
    /// Layer `layer`'s attention, rotating by the frequencies of its kind of layer.
    ///
    /// # Panics
    ///
    /// When the weights do not fit `config`'s sizes.
    #[must_use]
    pub fn new(weights: AttentionWeights<'a>, config: &Config, layer: usize) -> Self {
        let sizes = &config.attention;
        let (heads, head_dim, rank) = (sizes.heads, sizes.head_dim, sizes.out_rank);
        let shapes = [
            (
                "q_a",
                weights.q_a.cols(),
                weights.q_a.rows(),
                config.dim,
                sizes.q_rank,
            ),
            (
                "q_b",
                weights.q_b.cols(),
                weights.q_b.rows(),
                sizes.q_rank,
                heads * head_dim,
            ),
            (
                "kv",
                weights.kv.cols(),
                weights.kv.rows(),
                config.dim,
                head_dim,
            ),
            (
                "out_b",
                weights.out_b.cols(),
                weights.out_b.rows(),
                sizes.out_groups * rank,
                config.dim,
            ),
        ];
        for (name, cols, rows, want_cols, want_rows) in shapes {
            assert!(
                cols == want_cols && rows == want_rows,
                "{name} is {rows}×{cols}"
            );
        }
        let group_width = heads * head_dim / sizes.out_groups;
        assert_eq!(weights.out_a.len(), sizes.out_groups, "out_a groups");
        assert!(
            weights
                .out_a
                .iter()
                .all(|m| m.cols() == group_width && m.rows() == rank),
            "out_a"
        );
        assert_eq!(weights.q_norm.len(), sizes.q_rank, "q_norm");
        assert_eq!(weights.kv_norm.len(), head_dim, "kv_norm");
        assert_eq!(weights.sinks.len(), heads, "sinks");
        let rope = match config.layers[layer].attention {
            config::Attention::Window => Rope::new(sizes.rope_dim, config.rope.window_theta, None),
            config::Attention::Compressed { .. } => Rope::new(
                sizes.rope_dim,
                config.rope.compressed_theta,
                Some(&config.rope.yarn),
            ),
        };
        #[expect(clippy::cast_precision_loss, reason = "head widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (head_dim as f64).powf(-0.5) as f32;
        Self {
            weights,
            sizes: sizes.clone(),
            rope,
            norm_eps: config.norm_eps,
            scale,
        }
    }

    /// Attends the tokens of `x`, at positions from `start` on, in order, each after its key joins
    /// the `window`; writes each token's output into `out`.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` differs from it in length.
    pub fn forward(&self, x: &[f32], start: Position, window: &mut Window, out: &mut [f32]) {
        let AttentionSizes {
            heads,
            head_dim,
            rope_dim,
            ..
        } = self.sizes;
        let dim = self.weights.q_a.cols();
        assert!(
            x.len().is_multiple_of(dim) && out.len() == x.len(),
            "whole tokens"
        );
        let tokens = x.len() / dim;
        let rotations: Vec<Rotation> = (start.0..)
            .take(tokens)
            .map(|p| self.rope.at(Position(p)))
            .collect();
        let tail = head_dim - rope_dim;

        let low_rank = self.project_normed(&self.weights.q_a, &self.weights.q_norm, x);
        let mut queries = vec![0.0; tokens * heads * head_dim];
        self.weights.q_b.apply(&low_rank, &mut queries);
        let mut keys = self.project_normed(&self.weights.kv, &self.weights.kv_norm, x);
        let per_token = queries
            .chunks_exact_mut(heads * head_dim)
            .zip(keys.chunks_exact_mut(head_dim));
        for ((query, key), rotation) in per_token.zip(&rotations) {
            for head in query.chunks_exact_mut(head_dim) {
                rotation.apply(&mut head[tail..]);
            }
            rotation.apply(&mut key[tail..]);
            rounding::fp8(key);
        }

        let mut heads_out = vec![0.0; queries.len()];
        let per_token = queries
            .chunks_exact(heads * head_dim)
            .zip(keys.chunks_exact(head_dim));
        for (t, ((query, key), out)) in per_token
            .zip(heads_out.chunks_exact_mut(heads * head_dim))
            .enumerate()
        {
            let position = start.0 as usize + t;
            window.slot(position).copy_from_slice(key);
            let keys: Vec<&[f32]> = window.keys(position).collect();
            self.attend(query, &keys, out);
            for head in out.chunks_exact_mut(head_dim) {
                rotations[t].undo(&mut head[tail..]);
            }
            rounding::fp8(out);
        }
        self.project_out(&heads_out, out);
    }

    /// `matrix · x` for each token, each row normalized and scaled by `weight`.
    fn project_normed(&self, matrix: &Matrix, weight: &[f32], x: &[f32]) -> Vec<f32> {
        let rows = matrix.rows();
        let mut raw = vec![0.0; x.len() / matrix.cols() * rows];
        matrix.apply(x, &mut raw);
        let mut normed = vec![0.0; raw.len()];
        for (raw, normed) in raw.chunks_exact(rows).zip(normed.chunks_exact_mut(rows)) {
            rms_norm(raw, weight, self.norm_eps, normed);
        }
        normed
    }

    /// Each head of `query` attends over `keys`, with its sink taking a share of the weight.
    fn attend(&self, query: &[f32], keys: &[&[f32]], out: &mut [f32]) {
        let head_dim = self.sizes.head_dim;
        let heads = out.par_chunks_mut(head_dim).zip(query.par_chunks(head_dim));
        heads
            .zip(&self.weights.sinks)
            .for_each(|((out, query), sink)| {
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|key| dot(query, key) * self.scale)
                    .collect();
                let max = scores.iter().fold(f32::NEG_INFINITY, |max, s| max.max(*s));
                out.fill(0.0);
                let mut total = 0.0;
                for (key, score) in keys.iter().zip(&scores) {
                    let weight = (score - max).exp();
                    total += weight;
                    for (out, value) in out.iter_mut().zip(*key) {
                        *out += weight * value;
                    }
                }
                total += (sink - max).exp();
                for out in out {
                    *out /= total;
                }
            });
    }

    /// Projects each group of heads to its low rank, then all groups back to the model width.
    fn project_out(&self, heads_out: &[f32], out: &mut [f32]) {
        let AttentionSizes {
            heads,
            head_dim,
            out_groups,
            out_rank,
            ..
        } = self.sizes;
        let tokens = heads_out.len() / (heads * head_dim);
        let width = heads * head_dim / out_groups;
        let mut grouped = vec![0.0; tokens * out_groups * out_rank];
        let mut part = vec![0.0; tokens * width];
        let mut low_rank = vec![0.0; tokens * out_rank];
        for (g, matrix) in self.weights.out_a.iter().enumerate() {
            for (part, token) in part
                .chunks_exact_mut(width)
                .zip(heads_out.chunks_exact(heads * head_dim))
            {
                part.copy_from_slice(&token[g * width..(g + 1) * width]);
            }
            matrix.apply(&part, &mut low_rank);
            for (low_rank, token) in low_rank
                .chunks_exact(out_rank)
                .zip(grouped.chunks_exact_mut(out_groups * out_rank))
            {
                token[g * out_rank..(g + 1) * out_rank].copy_from_slice(low_rank);
            }
        }
        self.weights.out_b.apply(&grouped, out);
    }
}
