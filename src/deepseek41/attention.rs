//! Attention: every query head of a token attends over one shared key, which is also the value,
//! for each recent token in a sliding window and, in compressed layers, for some groups of
//! earlier tokens that an indexer picks.

mod gpu;
#[cfg(test)]
mod tests;

pub use gpu::{DraftBlock, GpuHandoff, Vectors, key_bytes};

use crate::attention::fours;
use crate::deepseek41::compressor::{Compressor, CompressorWeights, Pending};
use crate::deepseek41::config::{self, AttentionSizes, Config};
use crate::deepseek41::indexer::{Indexer, IndexerWeights};
use crate::deepseek41::kernels::Kernels;
use crate::deepseek41::rope::{Rope, Rotation};
use crate::deepseek41::rounding;
use crate::gpu::GpuError;
use crate::ops::{dot, rms_norm};
use crate::rows::RowKernels;
use crate::sequence::{Part, Walk};
use crate::threads::crew;
use crate::tokens::Position;
use crate::weights::Weights;

/// The weights of one layer's attention.
#[derive(Debug)]
pub struct AttentionWeights<'a> {
    /// Projects the input to the low-rank query.
    pub q_a: Weights<'a>,
    pub q_norm: Vec<f32>,
    /// Expands the low-rank query to every head.
    pub q_b: Weights<'a>,
    /// Projects the input to the shared key.
    pub kv: Weights<'a>,
    pub kv_norm: Vec<f32>,
    /// Projects each group of heads to its low-rank output.
    pub out_a: Vec<Weights<'a>>,
    /// Projects the groups' outputs back to the model width.
    pub out_b: Weights<'a>,
    /// A logit per head that takes a share of the attention and gives nothing back.
    pub sinks: Vec<f32>,
}

/// One layer's attention.
#[derive(Debug)]
pub struct Attention<'a> {
    weights: AttentionWeights<'a>,
    layer: usize,
    sizes: AttentionSizes,
    rope: Rope,
    norm_eps: f32,
    scale: f32,
    /// Present at compressed layers.
    reach: Option<Reach<'a>>,
}

/// How a compressed layer reaches past its window.
#[derive(Debug)]
struct Reach<'a> {
    ratio: usize,
    /// The layer whose compressed keys this one reads: itself when it compresses.
    source: usize,
    compressor: Option<Compressor<'a>>,
    indexer: Option<Indexer<'a>>,
}

impl<'a> Reach<'a> {
    /// The reach of layer `layer`, when it is a compressed layer.
    fn new(
        compressor: Option<CompressorWeights<'a>>,
        indexer: Option<IndexerWeights<'a>>,
        config: &Config,
        layer: usize,
    ) -> Option<Self> {
        let config::Attention::Compressed {
            ratio,
            compresses,
            indexer: role,
        } = config.layers[layer].attention
        else {
            assert!(compressor.is_none() && indexer.is_none(), "a window layer");
            return None;
        };
        assert_eq!(compressor.is_some(), compresses, "compressor");
        assert_eq!(indexer.is_some(), role.is_some(), "indexer");
        let compresses_at = |l: &usize| {
            matches!(
                config.layers[*l].attention,
                config::Attention::Compressed {
                    compresses: true,
                    ..
                }
            )
        };
        Some(Self {
            ratio,
            source: (0..=layer)
                .rev()
                .find(compresses_at)
                .expect("a layer that compresses"),
            compressor: compressor.map(|w| Compressor::new(w, config, layer)),
            indexer: indexer.map(|w| Indexer::new(w, config, layer)),
        })
    }
}

/// The compressed keys a thread brings to floats at once.
const READ_AT_ONCE: usize = 32;

/// What a sequence keeps in attention between its passes: each layer's window of keys, and the keys
/// of each layer that compresses.
#[derive(Debug)]
pub struct Memory {
    windows: Vec<Part<f32>>,
    compressed: Vec<Option<CompressedKeys>>,
}

/// What a compressing layer keeps of a sequence: the keys it has written, a row per group, and
/// what it has read of the group it is filling, where groups hold more than one token.
#[derive(Debug)]
struct CompressedKeys {
    pending: Option<Pending>,
    /// What attention reads, in 4 bits.
    keys: Part<u8>,
    /// What indexers read.
    // TODO: hold them in the 4 bits `fp4_rows` rounds them to, 80 bytes a key for 512, which is exact: up to 0.17 ms a token less after 35,540 tokens, and 123 MB (calculated, A40).
    index_keys: Part<f32>,
}

/// What a chunk's tokens hand from a layer to the layers after it.
#[derive(Clone, Debug)]
pub struct Handoff {
    /// Each token's compressed positions, as the last indexer picked them.
    picks: Vec<Vec<usize>>,
    /// Each token's candidate blocks, as the candidate source kept them.
    candidates: Vec<Vec<usize>>,
}

impl Memory {
    /// The memory of a sequence that has read nothing, in a model of `config`.
    #[must_use]
    pub fn new(config: &Config) -> Self {
        let (window, width) = (config.attention.window, config.attention.head_dim);
        let compressed = config.layers.iter().map(|layer| match layer.attention {
            config::Attention::Compressed {
                ratio,
                compresses: true,
                ..
            } => Some(CompressedKeys {
                pending: (ratio > 1).then(|| Pending::new(ratio, width)),
                keys: Part::rows(fours::row_bytes(width), ratio),
                index_keys: Part::rows(config.indexer.head_dim, ratio),
            }),
            _ => None,
        });
        Self {
            windows: (config.layers.iter())
                .map(|_| Part::window(width, window))
                .collect(),
            compressed: compressed.collect(),
        }
    }

    /// Shows its parts to `walk`, after `next` positions.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        for window in &mut self.windows {
            walk.part(window, next)?;
        }
        for layer in self.compressed.iter_mut().flatten() {
            if let Some(pending) = &mut layer.pending {
                pending.walk(next, walk)?;
            }
            walk.part(&mut layer.keys, next)?;
            walk.part(&mut layer.index_keys, next)?;
        }
        Ok(())
    }
}

impl CompressedKeys {
    /// The keys at `picks`, one after another, `head_dim` values each, of a model on the host.
    fn picked(&self, picks: &[usize], head_dim: usize) -> Vec<f32> {
        let (rows, bytes) = (self.keys.on_host(), fours::row_bytes(head_dim));
        let mut keys = vec![0.0; picks.len() * head_dim];
        let each = keys.chunks_mut(READ_AT_ONCE * head_dim);
        crew().for_each(
            each.zip(picks.chunks(READ_AT_ONCE)).collect(),
            |(keys, picks)| {
                for (key, pick) in keys.chunks_exact_mut(head_dim).zip(picks) {
                    fours::read(&rows[pick * bytes..(pick + 1) * bytes], key);
                }
            },
        );
        keys
    }
}

impl Handoff {
    /// Each token's compressed positions, as the last indexer picked them.
    #[must_use]
    pub fn picks(&self) -> &[Vec<usize>] {
        &self.picks
    }

    /// An empty handoff for a chunk of `tokens`.
    #[must_use]
    pub fn new(tokens: usize) -> Self {
        Self {
            picks: vec![Vec::new(); tokens],
            candidates: vec![Vec::new(); tokens],
        }
    }
}

impl<'a> Attention<'a> {
    /// Layer `layer`'s attention, rotating by the frequencies of its kind of layer, with a
    /// compressor at layers that compress and an indexer at layers that index.
    ///
    /// # Panics
    ///
    /// When the weights do not fit `config`'s sizes and the layer's role.
    #[must_use]
    pub fn new(
        weights: AttentionWeights<'a>,
        compressor: Option<CompressorWeights<'a>>,
        indexer: Option<IndexerWeights<'a>>,
        config: &Config,
        layer: usize,
    ) -> Self {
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
        let reach = Reach::new(compressor, indexer, config, layer);
        let handed = config.layers[layer].attention == config::Attention::Handed;
        let rope = if reach.is_some() || handed {
            Rope::new(
                sizes.rope_dim,
                config.rope.compressed_theta,
                Some(&config.rope.yarn),
            )
        } else {
            Rope::new(sizes.rope_dim, config.rope.window_theta, None)
        };
        #[expect(clippy::cast_precision_loss, reason = "head widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (head_dim as f64).powf(-0.5) as f32;
        Self {
            weights,
            layer,
            sizes: sizes.clone(),
            rope,
            norm_eps: config.norm_eps,
            scale,
            reach,
        }
    }

    /// The matrices the layer multiplies with, its compressor's and indexer's among them.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let weights = &mut self.weights;
        let reach = self.reach.iter_mut().flat_map(|reach| {
            let compressor = reach
                .compressor
                .iter_mut()
                .flat_map(Compressor::weights_mut);
            compressor.chain(reach.indexer.iter_mut().flat_map(Indexer::weights_mut))
        });
        let single = [
            &mut weights.q_a,
            &mut weights.q_b,
            &mut weights.kv,
            &mut weights.out_b,
        ];
        single.into_iter().chain(&mut weights.out_a).chain(reach)
    }

    /// Attends the tokens of `x`, at positions from `start` on, in order, each after its key joins
    /// the window; writes each token's output into `out`. A compressed layer also attends to the
    /// groups its indexer picks, or the last indexer picked for the token, as `handoff` carries.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` differs from it in length, `handoff` is not for as many
    /// tokens, or `memory` is not for this model.
    pub fn forward(
        &self,
        x: &[f32],
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
        out: &mut [f32],
    ) {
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
        assert_eq!(handoff.picks.len(), tokens, "a handoff per token");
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

        self.reach_back(x, &low_rank, start, memory, handoff);

        let window = &mut memory.windows[self.layer];
        let mut heads_out = vec![0.0; queries.len()];
        let per_token = queries
            .chunks_exact(heads * head_dim)
            .zip(keys.chunks_exact(head_dim));
        for (t, ((query, key), out)) in per_token
            .zip(heads_out.chunks_exact_mut(heads * head_dim))
            .enumerate()
        {
            let position = start.0 as usize + t;
            let slot = window.slot(position);
            window.on_host_mut()[slot].copy_from_slice(key);
            let picked = self.reach.as_ref().map_or_else(Vec::new, |reach| {
                let cache = memory.compressed[reach.source].as_ref();
                let cache = cache.expect("memory for this model");
                cache.picked(&handoff.picks[t], head_dim)
            });
            let keys: Vec<&[f32]> = window_keys(window, position)
                .chain(picked.chunks_exact(head_dim))
                .collect();
            attend(query, &keys, &self.weights.sinks, self.scale, out);
            for head in out.chunks_exact_mut(head_dim) {
                rotations[t].undo(&mut head[tail..]);
            }
            rounding::fp8(out);
        }
        self.project_out(&heads_out, out);
    }

    /// Writes the key of each token of `x`, at positions from `start` on, into the layer's window
    /// in `memory`, as [`Attention::forward`] writes it.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `memory` is not for this layer's model.
    pub fn remember(&self, x: &[f32], start: Position, memory: &mut Memory) {
        let window = &mut memory.windows[self.layer];
        let keys = self.keys(x, start);
        for (key, position) in keys
            .chunks_exact(self.sizes.head_dim)
            .zip(start.0 as usize..)
        {
            let slot = window.slot(position);
            window.on_host_mut()[slot].copy_from_slice(key);
        }
    }

    /// Attends each token of the block `x`, at positions after `last`, over the layer's window in
    /// `memory` up to `last` and over every key of the block, as a draft stage does; writes each
    /// token's output into `out`.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` differs from it in length, or `memory` is not for this
    /// layer's model.
    pub fn draft(&self, x: &[f32], last: Position, memory: &Memory, out: &mut [f32]) {
        let window = window_keys(&memory.windows[self.layer], last.0 as usize);
        let window: Vec<&[f32]> = window.collect();
        self.draft_over(x, last, &window, out, None);
    }

    /// Attends each token of the block `x`, at positions after `last`, over the keys of `context`
    /// and every key of the block, its products queued on the GPU of `kernels` where its weights
    /// are; writes each token's output into `out`.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` differs from it in length, or the GPU fails.
    pub fn draft_over(
        &self,
        x: &[f32],
        last: Position,
        context: &[&[f32]],
        out: &mut [f32],
        kernels: Option<&Kernels>,
    ) {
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
        let start = Position(last.0 + 1);
        let rotations: Vec<Rotation> = (start.0..)
            .take(x.len() / dim)
            .map(|p| self.rope.at(Position(p)))
            .collect();
        let tail = head_dim - rope_dim;
        // A single token's heads go out whole on the GPU, so only blocks queue there.
        let blocks = rotations.len() > 1;
        let kernels = kernels.filter(|kernels| blocks && self.drafts_on(kernels.gpu));
        let (low_rank, block) = if let Some(kernels) = kernels {
            let (low_rank, keys) = (self.projected_on_gpu(kernels, x)).expect("the GPU projects");
            let low_rank = self.normed(&low_rank, self.weights.q_a.rows(), &self.weights.q_norm);
            (low_rank, self.placed(&keys, start))
        } else {
            let low_rank = self.project_normed(&self.weights.q_a, &self.weights.q_norm, x);
            (low_rank, self.keys(x, start))
        };
        let mut queries = vec![0.0; rotations.len() * heads * head_dim];
        self.weights.q_b.apply(&low_rank, &mut queries);
        let keys: Vec<&[f32]> = (context.iter().copied())
            .chain(block.chunks_exact(head_dim))
            .collect();
        let mut heads_out = vec![0.0; queries.len()];
        let per_token = (queries.chunks_exact_mut(heads * head_dim))
            .zip(heads_out.chunks_exact_mut(heads * head_dim))
            .zip(&rotations);
        for ((query, out), rotation) in per_token {
            for head in query.chunks_exact_mut(head_dim) {
                rotation.apply(&mut head[tail..]);
            }
            attend(query, &keys, &self.weights.sinks, self.scale, out);
            for head in out.chunks_exact_mut(head_dim) {
                rotation.undo(&mut head[tail..]);
            }
            // On the GPU the heads round in the out projection's queue.
            if kernels.is_none() {
                rounding::fp8(out);
            }
        }
        if let Some(kernels) = kernels {
            let projected = self.project_out_from(kernels, &heads_out);
            out.copy_from_slice(&projected.expect("the GPU projects"));
        } else {
            self.project_out(&heads_out, out);
        }
    }

    /// The keys a draft reads at this layer after `last`: the window's up to `last`, oldest first,
    /// then the compressed keys the layer reads at `picks`; from the GPU of `kernels` when the keys
    /// are there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hand the keys over.
    ///
    /// # Panics
    ///
    /// When `memory` is not for this layer's model or a pick is past its compressed keys.
    pub fn context(
        &self,
        memory: &Memory,
        last: Position,
        picks: &[usize],
        kernels: Option<&RowKernels>,
    ) -> Result<Vec<f32>, GpuError> {
        let head_dim = self.sizes.head_dim;
        let source = self.reach.as_ref().map(|reach| reach.source);
        if let Some(kernels) = kernels {
            return memory.context_on_gpu(kernels, self.layer, source, last, picks);
        }
        let window = window_keys(&memory.windows[self.layer], last.0 as usize);
        let mut context: Vec<f32> = window.flatten().copied().collect();
        if let Some(source) = source {
            let compressed = memory.compressed[source].as_ref().expect("keys");
            context.extend(compressed.picked(picks, head_dim));
        }
        Ok(context)
    }

    /// Each token's key of `x`, at positions from `start` on, rotated and rounded as a window
    /// holds it.
    fn keys(&self, x: &[f32], start: Position) -> Vec<f32> {
        let mut raw = vec![0.0; x.len() / self.weights.kv.cols() * self.weights.kv.rows()];
        self.weights.kv.apply(x, &mut raw);
        self.placed(&raw, start)
    }

    /// The keys `raw` projects to, at positions from `start` on, normed, rotated and rounded as a
    /// window holds them.
    fn placed(&self, raw: &[f32], start: Position) -> Vec<f32> {
        let AttentionSizes {
            head_dim, rope_dim, ..
        } = self.sizes;
        let mut keys = self.normed(raw, self.weights.kv.rows(), &self.weights.kv_norm);
        for (key, position) in keys.chunks_exact_mut(head_dim).zip(start.0..) {
            self.rope
                .at(Position(position))
                .apply(&mut key[head_dim - rope_dim..]);
            rounding::fp8(key);
        }
        keys
    }

    /// Feeds the chunk `x` to the compressor where the layer compresses, and has its indexer pick
    /// each token's compressed positions into `handoff` where it indexes.
    fn reach_back(
        &self,
        x: &[f32],
        low_rank: &[f32],
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
    ) {
        let Some(reach) = &self.reach else {
            return;
        };
        if let Some(compressor) = &reach.compressor {
            let cache = memory.compressed[self.layer]
                .as_mut()
                .expect("memory for this model");
            self.compress(compressor, x, start, cache);
        }
        let Some(indexer) = &reach.indexer else {
            return;
        };
        let queries = indexer.queries(low_rank, x, start);
        let cache = memory.compressed[reach.source]
            .as_ref()
            .expect("memory for this model");
        // As many rows as the chunk's last token sees.
        let end = start.0 as usize + handoff.picks.len();
        let index_keys = cache.index_keys.first_rows(end / reach.ratio);
        let per_token = handoff.picks.iter_mut().zip(&mut handoff.candidates);
        for (t, (picks, candidates)) in per_token.enumerate() {
            // A group is visible once its last token has passed.
            let visible = (start.0 as usize + t + 1) / reach.ratio;
            *picks = if visible == 0 {
                Vec::new()
            } else {
                indexer.pick(queries.token(t), index_keys, visible, candidates)
            };
        }
    }

    /// Feeds a chunk to the compressor and keeps the keys of the groups it completes.
    fn compress(
        &self,
        compressor: &Compressor,
        x: &[f32],
        start: Position,
        cache: &mut CompressedKeys,
    ) {
        let made = compressor.compress(x, start, cache.pending.as_mut());
        if made.is_empty() {
            return;
        }
        let first = start.0 as usize / compressor.ratio();
        let latents: Vec<f32> = made.iter().flat_map(|c| c.latent.iter().copied()).collect();
        for (group, made) in (first..).zip(&made) {
            let mut key = vec![0; fours::row_bytes(made.key.len())];
            fours::write(&made.key, &mut key);
            cache.keys.put_on_host(group, &key);
        }
        let indexer = self.reach.as_ref().and_then(|r| r.indexer.as_ref());
        let indexer = indexer.expect("layers that compress index");
        (cache.index_keys).put_on_host(first, &indexer.keys(&latents, first));
    }

    /// `matrix · x` for each token, each row normalized and scaled by `weight`.
    fn project_normed(&self, matrix: &Weights, weight: &[f32], x: &[f32]) -> Vec<f32> {
        let rows = matrix.rows();
        let mut raw = vec![0.0; x.len() / matrix.cols() * rows];
        matrix.apply(x, &mut raw);
        self.normed(&raw, rows, weight)
    }

    /// Each row of `raw`, `rows` long, normed by `weight`.
    fn normed(&self, raw: &[f32], rows: usize, weight: &[f32]) -> Vec<f32> {
        let mut normed = vec![0.0; raw.len()];
        for (raw, normed) in raw.chunks_exact(rows).zip(normed.chunks_exact_mut(rows)) {
            rms_norm(raw, weight, self.norm_eps, normed);
        }
        normed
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

/// The keys of `window` that a token at `position` attends to, oldest first, once its own is in.
fn window_keys(window: &Part<f32>, position: usize) -> impl Iterator<Item = &[f32]> {
    let keys = window.on_host();
    window.held_slots(position).map(|slot| &keys[slot])
}

/// Each head of `query`, a head a sink, attends over `keys`, its scores scaled by `scale`, with its
/// sink taking a share of the weight.
pub(crate) fn attend(query: &[f32], keys: &[&[f32]], sinks: &[f32], scale: f32, out: &mut [f32]) {
    let head_dim = out.len() / sinks.len();
    let heads = out.chunks_mut(head_dim).zip(query.chunks(head_dim));
    crew().for_each(heads.zip(sinks).collect(), |((out, query), sink)| {
        let scores: Vec<f32> = keys.iter().map(|key| dot(query, key) * scale).collect();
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
