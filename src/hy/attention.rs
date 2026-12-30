//! Hy4.1 Flash's attention: the heads of a token share a key for each token before it, which begins with a latent that each
//! head makes its value of. A layer's tokens attend over the last keys, or over groups of them that an indexer picks. A
//! learned sink takes a share of each head's weight, and a gate made of the token scales what its heads give.

pub mod gpu;

use super::config::{AttentionSizes, Config, IndexerSizes, Over};
use super::memory::{Index, LayerRows};
use crate::attention::at::Stands;
use crate::attention::latent;
use crate::attention::per_head::HeadMatrices;
use crate::deepseek41::rope::{Rope, Rotation};
use crate::gpu::{Gpu, GpuError};
use crate::index;
use crate::lookup::given::Places;
use crate::ops::{pool, rms_norm, sigmoid};
use crate::sequence::Part;
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;
use half::f16;
use half::slice::HalfFloatSliceExt;
use std::iter::once;
use std::ops::Range;

/// The weights of a layer's attention.
#[derive(Debug)]
pub struct AttentionWeights<'a> {
    /// To what the queries of all heads and of the indexer are made of, and its norm.
    pub q_a: Weights<'a>,
    pub q_norm: Vec<f32>,
    /// To the queries.
    pub q_b: Weights<'a>,
    /// To the key, and the norm of its latent.
    pub key: Weights<'a>,
    pub latent_norm: Vec<f32>,
    /// From the plain part of each head's query to the width of a latent.
    pub to_latent: HeadMatrices<'a>,
    /// From the latent that each head sums to its output.
    pub from_latent: HeadMatrices<'a>,
    /// By head, the score of its sink.
    pub sinks: Vec<f32>,
    /// To the gate of each value that the heads give.
    pub gate: Weights<'a>,
    pub out: Weights<'a>,
    pub indexer: Option<IndexerWeights<'a>>,
}

/// The weights of the indexer of a layer that picks rows.
#[derive(Debug)]
pub struct IndexerWeights<'a> {
    /// To its queries, from what the attention's are made of.
    pub q: Weights<'a>,
    /// To a token's key, and its norm.
    pub key: Weights<'a>,
    pub key_norm: Vec<f32>,
    /// From a token's key to its part of its group's, and to the scores that weigh each value of the part.
    pub part: Weights<'a>,
    pub score: Weights<'a>,
    /// Added to the scores of a group's tokens, by their place in it.
    pub places: Vec<f32>,
    /// The norm of a group's key.
    pub group_norm: Vec<f32>,
    /// To the weight of each of its heads.
    pub weigh: Weights<'a>,
}

/// A layer's attention.
#[derive(Debug)]
pub struct Attention<'a> {
    weights: AttentionWeights<'a>,
    heads: usize,
    sizes: AttentionSizes,
    indexer: IndexerSizes,
    window: TokenCount,
    norm_eps: f32,
    rope_base: f32,
    rope: Rope,
}

/// The keys that a layer keeps, and the rows of them that one of its tokens attended over.
pub struct Picked<'r> {
    pub rows: &'r mut LayerRows,
    pub picks: &'r [Range<usize>],
}

/// What a pass's tokens attend with, before what they attend over is known.
struct Asking {
    /// What the queries are made of, normed.
    low_rank: Vec<f32>,
    rotations: Vec<Rotation>,
    keys: Vec<f16>,
    queries: Vec<f32>,
}

impl<'a> AttentionWeights<'a> {
    /// The weights in `tensors` whose names begin with `prefix`, of `heads` heads over tokens of `dim` values, without an
    /// indexer.
    ///
    /// # Errors
    ///
    /// [`TensorError`] naming a tensor that is missing or not of the shape the sizes give it.
    pub(super) fn read(
        tensors: &Tensors<'a>,
        prefix: &str,
        (dim, s): (usize, AttentionSizes),
        heads: usize,
    ) -> Result<Self, TensorError> {
        let name = |part: &str| format!("{prefix}.{part}.weight");
        let matrix = |part: &str, cols, rows| tensors.weights(&name(part), cols, rows);
        let floats = |part: &str, width| tensors.floats(&name(part), &[width]);
        let per_head = |part: &str, cols, rows| {
            let each = tensors.stacked_weights(&name(part), cols, rows, heads)?;
            Ok::<_, TensorError>(HeadMatrices::new(each))
        };
        let given = heads * s.output;
        Ok(Self {
            q_a: matrix("attn_q_a", dim, s.query_rank)?,
            q_norm: floats("attn_q_a_norm", s.query_rank)?,
            q_b: matrix("attn_q_b", s.query_rank, heads * s.query)?,
            key: matrix("attn_kv_a_mqa", dim, s.key())?,
            latent_norm: floats("attn_kv_a_norm", s.latent)?,
            to_latent: per_head("attn_k_b", s.plain(), s.latent)?,
            from_latent: per_head("attn_v_b", s.latent, s.output)?,
            sinks: floats("attn_sinks", heads)?,
            gate: matrix("attn_gate", dim, given)?,
            out: matrix("attn_output", given, dim)?,
            indexer: None,
        })
    }
}

impl<'a> Attention<'a> {
    /// The attention of `weights` at layer `layer` of a model of `config`.
    ///
    /// # Panics
    ///
    /// When the weights are not of the sizes of `config`.
    #[must_use]
    pub fn new(weights: AttentionWeights<'a>, config: &Config, layer: usize) -> Self {
        let (sizes, layer) = (config.attention, &config.layers[layer]);
        assert_eq!(weights.key.rows(), sizes.key(), "a key a token");
        assert_eq!(
            weights.q_b.rows(),
            layer.heads * sizes.query,
            "a query a head"
        );
        assert_eq!(weights.sinks.len(), layer.heads, "a sink a head");
        let picks = layer.over == Over::Picks;
        assert!(
            weights.indexer.is_none() || picks,
            "an indexer where it picks"
        );
        Self {
            weights,
            heads: layer.heads,
            sizes,
            indexer: config.indexer,
            window: config.window,
            norm_eps: config.norm_eps,
            rope_base: layer.rope_base,
            rope: Rope::new(sizes.turned, layer.rope_base, None),
        }
    }

    /// The matrices it multiplies with.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let w = &mut self.weights;
        let indexer = w.indexer.iter_mut().flat_map(|i| {
            [
                &mut i.q,
                &mut i.key,
                &mut i.part,
                &mut i.score,
                &mut i.weigh,
            ]
        });
        let shared = [&mut w.q_a, &mut w.q_b, &mut w.key, &mut w.gate, &mut w.out];
        (shared.into_iter())
            .chain(w.to_latent.weights_mut())
            .chain(w.from_latent.weights_mut())
            .chain(indexer)
    }

    /// Readies its matrices for steps on `gpu`, which holds them.
    ///
    /// # Errors
    ///
    /// As [`HeadMatrices::ready_on`].
    pub fn ready_on(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.weights.to_latent.ready_on(gpu)?;
        self.weights.from_latent.ready_on(gpu)
    }

    /// How the heads of `count` tokens turn that stand as `places` says, `apart` positions after each other.
    fn turns(&self, places: &Places, count: usize, apart: usize) -> Vec<Rotation> {
        match places {
            Places::Line(first) => (0..count)
                .map(|n| self.rope.at(Position::after(first + n * apart)))
                .collect(),
            Places::Each(places) => (places.iter())
                .map(|&place| self.rope.among(place, self.sizes.in_turn))
                .collect(),
        }
    }

    /// What the tokens of `x`, which stand as `stands` says, attend with.
    fn asking_in_memory(&self, x: &[f32], stands: &Stands) -> Asking {
        let (w, s) = (&self.weights, self.sizes);
        let tokens = x.len() / w.q_a.cols();
        assert_eq!(x.len(), tokens * w.q_a.cols(), "whole tokens");
        let rotations = self.turns(&stands.tokens, tokens, 1);
        let mut low_rank = applied(&w.q_a, x);
        self.norm(&mut low_rank, &w.q_norm);
        let mut keys = applied(&w.key, x);
        for (key, rotation) in keys.chunks_exact_mut(s.key()).zip(&rotations) {
            let (latent, turned) = key.split_at_mut(s.latent);
            self.norm(latent, &w.latent_norm);
            rotation.apply(turned);
        }
        let keys: Vec<f16> = keys.iter().copied().map(f16::from_f32).collect();
        let queries = self.queries(&low_rank, &rotations);
        Asking {
            low_rank,
            rotations,
            keys,
            queries,
        }
    }

    /// Writes what each token of `x`, which stand as `stands` says, attends to into `out`; `rows` take in the tokens'
    /// own. Gives the rows that each token attended over where the layer picks them.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` is not as long, or the rows have no room for the tokens.
    pub fn forward(
        &self,
        x: &[f32],
        stands: &Stands,
        rows: &mut LayerRows,
        out: &mut [f32],
    ) -> Vec<Vec<Range<usize>>> {
        let (w, s) = (&self.weights, self.sizes);
        let Asking {
            low_rank,
            rotations,
            keys,
            queries,
        } = self.asking_in_memory(x, stands);
        let first = stands.start.0 as usize;
        let mut latents = vec![0.0; rotations.len() * self.heads * s.latent];
        let mut picks = Vec::new();
        match (rows, &w.indexer) {
            (LayerRows::Picked { keys: held, index }, Some(indexer)) => {
                held.put_on_host(first, &keys);
                picks = self.pick(indexer, x, &low_rank, &rotations, index, stands);
                self.attend(&queries, &mut latents, |t, seen| {
                    for rows in &picks[t] {
                        read(held, held.span(rows.start, rows.len() * s.key()), seen);
                    }
                });
            }
            (LayerRows::Window(held), None) => {
                self.attend(&queries, &mut latents, |t, seen| {
                    let slot = held.slot(first + t);
                    held.on_host_mut()[slot].copy_from_slice(&keys[t * s.key()..][..s.key()]);
                    for slot in held.held_slots(first + t) {
                        read(held, slot, seen);
                    }
                });
            }
            _ => panic!("the rows of another layer"),
        }
        self.give(x, &latents, out);
        picks
    }

    /// [`Attention::forward`] over what another layer `picked` for the token before these, and over the tokens' own keys up
    /// to each token's own, which lie behind that layer's.
    ///
    /// # Panics
    ///
    /// As [`Attention::forward`], and when the layer keeps a window.
    pub fn forward_over(&self, x: &[f32], stands: &Stands, picked: Picked, out: &mut [f32]) {
        let Picked { rows, picks } = picked;
        let LayerRows::Picked { keys: held, .. } = rows else {
            panic!("the rows of a layer that picks");
        };
        let (s, first) = (self.sizes, stands.start.0 as usize);
        let asking = self.asking_in_memory(x, stands);
        held.put_on_host(first, &asking.keys);
        let mut latents = vec![0.0; asking.rotations.len() * self.heads * s.latent];
        self.attend(&asking.queries, &mut latents, |t, seen| {
            let own = first..first + t + 1;
            for rows in picks.iter().chain([&own]) {
                read(held, held.span(rows.start, rows.len() * s.key()), seen);
            }
        });
        self.give(x, &latents, out);
    }

    /// Writes what the heads of the tokens `x`, which summed `latents`, give into `out`.
    fn give(&self, x: &[f32], latents: &[f32], out: &mut [f32]) {
        let (w, s) = (&self.weights, self.sizes);
        let mut heads = vec![0.0; latents.len() / s.latent * s.output];
        w.from_latent.apply(latents, &mut heads);
        for (value, gate) in heads.iter_mut().zip(applied(&w.gate, x)) {
            *value *= sigmoid(gate);
        }
        w.out.apply(&heads, out);
    }

    /// Norms each row of `rows`, as wide as `weight`, by it.
    fn norm(&self, rows: &mut [f32], weight: &[f32]) {
        let mut normed = vec![0.0; weight.len()];
        for row in rows.chunks_exact_mut(weight.len()) {
            rms_norm(row, weight, self.norm_eps, &mut normed);
            row.copy_from_slice(&normed);
        }
    }

    /// The query of each head of each token, as wide as a key, from what `low_rank` holds of the tokens.
    fn queries(&self, low_rank: &[f32], rotations: &[Rotation]) -> Vec<f32> {
        let (w, s) = (&self.weights, self.sizes);
        let heads = applied(&w.q_b, low_rank);
        let plain: Vec<f32> = heads
            .chunks_exact(s.query)
            .flat_map(|head| &head[..s.plain()])
            .copied()
            .collect();
        let mut latents = vec![0.0; heads.len() / s.query * s.latent];
        w.to_latent.apply(&plain, &mut latents);
        let mut queries = Vec::with_capacity(heads.len() / s.query * s.key());
        let each = heads
            .chunks_exact(s.query)
            .zip(latents.chunks_exact(s.latent));
        for (i, (head, latent)) in each.enumerate() {
            queries.extend_from_slice(latent);
            queries.extend_from_slice(&head[s.plain()..]);
            let turned = queries.len() - s.turned;
            rotations[i / self.heads].apply(&mut queries[turned..]);
        }
        queries
    }

    /// Each head of `queries` attends over the keys that `keys` gives for its token, into its latent of `out`.
    fn attend(&self, queries: &[f32], out: &mut [f32], mut keys: impl FnMut(usize, &mut Vec<f32>)) {
        let s = self.sizes;
        let each = (queries.chunks_exact(self.heads * s.key()))
            .zip(out.chunks_exact_mut(self.heads * s.latent));
        let mut seen = Vec::new();
        for (t, (query, out)) in each.enumerate() {
            seen.clear();
            keys(t, &mut seen);
            let keys: Vec<&[f32]> = seen.chunks_exact(s.key()).collect();
            latent::attend(query, &keys, &self.weights.sinks, s.scale(), out);
        }
    }

    /// The rows that each token of `x`, which stand as `stands` says, attends over: those of the groups that `indexer`
    /// picks among the whole ones before its own, and those of its own up to itself. `index` takes in the tokens' groups.
    fn pick(
        &self,
        indexer: &IndexerWeights,
        x: &[f32],
        low_rank: &[f32],
        rotations: &[Rotation],
        index: &mut Index,
        stands: &Stands,
    ) -> Vec<Vec<Range<usize>>> {
        let i = self.indexer;
        let turned = i.head_dim - self.sizes.turned;
        self.index(indexer, x, index, stands);
        let first = stands.start.0 as usize;
        let seen = first..first + rotations.len();
        if seen.end <= i.top_k {
            return seen.map(|last| once(0..last + 1).collect()).collect();
        }
        let mut heads = applied(&indexer.q, low_rank);
        for (head, query) in heads.chunks_exact_mut(i.head_dim).enumerate() {
            rotations[head / i.heads].apply(&mut query[turned..]);
        }
        let mut weights = applied(&indexer.weigh, x);
        for weight in &mut weights {
            *weight *= i.scale();
        }
        let tokens = heads
            .chunks_exact(i.heads * i.head_dim)
            .zip(weights.chunks_exact(i.heads));
        let picks = tokens.zip(seen).map(|((heads, weights), last)| {
            let own = last / i.ratio;
            let scores = index::scores(heads, weights, index.groups.first_rows(own));
            let picked = index::top(&scores, (0..own).collect(), i.picked());
            let rows = picked
                .into_iter()
                .map(|group| group * i.ratio..(group + 1) * i.ratio);
            rows.chain(once(own * i.ratio..last + 1)).collect()
        });
        picks.collect()
    }

    /// Takes the tokens of `x`, which stand as `stands` says, into `index`, with a key for each group they complete.
    fn index(&self, indexer: &IndexerWeights, x: &[f32], index: &mut Index, stands: &Stands) {
        let (i, start) = (self.indexer, stands.start);
        let mut keys = applied(&indexer.key, x);
        self.norm(&mut keys, &indexer.key_norm);
        let tokens = keys.len() / i.head_dim;
        let joined = [
            (&mut index.parts, applied(&indexer.part, &keys)),
            (&mut index.scores, applied(&indexer.score, &keys)),
        ];
        let [parts, scores] = joined.map(|(part, new)| {
            let rows = part.joined_on_host(start, tokens);
            let held = rows.len() - new.len();
            rows[held..].copy_from_slice(&new);
            &*rows
        });
        let group = i.ratio * i.head_dim;
        let first = start.0 as usize / i.ratio;
        let each = parts.chunks_exact(group).zip(scores.chunks_exact(group));
        let turns = self.turns(
            &stands.groups,
            (start.0 as usize + tokens) / i.ratio - first,
            i.ratio,
        );
        for ((at, turn), (parts, scores)) in (first..).zip(turns).zip(each) {
            let placed = scores.iter().zip(&indexer.places);
            let scores: Vec<f32> = placed.map(|(score, place)| score + place).collect();
            let mut key = pool(parts, &scores, i.head_dim);
            self.norm(&mut key, &indexer.group_norm);
            let turned = &mut key[i.head_dim - self.sizes.turned..];
            turn.apply(turned);
            index.groups.put_on_host(at, &key);
        }
        let end = Position::after(start.0 as usize + tokens);
        index.parts.leave_on_host(end);
        index.scores.leave_on_host(end);
    }
}

/// The products of each row of `x` with `matrix`.
fn applied(matrix: &Weights, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len() / matrix.cols() * matrix.rows()];
    matrix.apply(x, &mut out);
    out
}

/// Puts the values `span` of `rows` behind those of `to`.
fn read(rows: &Part<f16>, span: Range<usize>, to: &mut Vec<f32>) {
    let from = to.len();
    to.resize(from + span.len(), 0.0);
    rows.on_host()[span].convert_to_f32_slice(&mut to[from..]);
}
