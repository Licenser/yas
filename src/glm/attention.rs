//! GLM-5.4's attention: the heads of a token share a key for each token before it, which begins with a latent that each
//! head makes its value of. Among many tokens an indexer picks those to attend over, for its layer and the ones after it.
//! In a layer's second run they also attend over the latest keys of that run.

pub(super) mod gpu;

use super::config::{Config, IndexerSizes, LatentSizes};
use super::memory::LayerRows;
use crate::attention::latent;
use crate::attention::per_head::HeadMatrices;
use crate::deepseek41::rope::{Rope, Rotation};
use crate::gpu::{Gpu, GpuError};
use crate::index;
use crate::ops::{layer_norm, rms_norm};
use crate::sequence::Part;
use crate::tokens::Position;
use crate::weights::Weights;
use half::f16;
use half::slice::HalfFloatSliceExt;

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
    pub out: Weights<'a>,
    pub indexer: Option<IndexerWeights<'a>>,
}

/// The weights of the indexer of a layer that picks rows.
#[derive(Debug)]
pub struct IndexerWeights<'a> {
    /// To its queries, from what the attention's are made of.
    pub q: Weights<'a>,
    pub key: Weights<'a>,
    /// The scale and the shift of the layer norm of its keys.
    pub key_norm: [Vec<f32>; 2],
    /// To the weight of each of its heads.
    pub weigh: Weights<'a>,
}

/// A layer's attention.
#[derive(Debug)]
pub struct Attention<'a> {
    weights: AttentionWeights<'a>,
    sizes: LatentSizes,
    indexer: IndexerSizes,
    norm_eps: f32,
    rope: Rope,
    /// The latest keys of a second run that a token attends over, none in a model whose layers run once.
    window: usize,
}

/// The rows that each token of a pass attends over, of each layer that picks some.
#[derive(Debug, Default)]
pub struct Picks(Vec<Option<Vec<Vec<usize>>>>);

impl Picks {
    /// Of a pass through `layers` layers, before the first.
    #[must_use]
    pub fn new(layers: usize) -> Self {
        Self(vec![None; layers])
    }

    /// The rows of each token that layer `layer` picked.
    ///
    /// # Panics
    ///
    /// Before it ran.
    #[must_use]
    pub fn of(&self, layer: usize) -> &[Vec<usize>] {
        self.0[layer].as_deref().expect("a layer that picked")
    }
}

/// Which of a layer's runs in a pass attends, and what it reads beside the tokens.
#[derive(Debug)]
pub struct Run<'r, P> {
    /// The layer whose picks it attends over: its own number where it picks them now.
    pub picked_by: usize,
    pub again: bool,
    pub rows: &'r mut LayerRows,
    /// The rows that each layer picked, on the host or a GPU.
    pub picks: &'r mut P,
}

impl<'a> Attention<'a> {
    /// The attention of `weights` in a model of `config`.
    ///
    /// # Panics
    ///
    /// When a matrix is not of the sizes of `config`.
    #[must_use]
    pub fn new(weights: AttentionWeights<'a>, config: &Config) -> Self {
        let (sizes, rope) = (config.attention, config.attention.turned);
        assert_eq!(weights.key.rows(), sizes.key(), "a key a token");
        assert_eq!(weights.q_b.rows(), sizes.heads * sizes.query, "queries");
        Self {
            weights,
            sizes,
            indexer: config.indexer,
            norm_eps: config.norm_eps,
            rope: Rope::new(rope, sizes.rope_base, None),
            window: config.looped.as_ref().map_or(0, |looped| looped.window),
        }
    }

    /// The matrices it multiplies with.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let w = &mut self.weights;
        let indexer = w.indexer.iter_mut();
        let indexer = indexer.flat_map(|i| [&mut i.q, &mut i.key, &mut i.weigh]);
        ([&mut w.q_a, &mut w.q_b, &mut w.key, &mut w.out].into_iter())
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

    /// Writes what each token of `x`, which stand from `start` on, attends to into `out`, in the run `run` of the layer,
    /// whose rows take in the tokens' own.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` is not as long, or the rows have no room for the tokens.
    pub fn forward(&self, x: &[f32], start: Position, run: Run<Picks>, out: &mut [f32]) {
        let (w, s) = (&self.weights, self.sizes);
        let tokens = x.len() / w.q_a.cols();
        assert_eq!(x.len(), tokens * w.q_a.cols(), "whole tokens");
        let rotations: Vec<Rotation> = (start.0..)
            .take(tokens)
            .map(|at| self.rope.at(Position(at)))
            .collect();
        let mut low_rank = applied(&w.q_a, x);
        self.normed(&mut low_rank, &w.q_norm);
        let mut keys = applied(&w.key, x);
        for (key, rotation) in keys.chunks_exact_mut(s.key()).zip(&rotations) {
            let (latent, turned) = key.split_at_mut(s.latent);
            self.normed(latent, &w.latent_norm);
            rotation.apply(turned);
        }
        let keys: Vec<f16> = keys.iter().copied().map(f16::from_f32).collect();
        let first = start.0 as usize;
        if !run.again {
            run.rows.keys.put_on_host(first, &keys);
            if let (Some(indexer), Some(index)) = (&w.indexer, &mut run.rows.index) {
                let picks = self.pick(indexer, x, &low_rank, &rotations, index, first);
                run.picks.0[run.picked_by] = Some(picks);
            }
        }
        let queries = self.queries(&low_rank, &rotations);
        let latents = self.attended(&queries, &keys, first, run);
        let mut heads = vec![0.0; tokens * s.heads * s.output];
        w.from_latent.apply(&latents, &mut heads);
        w.out.apply(&heads, out);
    }

    /// Each row of `rows`, as wide as `weight`, normed by it.
    fn normed(&self, rows: &mut [f32], weight: &[f32]) {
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
            rotations[i / s.heads].apply(&mut queries[turned..]);
        }
        queries
    }

    /// The latent that each head of the tokens of `queries` sums over its token's keys, those of the tokens' run `run`
    /// being `keys`, from position `first` on.
    fn attended(&self, queries: &[f32], keys: &[f16], first: usize, run: Run<Picks>) -> Vec<f32> {
        let Run {
            picked_by,
            again,
            rows,
            picks,
        } = run;
        let s = self.sizes;
        let sinks = vec![f32::NEG_INFINITY; s.heads];
        let mut out = vec![0.0; queries.len() / s.key() * s.latent];
        let each = (queries.chunks_exact(s.heads * s.key())).zip(keys.chunks_exact(s.key()));
        let each = each.zip(out.chunks_exact_mut(s.heads * s.latent));
        let mut seen = Vec::new();
        for (t, ((query, key), out)) in each.enumerate() {
            seen.clear();
            for &row in &picks.of(picked_by)[t] {
                read(&rows.keys, rows.keys.span(row, s.key()), &mut seen);
            }
            if let Some(again) = rows.again.as_mut().filter(|_| again) {
                let slot = again.slot(first + t);
                again.on_host_mut()[slot].copy_from_slice(key);
                for slot in again.held_slots(first + t) {
                    read(again, slot, &mut seen);
                }
            }
            let keys: Vec<&[f32]> = seen.chunks_exact(s.key()).collect();
            latent::attend(query, &keys, &sinks, s.scale(), out);
        }
        out
    }

    /// The rows that each token of `x` attends over, as `indexer` picks them among those of `index`, which take in the
    /// tokens' own from row `first` on.
    fn pick(
        &self,
        indexer: &IndexerWeights,
        x: &[f32],
        low_rank: &[f32],
        rotations: &[Rotation],
        index: &mut Part<f32>,
        first: usize,
    ) -> Vec<Vec<usize>> {
        let (i, turned) = (self.indexer, self.sizes.turned);
        let mut keys = applied(&indexer.key, x);
        let [scale, shift] = &indexer.key_norm;
        layer_norm(&mut keys, scale, shift, i.eps);
        for (key, rotation) in keys.chunks_exact_mut(i.head_dim).zip(rotations) {
            rotation.apply(&mut key[..turned]);
        }
        index.put_on_host(first, &keys);
        let seen = first..first + rotations.len();
        if seen.end <= i.top_k {
            return seen.map(|last| (0..=last).collect()).collect();
        }
        let mut heads = applied(&indexer.q, low_rank);
        for (head, query) in heads.chunks_exact_mut(i.head_dim).enumerate() {
            rotations[head / i.heads].apply(&mut query[..turned]);
        }
        let mut weights = applied(&indexer.weigh, x);
        for weight in &mut weights {
            *weight *= i.scale();
        }
        let tokens = heads
            .chunks_exact(i.heads * i.head_dim)
            .zip(weights.chunks_exact(i.heads));
        let picks = tokens.zip(seen).map(|((heads, weights), last)| {
            let keys = index.first_rows(last + 1);
            index::top(
                &index::scores(heads, weights, keys),
                (0..=last).collect(),
                i.top_k,
            )
        });
        picks.collect()
    }
}

/// The products of each row of `x` with `matrix`.
fn applied(matrix: &Weights, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len() / matrix.cols() * matrix.rows()];
    matrix.apply(x, &mut out);
    out
}

/// Puts the values `span` of `rows` behind those of `to`.
fn read(rows: &Part<f16>, span: std::ops::Range<usize>, to: &mut Vec<f32>) {
    let from = to.len();
    to.resize(from + span.len(), 0.0);
    rows.on_host()[span].convert_to_f32_slice(&mut to[from..]);
}
