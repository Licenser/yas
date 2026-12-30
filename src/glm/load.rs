//! Reads GLM-5.4's layers out of its GGUF files, each tensor checked against the shape that the model's settings give it.

use super::attention::{Attention, AttentionWeights, IndexerWeights};
use super::config::{self, Config, NEXT};
use super::gate::Gate;
use super::model::{Feed, Layer};
use crate::attention::per_head::HeadMatrices;
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::{Expert, Moe, Picking, Router};
use crate::rows::{Biased, Score};
use crate::tensors::{TensorError, Tensors};
use crate::weights::Weights;

/// What a network's gate and up give together.
const ACTIVATION: Activation = Activation::SwiGlu { limit: 0.0 };

/// What a next-token layer has beside a layer's own: the norms of a token's embedding and of the trunk's row before it,
/// the projection of the pair to a row, and the norm before the head.
#[derive(Debug)]
pub(super) struct Next<'a> {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub pair: Weights<'a>,
    pub norm: Vec<f32>,
}

/// Reads a model's layers out of its files.
pub(super) struct Reader<'t, 'a> {
    pub tensors: &'t Tensors<'a>,
    pub config: &'t Config,
}

impl<'a> Reader<'_, 'a> {
    /// Every layer, that of a next-token layer the last, its matrices still in the files.
    ///
    /// # Errors
    ///
    /// [`TensorError`] naming a tensor that is missing or not of the shape the settings give it.
    pub fn layers(&self) -> Result<Vec<Layer<'a>>, TensorError> {
        let next = self.config.next.then_some(NEXT);
        let layers = self.config.layers.iter().copied().chain(next);
        let layer = |(l, its)| self.layer(l, its);
        layers.enumerate().map(layer).collect()
    }

    /// What the next-token layer has beside a layer's own, where the model has one.
    ///
    /// # Errors
    ///
    /// As [`Reader::layers`].
    pub fn next(&self) -> Result<Option<Next<'a>>, TensorError> {
        let (l, dim) = (self.config.layers.len(), self.config.dim);
        let name = |part: &str| format!("blk.{l}.nextn.{part}.weight");
        let norm = |part: &str| self.tensors.floats(&name(part), &[dim]);
        let next = || {
            Ok(Next {
                enorm: norm("enorm")?,
                hnorm: norm("hnorm")?,
                pair: self.tensors.weights(&name("eh_proj"), 2 * dim, dim)?,
                norm: norm("shared_head_norm")?,
            })
        };
        self.config.next.then(next).transpose()
    }

    /// The gate of each round of the loop, where the model has one.
    ///
    /// # Errors
    ///
    /// As [`Reader::layers`].
    pub fn gates(&self) -> Result<Vec<Gate>, TensorError> {
        let rounds = self.config.looped.as_ref().map_or(0, |_| 2);
        let gate = |round| {
            let bias = self
                .tensors
                .floats(&format!("loop_gate_{round}.bias"), &[1])?;
            let weight = format!("loop_gate_{round}.weight");
            Ok(Gate {
                weight: self.tensors.floats(&weight, &[self.config.dim])?,
                bias: bias[0],
            })
        };
        (0..rounds).map(gate).collect()
    }

    fn layer(&self, l: usize, its: config::Layer) -> Result<Layer<'a>, TensorError> {
        let dim = self.config.dim;
        let norm = |part: &str| {
            self.tensors
                .floats(&format!("blk.{l}.{part}.weight"), &[dim])
        };
        Ok(Layer {
            attention_norm: norm("attn_norm")?,
            attention: self.attention(l, its.indexes)?,
            feed_norm: norm("ffn_norm")?,
            feed: if its.routed {
                Feed::Routed {
                    moe: self.moe(l)?,
                    again: None,
                    shared: self.network(l, "_shexp", self.config.moe.hidden)?,
                }
            } else {
                Feed::Dense(self.network(l, "", self.config.dense)?)
            },
        })
    }

    /// The attention of layer `l`, which `picks` its rows or not.
    fn attention(&self, l: usize, picks: bool) -> Result<Attention<'a>, TensorError> {
        let (dim, s, i) = (
            self.config.dim,
            &self.config.attention,
            &self.config.indexer,
        );
        let name = |part: &str| format!("blk.{l}.{part}");
        let matrix = |part: &str, cols, rows| {
            let name = name(&format!("{part}.weight"));
            self.tensors.weights(&name, cols, rows)
        };
        let per_head = |part: &str, cols, rows| {
            let name = name(&format!("{part}.weight"));
            let each = self.tensors.stacked_weights(&name, cols, rows, s.heads)?;
            Ok::<_, TensorError>(HeadMatrices::new(each))
        };
        let floats = |part: &str, width| self.tensors.floats(&name(part), &[width]);
        let indexer = || {
            Ok::<_, TensorError>(IndexerWeights {
                q: matrix("indexer.attn_q_b", s.rank, i.heads * i.head_dim)?,
                key: matrix("indexer.attn_k", dim, i.head_dim)?,
                key_norm: [
                    floats("indexer.k_norm.weight", i.head_dim)?,
                    floats("indexer.k_norm.bias", i.head_dim)?,
                ],
                weigh: matrix("indexer.proj", dim, i.heads)?,
            })
        };
        let weights = AttentionWeights {
            q_a: matrix("attn_q_a", dim, s.rank)?,
            q_norm: floats("attn_q_a_norm.weight", s.rank)?,
            q_b: matrix("attn_q_b", s.rank, s.heads * s.query)?,
            key: matrix("attn_kv_a_mqa", dim, s.key())?,
            latent_norm: floats("attn_kv_a_norm.weight", s.latent)?,
            to_latent: per_head("attn_k_b", s.plain(), s.latent)?,
            from_latent: per_head("attn_v_b", s.latent, s.output)?,
            out: matrix("attn_output", s.heads * s.output, dim)?,
            indexer: picks.then(indexer).transpose()?,
        };
        Ok(Attention::new(weights, self.config))
    }

    /// The network of layer `l` whose tensors' names end in `of`, from the model's width to `hidden` activations and back.
    fn network(&self, l: usize, of: &str, hidden: usize) -> Result<Expert<'a>, TensorError> {
        let dim = self.config.dim;
        let matrix = |part: &str, cols, rows| -> Result<Weights<'a>, TensorError> {
            (self.tensors).weights(&format!("blk.{l}.ffn_{part}{of}.weight"), cols, rows)
        };
        let matrices = Matrices::gated(
            matrix("gate", dim, hidden)?,
            matrix("up", dim, hidden)?,
            matrix("down", hidden, dim)?,
        );
        Ok(Expert::new(matrices, ACTIVATION))
    }

    fn moe(&self, l: usize) -> Result<Moe<'a>, TensorError> {
        let (dim, m) = (self.config.dim, &self.config.moe);
        let stack = |part: &str, cols, rows| {
            let name = format!("blk.{l}.ffn_{part}_exps.weight");
            self.tensors.stack(&name, cols, rows, m.experts)
        };
        let gates = stack("gate", dim, m.hidden)?;
        let ups = stack("up", dim, m.hidden)?;
        let downs = stack("down", m.hidden, dim)?;
        let each: Vec<Expert> = (gates.into_iter().zip(ups).zip(downs))
            .map(|((gate, up), down)| {
                let matrices = Matrices::gated(gate, up, down).map(Weights::Mapped);
                Expert::new(matrices, ACTIVATION)
            })
            .collect();
        let picking = Picking {
            score: Score::Sigmoid(Biased::Score),
            used: m.used,
            scale: m.scale,
            normalize: true,
        };
        let name = |part: &str| format!("blk.{l}.{part}");
        let project = (self.tensors).weights(&name("ffn_gate_inp.weight"), dim, m.experts)?;
        let bias = self
            .tensors
            .floats(&name("exp_probs_b.bias"), &[m.experts])?;
        Ok(Moe::new(Router::new(project, bias, picking), &each, None))
    }
}
