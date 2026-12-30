//! Reads Hy4.1 Flash's layers out of its GGUF files, each tensor checked against the shape that the model's settings give
//! it.

use super::attention::{Attention, AttentionWeights, IndexerWeights};
use super::config::{Config, Feed as Kind, Over};
use super::model::{Feed, Layer, Sublayer};
use crate::attention::per_head::HeadMatrices;
use crate::engram::load::joint_rows;
use crate::engram::{Copies, Engram, EngramWeights, SignalWeights};
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::{Expert, Moe, Picking, Router};
use crate::gated_streams::GatedConnection;
use crate::ngram::NgramHash;
use crate::rows::{Biased, Score};
use crate::tensors::{TensorError, Tensors};
use crate::weights::Weights;

/// What the gate and up of a network whose activations have no limit give together.
const ACTIVATION: Activation = Activation::SwiGlu { limit: 0.0 };

/// Epsilon of the norms of what an engram looks up: the reference states none, so theirs is that of f32.
const ENGRAM_EPS: f32 = f32::EPSILON;

/// Reads a model's layers out of its files.
pub(super) struct Reader<'t, 'a> {
    pub tensors: &'t Tensors<'a>,
    pub config: &'t Config,
    /// How the n-grams of its engrams hash.
    pub ngrams: &'t NgramHash,
}

impl<'a> Reader<'_, 'a> {
    /// Every layer, its matrices still in the files.
    ///
    /// # Errors
    ///
    /// [`TensorError`] naming a tensor that is missing or not of the shape the settings give it.
    pub fn layers(&self) -> Result<Vec<Layer<'a>>, TensorError> {
        (0..self.config.layers.len())
            .map(|l| self.layer(l))
            .collect()
    }

    /// The gates by which the head reads the streams after the last layer.
    ///
    /// # Errors
    ///
    /// As [`Reader::layers`].
    pub fn head(&self) -> Result<GatedConnection<'a>, TensorError> {
        self.connection("output_hc", 1)
    }

    /// The hyper-connection whose tensors' names begin with `name`, of `kinds` kinds of gates.
    fn connection(&self, name: &str, kinds: usize) -> Result<GatedConnection<'a>, TensorError> {
        let (sizes, eps) = (self.config.hyper, self.config.norm_eps);
        let gates = kinds * sizes.copies;
        let name = |part: &str| format!("{name}_{part}.weight");
        let width = sizes.copies * self.config.dim;
        Ok(GatedConnection::new(
            self.tensors.weights(&name("fn"), width, gates)?,
            self.tensors.floats(&name("base"), &[gates])?,
            self.tensors.floats(&name("scale"), &[kinds])?,
            sizes,
            eps,
        ))
    }

    fn layer(&self, l: usize) -> Result<Layer<'a>, TensorError> {
        let norm = |part: &str| {
            let name = format!("blk.{l}.{part}.weight");
            self.tensors.floats(&name, &[self.config.dim])
        };
        let sublayer = |name: &str, before: &str, after: &str| {
            Ok::<_, TensorError>(Sublayer {
                connection: self.connection(&format!("blk.{l}.hc_{name}"), 2)?,
                before: norm(before)?,
                after: norm(after)?,
            })
        };
        Ok(Layer {
            engram: (self.config.layers[l].engram)
                .then(|| self.engram(l))
                .transpose()?,
            around_attention: sublayer("attn", "attn_norm", "post_attention_norm")?,
            attention: self.attention(l)?,
            around_feed: sublayer("ffn", "ffn_norm", "post_ffw_norm")?,
            feed: match self.config.layers[l].feed {
                Kind::Dense { hidden } => Feed::Dense(self.network(l, "", hidden)?),
                Kind::Experts { limit } => self.experts(l, limit)?,
            },
        })
    }

    fn engram(&self, l: usize) -> Result<Engram<'a>, TensorError> {
        let (config, sizes) = (self.config, &self.config.engram);
        let name = |part: &str| format!("blk.{l}.engram_{part}.weight");
        let index = config.layers[..l].iter().filter(|l| l.engram).count();
        let copies = Copies {
            count: config.hyper.copies,
            dim: config.dim,
            norm_eps: ENGRAM_EPS,
        };
        let (dim, count) = (config.dim, copies.count);
        let floats = |part: &str, shape: &[usize]| self.tensors.floats(&name(part), shape);
        let weights = EngramWeights {
            table: joint_rows(self.tensors, sizes.head_dim, self.ngrams, index)?,
            kv: (self.tensors).weights(&name("kv"), sizes.width(), (count + 1) * dim)?,
            gate: floats("gate", &[dim, count])?,
            signal: Some(SignalWeights {
                rows: floats("lookup_norm", &[sizes.head_dim, sizes.cols()])?,
                bias: floats("kv_b", &[dim, count + 1])?,
                value: floats("pre_gamma", &[dim])?,
                offsets: floats("hc_scale", &[dim, count])?,
            }),
        };
        Ok(Engram::new(weights, sizes, copies, index))
    }

    fn attention(&self, l: usize) -> Result<Attention<'a>, TensorError> {
        let (dim, s, i) = (self.config.dim, self.config.attention, self.config.indexer);
        let layer = &self.config.layers[l];
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        let matrix = |part: &str, cols, rows| self.tensors.weights(&name(part), cols, rows);
        let floats = |part: &str, width| self.tensors.floats(&name(part), &[width]);
        let per_head = |part: &str, cols, rows| {
            let each = (self.tensors).stacked_weights(&name(part), cols, rows, layer.heads)?;
            Ok::<_, TensorError>(HeadMatrices::new(each))
        };
        let indexer = || {
            let width = i.head_dim;
            Ok::<_, TensorError>(IndexerWeights {
                q: matrix("indexer.attn_q_b", s.query_rank, i.heads * width)?,
                key: matrix("indexer.attn_k", dim, width)?,
                key_norm: floats("indexer.k_norm", width)?,
                part: matrix("indexer_compressor_value", width, width)?,
                score: matrix("indexer_compressor_gate", width, width)?,
                places: (self.tensors)
                    .floats(&name("indexer_compressor_ape"), &[width, i.ratio])?,
                group_norm: floats("indexer_compressor_norm", width)?,
                weigh: matrix("indexer.proj", dim, i.heads)?,
            })
        };
        let given = layer.heads * s.output;
        let weights = AttentionWeights {
            q_a: matrix("attn_q_a", dim, s.query_rank)?,
            q_norm: floats("attn_q_a_norm", s.query_rank)?,
            q_b: matrix("attn_q_b", s.query_rank, layer.heads * s.query)?,
            key: matrix("attn_kv_a_mqa", dim, s.key())?,
            latent_norm: floats("attn_kv_a_norm", s.latent)?,
            to_latent: per_head("attn_k_b", s.plain(), s.latent)?,
            from_latent: per_head("attn_v_b", s.latent, s.output)?,
            sinks: floats("attn_sinks", layer.heads)?,
            gate: matrix("attn_gate", dim, given)?,
            out: matrix("attn_output", given, dim)?,
            indexer: (layer.over == Over::Picks).then(indexer).transpose()?,
        };
        Ok(Attention::new(weights, self.config, l))
    }

    /// The network of layer `l` whose tensors' names end in `of`, from the model's width to `hidden` activations and back.
    fn network(&self, l: usize, of: &str, hidden: usize) -> Result<Expert<'a>, TensorError> {
        let dim = self.config.dim;
        let matrix = |part: &str, cols, rows| {
            (self.tensors).weights(&format!("blk.{l}.ffn_{part}{of}.weight"), cols, rows)
        };
        let matrices = Matrices::gated(
            matrix("gate", dim, hidden)?,
            matrix("up", dim, hidden)?,
            matrix("down", hidden, dim)?,
        );
        Ok(Expert::new(matrices, ACTIVATION))
    }

    /// The experts of layer `l`, the activations of the routed ones clamped to `limit`.
    fn experts(&self, l: usize, limit: f32) -> Result<Feed<'a>, TensorError> {
        let (dim, m) = (self.config.dim, &self.config.moe);
        let name = |part: &str| format!("blk.{l}.{part}");
        let matrix = |part: &str, cols, rows| {
            let name = name(&format!("{part}.weight"));
            self.tensors.weights(&name, cols, rows)
        };
        let stack = |part: &str, cols, rows| {
            let name = name(&format!("ffn_{part}_exps.weight"));
            self.tensors.stack(&name, cols, rows, m.experts)
        };
        let gates = stack("gate", m.latent, m.hidden)?;
        let ups = stack("up", m.latent, m.hidden)?;
        let downs = stack("down", m.hidden, m.latent)?;
        let each: Vec<Expert> = (gates.into_iter().zip(ups).zip(downs))
            .map(|((gate, up), down)| {
                let matrices = Matrices::gated(gate, up, down).map(Weights::Mapped);
                Expert::new(matrices, Activation::SwiGlu { limit })
            })
            .collect();
        let picking = Picking {
            score: Score::Sigmoid(Biased::Score),
            used: m.used,
            scale: m.scale,
            normalize: true,
        };
        let project = matrix("ffn_gate_inp", dim, m.experts)?;
        let bias = (self.tensors).floats(&name("exp_probs_b.bias"), &[m.experts])?;
        Ok(Feed::Experts {
            down: matrix("ffn_routed_down", dim, m.latent)?,
            routed: Moe::new(Router::new(project, bias, picking), &each, None),
            up: matrix("ffn_routed_up", m.latent, dim)?,
            shared: self.network(l, "_shexp", m.hidden)?,
        })
    }
}
