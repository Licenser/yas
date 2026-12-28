//! Reads a DeepSeek-V4.1 model's layers out of its GGUF files, checking each tensor against the
//! shape the model's settings give it.

#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, AttentionWeights};
use crate::deepseek41::compressor::CompressorWeights;
use crate::deepseek41::config::{self, Config, ConfigError, EngramSizes};
use crate::deepseek41::engram::{Engram, EngramWeights};
use crate::deepseek41::hyper::HyperConnection;
use crate::deepseek41::indexer::{IndexerWeights, KeyWeights};
use crate::deepseek41::model::draft::{Correction, DraftWeights, FlyWeights, Fusion};
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::{Expert, Moe, Picking, Router};
use crate::gpu::GpuError;
use crate::lora::Loras;
use crate::matrix::Matrix;
use crate::model_files::{Metadata, ModelFiles};
use crate::ngram::{Before, HashTables, NgramHash, NgramRules};
use crate::rows::Score;
use crate::settings::Settings;
use crate::tensors::{TensorError, Tensors};
use crate::weights::Weights;
use crate::weights::plan::ReadError;

/// Why a model's weights cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error(
        "tensor {0} mixes the streams for the head, which reads them by the last sublayer's mix"
    )]
    HeadMix(String),
    #[error("the engram's pad token {pad} is outside the vocabulary of {vocab}")]
    Pad { pad: u32, vocab: usize },
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error("metadata `{key}` holds {found} values, where the model's settings make it {expected}")]
    Count {
        key: String,
        found: usize,
        expected: usize,
    },
    #[error("metadata `{key}` holds {value} at {index}, where {expected}")]
    Setting {
        key: String,
        index: usize,
        value: u64,
        expected: &'static str,
    },
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// The tensor older conversions store the engram's token map in.
const TOKEN_MAP: &str = "engram_token_map.weight";

/// The table that holds every engram layer's rows, one layer's after another's, in files that keep them together.
pub(crate) const JOINT_TABLE: &str = "per_layer_token_embd.weight";

/// The name of the table that layer `layer`'s engram looks rows up in, where it has one of its own.
// TODO: read tables in I8, whose rows are 256 values in F8_E4M3 and 8 exponents.
fn table(layer: usize) -> String {
    format!("blk.{layer}.engram_embd.weight")
}

/// The names of the tables that the engrams of the model `config` describes look rows up in.
pub(crate) fn tables(config: &Config) -> impl Iterator<Item = String> {
    let layers = config.layers.iter().enumerate();
    layers
        .filter(|(_, its)| its.engram)
        .map(|(layer, _)| table(layer))
}

/// The sublayers a block wraps in hyper-connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sublayer {
    Attention,
    FeedForward,
}

/// Checks that the model in `files` mixes its streams for its sublayers alone, as its head reads
/// them by the last one's mix.
pub(super) fn mixes_for_sublayers(files: &ModelFiles) -> Result<(), LoadError> {
    match head_mix(files.tensors().map(|(name, _)| name)) {
        Some(name) => Err(LoadError::HeadMix(name.to_owned())),
        None => Ok(()),
    }
}

/// The first of the tensors `names` of a hyper-connection that is no sublayer's.
fn head_mix<'n>(names: impl Iterator<Item = &'n str>) -> Option<&'n str> {
    let sublayers = |name: &str| name.contains(".hc_attn_") || name.contains(".hc_ffn_");
    names
        .filter(|name| name.contains("hc_") && !sublayers(name))
        .min()
}

/// Reads a model's layers, each tensor checked against the model's settings.
pub struct Loader<'a> {
    tensors: Tensors<'a>,
    /// The model's settings, which hold the engram's hash tables in newer conversions.
    settings: Settings<'a>,
    config: Config,
}

impl<'a> Loader<'a> {
    /// A loader of the model in `files`, which `config` describes.
    #[must_use]
    pub fn new(files: &'a ModelFiles, config: Config) -> Self {
        Self::of(Tensors::new(files), files.metadata(), config)
    }

    /// A loader of `tensors`, those of the model `metadata` describes.
    fn of(tensors: Tensors<'a>, metadata: &'a Metadata, config: Config) -> Self {
        Self {
            tensors,
            settings: config::settings(metadata),
            config,
        }
    }

    /// The loader, its matrices changed by `loras`.
    #[must_use]
    pub fn with_loras(self, loras: Option<&'a Loras>) -> Self {
        Self {
            tensors: self.tensors.with_loras(loras),
            ..self
        }
    }

    /// Checks, once every tensor is read, that the model took on every change of the LoRAs to them.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming a tensor whose change it did not take on.
    pub fn check_loras(&self) -> Result<(), LoadError> {
        Ok(self.tensors.check_loras()?)
    }

    /// How many tokens the model embeds.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the embeddings are missing or not rows of the model's width.
    pub fn vocab(&self) -> Result<usize, LoadError> {
        Ok(self.embedding()?.rows())
    }

    /// The token embeddings, a row per token.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn embedding(&self) -> Result<Matrix<'a>, LoadError> {
        Ok((self.tensors).embedding("token_embd.weight", self.config.dim)?)
    }

    /// The final norm's weights and the projection to a logit per token.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn head(&self) -> Result<(Vec<f32>, Weights<'a>), LoadError> {
        let dim = self.config.dim;
        let norm = self.tensors.floats("output_norm.weight", &[dim])?;
        let head = (self.tensors).weights("output.weight", dim, self.vocab()?)?;
        Ok((norm, head))
    }

    /// Layer `layer`'s attention, with the compressor and indexer its role calls for.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn attention(&self, layer: usize) -> Result<Attention<'a>, LoadError> {
        let (config, sizes) = (&self.config, &self.config.attention);
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let width = sizes.heads * sizes.head_dim;
        let weights = AttentionWeights {
            q_a: self
                .tensors
                .weights(&name("attn_q_a"), config.dim, sizes.q_rank)?,
            q_norm: self
                .tensors
                .floats(&name("attn_q_a_norm"), &[sizes.q_rank])?,
            q_b: self
                .tensors
                .weights(&name("attn_q_b"), sizes.q_rank, width)?,
            kv: self
                .tensors
                .weights(&name("attn_kv"), config.dim, sizes.head_dim)?,
            kv_norm: self
                .tensors
                .floats(&name("attn_kv_a_norm"), &[sizes.head_dim])?,
            out_a: self.tensors.stacked_weights(
                &name("attn_output_a"),
                width / sizes.out_groups,
                sizes.out_rank,
                sizes.out_groups,
            )?,
            out_b: self.tensors.weights(
                &name("attn_output_b"),
                sizes.out_groups * sizes.out_rank,
                config.dim,
            )?,
            sinks: self.tensors.floats(&name("attn_sinks"), &[sizes.heads])?,
        };
        let (compressor, indexer) = match config.layers[layer].attention {
            config::Attention::Window | config::Attention::Handed => (None, None),
            config::Attention::Compressed {
                ratio,
                compresses,
                indexer,
            } => (
                compresses
                    .then(|| self.compressor(layer, ratio))
                    .transpose()?,
                indexer
                    .map(|_| self.indexer(layer, compresses))
                    .transpose()?,
            ),
        };
        Ok(Attention::new(weights, compressor, indexer, config, layer))
    }

    /// Layer `layer`'s compressor weights, which pool `ratio` tokens.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn compressor(
        &self,
        layer: usize,
        ratio: usize,
    ) -> Result<CompressorWeights<'a>, LoadError> {
        let name = |part: &str| format!("blk.{layer}.attn_compressor_{part}.weight");
        let (dim, head_dim) = (self.config.dim, self.config.attention.head_dim);
        Ok(CompressorWeights {
            kv: self.tensors.weights(&name("kv"), dim, head_dim)?,
            gate: (ratio > 1)
                .then(|| self.tensors.weights(&name("gate"), dim, head_dim))
                .transpose()?,
            norm: self.tensors.floats(&name("norm"), &[head_dim])?,
        })
    }

    /// Layer `layer`'s indexer weights, with the key weights of a layer that compresses when
    /// `owns_keys`.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn indexer(&self, layer: usize, owns_keys: bool) -> Result<IndexerWeights<'a>, LoadError> {
        let (config, sizes) = (&self.config, &self.config.indexer);
        let name = |part: &str| format!("blk.{layer}.indexer.{part}.weight");
        let keys = || -> Result<_, LoadError> {
            Ok(KeyWeights {
                project: self.tensors.weights(
                    &name("attn_k"),
                    config.attention.head_dim,
                    sizes.head_dim,
                )?,
                norm: self.tensors.floats(&name("k_norm"), &[sizes.head_dim])?,
            })
        };
        Ok(IndexerWeights {
            q_b: self.tensors.weights(
                &name("attn_q_b"),
                config.attention.q_rank,
                sizes.heads * sizes.head_dim,
            )?,
            proj: self
                .tensors
                .weights(&name("proj"), config.dim, sizes.heads)?,
            keys: owns_keys.then(keys).transpose()?,
        })
    }

    /// The hyper-connections around layer `layer`'s `sublayer`.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn hyper(
        &self,
        layer: usize,
        sublayer: Sublayer,
    ) -> Result<HyperConnection<'a>, LoadError> {
        let tag = match sublayer {
            Sublayer::Attention => "attn",
            Sublayer::FeedForward => "ffn",
        };
        let name = |part: &str| format!("blk.{layer}.hc_{tag}_{part}.weight");
        let copies = self.config.hyper.copies;
        let mixes = (2 + copies) * copies;
        let scale = self.tensors.floats(&name("scale"), &[3])?;
        let project = (self.tensors).matrix(&name("fn"), copies * self.config.dim, mixes)?;
        Ok(HyperConnection::new(
            Weights::Mapped(project),
            self.tensors.floats(&name("base"), &[mixes])?,
            [scale[0], scale[1], scale[2]],
            &self.config.hyper,
            self.config.norm_eps,
        ))
    }

    /// Layer `layer`'s norm weights before attention and before the feed-forward.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn norms(&self, layer: usize) -> Result<(Vec<f32>, Vec<f32>), LoadError> {
        let dim = self.config.dim;
        Ok((
            self.tensors
                .floats(&format!("blk.{layer}.attn_norm.weight"), &[dim])?,
            self.tensors
                .floats(&format!("blk.{layer}.ffn_norm.weight"), &[dim])?,
        ))
    }

    /// Layer `layer`'s mixture of experts.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn moe(&self, layer: usize) -> Result<Moe<'a>, LoadError> {
        let (dim, sizes, limits) = (
            self.config.dim,
            &self.config.moe,
            &self.config.layers[layer],
        );
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let stacked = |role: &str, cols, rows| {
            self.tensors.stack(
                &name(&format!("ffn_{role}_exps")),
                cols,
                rows,
                sizes.experts,
            )
        };
        let gates = stacked("gate", dim, sizes.hidden)?;
        let ups = stacked("up", dim, sizes.hidden)?;
        let downs = stacked("down", sizes.hidden, dim)?;
        let swiglu = |limit| Activation::SwiGlu { limit };
        let experts = gates.into_iter().zip(ups).zip(downs);
        let experts = experts.map(|((gate, up), down)| {
            let matrices = Matrices::gated(gate, up, down).map(Weights::Mapped);
            Expert::new(matrices, swiglu(limits.swiglu_limit))
        });
        let shared = |role: &str, cols, rows| {
            self.tensors
                .weights(&name(&format!("ffn_{role}_shexp")), cols, rows)
        };
        let shared = Matrices::gated(
            shared("gate", dim, sizes.hidden)?,
            shared("up", dim, sizes.hidden)?,
            shared("down", sizes.hidden, dim)?,
        );
        let shared = Expert::new(shared, swiglu(limits.shared_swiglu_limit));
        let router = Router::new(
            self.tensors
                .weights(&name("ffn_gate_inp"), dim, sizes.experts)?,
            self.tensors
                .floats(&format!("blk.{layer}.exp_probs_b.bias"), &[sizes.experts])?,
            Picking {
                score: Score::SqrtSoftplus,
                used: sizes.used,
                scale: sizes.scale,
                normalize: sizes.normalize,
            },
        );
        let of_pictures = format!("blk.{layer}.exp_probs_b_vl.bias");
        let router = if self.tensors.has(&of_pictures) {
            router.with_pictures(self.tensors.floats(&of_pictures, &[sizes.experts])?)
        } else {
            router
        };
        Ok(Moe::new(router, &experts.collect::<Vec<_>>(), Some(shared)))
    }

    /// What a drafter's stages share around their blocks: they read the inputs of `targets` of the
    /// backbone's layers and give logits over `vocab` tokens.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn draft(&self, targets: usize, vocab: usize) -> Result<DraftWeights<'a>, LoadError> {
        let dim = self.config.dim;
        let embed = "markov_w1.weight";
        let rank = self.tensors.cols(embed)?;
        Ok(DraftWeights {
            main: self.tensors.weights("fc.weight", targets * dim, dim)?,
            main_norm: self.tensors.floats("enc.output_norm.weight", &[dim])?,
            norm: self.tensors.floats("output_norm.weight", &[dim])?,
            markov_embed: self.tensors.weights(embed, rank, vocab)?,
            markov_head: self.tensors.weights("markov_w2.weight", rank, vocab)?,
            confidence: self.tensors.floats("conf_proj.weight", &[dim + rank, 1])?,
        })
    }

    /// What `DFly2` adds around its stages: the anchor's fusion with the backbone's last row, the
    /// norm after the stages, and the correction.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn fly(&self) -> Result<FlyWeights<'a>, LoadError> {
        let (dim, sizes) = (self.config.dim, &self.config.attention);
        let (heads, head_dim) = (sizes.heads, sizes.head_dim);
        let width = heads * head_dim;
        let corr = |part: &str| format!("corr.{part}.weight");
        let slots = self.tensors.cols(&corr("block_rel_bias"))?;
        let correction = Correction {
            hidden_norm: self.tensors.floats(&corr("hidden_norm"), &[dim])?,
            embed_norm: self.tensors.floats(&corr("embed_norm"), &[dim])?,
            gate: self.tensors.weights(&corr("ffn_gate"), 2 * dim, dim)?,
            up: self.tensors.weights(&corr("ffn_up"), 2 * dim, dim)?,
            down: self.tensors.weights(&corr("ffn_down"), dim, dim)?,
            q_a: self
                .tensors
                .weights(&corr("attn_q_a"), 2 * dim, sizes.q_rank)?,
            q_norm: self
                .tensors
                .floats(&corr("attn_q_a_norm"), &[sizes.q_rank])?,
            q_b: self
                .tensors
                .weights(&corr("attn_q_b"), sizes.q_rank, width)?,
            kv: self.tensors.weights(&corr("attn_kv"), 2 * dim, head_dim)?,
            kv_norm: self.tensors.floats(&corr("attn_kv_a_norm"), &[head_dim])?,
            sinks: self.tensors.floats(&corr("attn_sinks"), &[heads])?,
            block_sinks: self.tensors.floats(&corr("block_sinks"), &[heads])?,
            distance_bias: self
                .tensors
                .floats(&corr("block_rel_bias"), &[slots, heads])?,
            block_gate: self.tensors.weights(&corr("block_gate"), 2 * dim, heads)?,
            gate_bias: self
                .tensors
                .floats(&corr("block_gate_bias"), &[slots, heads])?,
            out_a: self.tensors.stacked_weights(
                &corr("attn_output_a"),
                width / sizes.out_groups,
                sizes.out_rank,
                sizes.out_groups,
            )?,
            out_b: self.tensors.weights(
                &corr("attn_output_b"),
                sizes.out_groups * sizes.out_rank,
                dim,
            )?,
        };
        Ok(FlyWeights {
            fusion: Fusion {
                project: self
                    .tensors
                    .weights("fusion.eh_proj.weight", 2 * dim, dim)?,
                embed_norm: self.tensors.floats("fusion.enorm.weight", &[dim])?,
                hidden_norm: self.tensors.floats("fusion.hnorm.weight", &[dim])?,
                gate: self.tensors.floats("fusion.gate.weight", &[dim])?,
            },
            norm: self.tensors.floats("output_norm.weight", &[dim])?,
            correction,
        })
    }

    /// How the engram hashes n-grams, when the model has one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor or setting at fault.
    pub fn ngram_hash(&self) -> Result<Option<NgramHash>, LoadError> {
        let Some(sizes) = &self.config.engram else {
            return Ok(None);
        };
        let vocab = self.vocab()?;
        if sizes.pad.0 as usize >= vocab {
            return Err(LoadError::Pad {
                pad: sizes.pad.0,
                vocab,
            });
        }
        // Older conversions store the hash tables as tensors, newer ones as settings.
        let tables = if self.tensors.has(TOKEN_MAP) {
            self.hash_tensors(sizes, vocab)?
        } else {
            self.hash_settings(sizes, vocab)?
        };
        let rules = NgramRules {
            max_ngram: sizes.max_ngram,
            heads: sizes.heads,
            before: Before::Pad(sizes.pad),
            picture: self.config.picture,
        };
        Ok(Some(NgramHash::new(tables, &rules)))
    }

    /// How many layers have an engram, and each one's hash columns, per n-gram length and head.
    fn hash_layout(&self, sizes: &EngramSizes) -> (usize, usize) {
        let layers = self.config.layers.iter().filter(|l| l.engram).count();
        (layers, (sizes.max_ngram - 1) * sizes.heads)
    }

    /// The hash tables as older conversions store them, as tensors.
    fn hash_tensors(&self, sizes: &EngramSizes, vocab: usize) -> Result<HashTables, LoadError> {
        let (layers, cols) = self.hash_layout(sizes);
        let ids = self.tensors.integers(TOKEN_MAP, &[vocab])?;
        let token_map = ids.iter().enumerate().map(|(index, id)| {
            u32::try_from(*id).map_err(|_| TensorError::Value {
                name: TOKEN_MAP.to_owned(),
                index,
                value: *id,
                expected: "token ids are not negative",
            })
        });
        Ok(HashTables {
            token_map: Some(token_map.collect::<Result<Vec<u32>, _>>()?),
            multipliers: self
                .tensors
                .integers("engram_multipliers.weight", &[sizes.max_ngram, layers])?,
            primes: self.tensors.bounded(
                "engram_primes.weight",
                &[cols, layers],
                1,
                "bucket counts are positive",
            )?,
            offsets: self.tensors.bounded(
                "engram_offsets.weight",
                &[cols, layers],
                0,
                "first rows are not negative",
            )?,
        })
    }

    /// The hash tables as newer conversions store them, as settings whose offsets run on through
    /// one table of every layer's rows; each layer's offsets here count from its own first row.
    fn hash_settings(&self, sizes: &EngramSizes, vocab: usize) -> Result<HashTables, LoadError> {
        let (layers, cols) = self.hash_layout(sizes);
        let mut offsets: Vec<i64> = self.hash_setting(
            "ple.head_offsets",
            cols * layers,
            0,
            "first rows fit in i64",
        )?;
        for layer in offsets.chunks_exact_mut(cols) {
            let first = layer.iter().copied().min().unwrap_or(0);
            for offset in layer {
                *offset -= first;
            }
        }
        Ok(HashTables {
            token_map: Some(self.hash_setting(
                "engram.token_map",
                vocab,
                0,
                "token ids fit in u32",
            )?),
            multipliers: self.hash_setting(
                "ple.layer_multipliers",
                sizes.max_ngram * layers,
                0,
                "multipliers fit in i64",
            )?,
            primes: self.hash_setting(
                "ple.head_vocab_sizes",
                cols * layers,
                1,
                "bucket counts are positive and fit in i64",
            )?,
            offsets,
        })
    }

    /// Setting `name` of the engram's hash tables: `count` integers, each at least `least` and in
    /// `T`'s range.
    fn hash_setting<T: TryFrom<u64>>(
        &self,
        name: &str,
        count: usize,
        least: u64,
        rule: &'static str,
    ) -> Result<Vec<T>, LoadError> {
        let key = self.settings.key(name);
        let values: Vec<u64> = self.settings.integers(name)?;
        if values.len() != count {
            return Err(LoadError::Count {
                key,
                found: values.len(),
                expected: count,
            });
        }
        let checked = values.iter().enumerate().map(|(index, &value)| {
            let fits = (value >= least).then(|| T::try_from(value).ok()).flatten();
            fits.ok_or_else(|| LoadError::Setting {
                key: key.clone(),
                index,
                value,
                expected: rule,
            })
        });
        checked.collect()
    }

    /// Layer `layer`'s engram, whose table must hold every row `ngrams` hashes to, when the layer
    /// has one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn engram(
        &self,
        layer: usize,
        ngrams: &NgramHash,
    ) -> Result<Option<Engram<'a>>, LoadError> {
        let config = &self.config;
        let (Some(sizes), true) = (&config.engram, config.layers[layer].engram) else {
            return Ok(None);
        };
        let name = |part: &str| format!("blk.{layer}.engram_{part}.weight");
        let index = config.layers[..layer].iter().filter(|l| l.engram).count();
        let copies = config.hyper.copies;
        let looked_up = (sizes.max_ngram - 1) * sizes.heads * sizes.head_dim;
        let kv = self.tensors.first(&[name("kv"), name("wkv")])?;
        let (own, cols, reach) = (table(layer), sizes.head_dim, ngrams.reach(index));
        let table = if self.tensors.first(&[own.clone(), JOINT_TABLE.to_owned()])? == own {
            self.tensors.table(&own, cols, reach)?
        } else {
            let first = (0..index).map(|before| ngrams.reach(before)).sum();
            let joint = self.tensors.table(JOINT_TABLE, cols, first + reach)?;
            joint.part(first..first + reach)
        };
        let weights = EngramWeights {
            table,
            kv: self
                .tensors
                .weights(&kv, looked_up, (copies + 1) * config.dim)?,
            gate: self.engram_gate(layer)?,
        };
        Ok(Some(Engram::new(weights, config, layer)))
    }

    /// Layer `layer`'s engram gate weights: one tensor in newer conversions, the product of two
    /// in older ones.
    fn engram_gate(&self, layer: usize) -> Result<Vec<f32>, LoadError> {
        let name = |part: &str| format!("blk.{layer}.engram_{part}.weight");
        let shape = [self.config.dim, self.config.hyper.copies];
        let gate = name("gate");
        if self.tensors.first(&[gate.clone(), name("q")])? == gate {
            return Ok(self.tensors.floats(&gate, &shape)?);
        }
        let (q, k) = (
            self.tensors.floats(&name("q"), &shape)?,
            self.tensors.floats(&name("k"), &shape)?,
        );
        Ok(q.into_iter().zip(k).map(|(q, k)| q * k).collect())
    }
}
