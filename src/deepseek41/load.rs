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
use crate::experts::{Expert, Moe, Picking, Router};
use crate::gguf::{GgmlType, Gguf, Metadata, TensorRef};
use crate::gpu::GpuError;
use crate::matrix::{Matrix, MatrixError};
use crate::ngram::{Before, HashTables, NgramHash, NgramRules};
use crate::rows::Score;
use crate::settings::Settings;
use crate::weights::Weights;
use crate::weights::plan::ReadError;

/// Why a model's weights cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("the model has no tensor {}", .0.join(" or "))]
    Missing(Vec<String>),
    #[error("tensor {name} is {found:?}, where the model's settings make it {expected:?}")]
    Shape {
        name: String,
        found: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("tensor {name}: {source}")]
    Matrix {
        name: String,
        #[source]
        source: MatrixError,
    },
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error("tensor {name} holds {found} values, where integers belong")]
    Integers { name: String, found: GgmlType },
    #[error("tensor {name} holds {value} at {index}, where {expected}")]
    Value {
        name: String,
        index: usize,
        value: i64,
        expected: &'static str,
    },
    #[error("tensor {name} has {rows} rows, where the n-gram hashes reach {reach}")]
    Short {
        name: String,
        rows: u64,
        reach: usize,
    },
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

/// Finds a model's tensors by name.
type Lookup<'a> = dyn Fn(&str) -> Option<TensorRef<'a>> + 'a;

/// The sublayers a block wraps in hyper-connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sublayer {
    Attention,
    FeedForward,
}

/// Reads a model's layers, each tensor checked against the model's settings.
pub struct Loader<'a> {
    tensor: Box<Lookup<'a>>,
    /// The model's settings, which hold the engram's hash tables in newer conversions.
    settings: Settings<'a>,
    config: Config,
}

impl<'a> Loader<'a> {
    /// A loader of the model in `gguf`, which `config` describes.
    #[must_use]
    pub fn new(gguf: &'a Gguf, config: Config) -> Self {
        Self::with_lookup(Box::new(|name| gguf.tensor(name)), gguf.metadata(), config)
    }

    /// A loader that finds tensors with `tensor`, of the model `metadata` describes.
    fn with_lookup(tensor: Box<Lookup<'a>>, metadata: &'a Metadata, config: Config) -> Self {
        Self {
            tensor,
            settings: config::settings(metadata),
            config,
        }
    }

    /// How many tokens the model embeds.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the embeddings are missing or not rows of the model's width.
    pub fn vocab(&self) -> Result<usize, LoadError> {
        let name = "token_embd.weight";
        let dims = self.get(name)?.shape.dims();
        match *dims {
            [cols, rows] if cols == width(self.config.dim) => Ok(count(rows)),
            _ => Err(LoadError::Shape {
                name: name.to_owned(),
                found: dims.to_vec(),
                expected: vec![width(self.config.dim), dims.get(1).copied().unwrap_or(1)],
            }),
        }
    }

    /// The token embeddings, a row per token.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn embedding(&self) -> Result<Matrix<'a>, LoadError> {
        self.matrix("token_embd.weight", self.config.dim, self.vocab()?)
    }

    /// The final norm's weights and the projection to a logit per token.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn head(&self) -> Result<(Vec<f32>, Weights<'a>), LoadError> {
        let dim = self.config.dim;
        let norm = self.floats("output_norm.weight", &[dim])?;
        Ok((norm, self.weights("output.weight", dim, self.vocab()?)?))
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
            q_a: self.weights(&name("attn_q_a"), config.dim, sizes.q_rank)?,
            q_norm: self.floats(&name("attn_q_a_norm"), &[sizes.q_rank])?,
            q_b: self.weights(&name("attn_q_b"), sizes.q_rank, width)?,
            kv: self.weights(&name("attn_kv"), config.dim, sizes.head_dim)?,
            kv_norm: self.floats(&name("attn_kv_a_norm"), &[sizes.head_dim])?,
            out_a: self.stacked_weights(
                &name("attn_output_a"),
                width / sizes.out_groups,
                sizes.out_rank,
                sizes.out_groups,
            )?,
            out_b: self.weights(
                &name("attn_output_b"),
                sizes.out_groups * sizes.out_rank,
                config.dim,
            )?,
            sinks: self.floats(&name("attn_sinks"), &[sizes.heads])?,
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
            kv: self.weights(&name("kv"), dim, head_dim)?,
            gate: (ratio > 1)
                .then(|| self.weights(&name("gate"), dim, head_dim))
                .transpose()?,
            norm: self.floats(&name("norm"), &[head_dim])?,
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
                project: self.weights(
                    &name("attn_k"),
                    config.attention.head_dim,
                    sizes.head_dim,
                )?,
                norm: self.floats(&name("k_norm"), &[sizes.head_dim])?,
            })
        };
        Ok(IndexerWeights {
            q_b: self.weights(
                &name("attn_q_b"),
                config.attention.q_rank,
                sizes.heads * sizes.head_dim,
            )?,
            proj: self.weights(&name("proj"), config.dim, sizes.heads)?,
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
        let scale = self.floats(&name("scale"), &[3])?;
        Ok(HyperConnection::new(
            self.weights(&name("fn"), copies * self.config.dim, mixes)?,
            self.floats(&name("base"), &[mixes])?,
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
            self.floats(&format!("blk.{layer}.attn_norm.weight"), &[dim])?,
            self.floats(&format!("blk.{layer}.ffn_norm.weight"), &[dim])?,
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
            self.stack(
                &name(&format!("ffn_{role}_exps")),
                cols,
                rows,
                sizes.experts,
            )
        };
        let gates = stacked("gate", dim, sizes.hidden)?;
        let ups = stacked("up", dim, sizes.hidden)?;
        let downs = stacked("down", sizes.hidden, dim)?;
        let experts = gates.into_iter().zip(ups).zip(downs);
        let experts = experts.map(|((gate, up), down)| {
            let [gate, up, down] = [gate, up, down].map(Weights::Mapped);
            Expert::new(gate, up, down, limits.swiglu_limit)
        });
        let shared =
            |role: &str, cols, rows| self.weights(&name(&format!("ffn_{role}_shexp")), cols, rows);
        let shared = Expert::new(
            shared("gate", dim, sizes.hidden)?,
            shared("up", dim, sizes.hidden)?,
            shared("down", sizes.hidden, dim)?,
            limits.shared_swiglu_limit,
        );
        let router = Router::new(
            self.weights(&name("ffn_gate_inp"), dim, sizes.experts)?,
            self.floats(&format!("blk.{layer}.exp_probs_b.bias"), &[sizes.experts])?,
            Picking {
                score: Score::SqrtSoftplus,
                used: sizes.used,
                scale: sizes.scale,
                normalize: sizes.normalize,
            },
        );
        Ok(Moe::new(router, experts.collect(), Some(shared)))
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
        let rank = count(self.get(embed)?.shape.dims().first().copied().unwrap_or(0));
        Ok(DraftWeights {
            main: self.weights("fc.weight", targets * dim, dim)?,
            main_norm: self.floats("enc.output_norm.weight", &[dim])?,
            norm: self.floats("output_norm.weight", &[dim])?,
            markov_embed: self.weights(embed, rank, vocab)?,
            markov_head: self.weights("markov_w2.weight", rank, vocab)?,
            confidence: self.floats("conf_proj.weight", &[dim + rank, 1])?,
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
        let slots = count(self.get(&corr("block_rel_bias"))?.shape.dims()[0]);
        let correction = Correction {
            hidden_norm: self.floats(&corr("hidden_norm"), &[dim])?,
            embed_norm: self.floats(&corr("embed_norm"), &[dim])?,
            gate: self.weights(&corr("ffn_gate"), 2 * dim, dim)?,
            up: self.weights(&corr("ffn_up"), 2 * dim, dim)?,
            down: self.weights(&corr("ffn_down"), dim, dim)?,
            q_a: self.weights(&corr("attn_q_a"), 2 * dim, sizes.q_rank)?,
            q_norm: self.floats(&corr("attn_q_a_norm"), &[sizes.q_rank])?,
            q_b: self.weights(&corr("attn_q_b"), sizes.q_rank, width)?,
            kv: self.weights(&corr("attn_kv"), 2 * dim, head_dim)?,
            kv_norm: self.floats(&corr("attn_kv_a_norm"), &[head_dim])?,
            sinks: self.floats(&corr("attn_sinks"), &[heads])?,
            block_sinks: self.floats(&corr("block_sinks"), &[heads])?,
            distance_bias: self.floats(&corr("block_rel_bias"), &[slots, heads])?,
            block_gate: self.weights(&corr("block_gate"), 2 * dim, heads)?,
            gate_bias: self.floats(&corr("block_gate_bias"), &[slots, heads])?,
            out_a: self.stacked_weights(
                &corr("attn_output_a"),
                width / sizes.out_groups,
                sizes.out_rank,
                sizes.out_groups,
            )?,
            out_b: self.weights(
                &corr("attn_output_b"),
                sizes.out_groups * sizes.out_rank,
                dim,
            )?,
        };
        Ok(FlyWeights {
            fusion: Fusion {
                project: self.weights("fusion.eh_proj.weight", 2 * dim, dim)?,
                embed_norm: self.floats("fusion.enorm.weight", &[dim])?,
                hidden_norm: self.floats("fusion.hnorm.weight", &[dim])?,
                gate: self.floats("fusion.gate.weight", &[dim])?,
            },
            norm: self.floats("output_norm.weight", &[dim])?,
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
        let tables = if (self.tensor)(TOKEN_MAP).is_some() {
            self.hash_tensors(sizes, vocab)?
        } else {
            self.hash_settings(sizes, vocab)?
        };
        let rules = NgramRules {
            max_ngram: sizes.max_ngram,
            heads: sizes.heads,
            before: Before::Pad(sizes.pad),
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
        let ids = self.integers(TOKEN_MAP, &[vocab])?;
        let token_map = ids.iter().enumerate().map(|(index, id)| {
            u32::try_from(*id).map_err(|_| LoadError::Value {
                name: TOKEN_MAP.to_owned(),
                index,
                value: *id,
                expected: "token ids are not negative",
            })
        });
        Ok(HashTables {
            token_map: Some(token_map.collect::<Result<Vec<u32>, _>>()?),
            multipliers: self.integers("engram_multipliers.weight", &[sizes.max_ngram, layers])?,
            primes: self.bounded(
                "engram_primes.weight",
                &[cols, layers],
                1,
                "bucket counts are positive",
            )?,
            offsets: self.bounded(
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
        let reach = ngrams.reach(index);
        let table = name("embd");
        let dims = self.get(&table)?.shape.dims();
        match *dims {
            [cols, rows] if cols == width(sizes.head_dim) => {
                if count(rows) < reach {
                    return Err(LoadError::Short {
                        name: table,
                        rows,
                        reach,
                    });
                }
            }
            _ => {
                return Err(LoadError::Shape {
                    name: table,
                    found: dims.to_vec(),
                    expected: vec![width(sizes.head_dim), width(reach)],
                });
            }
        }
        let rows = count(dims[1]);
        let copies = config.hyper.copies;
        let looked_up = (sizes.max_ngram - 1) * sizes.heads * sizes.head_dim;
        let kv = self.first(&[name("kv"), name("wkv")])?;
        let weights = EngramWeights {
            table: self.matrix(&table, sizes.head_dim, rows)?,
            kv: self.weights(&kv, looked_up, (copies + 1) * config.dim)?,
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
        if self.first(&[gate.clone(), name("q")])? == gate {
            return self.floats(&gate, &shape);
        }
        let (q, k) = (
            self.floats(&name("q"), &shape)?,
            self.floats(&name("k"), &shape)?,
        );
        Ok(q.into_iter().zip(k).map(|(q, k)| q * k).collect())
    }

    fn get(&self, name: &str) -> Result<TensorRef<'a>, LoadError> {
        (self.tensor)(name).ok_or_else(|| LoadError::Missing(vec![name.to_owned()]))
    }

    /// The first of `names`, each a name the same tensor may be stored under, that the model has.
    fn first(&self, names: &[String]) -> Result<String, LoadError> {
        let found = names.iter().find(|name| (self.tensor)(name).is_some());
        found
            .cloned()
            .ok_or_else(|| LoadError::Missing(names.to_vec()))
    }

    /// Tensor `name`, whose dimensions, innermost first, must be `expected`.
    fn shaped(&self, name: &str, expected: &[usize]) -> Result<TensorRef<'a>, LoadError> {
        let tensor = self.get(name)?;
        let expected: Vec<u64> = expected.iter().copied().map(width).collect();
        if tensor.shape.dims() != expected {
            return Err(LoadError::Shape {
                name: name.to_owned(),
                found: tensor.shape.dims().to_vec(),
                expected,
            });
        }
        Ok(tensor)
    }

    fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix<'a>, LoadError> {
        let tensor = self.shaped(name, &[cols, rows])?;
        Matrix::new(tensor.kind, tensor.shape.dims(), tensor.bytes).map_err(undecodable(name))
    }

    /// The matrix `name`, which the model multiplies with, still in the model's file.
    fn weights(&self, name: &str, cols: usize, rows: usize) -> Result<Weights<'a>, LoadError> {
        Ok(Weights::Mapped(self.matrix(name, cols, rows)?))
    }

    /// The `count` matrices of `rows` rows in `name`, which the model multiplies with, still in
    /// the model's file: stacked, or one after another in one matrix as newer conversions store
    /// them.
    fn stacked_weights(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Weights<'a>>, LoadError> {
        let tensor = match self.get(name)?.shape.dims().len() {
            2 => self.shaped(name, &[cols, rows * count])?,
            _ => self.shaped(name, &[cols, rows, count])?,
        };
        let dims = [cols, rows, count].map(width);
        let matrices =
            Matrix::stack(tensor.kind, &dims, tensor.bytes).map_err(undecodable(name))?;
        Ok(matrices.into_iter().map(Weights::Mapped).collect())
    }

    /// The `count` matrices stacked in `name`, or laid flat in it as one matrix of all their rows,
    /// the first's first.
    fn stack(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Matrix<'a>>, LoadError> {
        let dims = [cols, rows, count].map(width);
        let tensor = match self.shaped(name, &[cols, rows * count]) {
            Ok(flat) => flat,
            Err(_) => self.shaped(name, &[cols, rows, count])?,
        };
        Matrix::stack(tensor.kind, &dims, tensor.bytes).map_err(undecodable(name))
    }

    /// Tensor `name`'s values decoded to f32, innermost dimension first.
    fn floats(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, LoadError> {
        let tensor = self.shaped(name, expected)?;
        let cols = expected[0];
        let rows = expected[1..].iter().product();
        let matrix = Matrix::new(tensor.kind, &[width(cols), width(rows)], tensor.bytes)
            .map_err(undecodable(name))?;
        let mut values = vec![0.0; cols * rows];
        for (row, out) in values.chunks_exact_mut(cols).enumerate() {
            matrix.row(row, out);
        }
        Ok(values)
    }

    /// Tensor `name`'s integers, innermost dimension first.
    fn integers(&self, name: &str, expected: &[usize]) -> Result<Vec<i64>, LoadError> {
        let tensor = self.shaped(name, expected)?;
        match tensor.kind {
            GgmlType::I32 => {
                let (values, _) = tensor.bytes.as_chunks::<4>();
                Ok(values
                    .iter()
                    .map(|b| i64::from(i32::from_le_bytes(*b)))
                    .collect())
            }
            GgmlType::I64 => {
                let (values, _) = tensor.bytes.as_chunks::<8>();
                Ok(values.iter().map(|b| i64::from_le_bytes(*b)).collect())
            }
            found => Err(LoadError::Integers {
                name: name.to_owned(),
                found,
            }),
        }
    }

    /// Tensor `name`'s integers, each at least `least`.
    fn bounded(
        &self,
        name: &str,
        expected: &[usize],
        least: i64,
        rule: &'static str,
    ) -> Result<Vec<i64>, LoadError> {
        let values = self.integers(name, expected)?;
        match values.iter().position(|v| *v < least) {
            Some(index) => Err(LoadError::Value {
                name: name.to_owned(),
                index,
                value: values[index],
                expected: rule,
            }),
            None => Ok(values),
        }
    }
}

/// Names tensor `name` in the reason it cannot be decoded.
fn undecodable(name: &str) -> impl FnOnce(MatrixError) -> LoadError + '_ {
    move |source| LoadError::Matrix {
        name: name.to_owned(),
        source,
    }
}

/// A count GGUF stores, as the 64-bit targets this runs on hold it.
fn count(n: u64) -> usize {
    usize::try_from(n).expect("64-bit targets")
}

/// A dimension as GGUF stores it.
fn width(n: usize) -> u64 {
    u64::try_from(n).expect("dimensions fit in u64")
}
