//! Reads a DeepSeek-V4.1 model's layers out of its GGUF files, checking each tensor against the
//! shape the model's settings give it.

#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, AttentionWeights};
use crate::deepseek41::compressor::CompressorWeights;
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::engram::{Engram, EngramWeights, HashTables, NgramHash};
use crate::deepseek41::hyper::HyperConnection;
use crate::deepseek41::indexer::{IndexerWeights, KeyWeights};
use crate::deepseek41::model::draft::{Correction, DraftWeights, FlyWeights, Fusion};
use crate::deepseek41::moe::{Expert, Moe, Router};
use crate::gguf::{GgmlType, Gguf, TensorRef};
use crate::gpu::GpuError;
use crate::matrix::{Matrix, MatrixError};
use crate::weights::Weights;
use crate::weights::plan::ReadError;

/// Why a model's weights cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("the model has no tensor {0}")]
    Missing(String),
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
    Read(#[from] ReadError),
}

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
    config: Config,
}

impl<'a> Loader<'a> {
    /// A loader of the model in `gguf`, which `config` describes.
    #[must_use]
    pub fn new(gguf: &'a Gguf, config: Config) -> Self {
        Self::with_lookup(Box::new(|name| gguf.tensor(name)), config)
    }

    /// A loader that finds tensors with `tensor`.
    fn with_lookup(tensor: Box<Lookup<'a>>, config: Config) -> Self {
        Self { tensor, config }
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
            sizes,
        );
        Ok(Moe::new(router, experts.collect(), shared))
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
    /// [`LoadError`] naming the tensor at fault.
    pub fn ngram_hash(&self) -> Result<Option<NgramHash>, LoadError> {
        let Some(sizes) = &self.config.engram else {
            return Ok(None);
        };
        let layers = self.config.layers.iter().filter(|l| l.engram).count();
        let cols = (sizes.max_ngram - 1) * sizes.heads;
        let vocab = self.vocab()?;
        let ids = self.integers("engram_token_map.weight", &[vocab])?;
        let token_map = ids.iter().enumerate().map(|(index, id)| {
            u32::try_from(*id).map_err(|_| LoadError::Value {
                name: "engram_token_map.weight".to_owned(),
                index,
                value: *id,
                expected: "token ids are not negative",
            })
        });
        let token_map = token_map.collect::<Result<Vec<u32>, _>>()?;
        if sizes.pad.0 as usize >= vocab {
            return Err(LoadError::Pad {
                pad: sizes.pad.0,
                vocab,
            });
        }
        let tables = HashTables {
            token_map,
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
        };
        Ok(Some(NgramHash::new(tables, sizes)))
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
        let weights = EngramWeights {
            table: self.matrix(&table, sizes.head_dim, rows)?,
            kv: self.weights(&name("wkv"), looked_up, (copies + 1) * config.dim)?,
            q: self.floats(&name("q"), &[config.dim, copies])?,
            k: self.floats(&name("k"), &[config.dim, copies])?,
        };
        Ok(Some(Engram::new(weights, config, layer)))
    }

    fn get(&self, name: &str) -> Result<TensorRef<'a>, LoadError> {
        (self.tensor)(name).ok_or_else(|| LoadError::Missing(name.to_owned()))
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

    /// The `count` matrices stacked in `name`, which the model multiplies with, still in the
    /// model's file.
    fn stacked_weights(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Weights<'a>>, LoadError> {
        let matrices = self.stack(name, cols, rows, count)?;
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
