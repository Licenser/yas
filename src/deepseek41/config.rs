//! DeepSeek-V4.1's hyperparameters, as its GGUF metadata states them.

#[cfg(test)]
mod tests;

use crate::gguf::{Metadata, MetadataError, Value};
use crate::tokens::TokenId;
use std::collections::BTreeSet;

/// Activations are quantized in blocks of this many values wherever the reference rounds them.
const QUANT_BLOCK: usize = 32;

/// The shape and settings of a DeepSeek-V4.1 model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of the residual stream.
    pub dim: usize,
    /// The most positions the model was built for.
    pub context: usize,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    pub attention: AttentionSizes,
    pub rope: Rope,
    pub indexer: IndexerSizes,
    pub moe: Moe,
    pub hyper: Hyper,
    pub engram: Option<EngramSizes>,
    pub layers: Vec<Layer>,
}

/// Multi-head latent attention over one shared key-value head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionSizes {
    pub heads: usize,
    /// Width of a query head and of the shared key, which is also the value.
    pub head_dim: usize,
    /// The trailing dimensions of a head that are rotated by position.
    pub rope_dim: usize,
    /// Width of the low-rank query.
    pub q_rank: usize,
    /// Groups of heads the output projection treats apart.
    pub out_groups: usize,
    /// Width of each group's low-rank output.
    pub out_rank: usize,
    /// Positions of the sliding window.
    pub window: usize,
}

/// Rotary position embeddings: plain in window layers, stretched by `YaRN` in compressed ones.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    pub window_theta: f32,
    pub compressed_theta: f32,
    pub yarn: Yarn,
}

/// `YaRN` frequency scaling.
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub original_context: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// The indexer that picks which compressed positions a query attends to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexerSizes {
    pub heads: usize,
    pub head_dim: usize,
    /// Compressed positions each query keeps.
    pub top_k: usize,
    pub candidates: Option<Candidates>,
}

/// The first of two selection levels: blocks of compressed positions an indexer may pick from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
    pub blocks: usize,
    pub block_size: usize,
}

/// The mixture of experts: routed experts plus one shared expert every token goes through.
#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    pub experts: usize,
    /// Experts each token is routed to.
    pub used: usize,
    /// Hidden width of each expert.
    pub hidden: usize,
    /// Factor on the routing weights.
    pub scale: f32,
    /// Whether a token's routing weights are scaled to sum to one first.
    pub normalize: bool,
}

/// Hyper-connections: the residual stream as parallel copies, mixed by learned coefficients.
#[derive(Clone, Debug, PartialEq)]
pub struct Hyper {
    pub copies: usize,
    /// Sinkhorn normalizations of the mixing matrix.
    pub iterations: usize,
    pub eps: f32,
}

/// The engram: n-gram hash lookups added to the stream at some layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramSizes {
    /// The longest n-gram hashed; each position hashes the 2-grams up to it.
    pub max_ngram: usize,
    /// Hash heads per n-gram size.
    pub heads: usize,
    /// Width of one looked-up row.
    pub head_dim: usize,
    /// The token that fills n-gram slots before the sequence starts.
    pub pad: TokenId,
}

/// One block's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub attention: Attention,
    /// Whether the engram adds its lookup before this block.
    pub engram: bool,
    /// Clamp on the routed experts' activations.
    pub swiglu_limit: f32,
    /// Clamp on the shared expert's activations.
    pub shared_swiglu_limit: f32,
}

/// What a layer attends over, and its part in the state layers share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    /// The sliding window only.
    Window,
    /// Keys another model's layer hands over, rotated as its compressed layers rotate theirs.
    Handed,
    /// The window and compressed positions, each standing for `ratio` tokens.
    Compressed {
        ratio: usize,
        /// Whether this layer writes the compressed cache; otherwise it reads the last writer's.
        compresses: bool,
        /// How this layer picks positions; without one it reuses the last indexer's picks.
        indexer: Option<Indexer>,
    },
}

/// How an indexing layer picks compressed positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indexer {
    /// From all positions.
    Plain,
    /// From all positions, and it also picks the candidate blocks later indexers pick from.
    CandidateSource,
    /// From the candidate blocks only.
    Candidates,
}

/// Why metadata does not describe a model this engine runs.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("metadata `{key}` {reason}")]
    Invalid { key: String, reason: &'static str },
    #[error("layer {layer}: {reason}")]
    Layer { layer: usize, reason: &'static str },
}

impl Config {
    /// Reads the settings of the `deepseek41` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = Reader(metadata);
        let count = read.size("block_count")?;
        Reader::check("block_count", count > 0, "must be at least 1")?;
        let attention = read.attention()?;
        let candidates = read.candidates()?;
        let config = Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            rope: read.rope()?,
            indexer: read.indexer(&attention, candidates.map(|(_, sizes)| sizes))?,
            attention,
            moe: read.moe()?,
            hyper: read.hyper()?,
            engram: read.engram()?,
            layers: read.layers(count, candidates.map(|(layer, _)| layer))?,
        };
        Reader::check(
            "hash_layer_count",
            read.0.get(&Reader::key("hash_layer_count")).is_none()
                || read.size("hash_layer_count")? == 0,
            "is unsupported",
        )?;
        Ok(config)
    }
}

/// Reads keys of the `deepseek41` architecture.
struct Reader<'a>(&'a Metadata);

impl Reader<'_> {
    fn key(name: &str) -> String {
        format!("deepseek41.{name}")
    }

    fn invalid(name: &str, reason: &'static str) -> ConfigError {
        ConfigError::Invalid {
            key: Self::key(name),
            reason,
        }
    }

    fn check(name: &str, holds: bool, reason: &'static str) -> Result<(), ConfigError> {
        if holds {
            Ok(())
        } else {
            Err(Self::invalid(name, reason))
        }
    }

    fn size(&self, name: &str) -> Result<usize, ConfigError> {
        let n = self.0.u64(&Self::key(name))?;
        usize::try_from(n).map_err(|_| Self::invalid(name, "is too large"))
    }

    fn sizes(&self, name: &str) -> Result<Vec<usize>, ConfigError> {
        self.0
            .u64s(&Self::key(name))?
            .into_iter()
            .map(|n| usize::try_from(n).map_err(|_| Self::invalid(name, "is too large")))
            .collect()
    }

    fn float(&self, name: &str) -> Result<f32, ConfigError> {
        Ok(self.0.f32(&Self::key(name))?)
    }

    /// Whether `name` is set and true.
    fn flag(&self, name: &str) -> Result<bool, ConfigError> {
        match self.0.get(&Self::key(name)) {
            None => Ok(false),
            Some(_) => Ok(self.0.bool(&Self::key(name))?),
        }
    }

    fn attention(&self) -> Result<AttentionSizes, ConfigError> {
        let heads = self.size("attention.head_count")?;
        let head_dim = self.size("attention.key_length")?;
        let rope_dim = self.size("rope.dimension_count")?;
        let out_groups = self.size("attention.output_group_count")?;
        Self::check(
            "attention.head_count_kv",
            self.size("attention.head_count_kv")? == 1,
            "must be 1",
        )?;
        Self::check(
            "attention.key_length",
            head_dim > 0 && head_dim.is_multiple_of(QUANT_BLOCK),
            "must be a positive multiple of 32",
        )?;
        Self::check(
            "attention.value_length",
            self.size("attention.value_length")? == head_dim,
            "must equal the key length",
        )?;
        Self::check(
            "rope.dimension_count",
            rope_dim.is_multiple_of(2) && rope_dim <= head_dim,
            "must be even and fit a head",
        )?;
        Self::check(
            "attention.output_group_count",
            out_groups > 0
                && heads.is_multiple_of(out_groups)
                && (heads / out_groups * head_dim).is_multiple_of(QUANT_BLOCK),
            "must split the heads evenly",
        )?;
        let window = self.size("attention.sliding_window")?;
        Self::check("attention.sliding_window", window > 0, "must be positive")?;
        Ok(AttentionSizes {
            heads,
            head_dim,
            rope_dim,
            q_rank: self.size("attention.q_lora_rank")?,
            out_groups,
            out_rank: self.size("attention.output_lora_rank")?,
            window,
        })
    }

    fn rope(&self) -> Result<Rope, ConfigError> {
        Self::check(
            "rope.scaling.type",
            self.0.str(&Self::key("rope.scaling.type"))? == "yarn",
            "is unsupported",
        )?;
        Ok(Rope {
            window_theta: self.float("rope.freq_base")?,
            compressed_theta: self.float("attention.compress_rope_freq_base")?,
            yarn: Yarn {
                factor: self.float("rope.scaling.factor")?,
                original_context: self.size("rope.scaling.original_context_length")?,
                beta_fast: self.float("rope.scaling.yarn_beta_fast")?,
                beta_slow: self.float("rope.scaling.yarn_beta_slow")?,
            },
        })
    }

    /// The candidate source layer and the candidate blocks, when candidates are on.
    fn candidates(&self) -> Result<Option<(usize, Candidates)>, ConfigError> {
        let name = "attention.candidate_source_layer_id";
        let Some(value) = self.0.get(&Self::key(name)) else {
            return Ok(None);
        };
        if negative(value) {
            return Ok(None);
        }
        let candidates = Candidates {
            blocks: self.size("attention.candidate_topk_blocks")?,
            block_size: self.size("attention.candidate_block_size")?,
        };
        Self::check(
            "attention.candidate_block_size",
            candidates.blocks > 0 && candidates.block_size > 0,
            "must be positive, as must the candidate blocks",
        )?;
        Ok(Some((self.size(name)?, candidates)))
    }

    fn indexer(
        &self,
        attention: &AttentionSizes,
        candidates: Option<Candidates>,
    ) -> Result<IndexerSizes, ConfigError> {
        let head_dim = self.size("attention.indexer.key_length")?;
        Self::check(
            "attention.indexer.key_length",
            head_dim.is_multiple_of(QUANT_BLOCK) && head_dim >= attention.rope_dim,
            "must be a multiple of 32 that holds the rotated dimensions",
        )?;
        let top_k = self.size("attention.indexer.top_k")?;
        Self::check("attention.indexer.top_k", top_k > 0, "must be positive")?;
        Ok(IndexerSizes {
            heads: self.size("attention.indexer.head_count")?,
            head_dim,
            top_k,
            candidates,
        })
    }

    fn moe(&self) -> Result<Moe, ConfigError> {
        Self::check(
            "expert_scoring_func",
            self.0.str(&Self::key("expert_scoring_func"))? == "sqrtsoftplus",
            "is unsupported",
        )?;
        Self::check(
            "expert_shared_count",
            self.size("expert_shared_count")? == 1,
            "must be 1",
        )?;
        let experts = self.size("expert_count")?;
        let used = self.size("expert_used_count")?;
        Self::check(
            "expert_used_count",
            0 < used && used <= experts,
            "must be between 1 and the experts",
        )?;
        Ok(Moe {
            experts,
            used,
            hidden: self.size("expert_feed_forward_length")?,
            scale: self.float("expert_weights_scale")?,
            normalize: self.flag("expert_weights_norm")?,
        })
    }

    fn hyper(&self) -> Result<Hyper, ConfigError> {
        let copies = self.size("hyper_connection.count")?;
        Self::check("hyper_connection.count", copies > 0, "must be positive")?;
        let iterations = self.size("hyper_connection.sinkhorn_iterations")?;
        Self::check(
            "hyper_connection.sinkhorn_iterations",
            iterations > 0,
            "must be positive",
        )?;
        Ok(Hyper {
            copies,
            iterations,
            eps: self.float("hyper_connection.epsilon")?,
        })
    }

    fn engram(&self) -> Result<Option<EngramSizes>, ConfigError> {
        if !self.flag("engram.present")? {
            return Ok(None);
        }
        let max_ngram = self.size("engram_max_ngram_size")?;
        Self::check(
            "engram_max_ngram_size",
            max_ngram >= 2,
            "must be at least 2",
        )?;
        let pad = self.0.u64(&Self::key("engram_pad_token_id"))?;
        Ok(Some(EngramSizes {
            max_ngram,
            heads: self.size("engram_n_heads")?,
            head_dim: self.size("engram_head_dim")?,
            pad: TokenId(
                u32::try_from(pad)
                    .map_err(|_| Self::invalid("engram_pad_token_id", "is too large"))?,
            ),
        }))
    }

    /// Each layer's settings, with its role in the attention state that layers share.
    fn layers(
        &self,
        count: usize,
        candidate_source: Option<usize>,
    ) -> Result<Vec<Layer>, ConfigError> {
        let ratios = self.sizes("attention.compress_ratios")?;
        Self::check(
            "attention.compress_ratios",
            ratios.len() >= count,
            "must give every layer a ratio",
        )?;
        let limits = self.0.f32s(&Self::key("swiglu_clamp_exp"))?;
        Self::check(
            "swiglu_clamp_exp",
            limits.len() == count,
            "must give every layer a limit",
        )?;
        let shared_limits = self.0.f32s(&Self::key("swiglu_clamp_shexp"))?;
        Self::check(
            "swiglu_clamp_shexp",
            shared_limits.len() == count,
            "must give every layer a limit",
        )?;
        let within = |ids: Vec<usize>| -> Result<BTreeSet<usize>, ConfigError> {
            match ids.iter().find(|&&id| id >= count) {
                Some(&layer) => Err(ConfigError::Layer {
                    layer,
                    reason: "is beyond the last layer",
                }),
                None => Ok(ids.into_iter().collect()),
            }
        };
        let sources = within(self.sizes("kv_source_layer_ids")?)?;
        let indexers = within(self.sizes("index_source_layer_ids")?)?;
        within(candidate_source.into_iter().collect())?;
        let engram = if self.flag("engram.present")? {
            within(self.sizes("engram.layer_ids")?)?
        } else {
            BTreeSet::new()
        };
        let mut layers = Vec::with_capacity(count);
        for (layer, &ratio) in ratios[..count].iter().enumerate() {
            let fail = |reason| ConfigError::Layer { layer, reason };
            let attention = if ratio == 0 {
                if sources.contains(&layer)
                    || indexers.contains(&layer)
                    || candidate_source == Some(layer)
                {
                    return Err(fail("a window layer neither compresses nor indexes"));
                }
                Attention::Window
            } else {
                let last = |set: &BTreeSet<usize>| set.range(..=layer).next_back().copied();
                let source = last(&sources).ok_or_else(|| fail("no layer before compresses"))?;
                if ratios[source] != ratio {
                    return Err(fail("its compressed cache has another ratio"));
                }
                let compresses = source == layer;
                let indexer = if indexers.contains(&layer) {
                    Some(match candidate_source {
                        Some(c) if c == layer => Indexer::CandidateSource,
                        Some(c) if c < layer => {
                            if ratios[c] != ratio {
                                return Err(fail("its candidates are over another ratio"));
                            }
                            Indexer::Candidates
                        }
                        _ => Indexer::Plain,
                    })
                } else if compresses {
                    return Err(fail("a layer that compresses must index"));
                } else {
                    None
                };
                if candidate_source == Some(layer) && indexer.is_none() {
                    return Err(fail("the candidate source must index"));
                }
                Attention::Compressed {
                    ratio,
                    compresses,
                    indexer,
                }
            };
            layers.push(Layer {
                attention,
                engram: engram.contains(&layer),
                swiglu_limit: limits[layer],
                shared_swiglu_limit: shared_limits[layer],
            });
        }
        Ok(layers)
    }
}

/// Whether `value` is a negative integer, which turns a layer setting off.
fn negative(value: &Value) -> bool {
    match *value {
        Value::I8(n) => n < 0,
        Value::I16(n) => n < 0,
        Value::I32(n) => n < 0,
        Value::I64(n) => n < 0,
        _ => false,
    }
}
