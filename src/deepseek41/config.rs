//! DeepSeek-V4.1's hyperparameters, as its GGUF metadata states them.

#[cfg(test)]
mod tests;

use crate::gguf::{Metadata, MetadataError, Value};
use crate::tokens::TokenId;
use std::collections::BTreeSet;

/// Activations are quantized in blocks of this many values wherever the reference rounds them.
const QUANT_BLOCK: usize = 32;

/// Settings that older conversions store under another name: (name, older name).
const OLDER_NAMES: [(&str, &str); 10] = [
    ("attention.kv_source_layers", "kv_source_layer_ids"),
    ("attention.indexer.source_layers", "index_source_layer_ids"),
    (
        "attention.indexer.candidate_source_layer",
        "attention.candidate_source_layer_id",
    ),
    (
        "attention.indexer.candidate_top_k_blocks",
        "attention.candidate_topk_blocks",
    ),
    (
        "attention.indexer.candidate_block_size",
        "attention.candidate_block_size",
    ),
    ("ple.layers", "engram.layer_ids"),
    ("ple.ngram_size", "engram_max_ngram_size"),
    ("ple.heads_per_ngram", "engram_n_heads"),
    ("embedding_length_per_layer_input", "engram_head_dim"),
    ("engram.pad_token_id", "engram_pad_token_id"),
];

/// The id `expert_gating_func` gives the square root of softplus as the experts' score.
const SQRT_SOFTPLUS: u64 = 4;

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
    #[error("metadata {} is missing", either(.keys))]
    Missing { keys: Vec<String> },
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
        read.check("block_count", count > 0, "must be at least 1")?;
        let attention = read.attention()?;
        let candidates = read.candidates()?;
        let engram_layers = read.engram_layers()?;
        let config = Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            rope: read.rope()?,
            indexer: read.indexer(&attention, candidates.map(|(_, sizes)| sizes))?,
            attention,
            moe: read.moe()?,
            hyper: read.hyper()?,
            engram: engram_layers.is_some().then(|| read.engram()).transpose()?,
            layers: read.layers(
                count,
                candidates.map(|(layer, _)| layer),
                engram_layers.unwrap_or_default(),
            )?,
        };
        read.check(
            "hash_layer_count",
            read.found("hash_layer_count").is_none() || read.size("hash_layer_count")? == 0,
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

    /// The keys setting `name` may be stored under, its own first.
    fn keys(name: &str) -> impl Iterator<Item = String> {
        let older = OLDER_NAMES.iter().filter(move |(newer, _)| *newer == name);
        std::iter::once(name)
            .chain(older.map(|(_, older)| *older))
            .map(Self::key)
    }

    /// The key that holds setting `name`, when the metadata has it.
    fn found(&self, name: &str) -> Option<String> {
        Self::keys(name).find(|key| self.0.get(key).is_some())
    }

    /// The key that holds setting `name`.
    fn require(&self, name: &str) -> Result<String, ConfigError> {
        self.found(name).ok_or_else(|| ConfigError::Missing {
            keys: Self::keys(name).collect(),
        })
    }

    fn invalid(&self, name: &str, reason: &'static str) -> ConfigError {
        ConfigError::Invalid {
            key: self.found(name).unwrap_or_else(|| Self::key(name)),
            reason,
        }
    }

    fn check(&self, name: &str, holds: bool, reason: &'static str) -> Result<(), ConfigError> {
        if holds {
            Ok(())
        } else {
            Err(self.invalid(name, reason))
        }
    }

    fn size(&self, name: &str) -> Result<usize, ConfigError> {
        let n = self.0.u64(&self.require(name)?)?;
        usize::try_from(n).map_err(|_| self.invalid(name, "is too large"))
    }

    fn sizes(&self, name: &str) -> Result<Vec<usize>, ConfigError> {
        self.0
            .u64s(&self.require(name)?)?
            .into_iter()
            .map(|n| usize::try_from(n).map_err(|_| self.invalid(name, "is too large")))
            .collect()
    }

    fn float(&self, name: &str) -> Result<f32, ConfigError> {
        Ok(self.0.f32(&self.require(name)?)?)
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, ConfigError> {
        Ok(self.0.f32s(&self.require(name)?)?)
    }

    fn string(&self, name: &str) -> Result<&str, ConfigError> {
        Ok(self.0.str(&self.require(name)?)?)
    }

    /// Setting `name`, a flag, when the metadata has it.
    fn flag(&self, name: &str) -> Result<Option<bool>, ConfigError> {
        Ok(self.found(name).map(|key| self.0.bool(&key)).transpose()?)
    }

    fn attention(&self) -> Result<AttentionSizes, ConfigError> {
        let heads = self.size("attention.head_count")?;
        let head_dim = self.size("attention.key_length")?;
        let rope_dim = self.size("rope.dimension_count")?;
        let out_groups = self.size("attention.output_group_count")?;
        self.check(
            "attention.head_count_kv",
            self.size("attention.head_count_kv")? == 1,
            "must be 1",
        )?;
        self.check(
            "attention.key_length",
            head_dim > 0 && head_dim.is_multiple_of(QUANT_BLOCK),
            "must be a positive multiple of 32",
        )?;
        self.check(
            "attention.value_length",
            self.size("attention.value_length")? == head_dim,
            "must equal the key length",
        )?;
        self.check(
            "rope.dimension_count",
            rope_dim.is_multiple_of(2) && rope_dim <= head_dim,
            "must be even and fit a head",
        )?;
        self.check(
            "attention.output_group_count",
            out_groups > 0
                && heads.is_multiple_of(out_groups)
                && (heads / out_groups * head_dim).is_multiple_of(QUANT_BLOCK),
            "must split the heads evenly",
        )?;
        let window = self.size("attention.sliding_window")?;
        self.check("attention.sliding_window", window > 0, "must be positive")?;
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
        self.check(
            "rope.scaling.type",
            self.string("rope.scaling.type")? == "yarn",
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
        let name = "attention.indexer.candidate_source_layer";
        let Some(value) = self.found(name).and_then(|key| self.0.get(&key)) else {
            return Ok(None);
        };
        if negative(value) {
            return Ok(None);
        }
        let candidates = Candidates {
            blocks: self.size("attention.indexer.candidate_top_k_blocks")?,
            block_size: self.size("attention.indexer.candidate_block_size")?,
        };
        self.check(
            "attention.indexer.candidate_block_size",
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
        self.check(
            "attention.indexer.key_length",
            head_dim.is_multiple_of(QUANT_BLOCK) && head_dim >= attention.rope_dim,
            "must be a multiple of 32 that holds the rotated dimensions",
        )?;
        let top_k = self.size("attention.indexer.top_k")?;
        self.check("attention.indexer.top_k", top_k > 0, "must be positive")?;
        Ok(IndexerSizes {
            heads: self.size("attention.indexer.head_count")?,
            head_dim,
            top_k,
            candidates,
        })
    }

    /// Checks the experts' score is the square root of softplus, by whichever settings say it.
    fn scoring(&self) -> Result<(), ConfigError> {
        let (gating, scoring) = ("expert_gating_func", "expert_scoring_func");
        let (by_id, by_name) = (self.found(gating), self.found(scoring));
        if by_id.is_none() && by_name.is_none() {
            return Err(ConfigError::Missing {
                keys: vec![Self::key(gating), Self::key(scoring)],
            });
        }
        if let Some(key) = by_id {
            let id = self.0.u64(&key)?;
            self.check(gating, id == SQRT_SOFTPLUS, "is unsupported")?;
        }
        if let Some(key) = by_name {
            let name = self.0.str(&key)?;
            self.check(scoring, name == "sqrtsoftplus", "is unsupported")?;
        }
        Ok(())
    }

    fn moe(&self) -> Result<Moe, ConfigError> {
        self.scoring()?;
        self.check(
            "expert_shared_count",
            self.size("expert_shared_count")? == 1,
            "must be 1",
        )?;
        let experts = self.size("expert_count")?;
        let used = self.size("expert_used_count")?;
        self.check(
            "expert_used_count",
            0 < used && used <= experts,
            "must be between 1 and the experts",
        )?;
        Ok(Moe {
            experts,
            used,
            hidden: self.size("expert_feed_forward_length")?,
            scale: self.float("expert_weights_scale")?,
            normalize: self.flag("expert_weights_norm")?.unwrap_or(false),
        })
    }

    fn hyper(&self) -> Result<Hyper, ConfigError> {
        let copies = self.size("hyper_connection.count")?;
        self.check("hyper_connection.count", copies > 0, "must be positive")?;
        let iterations = self.size("hyper_connection.sinkhorn_iterations")?;
        self.check(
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

    /// The layers with an engram, as `engram.present` and the layer list say; newer files mark the
    /// engram by the list alone.
    fn engram_layers(&self) -> Result<Option<Vec<usize>>, ConfigError> {
        let present = match self.flag("engram.present")? {
            Some(present) => present,
            None => self.found("ple.layers").is_some(),
        };
        present.then(|| self.sizes("ple.layers")).transpose()
    }

    fn engram(&self) -> Result<EngramSizes, ConfigError> {
        let max_ngram = self.size("ple.ngram_size")?;
        self.check("ple.ngram_size", max_ngram >= 2, "must be at least 2")?;
        let pad = self.0.u64(&self.require("engram.pad_token_id")?)?;
        Ok(EngramSizes {
            max_ngram,
            heads: self.size("ple.heads_per_ngram")?,
            head_dim: self.size("embedding_length_per_layer_input")?,
            pad: TokenId(
                u32::try_from(pad)
                    .map_err(|_| self.invalid("engram.pad_token_id", "is too large"))?,
            ),
        })
    }

    /// Each layer's settings, with its role in the attention state that layers share.
    fn layers(
        &self,
        count: usize,
        candidate_source: Option<usize>,
        engram: Vec<usize>,
    ) -> Result<Vec<Layer>, ConfigError> {
        let ratios = self.sizes("attention.compress_ratios")?;
        self.check(
            "attention.compress_ratios",
            ratios.len() >= count,
            "must give every layer a ratio",
        )?;
        let limits = self.floats("swiglu_clamp_exp")?;
        self.check(
            "swiglu_clamp_exp",
            limits.len() == count,
            "must give every layer a limit",
        )?;
        let shared_limits = self.floats("swiglu_clamp_shexp")?;
        self.check(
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
        let sources = within(self.sizes("attention.kv_source_layers")?)?;
        let indexers = within(self.sizes("attention.indexer.source_layers")?)?;
        within(candidate_source.into_iter().collect())?;
        let engram = within(engram)?;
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

/// `keys` as one may name a setting stored under any of them.
fn either(keys: &[String]) -> String {
    let quoted: Vec<String> = keys.iter().map(|key| format!("`{key}`")).collect();
    quoted.join(" or ")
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
