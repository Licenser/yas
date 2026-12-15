//! Qwen4's hyperparameters, as its GGUF metadata (architecture `qwen4exp`) states them.

#[cfg(test)]
mod tests;

use crate::gguf::{Metadata, MetadataError, Value};
use crate::gpu::Bytes;
use crate::tokens::{TokenCount, TokenId};
use half::f16;

/// The `general.architecture` of Qwen4's GGUFs, which prefixes its settings.
pub const ARCHITECTURE: &str = "qwen4exp";

/// The shape and settings of a Qwen4 model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of each residual stream.
    pub dim: usize,
    /// The most positions the model was built for.
    pub context: usize,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    pub attention: AttentionSizes,
    pub delta: DeltaSizes,
    pub moe: MoeSizes,
    pub hyper: HyperSizes,
    pub indexer: IndexerSizes,
    pub ple: PleSizes,
    /// How each layer of the trunk mixes tokens.
    pub layers: Vec<Mixer>,
    /// How the next-token layer after the trunk mixes tokens, where the model has one.
    pub next: Option<Mixer>,
}

/// How a layer mixes tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// A gated delta net, which carries a state from token to token.
    Delta,
    /// Attention over earlier tokens' keys and values.
    Attention,
}

/// Gated attention over grouped key-value heads.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionSizes {
    pub heads: usize,
    pub kv_heads: usize,
    /// Width of a head's query, key and value.
    pub head_dim: usize,
    /// The leading dimensions of a head that are rotated by position, as halves apart.
    pub rope_dim: usize,
    pub rope_base: f32,
}

/// The gated delta net's heads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaSizes {
    /// Width of each head, and of each head's state in both directions.
    pub head_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    /// Taps of the causal convolution over the queries, keys and values.
    pub taps: usize,
}

/// The routed experts and the shared expert.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSizes {
    pub experts: usize,
    pub used: usize,
    pub hidden: usize,
    pub shared_hidden: usize,
}

/// The copies of the residual stream and the rank of the gates that read them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HyperSizes {
    pub copies: usize,
    pub rank: usize,
}

/// The indexer that picks the keys attention reads once there are many.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexerSizes {
    pub heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
    /// Keys pooled into each indexed block.
    pub ratio: usize,
}

/// The per-layer embedding of hashed n-grams, which one layer adds to its streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleSizes {
    pub layer: usize,
    /// The longest n-gram hashed.
    pub ngram: usize,
    /// Hash heads per n-gram length.
    pub heads: usize,
    /// Taps of its causal convolution, `ngram` rows apart.
    pub taps: usize,
    /// The token that cuts the n-grams before it.
    pub eos: TokenId,
    /// Width of a row of the table.
    pub head_dim: usize,
    pub multipliers: Vec<i64>,
    /// Each head's first row in the table.
    pub offsets: Vec<i64>,
    /// Each head's count of rows.
    pub buckets: Vec<i64>,
}

/// Why metadata does not describe a model this engine runs.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("metadata `{key}` {reason}")]
    Invalid { key: String, reason: &'static str },
}

impl Config {
    /// Reads the settings of the `qwen4exp` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = Reader(metadata);
        let dim = read.size("embedding_length")?;
        let hyper = HyperSizes {
            copies: read.size("hyper_connection.count")?,
            rank: read.size("hyper_connection.low_rank")?,
        };
        Reader::check(
            "hyper_connection.count",
            hyper.copies > 0,
            "must be positive",
        )?;
        Ok(Self {
            dim,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            attention: read.attention()?,
            delta: read.delta()?,
            moe: MoeSizes {
                experts: read.size("expert_count")?,
                used: read.size("expert_used_count")?,
                hidden: read.size("expert_feed_forward_length")?,
                shared_hidden: read.size("expert_shared_feed_forward_length")?,
            },
            hyper,
            indexer: read.indexer()?,
            ple: read.ple(dim)?,
            layers: read.layers()?,
            next: read.next()?,
        })
    }

    /// The most tokens a conversation holds, prompt and answer together.
    #[must_use]
    pub fn context_tokens(&self) -> TokenCount {
        TokenCount(u32::try_from(self.context).unwrap_or(u32::MAX))
    }

    /// GPU memory a token takes across the attention layers, the next-token layer's too where
    /// `next`: its keys and values and its index key in f16, and its share of its block's pooled
    /// key in f32.
    #[must_use]
    pub fn row_bytes(&self, next: bool) -> Bytes {
        let mixers = self.layers.iter().chain(self.next.iter().filter(|_| next));
        let layers = mixers.filter(|&&mixer| mixer == Mixer::Attention).count();
        let (a, i) = (&self.attention, &self.indexer);
        let rows = 2 * a.kv_heads * a.head_dim * size_of::<f16>();
        let index = i.head_dim * size_of::<f16>() + i.head_dim * size_of::<f32>() / i.ratio;
        Bytes(layers * (rows + index))
    }

    /// The most tokens a conversation holds when `room` holds its attention rows, the next-token
    /// layer's too where `next`: the model's context, or as many tokens as `room` takes rows of.
    #[must_use]
    pub fn context_within(&self, room: Bytes, next: bool) -> TokenCount {
        let rows = room.0 / self.row_bytes(next).0.max(1);
        TokenCount(u32::try_from(rows.min(self.context)).unwrap_or(u32::MAX))
    }
}

/// Reads keys of the `qwen4exp` architecture.
struct Reader<'a>(&'a Metadata);

impl Reader<'_> {
    fn key(name: &str) -> String {
        format!("{ARCHITECTURE}.{name}")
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
        (self.0.u64s(&Self::key(name))?.into_iter())
            .map(|n| usize::try_from(n).map_err(|_| Self::invalid(name, "is too large")))
            .collect()
    }

    fn signed(&self, name: &str) -> Result<Vec<i64>, ConfigError> {
        (self.0.u64s(&Self::key(name))?.into_iter())
            .map(|n| i64::try_from(n).map_err(|_| Self::invalid(name, "is too large")))
            .collect()
    }

    fn float(&self, name: &str) -> Result<f32, ConfigError> {
        Ok(self.0.f32(&Self::key(name))?)
    }

    fn attention(&self) -> Result<AttentionSizes, ConfigError> {
        let heads = self.size("attention.head_count")?;
        let kv_heads = self.size("attention.head_count_kv")?;
        let head_dim = self.size("attention.key_length")?;
        let rope_dim = self.size("rope.dimension_count")?;
        Self::check(
            "attention.head_count_kv",
            kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "must divide the heads",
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
        Ok(AttentionSizes {
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            rope_base: self.float("rope.freq_base")?,
        })
    }

    fn delta(&self) -> Result<DeltaSizes, ConfigError> {
        let sizes = DeltaSizes {
            head_dim: self.size("ssm.state_size")?,
            key_heads: self.size("ssm.group_count")?,
            value_heads: self.size("ssm.time_step_rank")?,
            taps: self.size("ssm.conv_kernel")?,
        };
        Self::check(
            "ssm.time_step_rank",
            sizes.key_heads > 0 && sizes.value_heads.is_multiple_of(sizes.key_heads),
            "must be a multiple of the key heads",
        )?;
        Self::check(
            "ssm.inner_size",
            self.size("ssm.inner_size")? == sizes.value_heads * sizes.head_dim,
            "must be the value heads' width",
        )?;
        Ok(sizes)
    }

    fn indexer(&self) -> Result<IndexerSizes, ConfigError> {
        let ratios = self.sizes("attention.compress_ratios")?;
        let ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or(1);
        Ok(IndexerSizes {
            heads: self.size("attention.indexer.head_count")?,
            head_dim: self.size("attention.indexer.key_length")?,
            top_k: self.size("attention.indexer.top_k")?,
            ratio,
        })
    }

    fn ple(&self, dim: usize) -> Result<PleSizes, ConfigError> {
        let layers = self.sizes("ple.layers")?;
        Self::check("ple.layers", layers.len() == 1, "must name one layer")?;
        let ngram = self.size("ple.ngram_size")?;
        let heads = self.size("ple.heads_per_ngram")?;
        let head_dim = self.size("embedding_length_per_layer_input")?;
        Self::check("ple.ngram_size", ngram >= 2, "must be at least 2")?;
        Self::check(
            "embedding_length_per_layer_input",
            (ngram - 1) * heads * head_dim == dim,
            "must make one stream of its heads",
        )?;
        let eos = self.0.u64(&Self::key("ple.eos_token_id"))?;
        let sizes = PleSizes {
            layer: layers[0],
            ngram,
            heads,
            taps: self.size("ple.conv_kernel")?,
            eos: TokenId(
                u32::try_from(eos)
                    .map_err(|_| Self::invalid("ple.eos_token_id", "is too large"))?,
            ),
            head_dim,
            multipliers: self.signed("ple.layer_multipliers")?,
            offsets: self.signed("ple.head_offsets")?,
            buckets: self.signed("ple.head_vocab_sizes")?,
        };
        let cols = (ngram - 1) * heads;
        Self::check(
            "ple.layer_multipliers",
            sizes.multipliers.len() == ngram,
            "must give one a token",
        )?;
        Self::check(
            "ple.head_offsets",
            sizes.offsets.len() == cols,
            "must give one a head",
        )?;
        Self::check(
            "ple.head_vocab_sizes",
            sizes.buckets.len() == cols,
            "must give one a head",
        )?;
        Ok(sizes)
    }

    /// The mixer of each layer before the next-token layers.
    fn layers(&self) -> Result<Vec<Mixer>, ConfigError> {
        let (count, next) = self.counts()?;
        self.mixers(0..count - next)
    }

    /// The mixer of the first next-token layer, where the model has one.
    fn next(&self) -> Result<Option<Mixer>, ConfigError> {
        let (count, next) = self.counts()?;
        Ok(self.mixers(count - next..count)?.first().copied())
    }

    /// The model's layers, and how many of them, the last, predict tokens further ahead.
    fn counts(&self) -> Result<(usize, usize), ConfigError> {
        let count = self.size("block_count")?;
        let next = self.size("nextn_predict_layers").unwrap_or(0);
        Self::check("block_count", count > next, "must leave a layer")?;
        Ok((count, next))
    }

    /// The mixers of `layers`.
    fn mixers(&self, layers: std::ops::Range<usize>) -> Result<Vec<Mixer>, ConfigError> {
        let recurrent = self.0.array(&Self::key("attention.recurrent_layers"))?;
        Self::check(
            "attention.recurrent_layers",
            recurrent.len() >= layers.end,
            "must cover every layer",
        )?;
        recurrent[layers]
            .iter()
            .map(|value| match value {
                Value::Bool(true) => Ok(Mixer::Delta),
                Value::Bool(false) => Ok(Mixer::Attention),
                _ => Err(Self::invalid(
                    "attention.recurrent_layers",
                    "must be booleans",
                )),
            })
            .collect()
    }
}
