//! Qwen4's hyperparameters, as its GGUF metadata (architecture `qwen4exp`) states them.

#[cfg(test)]
mod tests;

use crate::attention::Heads;
use crate::attention::at::InTurn;
use crate::attention::kept::{Form, KeepsRows, KeptHeads, KeptRows, Precision};
use crate::delta::DeltaSizes;
use crate::gpu::Bytes;
use crate::model_files::Metadata;
use crate::rows::Score;
pub use crate::settings::ConfigError;
use crate::settings::Settings;
use crate::tokens::TokenId;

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
    /// The next-token layers after that one, which nothing reads.
    pub unused: usize,
    /// GPU memory that a token's product takes beside its input and output with the widest matrix of the file's layers
    /// in STQ or EXL3 but the experts', 0 without one.
    pub dense_in_tiles: usize,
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
    /// Which of the pairs turn by a picture's rows and columns.
    pub in_turn: InTurn,
    /// How the keys and values are kept.
    pub kept: Precision,
}

impl AttentionSizes {
    /// The heads as the attention's kernels take them.
    #[must_use]
    pub fn grouped(&self) -> Heads {
        Heads {
            queries: self.heads,
            keys: self.kv_heads,
            dim: self.head_dim,
        }
    }
}

/// The routed experts and the shared expert.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSizes {
    pub experts: usize,
    pub used: usize,
    pub hidden: usize,
    pub shared_hidden: usize,
    /// Whether the file holds routed experts in STQ or EXL3.
    pub in_stq: bool,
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
    /// The token that n-grams hold for each row of a picture, where the file names one.
    pub picture: Option<TokenId>,
    /// Width of a row of the table.
    pub head_dim: usize,
    pub multipliers: Vec<i64>,
    /// Each head's first row in the table.
    pub offsets: Vec<i64>,
    /// Each head's count of rows.
    pub buckets: Vec<i64>,
}

impl Config {
    /// Reads the settings of the `qwen4exp` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let (mixers, trunk) = mixers(read)?;
        let dim = read.size("embedding_length")?;
        let hyper = HyperSizes {
            copies: read.size("hyper_connection.count")?,
            rank: read.size("hyper_connection.low_rank")?,
        };
        read.check(
            "hyper_connection.count",
            hyper.copies > 0,
            "must be positive",
        )?;
        Ok(Self {
            dim,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            attention: attention(read)?,
            delta: delta(read)?,
            moe: moe(read)?,
            hyper,
            indexer: indexer(read, &mixers)?,
            ple: ple(read, dim, trunk)?,
            layers: mixers[..trunk].to_vec(),
            next: mixers.get(trunk).copied(),
            unused: mixers.len().saturating_sub(trunk + 1),
            dense_in_tiles: 0,
        })
    }

    /// The settings with the next-token layer of the file that `drafter` describes.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when the file has no such layer, or the layers before it are not as many as
    /// the model's.
    pub fn with_next_of(self, drafter: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(drafter, ARCHITECTURE, &[]);
        let (mixers, trunk) = mixers(read)?;
        let name = "nextn_predict_layers";
        read.check(name, mixers.len() > trunk, "must count a layer")?;
        read.check(
            "block_count",
            trunk == self.layers.len(),
            "must continue the model's layers",
        )?;
        Ok(Self {
            next: mixers.get(trunk).copied(),
            unused: mixers.len() - trunk - 1,
            ..self
        })
    }

    /// GPU memory a token takes across the attention layers, the next-token layer's too where
    /// `next`: its keys and values, and its share of its block's pooled index key in f32.
    #[must_use]
    pub fn row_bytes(&self, next: bool) -> Bytes {
        // Those of a block hold for a whole pooled row.
        let block = self.indexer.ratio;
        Bytes(self.kept_bytes(next, block).0 / block)
    }
}

impl KeepsRows for Config {
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptRows> {
        let next = self.next.iter().filter(move |_| drafts);
        let attending = (self.layers.iter().chain(next)).filter(|&&m| m == Mixer::Attention);
        let (a, i) = (&self.attention, &self.indexer);
        let heads = KeptRows {
            per: 1,
            heads: 2 * a.kv_heads,
            dim: a.head_dim,
            form: a.kept.into(),
        };
        let pooled = KeptRows {
            per: i.ratio,
            heads: 1,
            dim: i.head_dim,
            form: Form::Floats,
        };
        attending.flat_map(move |_| [heads, pooled])
    }
}

impl AttentionSizes {
    /// What a layer keeps of each position.
    #[must_use]
    pub fn kept_heads(&self) -> KeptHeads {
        KeptHeads {
            heads: self.kv_heads,
            dim: self.head_dim,
        }
    }
}

fn attention(read: &Settings) -> Result<AttentionSizes, ConfigError> {
    read.unscaled_rope()?;
    read.honoured("attention.causal", Settings::bool, |causal| causal)?;
    let heads = read.size("attention.head_count")?;
    let kv_heads = read.size("attention.head_count_kv")?;
    let head_dim = read.size("attention.key_length")?;
    let rope_dim = read.size("rope.dimension_count")?;
    read.check(
        "attention.head_count_kv",
        kv_heads > 0 && heads.is_multiple_of(kv_heads),
        "must divide the heads",
    )?;
    read.check(
        "attention.value_length",
        read.size("attention.value_length")? == head_dim,
        "must equal the key length",
    )?;
    read.check(
        "rope.dimension_count",
        rope_dim.is_multiple_of(2) && rope_dim <= head_dim,
        "must be even and fit a head",
    )?;
    let sections = "rope.dimension_sections";
    let in_turn = match read.optional(sections, Settings::sizes)? {
        None => InTurn(rope_dim / 2),
        Some(each) => InTurn::of(&each, rope_dim / 2)
            .ok_or_else(|| read.invalid(sections, "is unsupported"))?,
    };
    Ok(AttentionSizes {
        heads,
        kv_heads,
        head_dim,
        rope_dim,
        rope_base: read.float("rope.freq_base")?,
        in_turn,
        kept: Precision::default(),
    })
}

fn delta(read: &Settings) -> Result<DeltaSizes, ConfigError> {
    let head_dim = read.size("ssm.state_size")?;
    let sizes = DeltaSizes {
        key_dim: head_dim,
        value_dim: head_dim,
        key_heads: read.size("ssm.group_count")?,
        value_heads: read.size("ssm.time_step_rank")?,
        updates: 1,
        taps: read.size("ssm.conv_kernel")?,
    };
    read.check(
        "ssm.time_step_rank",
        sizes.key_heads > 0 && sizes.value_heads.is_multiple_of(sizes.key_heads),
        "must be a multiple of the key heads",
    )?;
    read.check(
        "ssm.inner_size",
        read.size("ssm.inner_size")? == sizes.output(),
        "must be the value heads' width",
    )?;
    Ok(sizes)
}

fn moe(read: &Settings) -> Result<MoeSizes, ConfigError> {
    read.scored_by(Score::Softmax)?;
    read.weighed_by_share()?;
    let (experts, used) = read.routed()?;
    Ok(MoeSizes {
        experts,
        used,
        hidden: read.size("expert_feed_forward_length")?,
        shared_hidden: read.size("expert_shared_feed_forward_length")?,
        in_stq: false,
    })
}

/// The indexer of the layers of `mixers` that attend.
fn indexer(read: &Settings, mixers: &[Mixer]) -> Result<IndexerSizes, ConfigError> {
    let name = "attention.compress_ratios";
    let ratios = read.sizes(name)?;
    read.check(name, ratios.len() >= mixers.len(), "must cover every layer")?;
    let layers = mixers.iter().zip(ratios);
    let mut attended = layers.filter_map(|(m, ratio)| (*m == Mixer::Attention).then_some(ratio));
    let ratio = attended.next().unwrap_or(1);
    read.check(
        name,
        ratio > 0 && attended.all(|other| other == ratio),
        "must give every layer that attends the same ratio",
    )?;
    let top_k = read.size("attention.indexer.top_k")?;
    read.check(
        "attention.indexer.top_k",
        top_k >= ratio,
        "must hold a block of keys",
    )?;
    Ok(IndexerSizes {
        heads: read.size("attention.indexer.head_count")?,
        head_dim: read.size("attention.indexer.key_length")?,
        top_k,
        ratio,
    })
}

/// The per-layer embedding of a trunk of `trunk` layers `dim` wide.
fn ple(read: &Settings, dim: usize, trunk: usize) -> Result<PleSizes, ConfigError> {
    let layers = read.sizes("ple.layers")?;
    read.check(
        "ple.layers",
        layers.len() == 1 && layers[0] < trunk,
        "must name one layer of the model",
    )?;
    let ngram = read.size("ple.ngram_size")?;
    let heads = read.size("ple.heads_per_ngram")?;
    let head_dim = read.size("embedding_length_per_layer_input")?;
    read.check("ple.ngram_size", ngram >= 2, "must be at least 2")?;
    read.check(
        "embedding_length_per_layer_input",
        (ngram - 1) * heads * head_dim == dim,
        "must make one stream of its heads",
    )?;
    let sizes = PleSizes {
        layer: layers[0],
        ngram,
        heads,
        taps: read.size("ple.conv_kernel")?,
        eos: TokenId(read.integer("ple.eos_token_id")?),
        picture: read
            .optional("ple.image_token_id", Settings::integer)?
            .map(TokenId),
        head_dim,
        multipliers: read.integers("ple.layer_multipliers")?,
        offsets: read.integers("ple.head_offsets")?,
        buckets: read.integers("ple.head_vocab_sizes")?,
    };
    let cols = (ngram - 1) * heads;
    read.check(
        "ple.layer_multipliers",
        sizes.multipliers.len() == ngram,
        "must give one a token",
    )?;
    read.check(
        "ple.head_offsets",
        sizes.offsets.len() == cols,
        "must give one a head",
    )?;
    read.check(
        "ple.head_vocab_sizes",
        sizes.buckets.len() == cols && !sizes.buckets.contains(&0),
        "must give a positive one a head",
    )?;
    Ok(sizes)
}

/// The mixer of each layer, and how many are the trunk's, before those that predict next tokens: as
/// the file lists them, or attention in the latter and in every so many layers of the trunk.
fn mixers(read: &Settings) -> Result<(Vec<Mixer>, usize), ConfigError> {
    let count = read.size("block_count")?;
    let next = read.optional("nextn_predict_layers", Settings::size)?;
    let trunk = count.saturating_sub(next.unwrap_or(0));
    read.check("block_count", trunk > 0, "must leave a layer")?;
    let [list, interval] = ["attention.recurrent_layers", "full_attention_interval"];
    let recurrent = if let Some(mut listed) = read.optional(list, Settings::bools)? {
        read.check(list, listed.len() >= count, "must cover every layer")?;
        listed.truncate(count);
        listed
    } else if let Some(every) = read.optional(interval, Settings::size)? {
        read.check(interval, every > 0, "must be positive")?;
        (1..=count)
            .map(|nth| nth <= trunk && !nth.is_multiple_of(every))
            .collect()
    } else {
        let keys = [list, interval].map(|name| read.key(name)).to_vec();
        return Err(ConfigError::Missing { keys });
    };
    let mixer = |recurrent| {
        if recurrent {
            Mixer::Delta
        } else {
            Mixer::Attention
        }
    };
    Ok((recurrent.into_iter().map(mixer).collect(), trunk))
}
