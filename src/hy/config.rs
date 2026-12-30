//! Hy4.1 Flash's hyperparameters, as its GGUF metadata (architecture `hy_v4_flash`) states them.

#[cfg(test)]
mod tests;

use crate::attention::at::InTurn;
use crate::engram::{self, EngramSizes};
use crate::gated_streams::GateSizes;
use crate::model_files::Metadata;
use crate::rows::{Biased, Score};
pub use crate::settings::ConfigError;
use crate::settings::Settings;
use crate::tokens::{TokenCount, TokenId};

/// The `general.architecture` of Hy4.1 Flash's GGUFs, which prefixes its settings.
pub const ARCHITECTURE: &str = "hy_v4_flash";

/// The setting that tells which pairs of a head turn by a picture's time, rows and columns.
const SECTIONS: &str = "rope.dimension_sections";

/// The text of the token that stands for each row of a picture.
const PICTURE: &str = "<｜hy_image▁pad:opensource｜>";

/// The shape and settings of a Hy4.1 Flash model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of each residual stream.
    pub dim: usize,
    /// The most positions the model was built for.
    pub context: usize,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    pub hyper: GateSizes,
    pub attention: AttentionSizes,
    /// The keys up to a token's own that it attends over where a layer has a window.
    pub window: TokenCount,
    pub indexer: IndexerSizes,
    pub moe: MoeSizes,
    pub engram: EngramSizes,
    pub layers: Vec<Layer>,
    /// Whether a next-token layer, which picks its rows and has experts, follows the trunk.
    pub next: bool,
    /// GPU memory that a token's product takes beside its input and output with the widest matrix of the file's layers
    /// in STQ or EXL3 but the experts', 0 without one.
    pub dense_in_tiles: usize,
    /// The token of each row of a picture, where the vocabulary has it and the file tells how heads turn by one.
    pub picture: Option<TokenId>,
}

/// The attention of a layer's heads over the row that they share for each token: a latent and a turned part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSizes {
    /// Width of what the queries of all heads are made of.
    pub query_rank: usize,
    /// Width of the latent, which each head makes its values of.
    pub latent: usize,
    /// Values of a query, and of a token's row, that its position turns.
    pub turned: usize,
    /// Width of a head's query.
    pub query: usize,
    /// Width of a head's output.
    pub output: usize,
    /// Which pairs of the turned values turn by a picture's rows and columns.
    pub in_turn: InTurn,
}

/// The indexer that picks the rows a token attends over once there are many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerSizes {
    pub heads: usize,
    pub head_dim: usize,
    /// The rows a token attends over, those of its own group among them.
    pub top_k: usize,
    /// Tokens pooled into each index key.
    pub ratio: usize,
}

/// The routed experts and the shared expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeSizes {
    pub experts: usize,
    pub used: usize,
    /// Activations of an expert, the shared one's too.
    pub hidden: usize,
    /// Width of the rows that the routed experts read and write.
    pub latent: usize,
    /// What the weights of a token's experts sum to.
    pub scale: f32,
    /// Whether the model's files hold experts in STQ, whose products take more memory.
    pub in_stq: bool,
}

/// What a layer is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub heads: usize,
    pub rope_base: f32,
    pub over: Over,
    pub feed: Feed,
    /// Whether the engram adds its lookup before this layer.
    pub engram: bool,
}

/// The rows that a layer's tokens attend over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Over {
    /// Those its indexer picks.
    Picks,
    /// The last [`Config::window`].
    Window,
}

/// What a layer computes of each token alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Feed {
    /// A gated network of `hidden` activations.
    Dense { hidden: usize },
    /// Routed experts, their activations clamped to `limit`, and a shared one.
    Experts { limit: f32 },
}

impl AttentionSizes {
    /// Width of the row that a layer keeps of each token.
    #[must_use]
    pub fn key(&self) -> usize {
        self.latent + self.turned
    }

    /// The values of a head's query that no position turns.
    #[must_use]
    pub fn plain(&self) -> usize {
        self.query - self.turned
    }

    /// What the scores of a head are scaled by.
    #[must_use]
    pub fn scale(&self) -> f32 {
        inverse_root(self.query)
    }
}

impl IndexerSizes {
    /// The groups picked for a token beside its own.
    #[must_use]
    pub fn picked(&self) -> usize {
        self.top_k / self.ratio - 1
    }

    /// What the weights of its heads are scaled by.
    #[must_use]
    pub fn scale(&self) -> f32 {
        inverse_root(self.heads) * inverse_root(self.head_dim)
    }
}

/// `n^-0.5`, rounded once.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "widths are small, and the reference scales in f32"
)]
fn inverse_root(n: usize) -> f32 {
    (n as f64).powf(-0.5) as f32
}

impl Config {
    /// Reads the settings of the `hy_v4_flash` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        read.unscaled_rope()?;
        let engrams = read.sizes("ple.layers")?;
        let (layers, next) = layers(read, &engrams)?;
        let window = "attention.sliding_window";
        let reach = read.integer(window)?;
        read.check(window, reach > 0, "must be positive")?;
        Ok(Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            hyper: hyper(read)?,
            attention: attention(read)?,
            window: TokenCount(reach),
            indexer: indexer(read)?,
            moe: moe(read)?,
            engram: engram::load::sizes(read)?,
            dense_in_tiles: 0,
            layers,
            next,
            picture: (metadata.token_of(PICTURE)).filter(|_| read.has(SECTIONS)),
        })
    }
}

fn hyper(read: &Settings) -> Result<GateSizes, ConfigError> {
    let copies = read.size("hyper_connection.count")?;
    read.check("hyper_connection.count", copies > 0, "must be positive")?;
    Ok(GateSizes {
        copies,
        eps: read.float("hyper_connection.epsilon")?,
        magnitude: read.float("hyper_connection.magnitude")?,
    })
}

pub(super) fn attention(read: &Settings) -> Result<AttentionSizes, ConfigError> {
    read.honoured("attention.head_count_kv", Settings::size, |rows| rows == 1)?;
    let sizes = AttentionSizes {
        query_rank: read.size("attention.q_lora_rank")?,
        latent: read.size("attention.kv_lora_rank")?,
        turned: read.size("rope.dimension_count")?,
        query: read.size("attention.key_length_mla")?,
        output: read.size("attention.value_length_mla")?,
        in_turn: InTurn(0),
    };
    read.check(
        "rope.dimension_count",
        sizes.turned.is_multiple_of(2) && sizes.turned < sizes.query,
        "must be pairs of values of a query, and not all of it",
    )?;
    read.honoured("attention.key_length", Settings::size, |key| {
        key == sizes.key()
    })?;
    read.honoured("attention.value_length", Settings::size, |value| {
        value == sizes.latent
    })?;
    let Some(sections) = read.optional(SECTIONS, Settings::sizes)? else {
        return Ok(sizes);
    };
    let in_turn = InTurn::of(&sections, sizes.turned / 2);
    let in_turn = in_turn.ok_or_else(|| read.invalid(SECTIONS, "is unsupported"))?;
    Ok(AttentionSizes { in_turn, ..sizes })
}

fn indexer(read: &Settings) -> Result<IndexerSizes, ConfigError> {
    let sizes = IndexerSizes {
        heads: read.size("attention.indexer.head_count")?,
        head_dim: read.size("attention.indexer.key_length")?,
        top_k: read.size("attention.indexer.top_k")?,
        ratio: read.size("attention.indexer.kpool")?,
    };
    let positive = [
        ("attention.indexer.head_count", sizes.heads),
        ("attention.indexer.key_length", sizes.head_dim),
        ("attention.indexer.kpool", sizes.ratio),
    ];
    for (name, size) in positive {
        read.check(name, size > 0, "must be positive")?;
    }
    read.check(
        "attention.indexer.top_k",
        sizes.top_k > sizes.ratio && sizes.top_k.is_multiple_of(sizes.ratio),
        "must be more than one whole group",
    )?;
    let tail = "attention.indexer.kpool_select_tail";
    read.honoured(tail, Settings::bool, |own| own)?;
    Ok(sizes)
}

fn moe(read: &Settings) -> Result<MoeSizes, ConfigError> {
    read.scored_by(Score::Sigmoid(Biased::Score))?;
    read.honoured("expert_weights_norm", Settings::bool, |normalize| normalize)?;
    read.honoured("expert_shared_count", Settings::size, |shared| shared == 1)?;
    read.honoured("swiglu_clamp_shexp", Settings::floats, |limits| {
        limits.iter().all(|limit| *limit <= 0.0)
    })?;
    let (experts, used) = read.routed()?;
    Ok(MoeSizes {
        experts,
        used,
        hidden: read.size("expert_feed_forward_length")?,
        latent: read.size("expert_latent_length")?,
        scale: read.float("expert_weights_scale")?,
        in_stq: false,
    })
}

/// The trunk's layers, those of `engrams` with one, and whether a next-token layer follows.
fn layers(read: &Settings, engrams: &[usize]) -> Result<(Vec<Layer>, bool), ConfigError> {
    let count = read.size("block_count")?;
    let next = read.optional("nextn_predict_layers", Settings::size)?;
    let next = next.unwrap_or(0);
    read.check("nextn_predict_layers", next <= 1, "must be at most one")?;
    read.check("block_count", count > next, "must leave a layer")?;
    let trunk = count - next;
    let covers = |name: &str, len: usize| read.check(name, len >= trunk, "must cover every layer");
    let [heads, windows, indexers, limits] = [
        "attention.head_count",
        "attention.sliding_window_pattern",
        "attention.indexer.types",
        "swiglu_clamp_exp",
    ];
    let each_heads = read.sizes(heads)?;
    let windowed = read.bools(windows)?;
    let indexed = read.bools(indexers)?;
    let each_limit = read.floats(limits)?;
    covers(heads, each_heads.len())?;
    covers(windows, windowed.len())?;
    covers(indexers, indexed.len())?;
    covers(limits, each_limit.len())?;
    read.check(heads, !each_heads.contains(&0), "must be positive")?;
    let within = engrams.iter().all(|layer| *layer < trunk);
    let ascending = engrams.is_sorted_by(|a, b| a < b);
    read.check(
        "ple.layers",
        !engrams.is_empty() && within && ascending,
        "must name layers of the model in order",
    )?;
    let [far, near] = [
        read.float("rope.freq_base")?,
        read.float("rope.freq_base_swa")?,
    ];
    let dense = read.size("leading_dense_block_count")?;
    let hidden = read.size("feed_forward_length")?;
    let layer = |l: usize| {
        let over = match (windowed[l], indexed[l]) {
            (true, false) => Over::Window,
            (false, true) => Over::Picks,
            _ => {
                let reason = "must have either a window or an indexer";
                return Err(ConfigError::Layer { layer: l, reason });
            }
        };
        let limit = each_limit[l];
        Ok(Layer {
            heads: each_heads[l],
            rope_base: match over {
                Over::Picks => far,
                Over::Window => near,
            },
            over,
            feed: if l < dense {
                Feed::Dense { hidden }
            } else {
                Feed::Experts { limit }
            },
            engram: engrams.contains(&l),
        })
    };
    Ok(((0..trunk).map(layer).collect::<Result<_, _>>()?, next > 0))
}
