//! Mistral 5's hyperparameters, as its GGUF metadata (architecture `nemochonk`) states them.

#[cfg(test)]
mod tests;

use crate::attention::kept::{Form, KeepsRows, KeptHeads, KeptRows, Precision};
use crate::attention::{GROUP_DIM, Heads};
use crate::delta::{DeltaRules, DeltaSizes, OutputGate};
use crate::gpu::Bytes;
use crate::model_files::{Metadata, Value};
use crate::rows::{Biased, Score};
pub use crate::settings::ConfigError;
use crate::settings::Settings;
use crate::tokens::{LineEnds, PictureTokens, TokenId};

/// The `general.architecture` of Mistral 5's GGUFs, which prefixes its settings.
pub const ARCHITECTURE: &str = "nemochonk";

/// How often a token updates a delta net's state, which the architecture fixes.
const UPDATES: usize = 3;

/// The epsilon of the delta net's queries and keys, which the architecture fixes.
const KEY_EPS: f32 = 1e-6;

/// The shape and settings of a Mistral 5 model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of each residual stream.
    pub dim: usize,
    /// The most positions the model was built for.
    pub context: usize,
    /// Epsilon of every RMS norm.
    pub norm_eps: f32,
    /// The residual streams of a token.
    pub streams: usize,
    pub attention: Heads,
    /// How a sequence keeps its keys and values.
    pub kept: Precision,
    pub indexer: IndexerSizes,
    pub delta: DeltaSizes,
    pub delta_rules: DeltaRules,
    pub moe: MoeSizes,
    pub layers: Vec<Layer>,
    /// Whether a next-token layer, which attends and has experts, follows the trunk.
    pub next: bool,
    /// The tokens of a picture, where the vocabulary has them.
    pub picture: Option<PictureTokens>,
    /// GPU memory that a token's product takes beside its input and output with the widest matrix of the file's layers
    /// in STQ or EXL3 but the experts', 0 without one.
    pub dense_in_tiles: usize,
}

/// What a layer is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub mixer: Mixer,
    /// What follows the mixer, if anything does.
    pub feed: Option<Feed>,
}

/// How a layer mixes tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// A delta net, which carries a state from token to token.
    Delta,
    /// Attention over earlier tokens' keys and values.
    Attention,
}

/// What a layer computes of each token alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    /// Two matrices around `hidden` activations.
    Dense { hidden: usize },
    /// Routed experts and a shared one.
    Experts,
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
    /// What the router's bias is added to.
    pub biased: Biased,
    /// Whether the file holds routed experts in STQ or EXL3.
    pub in_stq: bool,
}

/// The indexer that picks the rows attention reads once there are many.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexerSizes {
    pub heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
    /// Epsilon of its layer norms.
    pub eps: f32,
}

impl Config {
    /// Reads the settings of the `nemochonk` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let (layers, hidden, next) = layers(read)?;
        let streams = read.size("hyper_connection.count")?;
        read.check("hyper_connection.count", streams > 0, "must be positive")?;
        let norm_eps = read.float("attention.layer_norm_rms_epsilon")?;
        Ok(Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps,
            streams,
            attention: attention(read)?,
            kept: Precision::default(),
            indexer: indexer(read)?,
            delta: delta(read)?,
            delta_rules: DeltaRules {
                gate: OutputGate::First,
                key_eps: KEY_EPS,
                eps: norm_eps,
                least_decay: (read.optional("ssm.decay_min", Settings::float)?)
                    .unwrap_or(f32::NEG_INFINITY),
            },
            moe: moe(read, hidden)?,
            layers,
            next,
            picture: picture(metadata),
            dense_in_tiles: 0,
        })
    }

    /// The settings with the next-token layer of the file that `drafter` describes.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when the file has no such layer, or the layers before it are not the model's.
    pub fn with_next_of(self, drafter: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(drafter, ARCHITECTURE, &[]);
        let (layers, hidden, next) = layers(read)?;
        read.check("nextn_predict_layers", next, "must count a layer")?;
        let continued = layers == self.layers && hidden == self.moe.hidden;
        read.check("block_count", continued, "must continue the model's layers")?;
        Ok(Self { next, ..self })
    }

    /// How many of the trunk's layers have experts.
    #[must_use]
    pub fn routed_layers(&self) -> usize {
        let routed = |layer: &&Layer| layer.feed == Some(Feed::Experts);
        self.layers.iter().filter(routed).count()
    }

    /// GPU memory a token takes across the attention layers, the next-token layer's too where
    /// `next`: its keys and values, and its index key.
    #[must_use]
    pub fn row_bytes(&self, next: bool) -> Bytes {
        self.kept_bytes(next, 1)
    }

    /// What an attention layer keeps of each position.
    #[must_use]
    pub fn kept_heads(&self) -> KeptHeads {
        KeptHeads {
            heads: self.attention.keys,
            dim: self.attention.dim,
        }
    }
}

impl KeepsRows for Config {
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptRows> {
        let attending = self.layers.iter().filter(|l| l.mixer == Mixer::Attention);
        let layers = attending.count() + usize::from(drafts && self.next);
        let heads = KeptRows {
            per: 1,
            heads: 2 * self.attention.keys,
            dim: self.attention.dim,
            form: self.kept.into(),
        };
        let index = KeptRows {
            per: 1,
            heads: 1,
            dim: self.indexer.head_dim,
            form: Form::Floats,
        };
        (0..layers).flat_map(move |_| [heads, index])
    }
}

/// The tokens of a picture, by their names in the vocabulary that `metadata` holds.
fn picture(metadata: &Metadata) -> Option<PictureTokens> {
    let texts = metadata.array("tokenizer.ggml.tokens").ok()?;
    let named = |name: &str| {
        let is_named = |text: &Value| matches!(text, Value::String(text) if text == name);
        let id = texts.iter().position(is_named)?;
        u32::try_from(id).ok().map(TokenId)
    };
    let ends = LineEnds {
        line: named("[IMG_BREAK]")?,
        picture: named("[IMG_END]")?,
    };
    Some(PictureTokens {
        row: named("[IMG]")?,
        ends: Some(ends),
    })
}

fn attention(read: &Settings) -> Result<Heads, ConfigError> {
    let dim = read.size("attention.key_length")?;
    read.check("attention.key_length", dim == GROUP_DIM, "is unsupported")?;
    read.check(
        "attention.value_length",
        read.size("attention.value_length")? == dim,
        "must equal the key length",
    )?;
    let queries = read.size("attention.head_count")?;
    read.check("attention.head_count", queries > 0, "must be positive")?;
    Ok(Heads {
        queries,
        keys: 1,
        dim,
    })
}

fn indexer(read: &Settings) -> Result<IndexerSizes, ConfigError> {
    let sizes = IndexerSizes {
        heads: read.size("attention.indexer.head_count")?,
        head_dim: read.size("attention.indexer.key_length")?,
        top_k: read.size("attention.indexer.top_k")?,
        eps: read.float("attention.layer_norm_epsilon")?,
    };
    let positive = [
        ("attention.indexer.head_count", sizes.heads),
        ("attention.indexer.key_length", sizes.head_dim),
        ("attention.indexer.top_k", sizes.top_k),
    ];
    for (name, size) in positive {
        read.check(name, size > 0, "must be positive")?;
    }
    Ok(sizes)
}

fn delta(read: &Settings) -> Result<DeltaSizes, ConfigError> {
    let heads = read.size("ssm.group_count")?;
    read.check("ssm.group_count", heads > 0, "must be positive")?;
    read.check(
        "ssm.time_step_rank",
        read.size("ssm.time_step_rank")? == heads,
        "must equal the heads",
    )?;
    let output = read.size("ssm.inner_size")?;
    read.check(
        "ssm.inner_size",
        output > 0 && output.is_multiple_of(heads),
        "must be whole heads",
    )?;
    Ok(DeltaSizes {
        key_dim: read.size("ssm.state_size")?,
        value_dim: output / heads,
        key_heads: heads,
        value_heads: heads,
        updates: UPDATES,
        taps: read.size("ssm.conv_kernel")?,
    })
}

/// The experts, of `hidden` activations.
fn moe(read: &Settings, hidden: usize) -> Result<MoeSizes, ConfigError> {
    let name = "router_bias_space";
    let biased = match read.string(name)? {
        "score" => Biased::Score,
        "logit" => Biased::Logit,
        _ => return Err(read.invalid(name, "is unsupported")),
    };
    read.scored_by(Score::Sigmoid(biased))?;
    read.honoured("expert_weights_norm", Settings::bool, |normalize| normalize)?;
    read.honoured("expert_shared_count", Settings::size, |shared| shared == 1)?;
    let (experts, used) = read.routed()?;
    Ok(MoeSizes {
        experts,
        used,
        hidden,
        latent: read.size("moe_latent_size")?,
        scale: read.float("expert_weights_scale")?,
        biased,
        in_stq: false,
    })
}

/// The trunk's layers, the activations of their experts, and whether a next-token layer follows.
fn layers(read: &Settings) -> Result<(Vec<Layer>, usize, bool), ConfigError> {
    let count = read.size("block_count")?;
    let after = read.optional("nextn_predict_layers", Settings::size)?;
    let after = after.unwrap_or(0);
    read.check("nextn_predict_layers", after <= 1, "must be at most one")?;
    read.check("block_count", count > after, "must leave a layer")?;
    let each = |name: &str| {
        let sizes = read.sizes(name)?;
        read.check(name, sizes.len() == count, "must cover every layer")?;
        Ok::<_, ConfigError>(sizes)
    };
    let heads = each("attention.head_count_kv")?;
    let dense = each("feed_forward_length")?;
    let routed = each("expert_feed_forward_length")?;
    read.check(
        "attention.head_count_kv",
        heads.iter().all(|&heads| heads <= 1),
        "must be one or none",
    )?;
    let mut widths = routed.iter().copied().filter(|&hidden| hidden > 0);
    let hidden = widths.next();
    let hidden = hidden.ok_or_else(|| read.invalid("expert_feed_forward_length", "has none"))?;
    read.check(
        "expert_feed_forward_length",
        widths.all(|other| other == hidden),
        "must give every layer's experts the same width",
    )?;
    let layer = |l: usize| {
        let mixer = match heads[l] {
            0 => Mixer::Delta,
            _ => Mixer::Attention,
        };
        let feed = match (dense[l], routed[l]) {
            (0, 0) => None,
            (hidden, 0) => Some(Feed::Dense { hidden }),
            (0, _) => Some(Feed::Experts),
            _ => {
                let reason = "both a dense layer and experts";
                return Err(ConfigError::Layer { layer: l, reason });
            }
        };
        Ok(Layer { mixer, feed })
    };
    let mut layers = (0..count).map(layer).collect::<Result<Vec<_>, _>>()?;
    let next = (after > 0).then(|| layers.remove(count - 1));
    let drafts = Layer {
        mixer: Mixer::Attention,
        feed: Some(Feed::Experts),
    };
    if next.is_some_and(|next| next != drafts) {
        return Err(ConfigError::Layer {
            layer: count - 1,
            reason: "a next-token layer must attend and have experts",
        });
    }
    Ok((layers, hidden, next.is_some()))
}
