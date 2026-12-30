//! DeepSeek-V4.1's hyperparameters, as its GGUF metadata states them.

#[cfg(test)]
mod tests;

use crate::attention::kept::{Form, KeepsRows, KeptRows};
use crate::model_files::{Metadata, Value};
use crate::rows::Score;
pub use crate::settings::ConfigError;
use crate::settings::Settings;
use crate::tokens::TokenId;
use std::collections::BTreeSet;

/// The `general.architecture` of DeepSeek-V4.1's GGUFs, which prefixes its settings.
pub const ARCHITECTURE: &str = "deepseek41";

/// What the vocabulary names the token that stands for each of a picture's.
const PICTURE: &str = "<｜deepseek_image｜>";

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
    /// The token that stands for each of a picture's, those before, between and after its rows among them.
    pub picture: Option<TokenId>,
    pub layers: Vec<Layer>,
    /// GPU memory that a token's product takes beside its input and output with the widest matrix of the file's layers
    /// in STQ or EXL3 but the experts', 0 without one.
    pub dense_in_tiles: usize,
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
    /// Whether the file holds routed experts in STQ or EXL3.
    pub in_stq: bool,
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

impl KeepsRows for Config {
    /// Each compressing layer's keys, which are the values too, as the model rounds them, and its index
    /// keys; the drafter keeps no such rows.
    fn kept(&self, _: bool) -> impl Iterator<Item = KeptRows> {
        let (keys, index) = (self.attention.head_dim, self.indexer.head_dim);
        let compressing = self
            .layers
            .iter()
            .filter_map(|layer| match layer.attention {
                Attention::Compressed {
                    ratio,
                    compresses: true,
                    ..
                } => Some(ratio),
                _ => None,
            });
        compressing.flat_map(move |per| {
            [(keys, Form::Fours), (index, Form::Floats)].map(|(dim, form)| KeptRows {
                per,
                heads: 1,
                dim,
                form,
            })
        })
    }
}

impl Config {
    /// Reads the settings of the `deepseek41` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &settings(metadata);
        let count = read.size("block_count")?;
        read.check("block_count", count > 0, "must be at least 1")?;
        let attention = attention(read)?;
        read.honoured("attention.causal", Settings::bool, |causal| causal)?;
        let candidates = candidates(read)?;
        let engram_layers = engram_layers(read)?;
        let config = Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            rope: rope(read)?,
            indexer: indexer(read, &attention, candidates.map(|(_, sizes)| sizes))?,
            attention,
            moe: moe(read)?,
            hyper: hyper(read)?,
            engram: engram_layers.is_some().then(|| engram(read)).transpose()?,
            picture: picture(metadata),
            dense_in_tiles: 0,
            layers: layers(
                read,
                count,
                candidates.map(|(layer, _)| layer),
                engram_layers.unwrap_or_default(),
            )?,
        };
        read.honoured("hash_layer_count", Settings::size, |count| count == 0)?;
        Ok(config)
    }
}

/// The token of a picture, by its name in the vocabulary that `metadata` holds.
// TODO: share the look-up by name with Nano's settings.
fn picture(metadata: &Metadata) -> Option<TokenId> {
    let texts = metadata.array("tokenizer.ggml.tokens").ok()?;
    let is_named = |text: &Value| matches!(text, Value::String(text) if text == PICTURE);
    let id = texts.iter().position(is_named)?;
    u32::try_from(id).ok().map(TokenId)
}

/// The model's settings in `metadata`.
pub(super) fn settings(metadata: &Metadata) -> Settings<'_> {
    Settings::new(metadata, ARCHITECTURE, &OLDER_NAMES)
}

pub(super) fn attention(read: &Settings) -> Result<AttentionSizes, ConfigError> {
    let heads = read.size("attention.head_count")?;
    let head_dim = read.size("attention.key_length")?;
    let rope_dim = read.size("rope.dimension_count")?;
    let out_groups = read.size("attention.output_group_count")?;
    read.check(
        "attention.head_count_kv",
        read.size("attention.head_count_kv")? == 1,
        "must be 1",
    )?;
    read.check(
        "attention.key_length",
        head_dim > 0 && head_dim.is_multiple_of(QUANT_BLOCK),
        "must be a positive multiple of 32",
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
    read.check(
        "attention.output_group_count",
        out_groups > 0
            && heads.is_multiple_of(out_groups)
            && (heads / out_groups * head_dim).is_multiple_of(QUANT_BLOCK),
        "must split the heads evenly",
    )?;
    let window = read.size("attention.sliding_window")?;
    read.check("attention.sliding_window", window > 0, "must be positive")?;
    Ok(AttentionSizes {
        heads,
        head_dim,
        rope_dim,
        q_rank: read.size("attention.q_lora_rank")?,
        out_groups,
        out_rank: read.size("attention.output_lora_rank")?,
        window,
    })
}

fn rope(read: &Settings) -> Result<Rope, ConfigError> {
    Ok(Rope {
        window_theta: read.float("rope.freq_base")?,
        compressed_theta: read.float("attention.compress_rope_freq_base")?,
        yarn: yarn(read)?,
    })
}

pub(super) fn yarn(read: &Settings) -> Result<Yarn, ConfigError> {
    read.check(
        "rope.scaling.type",
        read.string("rope.scaling.type")? == "yarn",
        "is unsupported",
    )?;
    Ok(Yarn {
        factor: read.float("rope.scaling.factor")?,
        original_context: read.size("rope.scaling.original_context_length")?,
        beta_fast: read.float("rope.scaling.yarn_beta_fast")?,
        beta_slow: read.float("rope.scaling.yarn_beta_slow")?,
    })
}

/// The candidate source layer and the candidate blocks, when candidates are on.
fn candidates(read: &Settings) -> Result<Option<(usize, Candidates)>, ConfigError> {
    let name = "attention.indexer.candidate_source_layer";
    if read.get(name).is_none_or(negative) {
        return Ok(None);
    }
    let candidates = Candidates {
        blocks: read.size("attention.indexer.candidate_top_k_blocks")?,
        block_size: read.size("attention.indexer.candidate_block_size")?,
    };
    read.check(
        "attention.indexer.candidate_block_size",
        candidates.blocks > 0 && candidates.block_size > 0,
        "must be positive, as must the candidate blocks",
    )?;
    Ok(Some((read.size(name)?, candidates)))
}

fn indexer(
    read: &Settings,
    attention: &AttentionSizes,
    candidates: Option<Candidates>,
) -> Result<IndexerSizes, ConfigError> {
    let head_dim = read.size("attention.indexer.key_length")?;
    read.check(
        "attention.indexer.key_length",
        head_dim.is_multiple_of(QUANT_BLOCK) && head_dim >= attention.rope_dim,
        "must be a multiple of 32 that holds the rotated dimensions",
    )?;
    let top_k = read.size("attention.indexer.top_k")?;
    read.check("attention.indexer.top_k", top_k > 0, "must be positive")?;
    Ok(IndexerSizes {
        heads: read.size("attention.indexer.head_count")?,
        head_dim,
        top_k,
        candidates,
    })
}

pub(super) fn moe(read: &Settings) -> Result<Moe, ConfigError> {
    if !read.scored_by(Score::SqrtSoftplus)? {
        return Err(read.unscored());
    }
    read.check(
        "expert_shared_count",
        read.size("expert_shared_count")? == 1,
        "must be 1",
    )?;
    let (experts, used) = read.routed()?;
    Ok(Moe {
        experts,
        used,
        hidden: read.size("expert_feed_forward_length")?,
        scale: read.float("expert_weights_scale")?,
        normalize: (read.optional("expert_weights_norm", Settings::bool)?).unwrap_or(false),
        in_stq: false,
    })
}

/// The hyper-connections, where each sublayer reads the streams by the mix of the one before and
/// the head by the last one's.
pub(super) fn hyper(read: &Settings) -> Result<Hyper, ConfigError> {
    read.honoured("hyper_connection.single_pass", Settings::bool, |single| {
        single
    })?;
    let copies = read.size("hyper_connection.count")?;
    read.check("hyper_connection.count", copies > 0, "must be positive")?;
    let iterations = read.size("hyper_connection.sinkhorn_iterations")?;
    read.check(
        "hyper_connection.sinkhorn_iterations",
        iterations > 0,
        "must be positive",
    )?;
    Ok(Hyper {
        copies,
        iterations,
        eps: read.float("hyper_connection.epsilon")?,
    })
}

/// The layers with an engram, as `engram.present` and the layer list say; newer files mark the
/// engram by the list alone.
fn engram_layers(read: &Settings) -> Result<Option<Vec<usize>>, ConfigError> {
    match read.optional("engram.present", Settings::bool)? {
        Some(true) => read.sizes("ple.layers").map(Some),
        Some(false) => Ok(None),
        None => read.optional("ple.layers", Settings::sizes),
    }
}

fn engram(read: &Settings) -> Result<EngramSizes, ConfigError> {
    let max_ngram = read.size("ple.ngram_size")?;
    read.check("ple.ngram_size", max_ngram >= 2, "must be at least 2")?;
    Ok(EngramSizes {
        max_ngram,
        heads: read.size("ple.heads_per_ngram")?,
        head_dim: read.size("embedding_length_per_layer_input")?,
        pad: TokenId(read.integer("engram.pad_token_id")?),
    })
}

/// Each layer's settings, with its role in the attention state that layers share.
fn layers(
    read: &Settings,
    count: usize,
    candidate_source: Option<usize>,
    engram: Vec<usize>,
) -> Result<Vec<Layer>, ConfigError> {
    let ratios = read.sizes("attention.compress_ratios")?;
    read.check(
        "attention.compress_ratios",
        ratios.len() >= count,
        "must give every layer a ratio",
    )?;
    let limits = read.floats("swiglu_clamp_exp")?;
    read.check(
        "swiglu_clamp_exp",
        limits.len() == count,
        "must give every layer a limit",
    )?;
    let shared_limits = read.floats("swiglu_clamp_shexp")?;
    read.check(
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
    let sources = within(read.sizes("attention.kv_source_layers")?)?;
    let indexers = within(read.sizes("attention.indexer.source_layers")?)?;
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
