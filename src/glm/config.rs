//! GLM-5.4's hyperparameters, as its GGUF metadata (architecture `glm-loop`) states them.

#[cfg(test)]
mod tests;

use crate::attention::kept::{Form, KeepsRows, KeptRows};
use crate::model_files::Metadata;
use crate::rows::{Biased, Score};
pub use crate::settings::ConfigError;
use crate::settings::Settings;
use std::ops::Range;

/// The `general.architecture` of GLM-5.4's GGUFs, which prefixes its settings.
pub const ARCHITECTURE: &str = "glm-loop";

/// The `general.architecture` of the files that hold a next-token layer for it alone, whose settings are those of a model
/// without the loop.
const DRAFTER_ARCHITECTURE: &str = "glm-dsa";

/// The epsilon of the index keys' layer norm, which the architecture fixes.
const INDEX_EPS: f32 = 1e-6;

/// What a next-token layer is made of.
pub const NEXT: Layer = Layer {
    indexes: true,
    routed: true,
};

/// The shape and settings of a GLM-5.4 model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of the residual stream.
    pub dim: usize,
    /// The most positions the model was built for.
    pub context: usize,
    /// Epsilon of every RMS norm with a weight.
    pub norm_eps: f32,
    pub attention: LatentSizes,
    pub indexer: IndexerSizes,
    /// Activations of a dense layer.
    pub dense: usize,
    pub moe: MoeSizes,
    pub layers: Vec<Layer>,
    pub looped: Option<Loop>,
    /// Whether a next-token layer follows them, [`NEXT`].
    pub next: bool,
    /// GPU memory that a token's product takes beside its input and output with the widest matrix of the file's layers
    /// in STQ or EXL3 but the experts', 0 without one.
    pub dense_in_tiles: usize,
}

/// What a layer is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Whether it picks the rows that it and the layers after it attend over, up to the next that does.
    pub indexes: bool,
    /// Whether it has experts in place of a dense layer.
    pub routed: bool,
}

/// Layers that run a second time once the last of them ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loop {
    pub layers: Range<usize>,
    /// The latest positions whose keys of the second time a token attends over, its own among them.
    pub window: usize,
}

/// A layer as a pass runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRun {
    pub layer: usize,
    /// Whether it ran before in the pass.
    pub again: bool,
}

/// Attention whose heads share a key a position, which begins with what each head makes its value of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentSizes {
    pub heads: usize,
    /// Width of what the heads' queries are made of.
    pub rank: usize,
    /// Values of the key that hold the value.
    pub latent: usize,
    /// Values of the key after these, which the position turns.
    pub turned: usize,
    /// Width of a head's query, whose last `turned` values the position turns.
    pub query: usize,
    /// Width of a head's output.
    pub output: usize,
    pub rope_base: f32,
}

/// The indexer that picks the rows attention reads once there are many.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexerSizes {
    pub heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
    /// Epsilon of its keys' layer norm.
    pub eps: f32,
}

/// The routed experts and the shared expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeSizes {
    pub experts: usize,
    pub used: usize,
    /// Activations of an expert, the shared one's too.
    pub hidden: usize,
    /// What the weights of a token's experts sum to.
    pub scale: f32,
    /// Whether the files hold experts in STQ.
    pub in_stq: bool,
}

impl Loop {
    /// Whether a round begins with `layer`.
    #[must_use]
    pub const fn begins(&self, layer: usize) -> bool {
        layer == self.layers.start
    }

    /// Whether a round ends with `layer`.
    #[must_use]
    pub const fn ends(&self, layer: usize) -> bool {
        layer + 1 == self.layers.end
    }
}

impl IndexerSizes {
    /// What the score of a key is multiplied by.
    #[must_use]
    pub fn scale(&self) -> f32 {
        #[expect(clippy::cast_precision_loss, reason = "heads are few and narrow")]
        let width = (self.heads * self.head_dim) as f32;
        width.sqrt().recip()
    }
}

impl LatentSizes {
    /// The values of a key.
    #[must_use]
    pub const fn key(&self) -> usize {
        self.latent + self.turned
    }

    /// The values of a head's query that no position turns.
    #[must_use]
    pub const fn plain(&self) -> usize {
        self.query - self.turned
    }

    /// What the products of a head's query and the keys are multiplied by.
    #[must_use]
    pub fn scale(&self) -> f32 {
        #[expect(clippy::cast_precision_loss, reason = "heads are narrow")]
        let width = self.query as f32;
        width.sqrt().recip()
    }
}

impl Config {
    /// Reads the settings of the `glm-loop` architecture.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let (layers, next) = layers(read)?;
        Ok(Self {
            dim: read.size("embedding_length")?,
            context: read.size("context_length")?,
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            attention: attention(read)?,
            indexer: indexer(read)?,
            dense: read.size("feed_forward_length")?,
            moe: moe(read)?,
            looped: looped(read, &layers)?,
            dense_in_tiles: 0,
            layers,
            next,
        })
    }

    /// The settings with the next-token layer of the file that `drafter` describes.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when the file has no such layer, or it does not continue the model's.
    pub fn with_next_of(self, drafter: &Metadata) -> Result<Self, ConfigError> {
        let architecture = match drafter.str("general.architecture")? {
            ARCHITECTURE => ARCHITECTURE,
            _ => DRAFTER_ARCHITECTURE,
        };
        let read = &Settings::new(drafter, architecture, &[]);
        let counted = read.optional("nextn_predict_layers", Settings::size)?;
        let counts = counted.is_some_and(|count| count > 0);
        read.check("nextn_predict_layers", counts, "must count a layer")?;
        let (layers, next) = layers(read)?;
        let continued = layers == self.layers;
        read.check("block_count", continued, "must continue the model's layers")?;
        let dim = read.size("embedding_length")?;
        read.check("embedding_length", dim == self.dim, "must be the model's")?;
        if attention(read)? != self.attention
            || indexer(read)? != self.indexer
            || moe(read)? != self.moe
        {
            return Err(ConfigError::Layer {
                layer: self.layers.len(),
                reason: "a next-token layer must be of the sizes of the model's layers",
            });
        }
        Ok(Self { next, ..self })
    }

    /// The layer whose picks `layer` attends over: the last that picks, up to itself, as a next-token layer does.
    ///
    /// # Panics
    ///
    /// When the model has no such layer.
    #[must_use]
    pub fn picked_by(&self, layer: usize) -> usize {
        if self.next && layer == self.layers.len() {
            return layer;
        }
        let picks = self.layers[..=layer]
            .iter()
            .rposition(|layer| layer.indexes);
        picks.expect("the first layer picks")
    }

    /// The runs of the layers with experts, in the order of a pass: the rows of the experts' places.
    pub fn routed(&self) -> impl Iterator<Item = LayerRun> {
        let routed = |run: &LayerRun| self.layers[run.layer].routed;
        self.order().filter(routed)
    }

    /// The run of the next-token layer, where one follows the others.
    #[must_use]
    pub fn next_run(&self) -> Option<LayerRun> {
        self.next.then_some(LayerRun {
            layer: self.layers.len(),
            again: false,
        })
    }

    /// The layers in the order a pass runs them, without a next-token layer.
    pub fn order(&self) -> impl Iterator<Item = LayerRun> + Clone + use<> {
        let count = self.layers.len();
        let looped = self.looped.as_ref().map(|looped| looped.layers.clone());
        let looped = looped.unwrap_or(count..count);
        let run = |again| move |layer| LayerRun { layer, again };
        (0..looped.end)
            .map(run(false))
            .chain(looped.clone().map(run(true)))
            .chain((looped.end..count).map(run(false)))
    }
}

impl KeepsRows for Config {
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptRows> {
        let row = |dim, form| KeptRows {
            per: 1,
            heads: 1,
            dim,
            form,
        };
        let keys = row(self.attention.key(), Form::Halves);
        let index = row(self.indexer.head_dim, Form::Floats);
        let each = move |layer: Layer| [Some(keys), layer.indexes.then_some(index)];
        let next = (drafts && self.next).then_some(NEXT);
        let layers = self.layers.iter().copied().chain(next);
        layers.flat_map(each).flatten()
    }
}

fn attention(read: &Settings) -> Result<LatentSizes, ConfigError> {
    read.unscaled_rope()?;
    read.honoured("attention.head_count_kv", Settings::size, |keys| keys == 1)?;
    let sizes = LatentSizes {
        heads: read.size("attention.head_count")?,
        rank: read.size("attention.q_lora_rank")?,
        latent: read.size("attention.kv_lora_rank")?,
        turned: read.size("rope.dimension_count")?,
        query: read.size("attention.key_length_mla")?,
        output: read.size("attention.value_length_mla")?,
        rope_base: read.float("rope.freq_base")?,
    };
    let positive = [
        ("attention.head_count", sizes.heads),
        ("attention.q_lora_rank", sizes.rank),
        ("attention.kv_lora_rank", sizes.latent),
        ("rope.dimension_count", sizes.turned),
        ("attention.value_length_mla", sizes.output),
    ];
    for (name, size) in positive {
        read.check(name, size > 0, "must be positive")?;
    }
    read.check(
        "rope.dimension_count",
        sizes.turned.is_multiple_of(2) && sizes.turned < sizes.query,
        "must be pairs of a part of each query",
    )?;
    read.honoured("attention.key_length", Settings::size, |key| {
        key == sizes.key()
    })?;
    read.honoured("attention.value_length", Settings::size, |value| {
        value == sizes.latent
    })?;
    // TODO: turn a picture's tokens by their time, row and column, each its section of the pairs.
    read.honoured("rope.dimension_sections", Settings::sizes, |sections| {
        2 * sections.iter().sum::<usize>() == sizes.turned
    })?;
    Ok(sizes)
}

fn indexer(read: &Settings) -> Result<IndexerSizes, ConfigError> {
    let sizes = IndexerSizes {
        heads: read.size("attention.indexer.head_count")?,
        head_dim: read.size("attention.indexer.key_length")?,
        top_k: read.size("attention.indexer.top_k")?,
        eps: INDEX_EPS,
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

fn moe(read: &Settings) -> Result<MoeSizes, ConfigError> {
    if !read.scored_by(Score::Sigmoid(Biased::Score))? {
        return Err(read.unscored());
    }
    read.honoured("expert_weights_norm", Settings::bool, |normalize| normalize)?;
    for name in [
        "expert_shared_count",
        "expert_group_count",
        "expert_group_used_count",
    ] {
        read.honoured(name, Settings::size, |count| count == 1)?;
    }
    let (experts, used) = read.routed()?;
    Ok(MoeSizes {
        experts,
        used,
        hidden: read.size("expert_feed_forward_length")?,
        scale: read.float("expert_weights_scale")?,
        in_stq: false,
    })
}

/// The layers of the trunk, and whether a next-token layer follows them.
fn layers(read: &Settings) -> Result<(Vec<Layer>, bool), ConfigError> {
    let after = read.optional("nextn_predict_layers", Settings::size)?;
    let after = after.unwrap_or(0);
    read.check("nextn_predict_layers", after <= 1, "must be at most one")?;
    let (count, dense) = (
        read.size("block_count")?,
        read.size("leading_dense_block_count")?,
    );
    read.check("block_count", count > after, "must leave a layer")?;
    let trunk = count - after;
    read.check(
        "leading_dense_block_count",
        dense < trunk,
        "must leave a layer with experts",
    )?;
    let name = "attention.indexer.types";
    let indexes = read.bools(name)?;
    let covered = (trunk..=count).contains(&indexes.len());
    read.check(name, covered, "must cover every layer")?;
    read.check(name, indexes[0], "must have the first layer pick its rows")?;
    let layer = |(l, indexes)| Layer {
        indexes,
        routed: l >= dense,
    };
    let layers = indexes.into_iter().take(trunk).enumerate().map(layer);
    Ok((layers.collect(), after > 0))
}

/// The layers that run twice, if any do.
fn looped(read: &Settings, layers: &[Layer]) -> Result<Option<Loop>, ConfigError> {
    let Some(count) = read.optional("loop.count", Settings::size)? else {
        return Ok(None);
    };
    read.check("loop.count", (1..=2).contains(&count), "is unsupported")?;
    if count == 1 {
        return Ok(None);
    }
    let (start, end) = (read.size("loop.start")?, read.size("loop.end")?);
    let its = layers.get(start..end).filter(|its| !its.is_empty());
    let its = its.ok_or_else(|| read.invalid("loop.end", "must end layers of the model"))?;
    read.check(
        "loop.start",
        its.iter().all(|layer| layer.routed),
        "must loop layers with experts",
    )?;
    let window = read.size("attention.sliding_window")?;
    read.check("attention.sliding_window", window > 0, "must be positive")?;
    Ok(Some(Loop {
        layers: start..end,
        window,
    }))
}
