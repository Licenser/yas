//! An image encoder's hyperparameters, as the metadata of its GGUF (architecture `clip`) states them.

#[cfg(test)]
mod tests;

use crate::lookup::given::{Breaks, Grid};
use crate::model_files::Metadata;
pub use crate::settings::ConfigError;
use crate::settings::Settings;

/// The `general.architecture` of image encoders' GGUFs, which prefixes their settings.
pub const ARCHITECTURE: &str = "clip";

/// The `projector_type` of the encoder that Qwen's models since Qwen3-VL share, of Mistral 5's, of DeepSeek V4.1's and
/// of Hy4.1 Flash's.
const QWEN: &str = "qwen3vl_merger";
pub const MISTRAL: &str = "nemochonk";
pub const DEEPSEEK: &str = "deepseek41v";
pub const HY: &str = "hy_v4_flash";

/// The pixels that Qwen's processor resizes a picture to at least and at most, where a file states none.
const PIXELS: [usize; 2] = [1 << 16, 1 << 24];

/// What Mistral's processor takes from the colours and divides them by, and its encoder's epsilon, which files leave out.
const MISTRALS_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const MISTRALS_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const MISTRALS_EPS: f32 = 1e-5;

/// The most tokens that DeepSeek's processor lets a picture take, which files leave out.
const DEEPSEEKS_TOKENS: usize = 1024;

/// The setting of DeepSeek's encoder for the patches a side that make a token.
pub const MERGE: &str = "vision.projector.scale_factor";

/// The first pair of a head's values turns almost this many times as fast as its last.
pub(super) const SLOWEST: f32 = 10_000.0;

/// The shape and settings of an image encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of a patch's row.
    pub dim: usize,
    /// Width of a block's feed-forward network.
    pub hidden: usize,
    pub heads: usize,
    pub blocks: usize,
    /// Epsilon of every norm.
    pub norm_eps: f32,
    /// Pixels a side of a patch.
    pub patch: usize,
    /// Patches a side of the square that learned places cover, where the encoder has those.
    pub grid: Option<usize>,
    /// Patches a side of the square that makes a token.
    pub merge: usize,
    pub sizes: Sizes,
    /// Width of a token's row, which is that of the model beside.
    pub out: usize,
    /// What is taken from the red, green and blue of a pixel, each from 0 to 1.
    pub mean: [f32; 3],
    /// What they are then divided by.
    pub std: [f32; 3],
    pub parts: Parts,
}

/// The sizes that a picture is resized to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sizes {
    /// Of at least and at most so many pixels.
    Pixels { min: usize, max: usize },
    /// With neither side longer than so many pixels.
    Sides(usize),
    /// Of at least about `min` pixels, and of at most so many tokens, those that start and end it and its rows counted.
    Tokens { min: usize, most: usize },
}

/// What an encoder's parts are, in which those of different makers differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    /// The frames that the product of a patch reads, each by weights of its own.
    pub frames: usize,
    /// The norms in blocks, and one before the first.
    pub norms: Norms,
    /// The norm after the last block.
    pub after: Norms,
    /// Whether the patches' rows are normed before the first block.
    pub normed_first: bool,
    pub biased: Biased,
    /// How heads turn by the places of patches, where they do.
    pub columns: Option<Columns>,
    /// How learned places lie over a picture, where the encoder has those.
    pub spread: Spread,
    pub feed: Feed,
    pub join: Join,
    /// The curve between the last two products.
    pub last: Curve,
    pub marked: Marked,
    pub fitted: Fitted,
}

/// What a norm does to a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norms {
    /// It takes the mean away, scales the rest to a variance of one, and then scales and shifts each value.
    Layer,
    /// It scales the row to a mean square of one, and then each value.
    Rms,
}

/// Where something is added to what products make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biased {
    Nowhere,
    /// Everywhere but in the feed-forward networks of blocks.
    OutsideFeed,
    Everywhere,
}

/// How fast heads turn by a patch's column, against how they turn by its row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Columns {
    /// Each pair as fast as the one that turns by the row.
    Alike,
    /// Each pair at the speed between those of that one and the next.
    Between,
}

/// How the square of learned places is stretched over a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    /// The outermost patches lie on the outermost places.
    ToPlaces,
    /// The square's edges lie on those of the picture, which is taken for a tenth of a patch longer than it is.
    ToEdges,
}

/// Which rows an encoder learned to stand around those of a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marked {
    Nowhere,
    /// One after each line of tokens, which takes the place of a further column.
    Lines,
    /// One before all, one after each line and one after all.
    Around,
}

/// What a block's feed-forward network does between its two products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    /// It puts the values on a curve.
    Curved(Curve),
    /// It multiplies each by that of a product beside the first, times its sigmoid.
    Gated,
}

/// How the rows of a token's patches become the token's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// By a product as wide as all of them, then one to the model's width.
    Wide,
    /// By a product of all of them to the model's width, then one as wide.
    Narrow,
    /// By a product of all of them to the width of one, then one to the model's width and one as wide.
    Merged,
}

/// How a picture gets the size that it is read in, as its maker's processor does it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fitted {
    /// Stretched to it, with the rounding of torchvision.
    Stretched,
    /// At its own proportions in a grey frame, with the rounding of Pillow, and its values rounded to bf16.
    Framed,
}

/// A curve that values are put on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Gelu,
    /// The one that a hyperbolic tangent comes near.
    GeluByTanh,
}

impl Parts {
    const QWENS: Self = Self {
        frames: 2,
        norms: Norms::Layer,
        after: Norms::Layer,
        normed_first: false,
        biased: Biased::Everywhere,
        columns: Some(Columns::Alike),
        spread: Spread::ToPlaces,
        feed: Feed::Curved(Curve::GeluByTanh),
        join: Join::Wide,
        last: Curve::Gelu,
        marked: Marked::Nowhere,
        fitted: Fitted::Stretched,
    };
    const MISTRALS: Self = Self {
        frames: 1,
        norms: Norms::Rms,
        after: Norms::Rms,
        normed_first: true,
        biased: Biased::Nowhere,
        columns: Some(Columns::Between),
        spread: Spread::ToPlaces,
        feed: Feed::Gated,
        join: Join::Merged,
        last: Curve::GeluByTanh,
        marked: Marked::Nowhere,
        fitted: Fitted::Stretched,
    };
    const DEEPSEEKS: Self = Self {
        frames: 1,
        norms: Norms::Rms,
        after: Norms::Rms,
        normed_first: false,
        biased: Biased::OutsideFeed,
        columns: Some(Columns::Alike),
        spread: Spread::ToPlaces,
        feed: Feed::Gated,
        join: Join::Narrow,
        last: Curve::Gelu,
        marked: Marked::Around,
        fitted: Fitted::Framed,
    };
    const HYS: Self = Self {
        frames: 1,
        norms: Norms::Layer,
        after: Norms::Rms,
        normed_first: false,
        biased: Biased::Everywhere,
        columns: None,
        spread: Spread::ToEdges,
        feed: Feed::Curved(Curve::Gelu),
        join: Join::Wide,
        last: Curve::Gelu,
        marked: Marked::Lines,
        fitted: Fitted::Stretched,
    };
}

impl Config {
    /// How the tokens of a picture of `rows` by `columns` patches lie, beside which a model has tokens of its own that end
    /// its rows where `ended`.
    #[must_use]
    pub const fn grid(&self, [rows, columns]: [usize; 2], ended: bool) -> Grid {
        let (rows, columns) = (rows.div_ceil(self.merge), columns.div_ceil(self.merge));
        let (columns, breaks) = match self.parts.marked {
            Marked::Around => (columns, Breaks::Given),
            Marked::Lines => (columns + 1, Breaks::None),
            Marked::Nowhere if ended => (columns, Breaks::Embedded),
            Marked::Nowhere => (columns, Breaks::None),
        };
        Grid {
            rows,
            columns,
            breaks,
        }
    }

    /// Reads the settings of an encoder.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when the file is of another encoder, or a setting is missing, malformed or outside what
    /// the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let reason = "names an image encoder that yas does not run";
        let parts = match read.string("projector_type")? {
            QWEN => Parts::QWENS,
            MISTRAL => Parts::MISTRALS,
            DEEPSEEK => Parts::DEEPSEEKS,
            HY => Parts::HYS,
            _ => return Err(read.invalid("projector_type", reason)),
        };
        read.honoured("has_vision_encoder", Settings::bool, |has| has)?;
        let gated = parts.feed == Feed::Gated;
        read.honoured("use_gelu", Settings::bool, |gelu| gelu != gated)?;
        read.honoured("use_silu", Settings::bool, |silu| silu == gated)?;
        let deepstack = "vision.is_deepstack_layers";
        read.honoured(deepstack, Settings::bools, |layers| !layers.contains(&true))?;
        read.honoured("vision.rope.freq_base", Settings::float, |base| {
            base == SLOWEST
        })?;
        let positive = |name| {
            let size = read.size(name)?;
            read.check(name, size > 0, "must be positive")?;
            Ok::<_, ConfigError>(size)
        };
        let (dim, heads) = (
            positive("vision.embedding_length")?,
            positive("vision.attention.head_count")?,
        );
        // Two halves of a head turn by a patch's row and its column, two values at a time.
        let turns = dim.is_multiple_of(heads) && (dim / heads).is_multiple_of(4);
        let reason = "must split the width into heads of a multiple of 4";
        read.check("vision.attention.head_count", turns, reason)?;
        let (side, patch) = (
            positive("vision.image_size")?,
            positive("vision.patch_size")?,
        );
        let whole = side.is_multiple_of(patch);
        read.check(
            "vision.image_size",
            whole,
            "must be a multiple of the patch's",
        )?;
        let (eps, mean, std) = (
            "vision.attention.layer_norm_epsilon",
            "vision.image_mean",
            "vision.image_std",
        );
        let least = "vision.image_min_pixels";
        let (grid, sizes, norm_eps, mean, std) = match parts {
            Parts::MISTRALS => (
                None,
                Sizes::Sides(side),
                read.optional(eps, Settings::float)?.unwrap_or(MISTRALS_EPS),
                read.optional(mean, colours)?.unwrap_or(MISTRALS_MEAN),
                read.optional(std, colours)?.unwrap_or(MISTRALS_STD),
            ),
            Parts::DEEPSEEKS => (
                None,
                Sizes::Tokens {
                    min: positive(least)?,
                    most: DEEPSEEKS_TOKENS,
                },
                read.float(eps)?,
                colours(read, mean)?,
                colours(read, std)?,
            ),
            _ => (
                Some(side / patch),
                pixels(read)?,
                read.float(eps)?,
                colours(read, mean)?,
                colours(read, std)?,
            ),
        };
        let merge = match parts {
            Parts::DEEPSEEKS => MERGE,
            _ => "vision.spatial_merge_size",
        };
        let divides = std.iter().all(|&value| value > 0.0);
        read.check("vision.image_std", divides, "must be positive")?;
        Ok(Self {
            dim,
            hidden: positive("vision.feed_forward_length")?,
            heads,
            blocks: positive("vision.block_count")?,
            norm_eps,
            patch,
            grid,
            merge: positive(merge)?,
            sizes,
            out: positive("vision.projection_dim")?,
            mean,
            std,
            parts,
        })
    }
}

/// The sizes of pictures, by the fewest and the most pixels.
fn pixels(read: &Settings) -> Result<Sizes, ConfigError> {
    let (least, most) = ("vision.image_min_pixels", "vision.image_max_pixels");
    let [min, max] = PIXELS;
    let min = read.optional(least, Settings::size)?.unwrap_or(min);
    let max = read.optional(most, Settings::size)?.unwrap_or(max);
    read.check(least, min > 0, "must be positive")?;
    read.check(most, min <= max, "must be at least the fewest pixels")?;
    Ok(Sizes::Pixels { min, max })
}

/// Setting `name`, a value for each of red, green and blue.
fn colours(read: &Settings, name: &str) -> Result<[f32; 3], ConfigError> {
    let values = read.floats(name)?;
    let values = values.try_into();
    values.map_err(|_| read.invalid(name, "must hold a value for each of three colours"))
}
