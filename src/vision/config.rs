//! An image encoder's hyperparameters, as the metadata of its GGUF (architecture `clip`) states them.

#[cfg(test)]
mod tests;

use crate::model_files::Metadata;
pub use crate::settings::ConfigError;
use crate::settings::Settings;

/// The `general.architecture` of image encoders' GGUFs, which prefixes their settings.
pub const ARCHITECTURE: &str = "clip";

/// The `projector_type` of the encoder that Qwen's models since Qwen3-VL share.
const PROJECTOR: &str = "qwen3vl_merger";

/// The pixels that Qwen's processor resizes a picture to at least and at most, where a file states none.
const PIXELS: [usize; 2] = [1 << 16, 1 << 24];

/// The shape and settings of an image encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Width of a patch's row.
    pub dim: usize,
    /// Width of a block's feed-forward network.
    pub hidden: usize,
    pub heads: usize,
    pub blocks: usize,
    /// Epsilon of every layer norm.
    pub norm_eps: f32,
    /// Pixels a side of a patch.
    pub patch: usize,
    /// Patches a side of the square that the learned places cover.
    pub grid: usize,
    /// Patches a side of the square that makes a token.
    pub merge: usize,
    /// The fewest pixels that a picture is resized to.
    pub min_pixels: usize,
    /// The most.
    pub max_pixels: usize,
    /// Width of a token's row, which is that of the model beside.
    pub out: usize,
    /// What is taken from the red, green and blue of a pixel, each from 0 to 1.
    pub mean: [f32; 3],
    /// What they are then divided by.
    pub std: [f32; 3],
}

impl Config {
    /// Reads the settings of the encoder that Qwen's models share.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when the file is of another encoder, or a setting is missing, malformed or outside what
    /// the engine runs.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, ConfigError> {
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let projector = read.string("projector_type")?;
        let reason = "names an image encoder that yas does not run";
        read.check("projector_type", projector == PROJECTOR, reason)?;
        read.honoured("has_vision_encoder", Settings::bool, |has| has)?;
        read.honoured("use_gelu", Settings::bool, |gelu| gelu)?;
        let deepstack = "vision.is_deepstack_layers";
        read.honoured(deepstack, Settings::bools, |layers| !layers.contains(&true))?;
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
        let [min_pixels, max_pixels] = pixels(read)?;
        let std = colours(read, "vision.image_std")?;
        let divides = std.iter().all(|&value| value > 0.0);
        read.check("vision.image_std", divides, "must be positive")?;
        Ok(Self {
            dim,
            hidden: positive("vision.feed_forward_length")?,
            heads,
            blocks: positive("vision.block_count")?,
            norm_eps: read.float("vision.attention.layer_norm_epsilon")?,
            patch,
            grid: side / patch,
            merge: positive("vision.spatial_merge_size")?,
            min_pixels,
            max_pixels,
            out: positive("vision.projection_dim")?,
            mean: colours(read, "vision.image_mean")?,
            std,
        })
    }
}

/// The fewest and the most pixels that a picture is resized to.
fn pixels(read: &Settings) -> Result<[usize; 2], ConfigError> {
    let (least, most) = ("vision.image_min_pixels", "vision.image_max_pixels");
    let [min, max] = PIXELS;
    let min = read.optional(least, Settings::size)?.unwrap_or(min);
    let max = read.optional(most, Settings::size)?.unwrap_or(max);
    read.check(least, min > 0, "must be positive")?;
    read.check(most, min <= max, "must be at least the fewest pixels")?;
    Ok([min, max])
}

/// Setting `name`, a value for each of red, green and blue.
fn colours(read: &Settings, name: &str) -> Result<[f32; 3], ConfigError> {
    let values = read.floats(name)?;
    let values = values.try_into();
    values.map_err(|_| read.invalid(name, "must hold a value for each of three colours"))
}
