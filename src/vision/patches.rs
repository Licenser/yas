//! A picture as an image encoder takes it: resized to whole tokens and cut into patches.

#[cfg(test)]
mod tests;

use crate::vision::config::Config;
use crate::vision::picture::{Picture, PictureError, Size};
use crate::vision::resize::resize;

/// How many times its shorter side a picture's longer one may be.
const NARROWEST: usize = 200;

/// The patches of a picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patches {
    /// Rows of patches.
    pub rows: usize,
    /// Patches in a row.
    pub columns: usize,
    /// The bytes of each patch by colour, line and column, the patches in the order of [`places`].
    pub bytes: Vec<u8>,
}

impl Patches {
    /// The patches that the encoder of `config` reads `picture` as.
    ///
    /// # Errors
    ///
    /// [`PictureError::Narrow`] when one side is too long for the other.
    pub fn of(picture: &Picture, config: &Config) -> Result<Self, PictureError> {
        let size = fitting(picture.size, config)?;
        let (picture, patch) = (resize(picture, size), config.patch);
        let (rows, columns) = (size.height / patch, size.width / patch);
        let (pixels, _) = picture.pixels.as_chunks::<3>();
        let mut bytes = Vec::with_capacity(picture.pixels.len());
        for (row, column) in places(rows, columns, config.merge) {
            let lines = pixels
                .chunks_exact(size.width)
                .skip(row * patch)
                .take(patch);
            for colour in 0..3 {
                for line in lines.clone() {
                    let line = &line[column * patch..][..patch];
                    bytes.extend(line.iter().map(|pixel| pixel[colour]));
                }
            }
        }
        Ok(Self {
            rows,
            columns,
            bytes,
        })
    }

    /// The values that the encoder of `config` multiplies, in the order of the bytes.
    #[must_use]
    pub fn values(&self, config: &Config) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.bytes.len());
        let parts = self.bytes.chunks_exact(config.patch * config.patch);
        for (part, bytes) in parts.enumerate() {
            let (mean, std) = (config.mean[part % 3], config.std[part % 3]);
            values.extend((bytes.iter()).map(|&byte| (f32::from(byte) / 255.0 - mean) / std));
        }
        values
    }
}

/// The row and the column of each of `rows` by `columns` patches in the order the encoder takes them: those that
/// make a token, `merge` a side, stand together.
pub fn places(rows: usize, columns: usize, merge: usize) -> impl Iterator<Item = (usize, usize)> {
    let tokens = (0..rows / merge)
        .flat_map(move |row| (0..columns / merge).map(move |column| (row * merge, column * merge)));
    tokens.flat_map(move |(row, column)| {
        (0..merge * merge).map(move |patch| (row + patch / merge, column + patch % merge))
    })
}

/// The size that a picture of `size` is resized to for the encoder of `config`: whole tokens a side, as Qwen's
/// `smart_resize` rounds them, and as many pixels as the encoder takes.
#[expect(clippy::cast_precision_loss, reason = "sizes are far below 2^52")]
fn fitting(size: Size, config: &Config) -> Result<Size, PictureError> {
    let (long, short) = (size.width.max(size.height), size.width.min(size.height));
    if short == 0 || long > NARROWEST * short {
        return Err(PictureError::Narrow(size));
    }
    let token = config.patch * config.merge;
    let sides = [size.width, size.height].map(|side| side as f64);
    let pixels = sides[0] * sides[1];
    let nearest = sides.map(|side| tokens((side / token as f64).round_ties_even()) * token);
    let [width, height] = match nearest[0] * nearest[1] {
        many if many > config.max_pixels => {
            let shrink = (pixels / config.max_pixels as f64).sqrt();
            sides.map(|side| tokens((side / shrink / token as f64).floor()).max(1) * token)
        }
        few if few < config.min_pixels => {
            let grow = (config.min_pixels as f64 / pixels).sqrt();
            sides.map(|side| tokens((side * grow / token as f64).ceil()) * token)
        }
        _ => nearest,
    };
    Ok(Size { width, height })
}

/// The number of tokens that `whole` is, a whole number.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn tokens(whole: f64) -> usize {
    whole as usize
}
