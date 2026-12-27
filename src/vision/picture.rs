//! A picture, decoded from its file to the colours of its pixels.

#[cfg(test)]
mod tests;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use std::io::Cursor;

/// The formats that pictures are read from.
const FORMATS: [ImageFormat; 4] = [
    ImageFormat::Png,
    ImageFormat::Jpeg,
    ImageFormat::WebP,
    ImageFormat::Gif,
];

/// Why a picture cannot be shown to a model.
#[derive(Debug, thiserror::Error)]
pub enum PictureError {
    #[error("a picture must be a PNG, JPEG, WebP or GIF file")]
    Format,
    #[error("a picture cannot be decoded: {0}")]
    Decode(#[from] image::ImageError),
    #[error("a picture's longer side must be at most 200 times its shorter one, got {} by {} pixels", .0.width, .0.height)]
    Narrow(Size),
}

/// How many pixels a picture has a side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

/// A picture as the red, green and blue of each pixel, line by line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub size: Size,
    pub pixels: Vec<u8>,
}

impl Picture {
    /// The picture in the file `bytes`: the first one of an animation, upright as its camera noted, and what is
    /// transparent on white.
    ///
    /// # Errors
    ///
    /// [`PictureError`] when the file is of another format, broken, or takes more memory than the decoder allows.
    pub fn decode(bytes: &[u8]) -> Result<Self, PictureError> {
        let format = image::guess_format(bytes).ok();
        let format = format.filter(|format| FORMATS.contains(format));
        let reader =
            ImageReader::with_format(Cursor::new(bytes), format.ok_or(PictureError::Format)?);
        let mut decoder = reader.into_decoder()?;
        // A small file can state a huge size: the decoder's own limits leave the picture itself out.
        Limits::default().reserve(decoder.total_bytes())?;
        let upright = decoder.orientation()?;
        let mut image = DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(upright);
        Ok(Self {
            size: Size {
                width: image.width() as usize,
                height: image.height() as usize,
            },
            pixels: if image.color().has_alpha() {
                on_white(&image.into_rgba8())
            } else {
                image.into_rgb8().into_raw()
            },
        })
    }
}

/// The colours of `pixels` of red, green, blue and opacity in front of white.
fn on_white(pixels: &[u8]) -> Vec<u8> {
    let (pixels, _) = pixels.as_chunks::<4>();
    let over = |[red, green, blue, opacity]: [u8; 4]| {
        [red, green, blue].map(|colour| {
            let (colour, opacity) = (u32::from(colour), u32::from(opacity));
            let mixed = (colour * opacity + 255 * (255 - opacity) + 127) / 255;
            u8::try_from(mixed).expect("between two colours")
        })
    };
    pixels.iter().copied().flat_map(over).collect()
}
