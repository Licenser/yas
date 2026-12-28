//! Resizing a picture as models' processors do: bicubic, over all the pixels that a smaller one covers, with
//! the rounding of torchvision or of Pillow.

#[cfg(test)]
mod tests;

use crate::vision::picture::{Picture, Size};

/// The most bits of a weight that can hold its fraction: a sum of weighted bytes then fits in 32 bits.
const MOST_BITS: u32 = 22;

/// The value of each colour of a frame.
const GREY: u8 = 127;

/// How finely pixels are weighed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weighed {
    /// In 16 bits, as by torchvision.
    Short,
    /// In as many bits as a sum has room for, as by Pillow.
    Long,
}

/// `picture` in the middle of a grey one of `size`, as large as fits there at its own proportions: Pillow's
/// `ImageOps.pad`.
#[expect(clippy::cast_precision_loss, reason = "sides are far below 2^52")]
pub fn framed(picture: &Picture, size: Size) -> Picture {
    let [of, frame] = [picture.size, size].map(|size| [size.width as f64, size.height as f64]);
    let nearest = |pixels: f64| whole(pixels.round_ties_even());
    let mut inner = size;
    if of[0] / of[1] > frame[0] / frame[1] {
        inner.height = nearest(of[1] / of[0] * frame[0]).max(1);
    } else {
        inner.width = nearest(of[0] / of[1] * frame[1]).max(1);
    }
    let picture = resize(picture, inner, Weighed::Long);
    let left = nearest((size.width - inner.width) as f64 * 0.5);
    let above = nearest((size.height - inner.height) as f64 * 0.5);
    let mut pixels = vec![GREY; 3 * size.width * size.height];
    let lines = pixels.chunks_exact_mut(3 * size.width).skip(above);
    for (line, own) in lines.zip(picture.pixels.chunks_exact(3 * inner.width)) {
        line[3 * left..][..own.len()].copy_from_slice(own);
    }
    Picture { size, pixels }
}

/// `picture` in `size`, its pixels `weighed` so finely.
pub fn resize(picture: &Picture, size: Size, weighed: Weighed) -> Picture {
    let from = picture.size;
    let wide = (from.width != size.width)
        .then(|| Axis::new(from.width, size.width, weighed).across(&picture.pixels, from.width));
    let pixels = wide.as_ref().unwrap_or(&picture.pixels);
    let pixels = if from.height == size.height {
        pixels.clone()
    } else {
        Axis::new(from.height, size.height, weighed).down(pixels, 3 * size.width)
    };
    Picture { size, pixels }
}

/// How the pixels along one side of a resized picture come from those of the picture.
struct Axis {
    /// The first pixel that each takes from, and the weights of that one and those after it.
    pixels: Vec<(usize, Vec<i32>)>,
    /// Bits of a weight that hold its fraction.
    bits: u32,
}

impl Axis {
    /// `to` pixels where there were `from`, `weighed` so finely.
    #[expect(clippy::cast_precision_loss, reason = "sides are far below 2^52")]
    fn new(from: usize, to: usize, weighed: Weighed) -> Self {
        let scale = from as f64 / to as f64;
        // A smaller picture's pixel takes from all those it covers.
        let spread = scale.max(1.0);
        let (reach, per_pixel) = (2.0 * spread, 1.0 / spread);
        let pixels: Vec<(usize, Vec<f64>)> = (0..to)
            .map(|pixel| {
                let centre = (pixel as f64 + 0.5) * scale;
                let first = whole(centre - reach + 0.5);
                let end = whole(centre + reach + 0.5).min(from);
                let weights =
                    (first..end).map(|at| bicubic((at as f64 - centre + 0.5) * per_pixel));
                let weights: Vec<f64> = weights.collect();
                let sum: f64 = weights.iter().sum();
                (first, weights.iter().map(|weight| weight / sum).collect())
            })
            .collect();
        let weights = pixels.iter().flat_map(|(_, weights)| weights);
        let largest = weights.fold(0.0, |a: f64, &b| a.max(b));
        // As many bits as leave the largest weight within 16.
        let short = |&bits: &u32| fixed(largest, bits + 1) >= 1 << 15;
        let bits = match weighed {
            Weighed::Short => (0..MOST_BITS).find(short).unwrap_or(MOST_BITS),
            Weighed::Long => MOST_BITS,
        };
        let fix = |weights: Vec<f64>| {
            weights
                .into_iter()
                .map(|weight| fixed(weight, bits))
                .collect()
        };
        Self {
            pixels: (pixels
                .into_iter()
                .map(|(first, weights)| (first, fix(weights))))
            .collect(),
            bits,
        }
    }

    /// The lines of `pixels`, each `width` pixels long, resized.
    fn across(&self, pixels: &[u8], width: usize) -> Vec<u8> {
        let lines = pixels.chunks_exact(3 * width);
        let mut out = Vec::with_capacity(lines.len() * 3 * self.pixels.len());
        for line in lines {
            let (line, _) = line.as_chunks::<3>();
            for (first, weights) in &self.pixels {
                let mut sums = [self.half(); 3];
                for (pixel, weight) in line[*first..].iter().zip(weights) {
                    for (sum, &colour) in sums.iter_mut().zip(pixel) {
                        *sum += i32::from(colour) * weight;
                    }
                }
                out.extend(sums.map(|sum| self.byte(sum)));
            }
        }
        out
    }

    /// The columns of `pixels`, whose lines are of `line` bytes, resized.
    fn down(&self, pixels: &[u8], line: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * line);
        let mut sums = vec![0; line];
        for (first, weights) in &self.pixels {
            sums.fill(self.half());
            for (bytes, weight) in pixels[first * line..].chunks_exact(line).zip(weights) {
                for (sum, &byte) in sums.iter_mut().zip(bytes) {
                    *sum += i32::from(byte) * weight;
                }
            }
            out.extend(sums.iter().map(|&sum| self.byte(sum)));
        }
        out
    }

    /// What a sum starts from to be rounded to the nearest.
    fn half(&self) -> i32 {
        1 << (self.bits - 1)
    }

    /// The byte that a sum of weighted ones stands for.
    fn byte(&self, sum: i32) -> u8 {
        u8::try_from((sum >> self.bits).clamp(0, 255)).expect("a byte's value")
    }
}

/// The whole pixels in `pixels`, none before the first.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn whole(pixels: f64) -> usize {
    pixels.max(0.0) as usize
}

/// `weight` with `bits` bits of its fraction, rounded to the nearest.
#[expect(clippy::cast_possible_truncation)]
fn fixed(weight: f64, bits: u32) -> i32 {
    (weight * f64::from(1 << bits)).round() as i32
}

/// The weight of a pixel `away` from the one it goes into.
fn bicubic(away: f64) -> f64 {
    const A: f64 = -0.5;
    let away = away.abs();
    if away < 1.0 {
        ((A + 2.0) * away - (A + 3.0)) * away * away + 1.0
    } else if away < 2.0 {
        (((away - 5.0) * away + 8.0) * away - 4.0) * A
    } else {
        0.0
    }
}
