//! Decodes the tiles of EXL3, the format of matrices that `ExLlamaV3` quantized: rotated, scaled and in tiles as those
//! in [STQ](super::stq), whose bits give a weight to each window of 16; and the rows of its tables of n-grams. Format
//! and codebook are `ExLlamaV3`'s, under its MIT licence in `third_party/exllamav3/`.

#[cfg(test)]
mod tests;

use super::Decode;
use super::stq::{SIDE, in_pairs, window};
use half::f16;
use serde::{Deserialize, Serialize};

/// How many bits two neighbouring weights take: an even number up to 16, or 3, 5 or 7.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct Bits(u8);

/// No tile gives two weights as many bits.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("no tile in EXL3 gives two weights {0} bits")]
pub struct BitsError(u8);

impl TryFrom<u8> for Bits {
    type Error = BitsError;

    fn try_from(bits: u8) -> Result<Self, BitsError> {
        Self::new(bits).ok_or(BitsError(bits))
    }
}

impl From<Bits> for u8 {
    fn from(Bits(bits): Bits) -> Self {
        bits
    }
}

impl Bits {
    /// Every count, each at its place.
    pub(super) const ALL: [Self; 11] = [
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
        Self(8),
        Self(10),
        Self(12),
        Self(14),
        Self(16),
    ];

    /// `bits` to two weights, if tiles come so.
    #[must_use]
    pub fn new(bits: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|known| known.0 == bits)
    }

    /// The bits.
    pub(super) const fn count(self) -> usize {
        self.0 as usize
    }

    /// How many bits the window of the second of two weights ends after that of the first.
    pub(super) const fn apart(self) -> usize {
        self.count().div_ceil(2)
    }

    /// The bytes of a tile.
    #[must_use]
    pub const fn tile_bytes(self) -> usize {
        SIDE * self.count()
    }

    /// Its place among all.
    pub(super) fn index(self) -> usize {
        let place = Self::ALL.iter().position(|&known| known == self);
        place.expect("bits that tiles come in")
    }
}

/// What a window is multiplied by: the bytes of the product add up to the window's level.
pub(crate) const FACTOR: u32 = 0x83DC_D12D;

/// What a level is times and what is added for its weight, before that is rounded to f16.
pub(super) const UNIT: f32 = 0.006_767_273;
pub(super) const LEAST: f32 = -3.453_125;

/// How many levels the four bytes of a product add up to.
const LEVELS: usize = 4 * 255 + 1;

/// The level of `window`, below [`LEVELS`].
pub(super) fn level(window: u16) -> i32 {
    let product = u32::from(window).wrapping_mul(FACTOR);
    product.to_le_bytes().into_iter().map(i32::from).sum()
}

/// The weight of each level.
static WEIGHTS: [f32; LEVELS] = {
    let mut weights = [0.0; LEVELS];
    let mut level = 0;
    while level < LEVELS {
        #[expect(clippy::cast_precision_loss, reason = "a level has 10 bits")]
        let weight = UNIT * level as f32 + LEAST;
        weights[level] = f16::from_f32_const(weight).to_f32_const();
        level += 1;
    }
    weights
};

/// The weight of `level`.
pub(super) fn weight(level: i32) -> f32 {
    WEIGHTS[level.cast_unsigned() as usize]
}

/// What `of` makes of the level of each weight of a tile, row by row, from its bytes.
pub(super) fn tile<T: Copy + Default>(
    bits: Bits,
    bytes: &[u8],
    of: fn(i32) -> T,
) -> [[T; SIDE]; SIDE] {
    in_pairs(|pair| {
        let end = (pair + 1) * bits.count();
        [end - bits.apart(), end].map(|end| of(level(window(bytes, end))))
    })
}

/// A row of a table of n-grams: the f16 that scales it, then for each value the bits of a step, which close to a ring.
/// The window of a value is of its own step, lowest, and of those before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ring {
    bits: u8,
    width: u16,
}

impl Ring {
    /// The bytes of the scale.
    const SCALE: usize = size_of::<f16>();

    /// A row of `width` values with steps of `bits` bits, if rows come so.
    #[must_use]
    pub fn new(bits: u8, width: u64) -> Option<Self> {
        let width = u16::try_from(width).ok()?;
        let known = (1..=8).contains(&bits) && width > 0 && width.is_multiple_of(16);
        known.then_some(Self { bits, width })
    }

    /// The bits of a step.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// The values of a row.
    #[must_use]
    pub const fn width(self) -> usize {
        self.width as usize
    }

    /// The bytes of a row.
    #[must_use]
    pub const fn row_bytes(self) -> usize {
        Self::SCALE + self.width() * self.bits as usize / 8
    }

    /// The decoder of such rows.
    pub(super) fn decoder(self) -> Decode {
        match self.bits {
            1 => decode_rings::<1>,
            2 => decode_rings::<2>,
            3 => decode_rings::<3>,
            4 => decode_rings::<4>,
            5 => decode_rings::<5>,
            6 => decode_rings::<6>,
            7 => decode_rings::<7>,
            _ => decode_rings::<8>,
        }
    }
}

/// Decodes rows with steps of `BITS` bits; the lengths tell how many.
// TODO: decode in the vectors of the CPU's latest set: 190 ns a row of 160 values, Q8_0's take 23 (3960X).
fn decode_rings<const BITS: usize>(bytes: &[u8], out: &mut [f32]) {
    let rows = (bytes.len() - out.len() * BITS / 8) / Ring::SCALE;
    let Some(width) = out.len().checked_div(rows) else {
        return;
    };
    let rows = bytes.chunks_exact(Ring::SCALE + width * BITS / 8);
    for (row, values) in rows.zip(out.chunks_exact_mut(width)) {
        let (scale, steps) = row.split_at(Ring::SCALE);
        let scale = f16::from_le_bytes([scale[0], scale[1]]).to_f32();
        let (steps, _) = steps.as_chunks::<BITS>();
        // The first windows reach back into the last 16 steps.
        let mut window = 0;
        for eight in &steps[steps.len() - 2..] {
            window = windows(eight, window)[7];
        }
        for (values, eight) in values.as_chunks_mut::<8>().0.iter_mut().zip(steps) {
            let windows = windows(eight, window);
            window = windows[7];
            for (value, level) in values.iter_mut().zip(windows.map(level)) {
                *value = weight(level) * scale;
            }
        }
    }
}

/// The windows of the eight steps in `bytes`, the first in the lowest bits, that follow the step of the window
/// `before`.
fn windows<const BITS: usize>(bytes: &[u8; BITS], before: u16) -> [u16; 8] {
    let mut steps = [0; 8];
    steps[..BITS].copy_from_slice(bytes);
    let steps = u64::from_le_bytes(steps);
    let mut window = before;
    std::array::from_fn(|at| {
        let [low, ..] = (steps >> (at * BITS)).to_le_bytes();
        window = window << BITS | u16::from(low & (u8::MAX >> (8 - BITS)));
        window
    })
}
