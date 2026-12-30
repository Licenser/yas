//! Decodes the tiles of EXL3, the format of matrices that `ExLlamaV3` quantized: rotated, scaled and in tiles as those
//! in [STQ](super::stq), whose bits give a weight to each window of 16. Format and codebook are `ExLlamaV3`'s, under
//! its MIT licence in `third_party/exllamav3/`.

#[cfg(test)]
mod tests;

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

/// The level of `window`, up to 1,020.
pub(super) fn level(window: u16) -> i32 {
    let product = u32::from(window).wrapping_mul(FACTOR);
    product.to_le_bytes().into_iter().map(i32::from).sum()
}

/// The weight of `level`.
#[expect(clippy::cast_precision_loss, reason = "a level has 10 bits")]
pub(super) fn weight(level: i32) -> f32 {
    f16::from_f32(UNIT * level as f32 + LEAST).to_f32()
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
