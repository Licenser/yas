//! Decodes STQ, the format of experts in Aether's files: a matrix rotated and scaled on both sides, in tiles
//! whose bits give two weights to each window of 16. The codebooks are sushi's, under its MIT licence in
//! `third_party/sushi/LICENSE`.

#[cfg(test)]
mod tests;

use super::{TURNED, rotate};
use half::f16;

/// Rows of a tile, and its columns.
const SIDE: usize = 16;

/// How many 16-bit words a tile takes, which is the bits of 16 weights: an even number from 24 to 64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rate(u8);

impl Rate {
    /// The fewest words, and the most.
    const FEWEST: u8 = 24;
    const MOST: u8 = 64;

    /// The rate of `words` to a tile, if tiles come in it.
    #[must_use]
    pub fn new(words: u8) -> Option<Self> {
        let known = (Self::FEWEST..=Self::MOST).contains(&words) && words.is_multiple_of(2);
        known.then_some(Self(words))
    }

    /// The bytes of a tile.
    #[must_use]
    pub fn tile_bytes(self) -> usize {
        2 * usize::from(self.0)
    }

    fn codebook(self) -> &'static Codebook {
        &CODEBOOKS[usize::from((self.0 - Self::FEWEST) / 2)]
    }
}

/// How a window gives two weights: each is the bits of its product with `factor` under a mask, the second's
/// after a turn to the left.
struct Codebook {
    factor: u32,
    turn: u32,
    masks: [u32; 2],
}

/// Declares the codebooks: a factor, a turn and two masks to each.
macro_rules! codebooks {
    ($($factor:literal $turn:literal $first:literal $second:literal,)+) => {
        [$(Codebook { factor: $factor, turn: $turn, masks: [$first, $second] },)+]
    };
}

/// The codebook of each rate, from the fewest words on.
static CODEBOOKS: [Codebook; 21] = codebooks! {
    0x58F4_1BF3 3 0x8ED7_8C13 0x8EEE_8C03,
    0x58F4_1BF3 3 0x8ED7_8C13 0x8EEE_8C03,
    0x7AA2_BE15 3 0x8ED7_8C13 0x8ECE_8C03,
    0x7B22_9E11 3 0x8ED7_8C13 0x8ECE_8C03,
    0x3B22_BE15 3 0x8ED7_8C13 0x8ECE_8C03,
    0x46C6_3E17 19 0x8F9A_8E6E 0x8E25_8FFE,
    0x46C6_3E17 19 0x8F9A_8E6E 0x8E25_8FFE,
    0x46C6_3E17 19 0x8E6E_8F9A 0x8E25_8FFE,
    0x46C6_3E17 19 0x8F9A_8E6E 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0xF75D_60FF 19 0x8E6E_8F9A 0x8E25_8FFE,
    0x8243_9F67 19 0x8E6E_8F9A 0x8E25_8FAE,
    0xE2C7_FC0D 19 0x8F40_8FB0 0x8F91_8F89,
    0xE2C7_FC0D 19 0x8F40_8FA0 0x8F11_8FC9,
    0xE2C7_FC0D 19 0x8F40_8FA0 0x8F11_8FC9,
    0xE2C7_FC0D 19 0x8F40_8FA0 0x8F11_8FC9,
};

impl Codebook {
    fn weights(&self, window: u16) -> [f32; 2] {
        let product = u32::from(window).wrapping_mul(self.factor);
        let [first, second] = self.masks;
        [product & first, product.rotate_left(self.turn) & second].map(weight)
    }
}

/// The sum of the two f16 in `halves`, rounded to f16, times 4096.
fn weight(halves: u32) -> f32 {
    let [a, b, c, d] = halves.to_le_bytes();
    let [low, high] = [[a, b], [c, d]].map(|half| f16::from_le_bytes(half).to_f32());
    f16::from_f32(low + high).to_f32() * 4096.0
}

/// The 16 bits of `tile` that end before bit `end`, counted from the highest of its first 32-bit word on;
/// before the first word comes the last.
fn window(tile: &[u8], end: usize) -> u16 {
    let (words, _) = tile.as_chunks::<4>();
    let last = (end - 1) / 32;
    let before = last.checked_sub(1).unwrap_or(words.len() - 1);
    let word = |at: usize| u64::from(u32::from_le_bytes(words[at]));
    let bits = (word(before) << 32 | word(last)) >> (32 * (last + 1) - end);
    let [low, high, ..] = bits.to_le_bytes();
    u16::from_le_bytes([low, high])
}

/// The weights of a tile, row by row, from its bytes.
fn tile(rate: Rate, bytes: &[u8]) -> [[f32; SIDE]; SIDE] {
    let codebook = rate.codebook();
    let mut weights = [[0.0; SIDE]; SIDE];
    for pair in 0..SIDE * SIDE / 2 {
        let end = (pair + 1) * usize::from(rate.0) / 8;
        let row = pair / 16 + 8 * (pair / 2 % 2);
        let col = 2 * (pair / 4 % 4) + 8 * (pair % 2);
        weights[row][col..col + 2].copy_from_slice(&codebook.weights(window(bytes, end)));
    }
    weights
}

/// Why bytes are not those of a matrix.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum StqError {
    #[error("{rows} rows of {cols} weights are not whole runs of {TURNED} both ways")]
    Sides { rows: usize, cols: usize },
    #[error("{what} take {expected} bytes, not {bytes}")]
    Length {
        what: &'static str,
        bytes: usize,
        expected: usize,
    },
}

/// A matrix in STQ.
#[derive(Clone, Copy, Debug)]
pub struct Stq<'a> {
    rate: Rate,
    cols: usize,
    /// Two rows of tiles at a time, column by column, the upper tile before the lower.
    tiles: &'a [u8],
    /// The f16 that each row is scaled by, and those of the columns.
    row_scales: &'a [[u8; 2]],
    col_scales: &'a [[u8; 2]],
}

impl<'a> Stq<'a> {
    /// The matrix of `rows` rows of `cols` weights in `tiles`, with the scales of its rows and of its columns.
    ///
    /// # Errors
    ///
    /// [`StqError::Sides`] when a side is not whole runs of [`TURNED`], [`StqError::Length`] when bytes are not
    /// as many as the matrix takes.
    pub fn new(
        rate: Rate,
        [rows, cols]: [usize; 2],
        tiles: &'a [u8],
        [row_scales, col_scales]: [&'a [u8]; 2],
    ) -> Result<Self, StqError> {
        let runs = |side: usize| side > 0 && side.is_multiple_of(TURNED);
        if !runs(rows) || !runs(cols) {
            return Err(StqError::Sides { rows, cols });
        }
        let tile_count = (rows / SIDE).saturating_mul(cols / SIDE);
        for (what, bytes, expected) in [
            ("tiles", tiles, tile_count.saturating_mul(rate.tile_bytes())),
            ("the scales of rows", row_scales, rows.saturating_mul(2)),
            ("the scales of columns", col_scales, cols.saturating_mul(2)),
        ] {
            let bytes = bytes.len();
            if bytes != expected {
                return Err(StqError::Length {
                    what,
                    bytes,
                    expected,
                });
            }
        }
        Ok(Self {
            rate,
            cols,
            tiles,
            row_scales: row_scales.as_chunks().0,
            col_scales: col_scales.as_chunks().0,
        })
    }

    /// Decodes the matrix into `out`, row by row.
    ///
    /// # Panics
    ///
    /// When `out` does not hold exactly its weights.
    pub fn decode(&self, out: &mut [f32]) {
        let weights = self.row_scales.len() * self.cols;
        assert_eq!(out.len(), weights, "the matrix holds {weights} weights");
        self.place_tiles(out);
        rotate(out);
        for row in out.chunks_exact_mut(self.cols) {
            scale(row, self.col_scales);
        }
        let runs = out.chunks_exact_mut(TURNED * self.cols);
        for (run, scales) in runs.zip(self.row_scales.as_chunks::<TURNED>().0) {
            for col in 0..self.cols {
                let mut values: [f32; TURNED] =
                    std::array::from_fn(|row| run[row * self.cols + col]);
                rotate(&mut values);
                scale(&mut values, scales);
                for (row, value) in values.into_iter().enumerate() {
                    run[row * self.cols + col] = value;
                }
            }
        }
    }

    /// Writes the weights of every tile to their places in `out`.
    fn place_tiles(&self, out: &mut [f32]) {
        let across = self.cols / SIDE;
        let tiles = self.tiles.chunks_exact(self.rate.tile_bytes());
        for (number, bytes) in tiles.enumerate() {
            let (pair, lower) = (number / 2, number % 2);
            let (top, left) = (SIDE * (2 * (pair / across) + lower), SIDE * (pair % across));
            for (row, weights) in (top..).zip(tile(self.rate, bytes)) {
                out[row * self.cols + left..][..SIDE].copy_from_slice(&weights);
            }
        }
    }
}

/// Multiplies each of `values` by its f16 in `scales`.
fn scale(values: &mut [f32], scales: &[[u8; 2]]) {
    for (value, scale) in values.iter_mut().zip(scales) {
        *value *= f16::from_le_bytes(*scale).to_f32();
    }
}
