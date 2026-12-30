//! Decodes STQ, the format of experts in Aether's files: a matrix rotated and scaled on both sides, in tiles
//! whose bits give two weights to each window of 16; and rows of tables, a tile each. The codebooks are sushi's,
//! under its MIT licence in `third_party/sushi/LICENSE`. Matrices whose tiles are in [EXL3](super::exl3) decode and
//! multiply here too.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod product;
#[cfg(target_arch = "x86_64")]
mod sse41;
#[cfg(test)]
mod tests;

use super::exl3::{self, Bits};
use super::{TURNED, rotate};
use half::f16;
use half::slice::HalfFloatSliceExt;
use product::Kernel;
pub(crate) use product::time_kernels;
pub use product::{TilesTimed, Tokens, Windows, compared};
use serde::{Deserialize, Serialize};
use std::mem::discriminant;

/// Rows of a tile, and its columns.
pub(super) const SIDE: usize = 16;

/// How many rows are summed together: those of two tiles.
pub const SUMMED: usize = 2 * SIDE;

/// How many 16-bit words a tile takes, which is the bits of 16 weights: an even number from 24 to 64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct Rate(u8);

/// No rate has as many words.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("no tile in STQ takes {0} words")]
pub struct RateError(u8);

impl TryFrom<u8> for Rate {
    type Error = RateError;

    fn try_from(words: u8) -> Result<Self, RateError> {
        Self::new(words).ok_or(RateError(words))
    }
}

impl From<Rate> for u8 {
    fn from(Rate(words): Rate) -> Self {
        words
    }
}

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
    pub const fn tile_bytes(self) -> usize {
        2 * self.0 as usize
    }

    /// The bytes of a table's row: those of a tile, and of its scale.
    pub(crate) const fn row_bytes(self) -> usize {
        self.tile_bytes() + size_of::<f16>()
    }

    /// Every rate, each at its place.
    fn all() -> impl Iterator<Item = Self> {
        (Self::FEWEST..=Self::MOST).step_by(2).map(Self)
    }

    /// The rate's place among all.
    fn index(self) -> usize {
        usize::from((self.0 - Self::FEWEST) / 2)
    }

    /// The bit of a tile that window `pair` ends before.
    fn end(self, pair: usize) -> usize {
        (pair + 1) * usize::from(self.0) / 8
    }

    pub(crate) fn codebook(self) -> &'static Codebook {
        &CODEBOOKS[self.index()]
    }
}

/// How the bits of a matrix's tiles give its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Code {
    #[serde(rename = "STQ")]
    Stq(Rate),
    #[serde(rename = "EXL3")]
    Exl3(Bits),
}

impl From<Rate> for Code {
    fn from(rate: Rate) -> Self {
        Self::Stq(rate)
    }
}

impl From<Bits> for Code {
    fn from(bits: Bits) -> Self {
        Self::Exl3(bits)
    }
}

impl Code {
    /// How many there are.
    const COUNT: usize = CODEBOOKS.len() + Bits::ALL.len();

    /// Every code, each at its place.
    pub(crate) fn all() -> impl Iterator<Item = Self> {
        Rate::all().map(Self::Stq).chain(Bits::ALL.map(Self::Exl3))
    }

    /// A code of each family, whose codes the same kernels take.
    pub(crate) fn families() -> [Self; 2] {
        [Self::Stq(Rate(Rate::FEWEST)), Self::Exl3(Bits::ALL[0])]
    }

    /// Its place among all.
    fn index(self) -> usize {
        match self {
            Self::Stq(rate) => rate.index(),
            Self::Exl3(bits) => CODEBOOKS.len() + bits.index(),
        }
    }

    /// Whether the same kernels take tiles in `other`.
    pub(crate) fn is_like(self, other: Self) -> bool {
        discriminant(&self) == discriminant(&other)
    }

    /// The bytes of a tile.
    #[must_use]
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::Stq(rate) => rate.tile_bytes(),
            Self::Exl3(bits) => bits.tile_bytes(),
        }
    }

    /// The bytes that a matrix of `rows` rows of `cols` weights takes: those of its tiles, and of its scales.
    pub(crate) const fn matrix_bytes(self, [rows, cols]: [usize; 2]) -> [usize; 2] {
        let tiles = rows / SIDE * (cols / SIDE);
        [tiles * self.tile_bytes(), (rows + cols) * size_of::<f16>()]
    }

    /// Which tile of a matrix lies `down` tiles down and `right` ones to the right, where a row has `across`.
    fn tile_at(self, [down, right]: [usize; 2], across: usize) -> usize {
        match self {
            // Two rows of tiles at a time, column by column, the upper tile before the lower.
            Self::Stq(_) => 2 * (down / 2 * across + right) + down % 2,
            Self::Exl3(_) => down * across + right,
        }
    }

    /// The weights of a tile, row by row, from its bytes.
    fn weights(self, bytes: &[u8]) -> [[f32; SIDE]; SIDE] {
        match self {
            Self::Stq(rate) => tile(rate, bytes, weight),
            Self::Exl3(bits) => exl3::tile(bits, bytes, exl3::weight),
        }
    }

    /// The weights of a tile in [`Code::unit`]s above [`Code::least`], row by row, from its bytes.
    fn units(self, bytes: &[u8]) -> [[i32; SIDE]; SIDE] {
        match self {
            Self::Stq(rate) => tile(rate, bytes, units),
            Self::Exl3(bits) => exl3::tile(bits, bytes, |level| level),
        }
    }

    /// The weight of a unit, and that of none.
    fn unit(self) -> f32 {
        match self {
            Self::Stq(_) => 1.0 / UNITS,
            Self::Exl3(_) => exl3::UNIT,
        }
    }

    fn least(self) -> f32 {
        match self {
            Self::Stq(_) => 0.0,
            Self::Exl3(_) => exl3::LEAST,
        }
    }
}

/// How a window gives two weights: each is the bits of its product with `factor` under a mask, the second's
/// after a turn to the left.
#[derive(Debug)]
pub(crate) struct Codebook {
    pub(crate) factor: u32,
    pub(crate) turn: u32,
    pub(crate) masks: [u32; 2],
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
    /// The two f16 whose sum is a weight, for both weights of `window`.
    fn halves(&self, window: u16) -> [u32; 2] {
        let product = u32::from(window).wrapping_mul(self.factor);
        let [first, second] = self.masks;
        [product & first, product.rotate_left(self.turn) & second]
    }
}

/// The sum of the two f16 in `halves`.
fn sum(halves: u32) -> f32 {
    let [a, b, c, d] = halves.to_le_bytes();
    let [low, high] = [[a, b], [c, d]].map(|half| f16::from_le_bytes(half).to_f32());
    low + high
}

/// The weight of `halves`: their sum rounded to f16, times 4096.
fn weight(halves: u32) -> f32 {
    f16::from_f32(sum(halves)).to_f32() * 4096.0
}

/// The sum of `halves` in units of the least f16, of which a weight of 1 has [`UNITS`].
fn units(halves: u32) -> i32 {
    #[expect(clippy::cast_possible_truncation, reason = "whole units below 2^14")]
    let units = (sum(halves) * (UNITS * 4096.0)) as i32;
    units
}

/// How many units a weight of 1 has.
const UNITS: f32 = 4096.0;

/// The 16 bits of `tile` that end before bit `end`, counted from the highest of its first 32-bit word on;
/// before the first word comes the last.
pub(super) fn window(tile: &[u8], end: usize) -> u16 {
    let (words, _) = tile.as_chunks::<4>();
    let last = (end - 1) / 32;
    let before = last.checked_sub(1).unwrap_or(words.len() - 1);
    let word = |at: usize| u64::from(u32::from_le_bytes(words[at]));
    let bits = (word(before) << 32 | word(last)) >> (32 * (last + 1) - end);
    let [low, high, ..] = bits.to_le_bytes();
    u16::from_le_bytes([low, high])
}

/// What `of` makes of the halves of each weight of a tile, row by row, from its bytes.
fn tile<T: Copy + Default>(rate: Rate, bytes: &[u8], of: fn(u32) -> T) -> [[T; SIDE]; SIDE] {
    let codebook = rate.codebook();
    in_pairs(|pair| codebook.halves(window(bytes, rate.end(pair))).map(of))
}

/// The rows of a tile whose pairs of neighbours `pair` gives in the order of their bits.
pub(super) fn in_pairs<T: Copy + Default>(pair: impl Fn(usize) -> [T; 2]) -> [[T; SIDE]; SIDE] {
    let mut rows = [[T::default(); SIDE]; SIDE];
    for number in 0..SIDE * SIDE / 2 {
        let row = number / 16 + 8 * (number / 2 % 2);
        let col = 2 * (number / 4 % 4) + 8 * (number % 2);
        rows[row][col..col + 2].copy_from_slice(&pair(number));
    }
    rows
}

/// Decodes a table's rows, each the weights of a tile in the order of its windows and then the f16 they are scaled by.
/// The lengths tell the rate.
///
/// # Panics
///
/// When no rate has rows of as many bytes.
// TODO: decode in the vectors of the CPU's latest set: 585 ns a row at 48 words, Q6_K's take 105 (3960X).
pub(super) fn decode_rows(bytes: &[u8], out: &mut [f32]) {
    const VALUES: usize = SIDE * SIDE;
    let (rows, _) = out.as_chunks_mut::<VALUES>();
    let Some(row_bytes) = bytes.len().checked_div(rows.len()) else {
        return;
    };
    let rate = Rate::all().find(|rate| rate.row_bytes() == row_bytes);
    let rate = rate.expect("rows at a rate");
    let codebook = rate.codebook();
    for (row, values) in bytes.chunks_exact(row_bytes).zip(rows) {
        let (tile, scale) = row.split_at(rate.tile_bytes());
        let scale = f16::from_le_bytes([scale[0], scale[1]]).to_f32() * 4096.0;
        // Each step for the whole row takes half as long as all steps for one window after another.
        let mut pairs = [[0; 2]; VALUES / 2];
        for (pair, halves) in pairs.iter_mut().enumerate() {
            *halves = codebook.halves(window(tile, rate.end(pair)));
        }
        let [mut lows, mut highs] = [[f16::ZERO; VALUES]; 2];
        for ((halves, low), high) in pairs.as_flattened().iter().zip(&mut lows).zip(&mut highs) {
            let [a, b, c, d] = halves.to_le_bytes();
            (*low, *high) = (f16::from_le_bytes([a, b]), f16::from_le_bytes([c, d]));
        }
        let mut others = [0.0; VALUES];
        lows.convert_to_f32_slice(values);
        highs.convert_to_f32_slice(&mut others);
        for (sum, other) in values.iter_mut().zip(others) {
            *sum += other;
        }
        // A weight is its sum rounded to f16.
        let mut weights = lows;
        weights.convert_from_f32_slice(values);
        weights.convert_to_f32_slice(values);
        for value in values {
            *value *= scale;
        }
    }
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

/// A matrix in STQ or EXL3.
#[derive(Clone, Copy, Debug)]
pub struct Stq<'a> {
    code: Code,
    cols: usize,
    /// Tile after tile as [`Code::tile_at`] says.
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
        code: impl Into<Code>,
        [rows, cols]: [usize; 2],
        tiles: &'a [u8],
        [row_scales, col_scales]: [&'a [u8]; 2],
    ) -> Result<Self, StqError> {
        let code = code.into();
        let runs = |side: usize| side > 0 && side.is_multiple_of(TURNED);
        if !runs(rows) || !runs(cols) {
            return Err(StqError::Sides { rows, cols });
        }
        let tile_count = (rows / SIDE).saturating_mul(cols / SIDE);
        for (what, bytes, expected) in [
            ("tiles", tiles, tile_count.saturating_mul(code.tile_bytes())),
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
            code,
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
                turn(&mut run[col..], self.cols, scales);
            }
        }
    }

    /// The tokens of `x`, a value to each column, as [`Stq::products`] takes them.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    #[must_use]
    pub fn prepare(&self, x: &[f32]) -> Tokens {
        assert!(x.len().is_multiple_of(self.cols), "tokens of {}", self.cols);
        let mut x = x.to_vec();
        for token in x.chunks_exact_mut(self.cols) {
            scale(token, self.col_scales);
        }
        rotate(&mut x);
        Tokens::new(self.code, &x, self.cols)
    }

    /// Fills `out` with the products of the rows from `first` on with each of `tokens`, a row's products
    /// together, as many rows as `out` holds.
    ///
    /// # Panics
    ///
    /// When `tokens` are not as wide as the matrix, or the rows are not whole runs of [`TURNED`] of its rows.
    pub fn products(&self, first: usize, tokens: &Tokens, out: &mut [f32]) {
        self.products_by(self.kernel(tokens), first, tokens, out);
    }

    fn kernel(&self, tokens: &Tokens) -> Kernel {
        product::kernel(self.code, tokens.count())
    }

    fn products_by(&self, kernel: Kernel, first: usize, tokens: &Tokens, out: &mut [f32]) {
        self.sums_by(kernel, first, tokens, out);
        self.finish(first, tokens.count(), out);
    }

    /// Fills `out` with the sums that [`Stq::finish`] makes the products of the rows from `first` on, a row's
    /// for each of `tokens` together, as many rows as `out` holds.
    ///
    /// # Panics
    ///
    /// When `tokens` are not as wide as the matrix, or the rows are not whole runs of [`SUMMED`] of its rows.
    pub fn sums(&self, first: usize, tokens: &Tokens, out: &mut [f32]) {
        self.sums_by(self.kernel(tokens), first, tokens, out);
    }

    fn sums_by(&self, kernel: Kernel, first: usize, tokens: &Tokens, out: &mut [f32]) {
        assert_eq!(tokens.cols(), self.cols, "tokens for the matrix");
        let summed = SUMMED * tokens.count();
        let whole = first.is_multiple_of(SUMMED) && out.len().is_multiple_of(summed);
        assert!(whole, "whole runs of {SUMMED} rows");
        let bytes = SUMMED / SIDE * (self.cols / SIDE) * self.code.tile_bytes();
        let tiles = self.tiles.chunks_exact(bytes).skip(first / SUMMED);
        for (tiles, out) in tiles.zip(out.chunks_exact_mut(summed)) {
            kernel(self.code, tiles, tokens, out);
            tokens.add_least(out);
        }
    }

    /// Makes the [`Stq::sums`] in `out` of the rows from `first` on, `count` tokens a row, their products.
    ///
    /// # Panics
    ///
    /// When the rows are not whole runs of [`TURNED`] of the matrix's.
    pub fn finish(&self, first: usize, count: usize, out: &mut [f32]) {
        let run = TURNED * count;
        let whole = first.is_multiple_of(TURNED) && out.len().is_multiple_of(run);
        assert!(whole, "whole runs of {TURNED} rows");
        let scales = &self.row_scales[first..][..out.len() / count];
        let runs = out.chunks_exact_mut(run);
        for (run, scales) in runs.zip(scales.as_chunks::<TURNED>().0) {
            for token in 0..count {
                turn(&mut run[token..], count, scales);
            }
        }
    }

    /// Writes the weights of every tile to their places in `out`.
    fn place_tiles(&self, out: &mut [f32]) {
        let across = self.cols / SIDE;
        let bytes = self.code.tile_bytes();
        for (down, rows) in out.chunks_exact_mut(SIDE * self.cols).enumerate() {
            for right in 0..across {
                let at = self.code.tile_at([down, right], across) * bytes;
                let weights = self.code.weights(&self.tiles[at..][..bytes]);
                for (row, weights) in rows.chunks_exact_mut(self.cols).zip(weights) {
                    row[SIDE * right..][..SIDE].copy_from_slice(&weights);
                }
            }
        }
    }
}

/// Rotates and scales a value of each row of a run, which lie `stride` apart.
fn turn(run: &mut [f32], stride: usize, scales: &[[u8; 2]; TURNED]) {
    let mut values: [f32; TURNED] = std::array::from_fn(|row| run[row * stride]);
    rotate(&mut values);
    scale(&mut values, scales);
    for (row, value) in values.into_iter().enumerate() {
        run[row * stride] = value;
    }
}

/// Multiplies each of `values`, whole runs of [`TURNED`], by its f16 in `scales`.
// TODO: scale in the vectors of the CPU's latest set.
fn scale(values: &mut [f32], scales: &[[u8; 2]]) {
    let runs = values.as_chunks_mut::<TURNED>().0.iter_mut();
    for (run, scales) in runs.zip(scales.as_chunks::<TURNED>().0) {
        let mut floats = [0.0; TURNED];
        let scales = scales.map(f16::from_le_bytes);
        scales.convert_to_f32_slice(&mut floats);
        for (value, scale) in run.iter_mut().zip(floats) {
            *value *= scale;
        }
    }
}
