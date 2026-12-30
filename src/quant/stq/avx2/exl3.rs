//! The windows of tiles in EXL3 and their levels, 16 to a vector, for the products of [`super::sixteen`].

use super::super::SIDE;
use super::super::exl3::{Bits, FACTOR};
use super::super::product::{ACROSS, of_run};
use super::halves;
use super::sixteen::{GROUPS, add};
use std::arch::x86_64::{
    __m256i, _mm_insert_epi32, _mm_loadu_si128, _mm_slli_si128, _mm256_add_epi16, _mm256_and_si256,
    _mm256_blend_epi16, _mm256_loadu_si256, _mm256_mulhi_epu16, _mm256_mullo_epi16,
    _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_shuffle_epi8, _mm256_sllv_epi32,
    _mm256_srli_epi16, _mm256_srlv_epi32,
};

/// Vectors of windows in a tile, two to each group of them: a row of the upper half, and the row eight below it.
pub(in crate::quant::stq) const VECTORS: usize = 2 * GROUPS;

/// The pair of windows of its vector's eight in each 32 bits: those of the one row, then those of the other.
const PAIRS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// Where the windows of a tile lie: those of each half of a vector are picked from 16 bytes of the tile.
/// Its vectors come first and from a cache line on, so that none crosses one.
#[repr(C, align(64))]
pub(in crate::quant::stq) struct Windows {
    /// The bytes that hold each pair of windows, the first on top.
    pub(in crate::quant::stq) picks: [[u8; 32]; VECTORS],
    /// How many bits of those come before the pair.
    pub(in crate::quant::stq) before: [[u32; 8]; VECTORS],
    /// The byte that the 16 start at.
    pub(in crate::quant::stq) starts: [[usize; 2]; VECTORS],
    /// Whether those of each half of the first vector are the tile's last four and its first twelve.
    pub(in crate::quant::stq) round: [bool; 2],
}

impl Windows {
    /// The windows of tiles of `bits`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "places in 16 bytes and in 8 bits"
    )]
    const fn of(bits: Bits) -> Self {
        let mut windows = Self {
            picks: [[0x80; 32]; VECTORS],
            before: [[0; 8]; VECTORS],
            starts: [[0; 2]; VECTORS],
            round: [false; 2],
        };
        let mut half = 0;
        while half < 2 * VECTORS {
            let (v, part) = (half / 2, half % 2);
            // The first bits of its pairs, counted from the 32 before the tile.
            let mut firsts = [0; 4];
            let mut lane = 0;
            while lane < 4 {
                let pair = 8 * v + PAIRS[4 * part + lane];
                firsts[lane] = 32 + (pair + 1) * bits.count() - bits.apart() - 16;
                lane += 1;
            }
            let round = firsts[0] < 32;
            let skipped = if round { 0 } else { 4 };
            let mut start = if round { 0 } else { bits.tile_bytes() - 16 };
            let mut turn = 0;
            // The first turn finds where the bytes start, the second their places from there.
            while turn < 2 {
                let mut lane = 0;
                while lane < 4 {
                    let mut byte = 0;
                    while byte <= (firsts[lane] % 8 + 16 + bits.apart() - 1) / 8 {
                        // The highest byte of a 32-bit word comes first.
                        let at = (firsts[lane] / 8 + byte - skipped) ^ 3;
                        if turn == 0 && at < start {
                            start = at;
                        }
                        if turn == 1 {
                            assert!(at - start < 16, "a half's windows in 16 bytes");
                            let place = 4 * (4 * part + lane) + 3 - byte;
                            windows.picks[v][place] = (at - start) as u8;
                        }
                        byte += 1;
                    }
                    windows.before[v][4 * part + lane] = (firsts[lane] % 8) as u32;
                    lane += 1;
                }
                turn += 1;
            }
            windows.starts[v][part] = start;
            if v == 0 {
                windows.round[part] = round;
            }
            half += 1;
        }
        windows
    }
}

/// The windows of each count of bits.
pub(in crate::quant::stq) static WINDOWS: [Windows; Bits::ALL.len()] = {
    let mut windows = [const { Windows::of(Bits::ALL[0]) }; Bits::ALL.len()];
    let mut at = 1;
    while at < Bits::ALL.len() {
        windows[at] = Windows::of(Bits::ALL[at]);
        at += 1;
    }
    windows
};

/// What turns the windows of tiles into their levels.
pub(super) struct Decoder {
    bits: Bits,
    windows: &'static Windows,
    /// How far down the second window of a pair lies below the first.
    down: __m256i,
    /// The factor's lower 16 bits and its upper.
    factor: [__m256i; 2],
}

impl Decoder {
    #[target_feature(enable = "avx2")]
    pub(super) fn of(bits: Bits) -> Self {
        let [a, b, c, d] = FACTOR.to_le_bytes();
        let half = |half| _mm256_set1_epi16(i16::from_le_bytes(half));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "at most 15"
        )]
        let down = 16 - bits.apart() as i32;
        Self {
            bits,
            windows: &WINDOWS[bits.index()],
            down: _mm256_set1_epi32(down),
            factor: [half([a, b]), half([c, d])],
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`, a tile of the lower after that above it.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) fn extract(&self, tiles: &[u8], run: usize, windows: &mut [__m256i]) {
        let bytes = self.bits.tile_bytes();
        for (tile, windows) in of_run(tiles, run, bytes).zip(windows.as_chunks_mut::<VECTORS>().0) {
            self.extract_tile(tile, windows);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn extract_tile(&self, tile: &[u8], windows: &mut [__m256i; VECTORS]) {
        let Windows {
            picks,
            before,
            starts,
            round,
        } = self.windows;
        // SAFETY: a tile holds 16 bytes from each start on.
        let from = |start: usize| unsafe { _mm_loadu_si128(tile.as_ptr().add(start).cast()) };
        let last = *tile.last_chunk().expect("a tile of more than four bytes");
        let rounded = _mm_insert_epi32::<0>(_mm_slli_si128::<4>(from(0)), i32::from_le_bytes(last));
        let tables = starts.iter().zip(picks).zip(before).enumerate();
        for (windows, (v, ((starts, picks), before))) in windows.iter_mut().zip(tables) {
            let half = |part: usize| {
                if v == 0 && round[part] {
                    rounded
                } else {
                    from(starts[part])
                }
            };
            // SAFETY: each table holds 32 bytes.
            let (picks, before) = unsafe {
                (
                    _mm256_loadu_si256(picks.as_ptr().cast()),
                    _mm256_loadu_si256(before.as_ptr().cast()),
                )
            };
            let picked = _mm256_shuffle_epi8(_mm256_set_m128i(half(1), half(0)), picks);
            let firsts = _mm256_sllv_epi32(picked, before);
            let seconds = _mm256_srlv_epi32(firsts, self.down);
            *windows = _mm256_blend_epi16::<0xAA>(seconds, firsts);
        }
    }

    /// Fills `levels` with those of `windows`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) fn decode(&self, windows: &[__m256i], levels: &mut [[__m256i; 2]]) {
        for (levels, windows) in levels.iter_mut().zip(windows.as_chunks::<2>().0) {
            *levels = [self.levels(windows[0]), self.levels(windows[1])];
        }
    }

    /// Adds the products of the levels of `windows` with a token's `inputs` to `totals`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub(super) fn multiply(
        &self,
        windows: &[__m256i],
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m256i; 2 * GROUPS],
    ) {
        let tiles = windows.as_chunks::<2>().0.as_chunks::<{ 2 * GROUPS }>().0;
        for (windows, inputs) in tiles.iter().zip(inputs) {
            let inputs = halves(inputs);
            for (total, windows) in totals.iter_mut().zip(windows) {
                let levels = [self.levels(windows[0]), self.levels(windows[1])];
                *total = add(*total, levels, inputs);
            }
        }
    }

    /// The sums of the bytes of the products of `windows` with the factor.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn levels(&self, windows: __m256i) -> __m256i {
        let [low, high] = self.factor;
        let lower = _mm256_mullo_epi16(windows, low);
        let carried = _mm256_mulhi_epu16(windows, low);
        let upper = _mm256_add_epi16(carried, _mm256_mullo_epi16(windows, high));
        let byte = _mm256_set1_epi16(0xFF);
        let even = _mm256_add_epi16(_mm256_and_si256(lower, byte), _mm256_and_si256(upper, byte));
        let odd = _mm256_add_epi16(_mm256_srli_epi16::<8>(lower), _mm256_srli_epi16::<8>(upper));
        _mm256_add_epi16(even, odd)
    }
}
