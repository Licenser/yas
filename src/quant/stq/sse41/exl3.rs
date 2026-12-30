//! The windows of tiles in EXL3 and their levels, eight to a vector, for the products of [`super`].

use super::super::avx2::exl3::{VECTORS, WINDOWS, Windows as Places};
use super::super::avx2::sixteen::GROUPS;
use super::super::exl3::{Bits, FACTOR};
use super::super::product::{ACROSS, of_run};
use super::super::{SIDE, SUMMED};
use super::{add, halves, load};
use std::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_and_si128, _mm_blend_epi16, _mm_cvtsi32_si128, _mm_insert_epi32,
    _mm_loadu_si128, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_mullo_epi32, _mm_set1_epi16,
    _mm_shuffle_epi8, _mm_slli_si128, _mm_srl_epi32, _mm_srli_epi16,
};

/// What moves each pair of windows to the top of its 32 bits: two to the power of the bits before it.
static LIFTS: [[[u32; 8]; VECTORS]; Bits::ALL.len()] = {
    let mut lifts = [[[0; 8]; VECTORS]; Bits::ALL.len()];
    let mut place = 0;
    while place < 8 * VECTORS * Bits::ALL.len() {
        let (bits, v, pair) = (place / (8 * VECTORS), place / 8 % VECTORS, place % 8);
        lifts[bits][v][pair] = 1 << WINDOWS[bits].before[v][pair];
        place += 1;
    }
    lifts
};

/// What turns the windows of tiles into their levels.
pub(super) struct Decoder {
    bits: Bits,
    places: &'static Places,
    lifts: &'static [[u32; 8]; VECTORS],
    /// How far down the second window of a pair lies below the first.
    down: __m128i,
    /// The factor's lower 16 bits and its upper.
    factor: [__m128i; 2],
}

impl Decoder {
    #[target_feature(enable = "sse4.1")]
    pub(super) fn of(bits: Bits) -> Self {
        let [a, b, c, d] = FACTOR.to_le_bytes();
        let half = |half| _mm_set1_epi16(i16::from_le_bytes(half));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "at most 15"
        )]
        let down = 16 - bits.apart() as i32;
        Self {
            bits,
            places: &WINDOWS[bits.index()],
            lifts: &LIFTS[bits.index()],
            down: _mm_cvtsi32_si128(down),
            factor: [half([a, b]), half([c, d])],
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`, two vectors for each row of a tile.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    pub(super) fn extract(&self, tiles: &[u8], run: usize, windows: &mut [[__m128i; 2]]) {
        let bytes = self.bits.tile_bytes();
        for (tile, windows) in of_run(tiles, run, bytes).zip(windows.as_chunks_mut::<SIDE>().0) {
            self.extract_tile(tile, windows);
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn extract_tile(&self, tile: &[u8], windows: &mut [[__m128i; 2]; SIDE]) {
        let Places {
            picks,
            starts,
            round,
            ..
        } = self.places;
        // SAFETY: a tile holds 16 bytes from each start on.
        let from = |start: usize| unsafe { _mm_loadu_si128(tile.as_ptr().add(start).cast()) };
        let last = *tile.last_chunk().expect("a tile of more than four bytes");
        let rounded = _mm_insert_epi32::<0>(_mm_slli_si128::<4>(from(0)), i32::from_le_bytes(last));
        for (v, ((starts, picks), lifts)) in starts.iter().zip(picks).zip(self.lifts).enumerate() {
            // The first half of the tables' vectors are windows of a row, the last those of the row eight below.
            for half in 0..2 {
                let bytes = if v == 0 && round[half] {
                    rounded
                } else {
                    from(starts[half])
                };
                let picked = _mm_shuffle_epi8(bytes, load::<u8, 16>(&picks.as_chunks().0[half]));
                let firsts = _mm_mullo_epi32(picked, load::<u32, 4>(&lifts.as_chunks().0[half]));
                let seconds = _mm_srl_epi32(firsts, self.down);
                windows[v / 2 + GROUPS * half][v % 2] = _mm_blend_epi16::<0xAA>(seconds, firsts);
            }
        }
    }

    /// Fills `levels` with those of `windows`.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    pub(super) fn decode(&self, windows: &[[__m128i; 2]], levels: &mut [[__m128i; 2]]) {
        for (levels, &[first, second]) in levels.iter_mut().zip(windows) {
            *levels = [self.levels(first), self.levels(second)];
        }
    }

    /// Adds the products of the levels of `windows` with a token's `inputs` to `totals`.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    pub(super) fn multiply(
        &self,
        windows: &[[__m128i; 2]],
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m128i; SUMMED],
    ) {
        for (windows, inputs) in windows.as_chunks::<SUMMED>().0.iter().zip(inputs) {
            let inputs = halves(inputs);
            for (total, &[first, second]) in totals.iter_mut().zip(windows) {
                *total = add(*total, [self.levels(first), self.levels(second)], inputs);
            }
        }
    }

    /// The sums of the bytes of the products of `windows` with the factor.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn levels(&self, windows: __m128i) -> __m128i {
        let [low, high] = self.factor;
        let lower = _mm_mullo_epi16(windows, low);
        let carried = _mm_mulhi_epu16(windows, low);
        let upper = _mm_add_epi16(carried, _mm_mullo_epi16(windows, high));
        let byte = _mm_set1_epi16(0xFF);
        let even = _mm_add_epi16(_mm_and_si128(lower, byte), _mm_and_si128(upper, byte));
        let odd = _mm_add_epi16(_mm_srli_epi16::<8>(lower), _mm_srli_epi16::<8>(upper));
        _mm_add_epi16(even, odd)
    }
}
