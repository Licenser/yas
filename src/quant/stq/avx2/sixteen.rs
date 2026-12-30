//! The products with 16 windows of a tile in a vector, each step done for a run of tiles.

use super::super::product::{ACROSS, Tokens};
use super::super::{CODEBOOKS, Code, Codebook, Rate, SIDE};
use super::{exl3, halves, rows};
use std::arch::x86_64::{
    __m256i, _mm_insert_epi32, _mm_loadu_si128, _mm_slli_si128, _mm256_add_epi16, _mm256_add_epi32,
    _mm256_add_ps, _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_cvtepi32_ps,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mul_ps, _mm256_mulhi_epu16, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_sign_epi16, _mm256_slli_epi16, _mm256_srli_epi16,
    _mm256_subs_epu16,
};

/// Groups of 16 windows in a tile, each those of a row of the upper half and of the row eight below it.
pub(in crate::quant::stq) const GROUPS: usize = SIDE / 2;

/// The window of its group at each even place of a vector, the row's before the lower row's. The odd places hold the
/// windows eight further on.
const WINDOWS_OF: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// A vector for each group of a row of tiles and of the row below, by the tiles across a run.
type Vectors<T> = [[T; 2 * GROUPS]; ACROSS];

/// Room for the windows of a run, of which tiles in STQ take half.
type Room = [__m256i; 2 * 2 * GROUPS * ACROSS];

/// Where the windows of a tile lie: a group's come from 16 bytes of the tile, or from 16 for its first eight windows
/// and 16 for its others.
/// Its vectors come first and from a cache line on, so that none crosses one.
#[repr(C, align(64))]
pub(in crate::quant::stq) struct Windows {
    /// The two bytes at which each window begins, and the third above an empty byte.
    pub(in crate::quant::stq) begins: [[[u8; 32]; 2]; GROUPS],
    pub(in crate::quant::stq) ends: [[[u8; 32]; 2]; GROUPS],
    /// What moves each window to the top of its first two bytes: two to the power of the bits before it.
    pub(in crate::quant::stq) lifts: [[u16; 16]; GROUPS],
    /// The byte that they start at; the first group's are the tile's last four and its first twelve.
    pub(in crate::quant::stq) starts: [[usize; 2]; GROUPS],
    /// Whether 16 bytes hold a whole group's.
    pub(in crate::quant::stq) whole: bool,
}

impl Windows {
    /// The windows of tiles of `words` 16-bit words.
    const fn of(words: usize) -> Self {
        let whole = Self::placed(words, true);
        if whole.whole {
            whole
        } else {
            Self::placed(words, false)
        }
    }

    /// The windows with 16 bytes for a `whole` group, unmarked where those are too few, or for half of one.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "places in 16 bytes and powers of up to 7 bits"
    )]
    const fn placed(words: usize, whole: bool) -> Self {
        let mut windows = Self {
            whole,
            starts: [[0; 2]; GROUPS],
            begins: [[[0x80; 32]; 2]; GROUPS],
            ends: [[[0x80; 32]; 2]; GROUPS],
            lifts: [[0; 16]; GROUPS],
        };
        let mut place = 0;
        while place < 16 * GROUPS {
            let (group, lane) = (place / 16, place % 16);
            let window = WINDOWS_OF[lane / 2] + 8 * (lane % 2);
            let part = if whole { 0 } else { window / 8 };
            // Bits count from the first of the part's bytes for the tile's first windows, from the tile's for others.
            let before = if group == 0 && part == 0 { 32 } else { 0 };
            let bit = before + (16 * group + window + 1) * words / 8 - 16;
            let first = before + (16 * group + 8 * part + 1) * words / 8 - 16;
            let last = 2 * words - 16;
            let start = if first / 32 * 4 < last {
                first / 32 * 4
            } else {
                last
            };
            windows.starts[group][part] = start;
            // The highest byte of a 32-bit word comes first.
            let bytes = [(bit / 8) ^ 3, (bit / 8 + 1) ^ 3, (bit / 8 + 2) ^ 3];
            windows.begins[group][part][2 * lane] = (bytes[1] - start) as u8;
            windows.begins[group][part][2 * lane + 1] = (bytes[0] - start) as u8;
            if !bit.is_multiple_of(8) {
                windows.ends[group][part][2 * lane + 1] = (bytes[2] - start) as u8;
                windows.whole &= bytes[2] - start < 16;
            }
            windows.whole &= bytes[0] - start < 16 && bytes[1] - start < 16;
            windows.lifts[group][lane] = 1 << (bit % 8);
            place += 1;
        }
        windows
    }
}

/// The windows of each rate, from the fewest words on.
pub(in crate::quant::stq) static WINDOWS: [Windows; CODEBOOKS.len()] = {
    let mut windows = [const { Windows::of(Rate::FEWEST as usize) }; CODEBOOKS.len()];
    let mut rate = 1;
    while rate < CODEBOOKS.len() {
        windows[rate] = Windows::of(Rate::FEWEST as usize + 2 * rate);
        rate += 1;
    }
    windows
};

/// Fills `out` with the products of two rows of tiles with `tokens`.
#[target_feature(enable = "avx2")]
pub(super) fn products(code: Code, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
    let decoder = AnyDecoder::of(code);
    let count = tokens.count();
    let zero = _mm256_setzero_si256();
    let mut sums = vec![[_mm256_setzero_ps(); 2 * GROUPS]; count];
    let mut totals = vec![[zero; 2 * GROUPS]; count];
    // Each step is done for a whole run before the next, as a tile's next step would wait for the last.
    let mut windows: Room = [zero; _];
    let mut weights = [[[zero; 2]; 2 * GROUPS]; ACROSS];
    for run in 0..tokens.cols() / (ACROSS * SIDE) {
        totals.fill([zero; 2 * GROUPS]);
        decoder.extract(tiles, run, &mut windows);
        if let [totals] = &mut totals[..] {
            for (inputs, _) in tokens.runs(run) {
                decoder.multiply(&windows, inputs, totals);
            }
        } else {
            decoder.decode(&windows, &mut weights);
            for ((inputs, _), totals) in tokens.runs(run).zip(&mut totals) {
                multiply(&weights, inputs, totals);
            }
        }
        for (((_, scale), totals), sums) in tokens.runs(run).zip(&totals).zip(&mut sums) {
            let scale = _mm256_set1_ps(scale * code.unit());
            for (sum, &total) in sums.iter_mut().zip(totals) {
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(_mm256_cvtepi32_ps(total), scale));
            }
        }
    }
    for (token, sums) in sums.iter().enumerate() {
        for (i, &sum) in sums.iter().enumerate() {
            let row = i / GROUPS * SIDE + i % GROUPS;
            let [upper, lower] = rows(sum);
            out[row * count + token] = upper;
            out[(row + GROUPS) * count + token] = lower;
        }
    }
}

/// What turns the windows of tiles in a code into weights.
enum AnyDecoder {
    Stq(Decoder),
    Exl3(exl3::Decoder),
}

impl AnyDecoder {
    #[target_feature(enable = "avx2")]
    fn of(code: Code) -> Self {
        match code {
            Code::Stq(rate) => Self::Stq(Decoder::of(rate)),
            Code::Exl3(bits) => Self::Exl3(exl3::Decoder::of(bits)),
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`.
    #[target_feature(enable = "avx2")]
    fn extract(&self, tiles: &[u8], run: usize, windows: &mut Room) {
        match self {
            Self::Stq(decoder) => {
                let bytes = 2 * ACROSS * decoder.rate.tile_bytes();
                let (windows, _) = windows.as_chunks_mut();
                decoder.extract(&tiles[run * bytes..][..bytes], &mut windows[0]);
            }
            Self::Exl3(decoder) => decoder.extract(tiles, run, windows),
        }
    }

    /// Fills `weights` with those of `windows` in units.
    #[target_feature(enable = "avx2")]
    fn decode(&self, windows: &Room, weights: &mut Vectors<[__m256i; 2]>) {
        match self {
            Self::Stq(decoder) => decoder.decode(&windows.as_chunks().0[0], weights),
            Self::Exl3(decoder) => decoder.decode(windows, weights.as_flattened_mut()),
        }
    }

    /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
    #[target_feature(enable = "avx2")]
    fn multiply(
        &self,
        windows: &Room,
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m256i; 2 * GROUPS],
    ) {
        match self {
            Self::Stq(decoder) => decoder.multiply(&windows.as_chunks().0[0], inputs, totals),
            Self::Exl3(decoder) => decoder.multiply(windows, inputs, totals),
        }
    }
}

/// What turns the windows of tiles at a rate into weights.
struct Decoder {
    rate: Rate,
    windows: &'static Windows,
    /// The factor's lower 16 bits and its upper.
    factor: [__m256i; 2],
    /// The bits of the lower and the upper half of each weight, but their signs.
    masks: [[__m256i; 2]; 2],
}

impl Decoder {
    #[target_feature(enable = "avx2")]
    fn of(rate: Rate) -> Self {
        let Codebook {
            factor,
            turn,
            masks: [first, second],
        } = *rate.codebook();
        let halves = |bits: u32| {
            let [a, b, c, d] = bits.to_le_bytes();
            [[a, b], [c, d]].map(|half| _mm256_set1_epi16(i16::from_le_bytes(half)))
        };
        // The halves of a weight are summed, so half a turn is a swap of its mask's halves.
        let masks = [first, second.rotate_right(turn - 3)];
        Self {
            rate,
            windows: &WINDOWS[rate.index()],
            factor: halves(factor),
            masks: masks.map(|mask| halves(mask & 0x7FFF_7FFF)),
        }
    }

    /// Fills `windows` with those of `tiles`, two rows of a run.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn extract(&self, tiles: &[u8], windows: &mut [__m256i; 2 * GROUPS * ACROSS]) {
        let Windows {
            whole,
            starts,
            begins,
            ends,
            lifts,
        } = self.windows;
        let tiles = tiles.chunks_exact(self.rate.tile_bytes());
        for (tile, windows) in tiles.zip(windows.as_chunks_mut::<GROUPS>().0) {
            let pick = |group: usize, part: usize| {
                // SAFETY: a tile holds 16 bytes from each start on, and each table 32.
                let (mut from, begins, ends) = unsafe {
                    (
                        _mm_loadu_si128(tile.as_ptr().add(starts[group][part]).cast()),
                        _mm256_loadu_si256(begins[group][part].as_ptr().cast()),
                        _mm256_loadu_si256(ends[group][part].as_ptr().cast()),
                    )
                };
                if group == 0 && part == 0 {
                    let last = *tile.last_chunk().expect("a tile of more than four bytes");
                    from =
                        _mm_insert_epi32::<0>(_mm_slli_si128::<4>(from), i32::from_le_bytes(last));
                }
                let from = _mm256_broadcastsi128_si256(from);
                [begins, ends].map(|places| _mm256_shuffle_epi8(from, places))
            };
            for (group, windows) in windows.iter_mut().enumerate() {
                let [mut begin, mut end] = pick(group, 0);
                if !whole {
                    let [begins, ends] = pick(group, 1);
                    begin = _mm256_or_si256(begin, begins);
                    end = _mm256_or_si256(end, ends);
                }
                // SAFETY: the table holds 32 bytes.
                let lift = unsafe { _mm256_loadu_si256(lifts[group].as_ptr().cast()) };
                let end = _mm256_mulhi_epu16(end, lift);
                *windows = _mm256_or_si256(_mm256_mullo_epi16(begin, lift), end);
            }
        }
    }

    /// Fills `weights` with the first of each of `windows` and the second, in units.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn decode(
        &self,
        windows: &[__m256i; 2 * GROUPS * ACROSS],
        weights: &mut Vectors<[__m256i; 2]>,
    ) {
        let weights = weights.as_flattened_mut().iter_mut();
        for (weights, &windows) in weights.zip(windows) {
            *weights = self.weights(self.products(windows));
        }
    }

    /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn multiply(
        &self,
        windows: &[__m256i; 2 * GROUPS * ACROSS],
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m256i; 2 * GROUPS],
    ) {
        // A group's steps wait on each other, so the first of the next group run beside them.
        let mut next = self.products(windows[0]);
        for (across, inputs) in inputs.iter().enumerate() {
            let inputs = halves(inputs);
            for (group, total) in totals.iter_mut().enumerate() {
                let products = next;
                let after = across * 2 * GROUPS + group + 1;
                next = self.products(windows[after % windows.len()]);
                *total = add(*total, self.weights(products), inputs);
            }
        }
    }

    /// The lower and the upper 16 bits of the products of `windows` with the codebook's factor.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn products(&self, windows: __m256i) -> [__m256i; 2] {
        let [low, high] = self.factor;
        let carried = _mm256_mulhi_epu16(windows, low);
        [
            _mm256_mullo_epi16(windows, low),
            _mm256_add_epi16(carried, _mm256_mullo_epi16(windows, high)),
        ]
    }

    /// The first weight and the second of the windows with the products `lower` and `upper`, in units.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn weights(&self, [lower, upper]: [__m256i; 2]) -> [__m256i; 2] {
        let turned = |x, y| _mm256_or_si256(_mm256_slli_epi16::<3>(x), _mm256_srli_epi16::<13>(y));
        let sum = |[a, b]: [__m256i; 2], [of_a, of_b]: [__m256i; 2]| {
            _mm256_add_epi16(units(a, of_a), units(b, of_b))
        };
        let [first, second] = self.masks;
        [
            sum([lower, upper], first),
            sum([turned(lower, upper), turned(upper, lower)], second),
        ]
    }
}

/// Adds the products of `weights` with a token's `inputs` to `totals`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn multiply(
    weights: &Vectors<[__m256i; 2]>,
    inputs: &[[i16; SIDE]; ACROSS],
    totals: &mut [__m256i; 2 * GROUPS],
) {
    // As many totals as stay in registers over the run.
    const TOGETHER: usize = 4;
    for (at, totals) in totals.as_chunks_mut::<TOGETHER>().0.iter_mut().enumerate() {
        let mut sums = *totals;
        for (weights, inputs) in weights.iter().zip(inputs) {
            let inputs = halves(inputs);
            for (sum, &weights) in sums.iter_mut().zip(&weights.as_chunks::<TOGETHER>().0[at]) {
                *sum = add(*sum, weights, inputs);
            }
        }
        *totals = sums;
    }
}

/// `total` and the products of the `first` and the `second` weights of 16 pairs with the inputs `x` and `y`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn add(total: __m256i, [first, second]: [__m256i; 2], [x, y]: [__m256i; 2]) -> __m256i {
    let both = _mm256_add_epi32(_mm256_madd_epi16(first, x), _mm256_madd_epi16(second, y));
    _mm256_add_epi32(total, both)
}

/// The f16 in `bits`, whose bits but the sign are under `mask`, in units of the least f16.
#[inline]
#[target_feature(enable = "avx2")]
fn units(bits: __m256i, mask: __m256i) -> __m256i {
    // Exponents are at most 3: magnitudes count units up to 2048, then twos, and fours once those reach 4096.
    let magnitude = _mm256_and_si256(bits, mask);
    let above = |x, bound| _mm256_subs_epu16(x, _mm256_set1_epi16(bound));
    let twos = _mm256_add_epi16(magnitude, above(magnitude, 2048));
    let fours = _mm256_add_epi16(twos, above(twos, 4096));
    _mm256_sign_epi16(fours, bits)
}
