//! The products with 32 windows of a tile in a 512-bit vector, each step done for a run of tiles.

use super::avx2::rows;
use super::product::{ACROSS, Kernel, LARGEST, PLACES, Tokens, Windows as Taken, inverse};
use super::{CODEBOOKS, Codebook, Rate, SIDE, TURNED, UNITS};
use std::arch::x86_64::{
    __m512, __m512i, _mm_loadu_si128, _mm256_storeu_si256, _mm512_add_epi16, _mm512_and_ps,
    _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_castps512_ps256, _mm512_castsi512_ps,
    _mm512_cvtps_epi32, _mm512_cvtsepi32_epi16, _mm512_extractf32x8_ps, _mm512_loadu_ps,
    _mm512_loadu_si512, _mm512_mask_set1_epi32, _mm512_mask_sub_epi16, _mm512_maskz_loadu_epi16,
    _mm512_max_ps, _mm512_movepi16_mask, _mm512_mul_ps, _mm512_mulhi_epu16, _mm512_mullo_epi16,
    _mm512_or_si512, _mm512_permutexvar_epi16, _mm512_permutexvar_epi32, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_slli_epi16,
    _mm512_sllv_epi16, _mm512_srli_epi16, _mm512_srlv_epi16, _mm512_storeu_ps, _mm512_sub_epi16,
    _mm512_subs_epu16,
};

/// Windows in a vector: those of two rows of the upper half of a tile, each with those of the row eight below it.
const LANES: usize = 32;

/// Vectors of windows in a tile.
const VECTORS: usize = 128 / LANES;

/// The window of its row and the row eight below at each even place of 16, the row's before the lower row's. The odd
/// places hold the windows eight further on.
const WINDOWS_OF: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// Words in a vector.
const WORDS: usize = 32;

/// A vector for each two rows of a row of tiles and of the row below, by the tiles across a run.
type Vectors<T> = [[T; 2 * VECTORS]; ACROSS];

/// Where the windows of a tile lie: a vector's come from the 64 bytes at `start`.
/// Its vectors come first and from a cache line on, so that none crosses one.
#[repr(C, align(64))]
struct Windows {
    /// The words that hold a window's first bits and its last, and how many bits of the first come before it.
    firsts: [[u16; LANES]; VECTORS],
    lasts: [[u16; LANES]; VECTORS],
    before: [[u16; LANES]; VECTORS],
    starts: [usize; VECTORS],
}

impl Windows {
    /// The windows of tiles of `words` 16-bit words.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "places in 32 words of 16 bits"
    )]
    const fn of(words: usize) -> Self {
        let mut windows = Self {
            starts: [0; VECTORS],
            firsts: [[0; LANES]; VECTORS],
            lasts: [[0; LANES]; VECTORS],
            before: [[0; LANES]; VECTORS],
        };
        let mut place = 0;
        while place < LANES * VECTORS {
            let (vector, lane) = (place / LANES, place % LANES);
            // The first window's first bits are the tile's last: the first vector has the tile's last four bytes at its
            // end, and counts bits from there.
            let round = if vector == 0 { 8 * 64 } else { 0 };
            let first = (LANES * vector + 1) * words / 8 + round - 16;
            let window = WINDOWS_OF[lane % 16 / 2] + 8 * (lane % 2) + 16 * (lane / 16);
            let bit = (LANES * vector + window + 1) * words / 8 + round - 16;
            let start = if vector == 0 {
                0
            } else if first / 32 * 4 + 64 < 2 * words {
                first / 32 * 4
            } else {
                (2 * words).saturating_sub(64)
            };
            windows.starts[vector] = start;
            // The upper half of a 32-bit word comes first.
            let word = (bit / 16) ^ 1;
            let next = (bit / 16 + 1) ^ 1;
            windows.firsts[vector][lane] = ((word - start / 2) % WORDS) as u16;
            windows.lasts[vector][lane] = ((next - start / 2) % WORDS) as u16;
            windows.before[vector][lane] = (bit % 16) as u16;
            place += 1;
        }
        windows
    }
}

/// The windows of each rate, from the fewest words on.
static WINDOWS: [Windows; CODEBOOKS.len()] = {
    let mut windows = [const { Windows::of(Rate::FEWEST as usize) }; CODEBOOKS.len()];
    let mut rate = 1;
    while rate < CODEBOOKS.len() {
        windows[rate] = Windows::of(Rate::FEWEST as usize + 2 * rate);
        rate += 1;
    }
    windows
};

/// The kernels for a CPU with AVX-512, and for one with VNNI too.
pub(super) const PLAIN: [(Taken, Kernel); 1] = [(Taken::ThirtyTwo, |rate, tiles, tokens, out| {
    // SAFETY: the CPU has AVX-512.
    unsafe { plain::products(rate, tiles, tokens, out) }
})];
pub(super) const VNNI: [(Taken, Kernel); 1] =
    [(Taken::ThirtyTwoVnni, |rate, tiles, tokens, out| {
        // SAFETY: the CPU has AVX-512 and its VNNI.
        unsafe { vnni::products(rate, tiles, tokens, out) }
    })];

/// The products compiled with `$features`, whose `add` adds products of words to a total.
macro_rules! products {
    ($features:literal) => {
        use super::{ACROSS, Decoder, Rate, SIDE, Tokens, UNITS, VECTORS, Vectors, halves, place};
        use std::arch::x86_64::{
            __m512i, _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_mul_ps, _mm512_set1_ps,
            _mm512_setzero_ps, _mm512_setzero_si512,
        };

        /// Fills `out` with the products of two rows of tiles with `tokens`.
        #[target_feature(enable = $features)]
        pub(super) fn products(rate: Rate, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
            let decoder = Decoder::of(rate);
            let count = tokens.count();
            let zero = _mm512_setzero_si512();
            let mut sums = vec![[_mm512_setzero_ps(); 2 * VECTORS]; count];
            let mut totals = vec![[zero; 2 * VECTORS]; count];
            // Each step is done for a whole run before the next, as a tile's next step would wait for the last.
            let mut windows = [[zero; 2 * VECTORS]; ACROSS];
            let mut weights = [[[zero; 2]; 2 * VECTORS]; ACROSS];
            let runs = tiles.chunks_exact(2 * ACROSS * rate.tile_bytes());
            for (run, tiles) in runs.enumerate() {
                totals.fill([zero; 2 * VECTORS]);
                decoder.extract(tiles, &mut windows);
                if let [totals] = &mut totals[..] {
                    for (inputs, _) in tokens.runs(run) {
                        multiply_windows(&decoder, &windows, inputs, totals);
                    }
                } else {
                    decoder.decode(&windows, &mut weights);
                    for ((inputs, _), totals) in tokens.runs(run).zip(&mut totals) {
                        multiply(&weights, inputs, totals);
                    }
                }
                for (((_, scale), totals), sums) in tokens.runs(run).zip(&totals).zip(&mut sums) {
                    let scale = _mm512_set1_ps(scale / UNITS);
                    for (sum, &total) in sums.iter_mut().zip(totals) {
                        *sum = _mm512_add_ps(*sum, _mm512_mul_ps(_mm512_cvtepi32_ps(total), scale));
                    }
                }
            }
            for (token, sums) in sums.iter().enumerate() {
                place(sums, token, count, out);
            }
        }

        /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn multiply_windows(
            decoder: &Decoder,
            windows: &Vectors<__m512i>,
            inputs: &[[i16; SIDE]; ACROSS],
            totals: &mut [__m512i; 2 * VECTORS],
        ) {
            let mut sums = *totals;
            for (windows, inputs) in windows.iter().zip(inputs) {
                let inputs = halves(inputs);
                for (sum, &windows) in sums.iter_mut().zip(windows) {
                    *sum = add(*sum, decoder.weights(decoder.products(windows)), inputs);
                }
            }
            *totals = sums;
        }

        /// Adds the products of `weights` with a token's `inputs` to `totals`, which stay in registers over the run.
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn multiply(
            weights: &Vectors<[__m512i; 2]>,
            inputs: &[[i16; SIDE]; ACROSS],
            totals: &mut [__m512i; 2 * VECTORS],
        ) {
            let mut sums = *totals;
            for (weights, inputs) in weights.iter().zip(inputs) {
                let inputs = halves(inputs);
                for (sum, &weights) in sums.iter_mut().zip(weights) {
                    *sum = add(*sum, weights, inputs);
                }
            }
            *totals = sums;
        }
    };
}

/// The products with sums of words in two steps.
mod plain {
    use std::arch::x86_64::{_mm512_add_epi32, _mm512_madd_epi16};

    products!("avx512f,avx512bw,avx512dq,avx512vl");

    /// `total` and the products of the first and the second weights of 32 windows with a token's inputs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn add(total: __m512i, [first, second]: [__m512i; 2], [x, y]: [__m512i; 2]) -> __m512i {
        let both = _mm512_add_epi32(_mm512_madd_epi16(first, x), _mm512_madd_epi16(second, y));
        _mm512_add_epi32(total, both)
    }
}

/// The products with sums of words in one step.
mod vnni {
    use std::arch::x86_64::_mm512_dpwssd_epi32;

    products!("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni");

    /// `total` and the products of the first and the second weights of 32 windows with a token's inputs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni")]
    fn add(total: __m512i, [first, second]: [__m512i; 2], [x, y]: [__m512i; 2]) -> __m512i {
        _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(total, first, x), second, y)
    }
}

/// Writes the products of a `token` of `count`, which are the sums of the lanes in `sums`, to their rows of `out`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn place(sums: &[__m512; 2 * VECTORS], token: usize, count: usize, out: &mut [f32]) {
    for (i, &sum) in sums.iter().enumerate() {
        let row = i / VECTORS * SIDE + i % VECTORS * 2;
        let pairs = [
            _mm512_castps512_ps256(sum),
            _mm512_extractf32x8_ps::<1>(sum),
        ];
        for (row, pair) in (row..).zip(pairs) {
            let [upper, lower] = rows(pair);
            out[row * count + token] = upper;
            out[(row + SIDE / 2) * count + token] = lower;
        }
    }
}

/// What turns the windows of tiles at a rate into weights.
struct Decoder {
    rate: Rate,
    windows: &'static Windows,
    /// The factor's lower 16 bits and its upper.
    factor: [__m512i; 2],
    /// The bits of the lower and the upper half of each weight, but their signs.
    masks: [[__m512i; 2]; 2],
}

impl Decoder {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn of(rate: Rate) -> Self {
        let Codebook {
            factor,
            turn,
            masks: [first, second],
        } = *rate.codebook();
        let halves = |bits: u32| {
            let [a, b, c, d] = bits.to_le_bytes();
            [[a, b], [c, d]].map(|half| _mm512_set1_epi16(i16::from_le_bytes(half)))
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
    #[target_feature(enable = "avx512f,avx512bw")]
    fn extract(&self, tiles: &[u8], windows: &mut Vectors<__m512i>) {
        let Windows {
            starts,
            firsts,
            lasts,
            before,
        } = self.windows;
        let load = |words: &[u16; LANES]| {
            // SAFETY: the words are the 64 bytes read.
            unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
        };
        // The words of a tile of fewer than 64 bytes.
        let held = u32::MAX >> (WORDS - (self.rate.tile_bytes() / 2).min(WORDS));
        let tiles = tiles.chunks_exact(self.rate.tile_bytes());
        for (tile, windows) in tiles.zip(windows.as_flattened_mut().as_chunks_mut::<VECTORS>().0) {
            for (vector, windows) in windows.iter_mut().enumerate() {
                // SAFETY: a tile holds 64 bytes from each start on, or all that are `held` from its own.
                let mut from = unsafe {
                    _mm512_maskz_loadu_epi16(held, tile.as_ptr().add(starts[vector]).cast())
                };
                if vector == 0 {
                    let last = *tile.last_chunk().expect("a tile of more than four bytes");
                    from = _mm512_mask_set1_epi32(from, 1 << 15, i32::from_le_bytes(last));
                }
                let before = load(&before[vector]);
                let after = _mm512_sub_epi16(_mm512_set1_epi16(16), before);
                let first = _mm512_permutexvar_epi16(load(&firsts[vector]), from);
                let last = _mm512_permutexvar_epi16(load(&lasts[vector]), from);
                *windows = _mm512_or_si512(
                    _mm512_sllv_epi16(first, before),
                    _mm512_srlv_epi16(last, after),
                );
            }
        }
    }

    /// Fills `weights` with the first of each of `windows` and the second, in units.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn decode(&self, windows: &Vectors<__m512i>, weights: &mut Vectors<[__m512i; 2]>) {
        let weights = weights.as_flattened_mut().iter_mut();
        for (weights, &windows) in weights.zip(windows.as_flattened()) {
            *weights = self.weights(self.products(windows));
        }
    }

    /// The lower and the upper 16 bits of the products of `windows` with the codebook's factor.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn products(&self, windows: __m512i) -> [__m512i; 2] {
        let [low, high] = self.factor;
        let carried = _mm512_mulhi_epu16(windows, low);
        [
            _mm512_mullo_epi16(windows, low),
            _mm512_add_epi16(carried, _mm512_mullo_epi16(windows, high)),
        ]
    }

    /// The first weight and the second of the windows with the products `lower` and `upper`, in units.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn weights(&self, [lower, upper]: [__m512i; 2]) -> [__m512i; 2] {
        let turned = |x, y| _mm512_or_si512(_mm512_slli_epi16::<3>(x), _mm512_srli_epi16::<13>(y));
        let sum = |[a, b]: [__m512i; 2], [of_a, of_b]: [__m512i; 2]| {
            _mm512_add_epi16(units(a, of_a), units(b, of_b))
        };
        let [first, second] = self.masks;
        [
            sum([lower, upper], first),
            sum([turned(lower, upper), turned(upper, lower)], second),
        ]
    }
}

/// The first half of a token's `inputs` for a tile, and the second, each four times.
#[inline]
#[target_feature(enable = "avx512f")]
fn halves(inputs: &[i16; SIDE]) -> [__m512i; 2] {
    let (halves, _) = inputs.as_chunks::<8>();
    // SAFETY: each half holds the 16 bytes read.
    let half = |half: &[i16; 8]| unsafe { _mm_loadu_si128(half.as_ptr().cast()) };
    [0, 1].map(|at| _mm512_broadcast_i32x4(half(&halves[at])))
}

/// The f16 in `bits`, whose bits but the sign are under `mask`, in units of the least f16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn units(bits: __m512i, mask: __m512i) -> __m512i {
    // Exponents are at most 3: magnitudes count units up to 2048, then twos, and fours once those reach 4096.
    let magnitude = _mm512_and_si512(bits, mask);
    let above = |x, bound| _mm512_subs_epu16(x, _mm512_set1_epi16(bound));
    let twos = _mm512_add_epi16(magnitude, above(magnitude, 2048));
    let fours = _mm512_add_epi16(twos, above(twos, 4096));
    let negative = _mm512_movepi16_mask(bits);
    _mm512_mask_sub_epi16(fours, negative, _mm512_setzero_si512(), fours)
}

/// Rounds a `run` of a token into `values` and gives its scale.
#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn rounded(run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    // SAFETY: the values are as many as the vector holds.
    let load = |x: &[f32; SIDE]| unsafe { _mm512_loadu_ps(x.as_ptr()) };
    let sizes = _mm512_castsi512_ps(_mm512_set1_epi32(i32::MAX));
    let vectors = run.as_chunks::<SIDE>().0;
    let most = vectors.iter().fold(_mm512_setzero_ps(), |most, x| {
        _mm512_max_ps(_mm512_and_ps(sizes, load(x)), most)
    });
    let mut lanes = [0.0; SIDE];
    // SAFETY: the lanes are as many as the vector holds.
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), most) };
    let largest = lanes.into_iter().fold(0.0, f32::max);
    let inverse = _mm512_set1_ps(inverse(largest));
    // SAFETY: the places are as many as the vector holds.
    let order = unsafe { _mm512_loadu_si512(LANE_PLACES.as_ptr().cast()) };
    for (inputs, values) in vectors.iter().zip(values.as_chunks_mut::<SIDE>().0) {
        let rounded = _mm512_cvtps_epi32(_mm512_mul_ps(load(inputs), inverse));
        let placed = _mm512_cvtsepi32_epi16(_mm512_permutexvar_epi32(order, rounded));
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), placed) };
    }
    largest / LARGEST
}

/// [`PLACES`] for a vector's lanes.
static LANE_PLACES: [u32; SIDE] = {
    let mut places = [0; SIDE];
    let mut at = 0;
    while at < SIDE {
        #[expect(clippy::cast_possible_truncation, reason = "under 16")]
        let place = PLACES[at] as u32;
        places[at] = place;
        at += 1;
    }
    places
};
