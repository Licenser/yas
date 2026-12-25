//! The products in AVX2 vectors, eight windows of a tile in one.

use super::product::{ACROSS, Kernel, LARGEST, Rounding, Tokens, inverse};
use super::{CODEBOOKS, Codebook, Rate, SIDE, TURNED, UNITS};
use std::arch::is_x86_feature_detected;
use std::arch::x86_64::{
    __m256, __m256i, _mm_cvtss_f32, _mm_hadd_ps, _mm_insert_epi32, _mm_loadu_si128, _mm_slli_si128,
    _mm256_add_epi16, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_andnot_ps,
    _mm256_blend_epi16, _mm256_broadcastsi128_si256, _mm256_castps256_ps128, _mm256_cvtepi32_ps,
    _mm256_cvtps_epi32, _mm256_extractf128_ps, _mm256_loadu_ps, _mm256_loadu_si256,
    _mm256_madd_epi16, _mm256_max_ps, _mm256_mul_ps, _mm256_mullo_epi32, _mm256_or_si256,
    _mm256_packs_epi32, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_shufflehi_epi16,
    _mm256_shufflelo_epi16, _mm256_sign_epi16, _mm256_slli_epi32, _mm256_srli_epi32,
    _mm256_srlv_epi32, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_subs_epu16,
};

/// Vectors of windows in a tile, two to each row of the upper half and the row eight below it.
const VECTORS: usize = 16;

/// The window of each eight at each place of their vector: those of one row, then those of the other.
const WINDOWS_OF: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// Where the windows of a tile lie: a vector's are picked from 16 bytes of the tile and shifted down.
struct Windows {
    /// The byte that a vector's 16 start at; the first vector's are the tile's last four and its first twelve.
    starts: [usize; VECTORS],
    picks: [[u8; 32]; VECTORS],
    shifts: [[u32; 8]; VECTORS],
}

impl Windows {
    /// The windows of tiles of `words` 16-bit words.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "places in 16 bytes and in 8 bits"
    )]
    const fn of(words: usize) -> Self {
        let mut windows = Self {
            starts: [0; VECTORS],
            picks: [[0x80; 32]; VECTORS],
            shifts: [[0; 8]; VECTORS],
        };
        let mut v = 0;
        while v < VECTORS {
            // Bits count from the first of the vector's bytes for the first vector, from the tile's for others.
            let before = if v == 0 { 32 } else { 0 };
            let first = (before + (8 * v + 1) * words / 8 - 1) / 8 - 2;
            let last = 2 * words - 16;
            let start = if first / 4 * 4 < last {
                first / 4 * 4
            } else {
                last
            };
            windows.starts[v] = start;
            let mut place = 0;
            while place < 8 {
                let bit = before + (8 * v + WINDOWS_OF[place] + 1) * words / 8 - 1;
                let mut byte = 0;
                while byte < 3 {
                    // The highest byte of a 32-bit word comes first.
                    windows.picks[v][4 * place + byte] = (((bit / 8 - byte) ^ 3) - start) as u8;
                    byte += 1;
                }
                windows.shifts[v][place] = (7 - bit % 8) as u32;
                place += 1;
            }
            v += 1;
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

/// The kernel, if this CPU has its instructions.
pub(super) fn kernel() -> Option<Kernel> {
    is_x86_feature_detected!("avx2").then_some(|rate, tiles, tokens, out| {
        // SAFETY: the CPU has AVX2.
        unsafe { products(rate, tiles, tokens, out) }
    })
}

/// The rounding, if this CPU has its instructions.
pub(super) fn rounding() -> Option<Rounding> {
    is_x86_feature_detected!("avx2").then_some(|run, values| {
        // SAFETY: the CPU has AVX2.
        unsafe { rounded(run, values) }
    })
}

/// Rounds a `run` of a token into `values` and gives its scale.
#[target_feature(enable = "avx2")]
fn rounded(run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    // SAFETY: the values are as many as the vector holds.
    let load = |x: &[f32; 8]| unsafe { _mm256_loadu_ps(x.as_ptr()) };
    let sign = _mm256_set1_ps(-0.0);
    let vectors = run.as_chunks().0;
    let most = vectors.iter().fold(_mm256_setzero_ps(), |most, x| {
        _mm256_max_ps(_mm256_andnot_ps(sign, load(x)), most)
    });
    let mut lanes = [0.0; 8];
    // SAFETY: the lanes are as many as the vector holds.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), most) };
    let largest = lanes.into_iter().fold(0.0, f32::max);
    let inverse = _mm256_set1_ps(inverse(largest));
    let round = |x| _mm256_cvtps_epi32(_mm256_mul_ps(load(x), inverse));
    let inputs = vectors.as_chunks::<2>().0.iter();
    for ([low, high], values) in inputs.zip(values.as_chunks_mut::<SIDE>().0) {
        // Packing takes four inputs of each half in turn, which leaves the middle pairs of a lane to swap.
        let packed = _mm256_packs_epi32(round(low), round(high));
        let placed = _mm256_shuffle_epi32::<0b11_01_10_00>(packed);
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), placed) };
    }
    largest / LARGEST
}

/// Fills `out` with the products of two rows of tiles with `tokens`.
#[target_feature(enable = "avx2")]
fn products(rate: Rate, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
    let decoder = Decoder::of(rate);
    let count = tokens.count();
    let mut sums = vec![[_mm256_setzero_ps(); SIDE]; count];
    let mut totals = vec![[[_mm256_setzero_si256(); SIDE / 2]; 2]; count];
    // The steps of a tile go through memory: each then has the tile's other vectors to work on while it waits.
    let mut products = [_mm256_setzero_si256(); VECTORS];
    let mut weights = [_mm256_setzero_si256(); VECTORS];
    let runs = tiles.chunks_exact(2 * ACROSS * rate.tile_bytes());
    for (run, tiles) in runs.enumerate() {
        totals.fill([[_mm256_setzero_si256(); SIDE / 2]; 2]);
        for (number, tile) in tiles.chunks_exact(rate.tile_bytes()).enumerate() {
            let (across, lower) = (number / 2, number % 2);
            decoder.multiply(tile, &mut products);
            if let [totals] = &mut totals[..] {
                for (inputs, _) in tokens.runs(run) {
                    decoder.add_one(&products, &inputs[across], &mut totals[lower]);
                }
                continue;
            }
            decoder.weights(&products, &mut weights);
            for ((inputs, _), totals) in tokens.runs(run).zip(&mut totals) {
                add(&weights, &inputs[across], &mut totals[lower]);
            }
        }
        for (((_, scale), totals), sums) in tokens.runs(run).zip(&totals).zip(&mut sums) {
            let scale = _mm256_set1_ps(scale / UNITS);
            for (sum, &total) in sums.iter_mut().zip(totals.as_flattened()) {
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(_mm256_cvtepi32_ps(total), scale));
            }
        }
    }
    for (token, sums) in sums.iter().enumerate() {
        for (i, &sum) in sums.iter().enumerate() {
            let row = i / 8 * SIDE + i % 8;
            let [upper, lower] = rows(sum);
            out[row * count + token] = upper;
            out[(row + 8) * count + token] = lower;
        }
    }
}

/// The sum of each half of `sums`, its first two lanes and its last two first.
#[inline]
#[target_feature(enable = "avx2")]
fn rows(sums: __m256) -> [f32; 2] {
    [
        _mm256_castps256_ps128(sums),
        _mm256_extractf128_ps::<1>(sums),
    ]
    .map(|half| {
        let pairs = _mm_hadd_ps(half, half);
        _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
    })
}

/// What turns the windows of tiles at a rate into weights.
struct Decoder {
    windows: &'static Windows,
    factor: __m256i,
    /// The bits of each weight's halves but their signs.
    masks: [__m256i; 2],
}

impl Decoder {
    #[target_feature(enable = "avx2")]
    fn of(rate: Rate) -> Self {
        let Codebook {
            factor,
            turn,
            masks: [first, second],
        } = *rate.codebook();
        // The halves of a weight are summed, so half a turn is a swap of its mask's halves.
        let masks = [first, second.rotate_right(turn - 3)];
        Self {
            windows: &WINDOWS[rate.index()],
            factor: _mm256_set1_epi32(factor.cast_signed()),
            masks: masks.map(|mask| _mm256_set1_epi32((mask & 0x7FFF_7FFF).cast_signed())),
        }
    }

    /// Fills `products` with those of the windows of `tile` with the codebook's factor.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn multiply(&self, tile: &[u8], products: &mut [__m256i; VECTORS]) {
        let Windows {
            starts,
            picks,
            shifts,
        } = self.windows;
        let parts = starts.iter().zip(picks).zip(shifts).enumerate();
        for (product, (v, ((&start, picks), shifts))) in products.iter_mut().zip(parts) {
            // SAFETY: a tile holds 16 bytes from each start on, and each table 32.
            let (mut from, picks, shifts) = unsafe {
                (
                    _mm_loadu_si128(tile.as_ptr().add(start).cast()),
                    _mm256_loadu_si256(picks.as_ptr().cast()),
                    _mm256_loadu_si256(shifts.as_ptr().cast()),
                )
            };
            if v == 0 {
                let last = *tile.last_chunk().expect("a tile of more than four bytes");
                from = _mm_insert_epi32::<0>(_mm_slli_si128::<4>(from), i32::from_le_bytes(last));
            }
            let from = _mm256_broadcastsi128_si256(from);
            // Counts are below 32, which the compiler cannot see in the table.
            let shifts = _mm256_and_si256(shifts, _mm256_set1_epi32(31));
            let shifted = _mm256_srlv_epi32(_mm256_shuffle_epi8(from, picks), shifts);
            let windows = _mm256_and_si256(shifted, _mm256_set1_epi32(0xFFFF));
            *product = _mm256_mullo_epi32(windows, self.factor);
        }
    }

    /// The halves of the first and of the second weight of each of `products`, in units.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn halves(&self, product: __m256i) -> [__m256i; 2] {
        let high = _mm256_srli_epi32::<29>(product);
        let turned = _mm256_or_si256(_mm256_slli_epi32::<3>(product), high);
        [units(product, self.masks[0]), units(turned, self.masks[1])]
    }

    /// Adds the products of a tile with one token's `inputs` to `totals`, each half of a weight for itself.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn add_one(
        &self,
        products: &[__m256i; VECTORS],
        inputs: &[i16; SIDE],
        totals: &mut [__m256i; SIDE / 2],
    ) {
        // Each pair of inputs as the first twice and as the second twice.
        let twice = pairs(inputs).map(|x| {
            [
                _mm256_shufflehi_epi16::<0xA0>(_mm256_shufflelo_epi16::<0xA0>(x)),
                _mm256_shufflehi_epi16::<0xF5>(_mm256_shufflelo_epi16::<0xF5>(x)),
            ]
        });
        for (total, products) in totals.iter_mut().zip(products.as_chunks::<2>().0) {
            for (&product, [x, y]) in products.iter().zip(twice) {
                let [first, second] = self.halves(product);
                let first = _mm256_madd_epi16(first, x);
                let both = _mm256_add_epi32(first, _mm256_madd_epi16(second, y));
                *total = _mm256_add_epi32(*total, both);
            }
        }
    }

    /// Fills `weights` with those of `products` in units, a window's two together.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn weights(&self, products: &[__m256i; VECTORS], weights: &mut [__m256i; VECTORS]) {
        let ones = _mm256_set1_epi16(1);
        for (weights, &product) in weights.iter_mut().zip(products) {
            let [first, second] = self.halves(product);
            let second = _mm256_slli_epi32::<16>(_mm256_madd_epi16(second, ones));
            *weights = _mm256_blend_epi16::<0xAA>(_mm256_madd_epi16(first, ones), second);
        }
    }
}

/// A token's `inputs` for a tile: the pairs of each row's first vector, then those of its second.
#[inline]
#[target_feature(enable = "avx2")]
fn pairs(inputs: &[i16; SIDE]) -> [__m256i; 2] {
    let (halves, _) = inputs.as_chunks::<8>();
    // SAFETY: each half holds the 16 bytes read.
    let pairs = |half: &[i16; 8]| unsafe { _mm_loadu_si128(half.as_ptr().cast()) };
    [0, 1].map(|half| _mm256_broadcastsi128_si256(pairs(&halves[half])))
}

/// Adds the products of a tile's `weights` with a token's `inputs` to `totals`.
#[inline]
#[target_feature(enable = "avx2")]
fn add(weights: &[__m256i; VECTORS], inputs: &[i16; SIDE], totals: &mut [__m256i; SIDE / 2]) {
    let [x, y] = pairs(inputs);
    for (total, &[first, second]) in totals.iter_mut().zip(weights.as_chunks::<2>().0) {
        let first = _mm256_madd_epi16(first, x);
        let both = _mm256_add_epi32(first, _mm256_madd_epi16(second, y));
        *total = _mm256_add_epi32(*total, both);
    }
}

/// The f16 in `bits`, whose bits but the sign are under `mask`, in units of the least f16.
#[inline]
#[target_feature(enable = "avx2")]
fn units(bits: __m256i, mask: __m256i) -> __m256i {
    // Exponents are at most 3: magnitudes count units up to 2048, then twos, and fours from 3072 on.
    let magnitude = _mm256_and_si256(bits, mask);
    let twos = _mm256_subs_epu16(magnitude, _mm256_set1_epi16(2048));
    let fours = _mm256_subs_epu16(magnitude, _mm256_set1_epi16(3072));
    let more = _mm256_add_epi16(twos, _mm256_add_epi16(fours, fours));
    _mm256_sign_epi16(_mm256_add_epi16(magnitude, more), bits)
}
