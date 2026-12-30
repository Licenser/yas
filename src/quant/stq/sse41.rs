//! The products in SSE4.1 vectors, with eight windows of a tile's row in one, each step done for a run of tiles.

mod exl3;

use super::avx2::sixteen::{GROUPS, WINDOWS, Windows as Places};
use super::product::{ACROSS, Kernel, Tokens, Windows, inverse};
use super::{Code, Codebook, Rate, SIDE, SUMMED, TURNED};
use std::arch::x86_64::{
    __m128, __m128i, _mm_add_epi16, _mm_add_epi32, _mm_add_ps, _mm_and_si128, _mm_andnot_ps,
    _mm_cvtepi32_ps, _mm_cvtps_epi32, _mm_cvtss_f32, _mm_hadd_ps, _mm_insert_epi32, _mm_loadu_ps,
    _mm_loadu_si128, _mm_madd_epi16, _mm_max_ps, _mm_mul_ps, _mm_mulhi_epu16, _mm_mullo_epi16,
    _mm_or_si128, _mm_packs_epi32, _mm_set1_epi16, _mm_set1_ps, _mm_setr_epi8, _mm_setzero_ps,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_sign_epi16, _mm_slli_epi16, _mm_slli_si128,
    _mm_srli_epi16, _mm_storeu_ps, _mm_storeu_si128, _mm_subs_epu16, _mm_unpackhi_epi32,
    _mm_unpacklo_epi32,
};

/// The kernel, for a CPU with SSE4.1.
pub(super) const KERNELS: [(Windows, Kernel); 1] =
    [(Windows::Eight, |code, tiles, tokens, out| {
        // SAFETY: the CPU has SSE4.1.
        unsafe { products(code, tiles, tokens, out) }
    })];

/// A vector for each row of two tiles, by the tiles across a run.
type Vectors<T> = [[T; SUMMED]; ACROSS];

/// Room for the windows of a run, of which tiles in STQ take half.
type Room = [__m128i; 2 * SUMMED * ACROSS];

/// Rounds a `run` of a token for a matrix in `code` into `values` and gives its scale.
#[target_feature(enable = "sse4.1")]
pub(super) fn rounded(code: Code, run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    // SAFETY: the values are as many as the vector holds.
    let load = |x: &[f32; 4]| unsafe { _mm_loadu_ps(x.as_ptr()) };
    let sign = _mm_set1_ps(-0.0);
    let vectors = run.as_chunks().0;
    let most = vectors.iter().fold(_mm_setzero_ps(), |most, x| {
        _mm_max_ps(_mm_andnot_ps(sign, load(x)), most)
    });
    let mut lanes = [0.0; 4];
    // SAFETY: the lanes are as many as the vector holds.
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), most) };
    let largest = lanes.into_iter().fold(0.0, f32::max);
    let inverse = _mm_set1_ps(inverse(code, largest));
    let round = |x| _mm_cvtps_epi32(_mm_mul_ps(load(x), inverse));
    // Of eight inputs the even ones go first, and of either four every second.
    let woven = _mm_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15);
    let swapped = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    let inputs = vectors.as_chunks::<4>().0.iter();
    for ([a, b, c, d], values) in inputs.zip(values.as_chunks_mut::<8>().0.as_chunks_mut().0) {
        let [a, b, c, d] = [a, b, c, d].map(round);
        let placed = match code {
            Code::Stq(_) => {
                let low = _mm_shuffle_epi8(_mm_packs_epi32(a, b), woven);
                let high = _mm_shuffle_epi8(_mm_packs_epi32(c, d), woven);
                [_mm_unpacklo_epi32(low, high), _mm_unpackhi_epi32(low, high)]
            }
            Code::Exl3(_) => [_mm_packs_epi32(a, c), _mm_packs_epi32(b, d)]
                .map(|pairs| _mm_shuffle_epi8(pairs, swapped)),
        };
        let [first, second] = values;
        // SAFETY: the values are as many as each vector holds.
        unsafe {
            _mm_storeu_si128(first.as_mut_ptr().cast(), placed[0]);
            _mm_storeu_si128(second.as_mut_ptr().cast(), placed[1]);
        }
    }
    largest / code.largest()
}

/// Fills `out` with the products of two rows of tiles with `tokens`.
#[target_feature(enable = "sse4.1")]
fn products(code: Code, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
    let decoder = AnyDecoder::of(code);
    let count = tokens.count();
    let zero = _mm_setzero_si128();
    let mut sums = vec![[_mm_setzero_ps(); SUMMED]; count];
    let mut totals = vec![[zero; SUMMED]; count];
    // Each step is done for a whole run before the next, as a tile's next step would wait for the last.
    let mut windows: Room = [zero; _];
    let mut weights = [[[zero; 2]; SUMMED]; ACROSS];
    for run in 0..tokens.cols() / (ACROSS * SIDE) {
        totals.fill([zero; SUMMED]);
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
            let scale = _mm_set1_ps(scale * code.unit());
            for (sum, &total) in sums.iter_mut().zip(totals) {
                *sum = _mm_add_ps(*sum, _mm_mul_ps(_mm_cvtepi32_ps(total), scale));
            }
        }
    }
    for (token, sums) in sums.iter().enumerate() {
        for (row, &sum) in sums.iter().enumerate() {
            out[row * count + token] = row_sum(sum);
        }
    }
}

/// What turns the windows of tiles in a code into weights.
enum AnyDecoder {
    Stq(Decoder),
    Exl3(exl3::Decoder),
}

impl AnyDecoder {
    #[target_feature(enable = "sse4.1")]
    fn of(code: Code) -> Self {
        match code {
            Code::Stq(rate) => Self::Stq(Decoder::of(rate)),
            Code::Exl3(bits) => Self::Exl3(exl3::Decoder::of(bits)),
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`.
    #[target_feature(enable = "sse4.1")]
    fn extract(&self, tiles: &[u8], run: usize, windows: &mut Room) {
        match self {
            Self::Stq(decoder) => {
                let bytes = 2 * ACROSS * decoder.rate.tile_bytes();
                let (windows, _) = windows.as_chunks_mut().0.as_chunks_mut();
                decoder.extract(&tiles[run * bytes..][..bytes], &mut windows[0]);
            }
            Self::Exl3(decoder) => decoder.extract(tiles, run, windows.as_chunks_mut().0),
        }
    }

    /// Fills `weights` with those of `windows` in units.
    #[target_feature(enable = "sse4.1")]
    fn decode(&self, windows: &Room, weights: &mut Vectors<[__m128i; 2]>) {
        match self {
            Self::Stq(decoder) => decoder.decode(in_stq(windows), weights),
            Self::Exl3(decoder) => {
                decoder.decode(windows.as_chunks().0, weights.as_flattened_mut());
            }
        }
    }

    /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
    #[target_feature(enable = "sse4.1")]
    fn multiply(
        &self,
        windows: &Room,
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m128i; SUMMED],
    ) {
        match self {
            Self::Stq(decoder) => decoder.multiply(in_stq(windows), inputs, totals),
            Self::Exl3(decoder) => decoder.multiply(windows.as_chunks().0, inputs, totals),
        }
    }
}

/// The windows of tiles in STQ, which take the first half of the room.
fn in_stq(windows: &Room) -> &Vectors<__m128i> {
    &windows.as_chunks().0.as_chunks().0[0]
}

/// What turns the windows of tiles at a rate into weights.
struct Decoder {
    rate: Rate,
    places: &'static Places,
    /// The factor's lower 16 bits and its upper.
    factor: [__m128i; 2],
    /// The bits of the lower and the upper half of each weight, but their signs.
    masks: [[__m128i; 2]; 2],
}

impl Decoder {
    #[target_feature(enable = "sse4.1")]
    fn of(rate: Rate) -> Self {
        let Codebook {
            factor,
            turn,
            masks: [first, second],
        } = *rate.codebook();
        let halves = |bits: u32| {
            let [a, b, c, d] = bits.to_le_bytes();
            [[a, b], [c, d]].map(|half| _mm_set1_epi16(i16::from_le_bytes(half)))
        };
        // The halves of a weight are summed, so half a turn is a swap of its mask's halves.
        let masks = [first, second.rotate_right(turn - 3)];
        Self {
            rate,
            places: &WINDOWS[rate.index()],
            factor: halves(factor),
            masks: masks.map(|mask| halves(mask & 0x7FFF_7FFF)),
        }
    }

    /// Fills `windows` with those of `tiles`, two rows of a run.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    fn extract(&self, tiles: &[u8], windows: &mut Vectors<__m128i>) {
        let Places {
            whole,
            starts,
            begins,
            ends,
            lifts,
        } = self.places;
        let tiles = tiles.chunks_exact(self.rate.tile_bytes());
        for (tile, windows) in tiles.zip(windows.as_flattened_mut().as_chunks_mut::<SIDE>().0) {
            let from = |group: usize, part: usize| {
                // SAFETY: a tile holds 16 bytes from each start on.
                let from =
                    unsafe { _mm_loadu_si128(tile.as_ptr().add(starts[group][part]).cast()) };
                if group == 0 && part == 0 {
                    let last = *tile.last_chunk().expect("a tile of more than four bytes");
                    _mm_insert_epi32::<0>(_mm_slli_si128::<4>(from), i32::from_le_bytes(last))
                } else {
                    from
                }
            };
            for group in 0..GROUPS {
                let first = from(group, 0);
                let second = if *whole { first } else { from(group, 1) };
                // A group's first half are the windows of a row, its last those of the row eight below.
                for half in 0..2 {
                    let pick = |places: &[[u8; 32]; 2]| {
                        let [places, others] = places.each_ref().map(|at| &at.as_chunks().0[half]);
                        let picked = _mm_shuffle_epi8(first, load::<u8, 16>(places));
                        if *whole {
                            picked
                        } else {
                            _mm_or_si128(picked, _mm_shuffle_epi8(second, load::<u8, 16>(others)))
                        }
                    };
                    let lift = load::<u16, 8>(&lifts[group].as_chunks().0[half]);
                    let end = _mm_mulhi_epu16(pick(&ends[group]), lift);
                    let begin = _mm_mullo_epi16(pick(&begins[group]), lift);
                    windows[group + GROUPS * half] = _mm_or_si128(begin, end);
                }
            }
        }
    }

    /// Fills `weights` with the first of each of `windows` and the second, in units.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    fn decode(&self, windows: &Vectors<__m128i>, weights: &mut Vectors<[__m128i; 2]>) {
        let weights = weights.as_flattened_mut().iter_mut();
        for (weights, &windows) in weights.zip(windows.as_flattened()) {
            *weights = self.weights(windows);
        }
    }

    /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    fn multiply(
        &self,
        windows: &Vectors<__m128i>,
        inputs: &[[i16; SIDE]; ACROSS],
        totals: &mut [__m128i; SUMMED],
    ) {
        for (windows, inputs) in windows.iter().zip(inputs) {
            let inputs = halves(inputs);
            for (total, &windows) in totals.iter_mut().zip(windows) {
                *total = add(*total, self.weights(windows), inputs);
            }
        }
    }

    /// The first weight and the second of `windows`, in units.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn weights(&self, windows: __m128i) -> [__m128i; 2] {
        // The lower and the upper 16 bits of the windows' products with the codebook's factor.
        let [low, high] = self.factor;
        let carried = _mm_mulhi_epu16(windows, low);
        let lower = _mm_mullo_epi16(windows, low);
        let upper = _mm_add_epi16(carried, _mm_mullo_epi16(windows, high));
        let turned = |x, y| _mm_or_si128(_mm_slli_epi16::<3>(x), _mm_srli_epi16::<13>(y));
        let sum = |[a, b]: [__m128i; 2], [of_a, of_b]: [__m128i; 2]| {
            _mm_add_epi16(units(a, of_a), units(b, of_b))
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
#[target_feature(enable = "sse4.1")]
fn multiply(
    weights: &Vectors<[__m128i; 2]>,
    inputs: &[[i16; SIDE]; ACROSS],
    totals: &mut [__m128i; SUMMED],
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

/// `total` and the products of the `first` and the `second` weights of eight windows with the inputs `x` and `y`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn add(total: __m128i, [first, second]: [__m128i; 2], [x, y]: [__m128i; 2]) -> __m128i {
    let both = _mm_add_epi32(_mm_madd_epi16(first, x), _mm_madd_epi16(second, y));
    _mm_add_epi32(total, both)
}

/// The f16 in `bits`, whose bits but the sign are under `mask`, in units of the least f16.
#[inline]
#[target_feature(enable = "sse4.1")]
fn units(bits: __m128i, mask: __m128i) -> __m128i {
    // Exponents are at most 3: magnitudes count units up to 2048, then twos, and fours once those reach 4096.
    let magnitude = _mm_and_si128(bits, mask);
    let above = |x, bound| _mm_subs_epu16(x, _mm_set1_epi16(bound));
    let twos = _mm_add_epi16(magnitude, above(magnitude, 2048));
    let fours = _mm_add_epi16(twos, above(twos, 4096));
    _mm_sign_epi16(fours, bits)
}

/// The first half of a token's `inputs` for a tile, and the second.
#[inline]
#[target_feature(enable = "sse4.1")]
fn halves(inputs: &[i16; SIDE]) -> [__m128i; 2] {
    let (halves, _) = inputs.as_chunks::<8>();
    [load(&halves[0]), load(&halves[1])]
}

/// The sum of `sums`, its first two lanes and its last two first.
#[inline]
#[target_feature(enable = "sse4.1")]
fn row_sum(sums: __m128) -> f32 {
    let pairs = _mm_hadd_ps(sums, sums);
    _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
}

/// The 16 bytes of `values`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn load<T, const N: usize>(values: &[T; N]) -> __m128i {
    const { assert!(size_of::<[T; N]>() == 16) }
    // SAFETY: the values hold the 16 bytes read.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}
