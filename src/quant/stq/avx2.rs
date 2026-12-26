//! The products in AVX2 vectors, in two forms of which the quicker on this CPU is taken.

mod eight;
mod sixteen;

use super::product::{ACROSS, Kernel, LARGEST, Rounding, TilesTimed, Tokens, Windows, inverse};
use super::{CODEBOOKS, Rate, SIDE, SUMMED, TURNED};
use crate::quickest::{Compared, Quickest};
use crate::tokens::TokenCount;
use std::arch::is_x86_feature_detected;
use std::arch::x86_64::{
    __m256, __m256i, _mm_cvtss_f32, _mm_hadd_ps, _mm_loadu_si128, _mm_setr_epi8, _mm256_andnot_ps,
    _mm256_broadcastsi128_si256, _mm256_castps256_ps128, _mm256_cvtps_epi32, _mm256_extractf128_ps,
    _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_packs_epi32, _mm256_permute4x64_epi64,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_shuffle_epi8, _mm256_storeu_ps, _mm256_storeu_si256,
};
use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Instant;

/// The kernels, if this CPU has their instructions: with eight windows of a tile in a vector, and with 16.
pub(super) fn kernels() -> Option<[Kernel; 2]> {
    is_x86_feature_detected!("avx2").then_some([
        |rate, tiles, tokens, out| {
            // SAFETY: the CPU has AVX2.
            unsafe { eight::products(rate, tiles, tokens, out) }
        },
        |rate, tiles, tokens, out| {
            // SAFETY: the CPU has AVX2.
            unsafe { sixteen::products(rate, tiles, tokens, out) }
        },
    ])
}

/// Counts of tokens less than twice apart are timed as one, and all from the last on.
const COUNTS: usize = 4;

/// Which of the [`kernels`] is the quickest here, by the tiles' rate and the count of tokens, and what they took.
static QUICKEST: [[OnceLock<(usize, Quickest<2>)>; COUNTS]; CODEBOOKS.len()] =
    [const { [const { OnceLock::new() }; COUNTS] }; CODEBOOKS.len()];

/// The quickest of the [`kernels`] here for tiles at `rate` with `count` tokens.
pub(super) fn kernel(rate: Rate, count: usize) -> Option<Kernel> {
    let kernels = kernels()?;
    let power = count.checked_ilog2().unwrap_or(0) as usize;
    let power = power.min(COUNTS - 1);
    let known = &QUICKEST[rate.index()][power];
    let (quickest, _) = known.get_or_init(|| quickest(&kernels, rate, 1 << power));
    Some(kernels[*quickest])
}

/// The latest times of the [`kernels`], for every rate and count of tokens that was timed.
pub(super) fn compared() -> Vec<Compared<TilesTimed, Windows>> {
    let rates = Rate::all().zip(&QUICKEST);
    let known = rates.flat_map(|(rate, counts)| {
        let known = counts.iter().filter_map(OnceLock::get);
        known.map(move |(_, ways)| (rate, ways))
    });
    known
        .flat_map(|(rate, ways)| {
            let of = move |tokens| TilesTimed {
                rate,
                tokens: TokenCount::of(tokens),
            };
            ways.compared([Windows::Eight, Windows::Sixteen], of)
        })
        .collect()
}

/// Which of `kernels` is the quickest for tiles at `rate` with `count` tokens, by the times of a row of them, which
/// come with it.
fn quickest(kernels: &[Kernel; 2], rate: Rate, count: usize) -> (usize, Quickest<2>) {
    // Runs in the row: enough that what a call costs beside its tiles counts for little.
    const RUNS: usize = 8;
    // How often each goes before it is timed, which has its code and its memory in the cache.
    const BEFORE: usize = 4;
    let tokens = Tokens::new(&vec![1.0; count * RUNS * TURNED], RUNS * TURNED);
    let tiles = vec![0; 2 * ACROSS * RUNS * rate.tile_bytes()];
    let mut out = vec![0.0; SUMMED * count];
    let mut multiply = |way: usize| kernels[way](rate, &tiles, &tokens, black_box(&mut out));
    (0..BEFORE)
        .flat_map(|_| 0..kernels.len())
        .for_each(&mut multiply);
    let mut ways = Quickest::<2>::default();
    loop {
        let run = ways.pick(count);
        if !run.timed {
            tracing::debug!(
                "STQ at {rate:?} with {count} tokens: kernel {} is the quickest",
                run.way
            );
            return (run.way, ways);
        }
        let started = Instant::now();
        multiply(run.way);
        ways.learn(run, started.elapsed());
    }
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
    let twice = |places| _mm256_broadcastsi128_si256(places);
    let even = twice(_mm_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    ));
    let woven = twice(_mm_setr_epi8(
        0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15,
    ));
    let inputs = vectors.as_chunks::<2>().0.iter();
    for ([low, high], values) in inputs.zip(values.as_chunks_mut::<SIDE>().0) {
        // Packing takes four inputs of each half in turn: the even ones go first, then every fourth together.
        let packed = _mm256_packs_epi32(round(low), round(high));
        let parted = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(packed, even));
        let placed = _mm256_shuffle_epi8(parted, woven);
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), placed) };
    }
    largest / LARGEST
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

/// The first half of a token's `inputs` for a tile, and the second, each twice.
#[inline]
#[target_feature(enable = "avx2")]
fn halves(inputs: &[i16; SIDE]) -> [__m256i; 2] {
    let (halves, _) = inputs.as_chunks::<8>();
    // SAFETY: each half holds the 16 bytes read.
    let half = |half: &[i16; 8]| unsafe { _mm_loadu_si128(half.as_ptr().cast()) };
    [0, 1].map(|at| _mm256_broadcastsi128_si256(half(&halves[at])))
}
