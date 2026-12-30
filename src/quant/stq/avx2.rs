//! The products in AVX2 vectors, in two forms.

mod eight;
pub(super) mod exl3;
pub(super) mod sixteen;

use super::product::{Kernel, Windows, inverse};
use super::{Code, SIDE, TURNED};
use std::arch::x86_64::{
    __m256, __m256i, _mm_cvtss_f32, _mm_hadd_ps, _mm_loadu_si128, _mm_setr_epi8, _mm256_andnot_ps,
    _mm256_broadcastsi128_si256, _mm256_castps256_ps128, _mm256_cvtps_epi32, _mm256_extractf128_ps,
    _mm256_loadu_ps, _mm256_max_ps, _mm256_mul_ps, _mm256_packs_epi32, _mm256_permute4x64_epi64,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_shuffle_epi8, _mm256_storeu_ps, _mm256_storeu_si256,
};

/// The kernels for tiles in STQ, for a CPU with AVX2: with eight windows of a tile in a vector, and with 16.
pub(super) const KERNELS: [(Windows, Kernel); 2] = [
    (Windows::Eight, |code, tiles, tokens, out| {
        let Code::Stq(rate) = code else {
            panic!("tiles in STQ, not {code:?}");
        };
        // SAFETY: the CPU has AVX2.
        unsafe { eight::products(rate, tiles, tokens, out) }
    }),
    SIXTEEN,
];

/// The kernels for tiles in EXL3, for the same.
// TODO: a form with eight windows in a vector: STQ's multiplies 8 tokens 1.7 times as fast as that with 16 (3960X).
pub(super) const EXL3_KERNELS: [(Windows, Kernel); 1] = [SIXTEEN];

const SIXTEEN: (Windows, Kernel) = (Windows::Sixteen, |code, tiles, tokens, out| {
    // SAFETY: the CPU has AVX2.
    unsafe { sixteen::products(code, tiles, tokens, out) }
});

/// Rounds a `run` of a token for a matrix in `code` into `values` and gives its scale.
#[target_feature(enable = "avx2")]
pub(super) fn rounded(code: Code, run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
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
    let inverse = _mm256_set1_ps(inverse(code, largest));
    let round = |x| _mm256_cvtps_epi32(_mm256_mul_ps(load(x), inverse));
    let twice = |places| _mm256_broadcastsi128_si256(places);
    let even = twice(_mm_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    ));
    let woven = twice(_mm_setr_epi8(
        0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15,
    ));
    let swapped = twice(_mm_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
    ));
    let inputs = vectors.as_chunks::<2>().0.iter();
    for ([low, high], values) in inputs.zip(values.as_chunks_mut::<SIDE>().0) {
        // Packing takes four inputs of each half in turn.
        let packed = _mm256_packs_epi32(round(low), round(high));
        let placed = match code {
            // The even ones go first, then every fourth together.
            Code::Stq(_) => {
                let parted = _mm256_shuffle_epi8(packed, even);
                _mm256_shuffle_epi8(_mm256_permute4x64_epi64::<0b11_01_10_00>(parted), woven)
            }
            Code::Exl3(_) => _mm256_shuffle_epi8(packed, swapped),
        };
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), placed) };
    }
    largest / code.largest()
}

/// The sum of each half of `sums`, its first two lanes and its last two first.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn rows(sums: __m256) -> [f32; 2] {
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
