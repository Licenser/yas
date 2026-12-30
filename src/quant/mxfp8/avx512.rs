//! MXFP8 decoded in AVX-512 vectors through the CPU's conversion of f16, as [`f16c`](super::f16c) does.

use super::{each_run, each_scale};
use std::arch::x86_64::{
    _mm_loadu_si128, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi16,
    _mm256_cvtepi8_epi16, _mm256_or_si256, _mm256_set1_epi16, _mm256_slli_epi16, _mm512_cvtph_ps,
    _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
};

/// Values in a vector.
const LANES: usize = 16;

#[target_feature(enable = "avx512f,avx2")]
pub(super) fn decode(bytes: &[u8], out: &mut [f32]) {
    each_scale(bytes, out, |scale, codes, values| {
        scaled::<false>(scale, codes, values);
    });
}

/// [`decode`] of runs, whose codes that stand for no number are 0.
#[target_feature(enable = "avx512f,avx2")]
pub(super) fn decode_runs(bytes: &[u8], out: &mut [f32]) {
    each_run(bytes, out, |scale, codes, values| {
        scaled::<true>(scale, codes, values);
    });
}

/// Writes the values of `codes` times `scale`, whole vectors of them; codes that stand for no number are 0 where
/// `ZEROED`.
#[inline]
#[target_feature(enable = "avx512f,avx2")]
fn scaled<const ZEROED: bool>(scale: f32, codes: &[u8], values: &mut [f32]) {
    // The f16 of a code's bits is 2^-8 times its value: an f16's exponent is 15 above its own, a code's 7.
    let below = _mm512_set1_ps(256.0);
    let scale = _mm512_set1_ps(scale);
    // A sign and the bits of a code, those bits all set, and what makes them an f16 that is no number.
    let [kept, all, none] =
        [0xBF80, 0x3F80, 0x7E00].map(|bits: u16| _mm256_set1_epi16(bits.cast_signed()));
    let lanes = codes.as_chunks::<LANES>().0.iter();
    for (codes, values) in lanes.zip(values.as_chunks_mut::<LANES>().0) {
        // SAFETY: the codes are as many bytes as it loads.
        let codes = unsafe { _mm_loadu_si128(codes.as_ptr().cast()) };
        let halves = _mm256_and_si256(_mm256_slli_epi16::<7>(_mm256_cvtepi8_epi16(codes)), kept);
        let set = _mm256_cmpeq_epi16(_mm256_and_si256(halves, all), all);
        let halves = if ZEROED {
            _mm256_andnot_si256(set, halves)
        } else {
            _mm256_or_si256(halves, _mm256_and_si256(set, none))
        };
        let sizes = _mm512_mul_ps(_mm512_cvtph_ps(halves), below);
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm512_storeu_ps(values.as_mut_ptr(), _mm512_mul_ps(sizes, scale)) };
    }
}
