//! MXFP8 decoded in AVX2 vectors through the CPU's conversion of f16.

use super::each_scale;
use crate::quant::Decode;
use std::arch::is_x86_feature_detected;
use std::arch::x86_64::{
    _mm_and_si128, _mm_cmpeq_epi16, _mm_cvtepi8_epi16, _mm_loadl_epi64, _mm_or_si128,
    _mm_set1_epi16, _mm_slli_epi16, _mm256_cvtph_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_storeu_ps,
};

/// Values in a vector.
const LANES: usize = 8;

/// The decoder, if this CPU has its instructions.
pub(super) fn decoder() -> Option<Decode> {
    let has = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c");
    has.then_some(|bytes, out| {
        // SAFETY: the CPU has AVX2 and F16C.
        unsafe { decode(bytes, out) }
    })
}

#[target_feature(enable = "avx2,f16c")]
fn decode(bytes: &[u8], out: &mut [f32]) {
    each_scale(bytes, out, |scale, codes, values| {
        scaled(scale, codes, values);
    });
}

/// Writes the values of `codes` times `scale`, whole vectors of them.
#[inline]
#[target_feature(enable = "avx2,f16c")]
fn scaled(scale: f32, codes: &[u8], values: &mut [f32]) {
    // The f16 of a code's bits is 2^-8 times its value: an f16's exponent is 15 above its own, a code's 7.
    let below = _mm256_set1_ps(256.0);
    let scale = _mm256_set1_ps(scale);
    // A sign and the bits of a code, those bits all set, and what makes them an f16 that is no number.
    let [kept, all, none] =
        [0xBF80, 0x3F80, 0x7E00].map(|bits: u16| _mm_set1_epi16(bits.cast_signed()));
    let lanes = codes.as_chunks::<LANES>().0.iter();
    for (codes, values) in lanes.zip(values.as_chunks_mut::<LANES>().0) {
        // SAFETY: the codes are the eight bytes that it loads.
        let codes = unsafe { _mm_loadl_epi64(codes.as_ptr().cast()) };
        let halves = _mm_and_si128(_mm_slli_epi16::<7>(_mm_cvtepi8_epi16(codes)), kept);
        let set = _mm_cmpeq_epi16(_mm_and_si128(halves, all), all);
        let halves = _mm_or_si128(halves, _mm_and_si128(set, none));
        let sizes = _mm256_mul_ps(_mm256_cvtph_ps(halves), below);
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), _mm256_mul_ps(sizes, scale)) };
    }
}
