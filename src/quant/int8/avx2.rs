//! The operations of the integer products in AVX2 vectors, a sub-block's 32 values in one.

use super::{Product, Q8Token, SUB, Simd, products_in, quantized};
use crate::gguf::GgmlType;
use std::arch::x86_64::{
    __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_set1_epi16, _mm_shuffle_epi32, _mm256_abs_epi8,
    _mm256_add_epi8, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set_epi64x,
    _mm256_set_m128i, _mm256_setzero_si256, _mm256_sign_epi8,
};

/// AVX2, a sub-block's bytes in one vector.
pub(super) struct Avx2;

impl Simd for Avx2 {
    type Bytes = __m256i;
    type Scales = __m256i;
    type Total = __m256i;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn words(words: [u64; 4]) -> __m256i {
        let [a, b, c, d] = words.map(u64::cast_signed);
        _mm256_set_epi64x(d, c, b, a)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(values: &[i8; SUB]) -> __m256i {
        // SAFETY: `values` holds the 32 bytes read.
        unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sign(values: __m256i, signs: __m256i) -> __m256i {
        _mm256_sign_epi8(values, signs)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn abs(bytes: __m256i) -> __m256i {
        _mm256_abs_epi8(bytes)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eighths(levels: __m256i, shifts: __m256i) -> __m256i {
        let twice = _mm256_add_epi8(levels, levels);
        let four = _mm256_add_epi8(twice, twice);
        _mm256_add_epi8(_mm256_add_epi8(four, four), shifts)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scales(low: u8, high: u8) -> __m256i {
        let lane = |s: u8| _mm_set1_epi16(2 * i16::from(s) + 1);
        _mm256_set_m128i(lane(high), lane(low))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn add(
        total: __m256i,
        magnitudes: __m256i,
        values: __m256i,
        scales: __m256i,
    ) -> __m256i {
        let pairs = _mm256_maddubs_epi16(magnitudes, values);
        _mm256_add_epi32(total, _mm256_madd_epi16(pairs, scales))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum(total: __m256i) -> i32 {
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(total),
            _mm256_extracti128_si256::<1>(total),
        );
        let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b0100_1110>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(
            pairs,
            _mm_shuffle_epi32::<0b1011_0001>(pairs),
        ))
    }
}

products_in!(Avx2, "avx2");

/// [`Q8Token::new`], compiled for AVX2.
#[target_feature(enable = "avx2")]
pub(super) fn quantize(x: &[f32]) -> Q8Token {
    quantized(x)
}
