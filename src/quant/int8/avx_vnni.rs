//! The integer products for CPUs whose 256-bit vectors sum the products of bytes in one step (AVX-VNNI).

use super::as_avx2::{as_avx2, decoding_as_avx2};
use super::avx2::Avx2;
use super::{GROUP, Product, Q8Token, SUB, Signs, Simd, integers, products_in};
use crate::quant::WeightType;
use std::arch::x86_64::{
    __m256i, _mm256_dpbusd_avx_epi32, _mm256_dpwssd_avx_epi32, _mm256_hadd_epi32,
    _mm256_maddubs_epi16, _mm256_setzero_si256,
};

/// AVX-VNNI, a sub-block's bytes in one vector.
pub(super) struct AvxVnni;

impl Simd for AvxVnni {
    const COUNTED: usize = GROUP;

    type Total = __m256i;
    /// The sums of each four neighbours' products.
    type Pairs = __m256i;
    type Fours = __m256i;

    decoding_as_avx2!();

    as_avx2! {
        zero() -> __m256i;
        sum(total: __m256i) -> i32;
        no_fours() -> __m256i;
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn add(
        total: __m256i,
        magnitudes: __m256i,
        values: __m256i,
        scales: __m256i,
    ) -> __m256i {
        _mm256_dpwssd_avx_epi32(total, _mm256_maddubs_epi16(magnitudes, values), scales)
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn pairs(magnitudes: __m256i, values: __m256i) -> __m256i {
        _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitudes, values)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn joined<const H: usize>(fours: [__m256i; 2]) -> [[i32; 8]; H] {
        // SAFETY: the CPU has AVX2.
        unsafe { Avx2::joined(fours) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fours<const LARGEST: u8>([a, b, c, d]: [__m256i; 4]) -> __m256i {
        _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d))
    }
}

products_in!(
    #[target_feature(enable = "avx2,f16c,avxvnni")]
    AvxVnni
);
