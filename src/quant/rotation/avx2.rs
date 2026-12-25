//! The rotation in AVX2 vectors.

use super::{Kernel, SCALE, TURNED};
use std::arch::is_x86_feature_detected;
use std::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_blend_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permute_ps,
    _mm256_permute2f128_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
};

/// Values in a vector.
const LANES: usize = 8;

/// The kernel, if this CPU has its instructions.
pub(super) fn kernel() -> Option<Kernel> {
    is_x86_feature_detected!("avx2").then_some(|runs| {
        // SAFETY: the CPU has AVX2.
        unsafe { rotate(runs) }
    })
}

#[target_feature(enable = "avx2")]
fn rotate(runs: &mut [[f32; TURNED]]) {
    let scale = _mm256_set1_ps(SCALE);
    for run in runs {
        let mut vectors = [_mm256_setzero_ps(); TURNED / LANES];
        for (vector, values) in vectors.iter_mut().zip(run.as_chunks::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            *vector = within(unsafe { _mm256_loadu_ps(values.as_ptr()) });
        }
        let mut half = 1;
        while half < vectors.len() {
            for pair in vectors.chunks_exact_mut(2 * half) {
                let (first, second) = pair.split_at_mut(half);
                for (a, b) in first.iter_mut().zip(second) {
                    (*a, *b) = (_mm256_add_ps(*a, *b), _mm256_sub_ps(*a, *b));
                }
            }
            half *= 2;
        }
        for (vector, values) in vectors.iter().zip(run.as_chunks_mut::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), _mm256_mul_ps(*vector, scale)) };
        }
    }
}

/// The steps that add and subtract the values of one vector: those next to each other, two apart, then four.
#[inline]
#[target_feature(enable = "avx2")]
fn within(x: __m256) -> __m256 {
    let other = _mm256_permute_ps::<0b10_11_00_01>(x);
    let sums = [_mm256_add_ps(x, other), _mm256_sub_ps(other, x)];
    let x = _mm256_blend_ps::<0b1010_1010>(sums[0], sums[1]);
    let other = _mm256_permute_ps::<0b01_00_11_10>(x);
    let sums = [_mm256_add_ps(x, other), _mm256_sub_ps(other, x)];
    let x = _mm256_blend_ps::<0b1100_1100>(sums[0], sums[1]);
    let other = _mm256_permute2f128_ps::<1>(x, x);
    let sums = [_mm256_add_ps(x, other), _mm256_sub_ps(other, x)];
    _mm256_blend_ps::<0b1111_0000>(sums[0], sums[1])
}
