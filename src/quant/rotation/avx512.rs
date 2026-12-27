//! The rotation in AVX-512 vectors.

use super::{SCALE, TURNED};
use std::arch::x86_64::{
    __m512, _mm512_add_ps, _mm512_loadu_ps, _mm512_mask_sub_ps, _mm512_mul_ps, _mm512_permute_ps,
    _mm512_set1_ps, _mm512_setzero_ps, _mm512_shuffle_f32x4, _mm512_storeu_ps, _mm512_sub_ps,
};

/// Values in a vector.
const LANES: usize = 16;

#[target_feature(enable = "avx512f")]
pub(super) fn rotate(runs: &mut [[f32; TURNED]]) {
    let scale = _mm512_set1_ps(SCALE);
    for run in runs {
        let mut vectors = [_mm512_setzero_ps(); TURNED / LANES];
        for (vector, values) in vectors.iter_mut().zip(run.as_chunks::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            *vector = within(unsafe { _mm512_loadu_ps(values.as_ptr()) });
        }
        let mut half = 1;
        while half < vectors.len() {
            for pair in vectors.chunks_exact_mut(2 * half) {
                let (first, second) = pair.split_at_mut(half);
                for (a, b) in first.iter_mut().zip(second) {
                    (*a, *b) = (_mm512_add_ps(*a, *b), _mm512_sub_ps(*a, *b));
                }
            }
            half *= 2;
        }
        for (vector, values) in vectors.iter().zip(run.as_chunks_mut::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            unsafe { _mm512_storeu_ps(values.as_mut_ptr(), _mm512_mul_ps(*vector, scale)) };
        }
    }
}

/// The steps that add and subtract the values of one vector: those next to each other, two apart, four, then eight.
#[inline]
#[target_feature(enable = "avx512f")]
fn within(x: __m512) -> __m512 {
    // The sums of `x` and the values `other` that lie a step on, and at the second of each two their differences.
    let step = |x, other, second| _mm512_mask_sub_ps(_mm512_add_ps(x, other), second, other, x);
    let x = step(x, _mm512_permute_ps::<0b10_11_00_01>(x), 0xAAAA);
    let x = step(x, _mm512_permute_ps::<0b01_00_11_10>(x), 0xCCCC);
    let x = step(x, _mm512_shuffle_f32x4::<0b10_11_00_01>(x, x), 0xF0F0);
    step(x, _mm512_shuffle_f32x4::<0b01_00_11_10>(x, x), 0xFF00)
}
