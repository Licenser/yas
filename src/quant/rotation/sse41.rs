//! The rotation in SSE4.1 vectors.

use super::{SCALE, TURNED};
use std::arch::x86_64::{
    __m128, _mm_add_ps, _mm_blend_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps,
    _mm_shuffle_ps, _mm_storeu_ps, _mm_sub_ps,
};

/// Values in a vector.
const LANES: usize = 4;

#[target_feature(enable = "sse4.1")]
pub(super) fn rotate(runs: &mut [[f32; TURNED]]) {
    let scale = _mm_set1_ps(SCALE);
    for run in runs {
        let mut vectors = [_mm_setzero_ps(); TURNED / LANES];
        for (vector, values) in vectors.iter_mut().zip(run.as_chunks::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            *vector = within(unsafe { _mm_loadu_ps(values.as_ptr()) });
        }
        let mut half = 1;
        while half < vectors.len() {
            for pair in vectors.chunks_exact_mut(2 * half) {
                let (first, second) = pair.split_at_mut(half);
                for (a, b) in first.iter_mut().zip(second) {
                    (*a, *b) = (_mm_add_ps(*a, *b), _mm_sub_ps(*a, *b));
                }
            }
            half *= 2;
        }
        for (vector, values) in vectors.iter().zip(run.as_chunks_mut::<LANES>().0) {
            // SAFETY: the values are as many as the vector holds.
            unsafe { _mm_storeu_ps(values.as_mut_ptr(), _mm_mul_ps(*vector, scale)) };
        }
    }
}

/// The steps that add and subtract the values of one vector: those next to each other, then two apart.
#[inline]
#[target_feature(enable = "sse4.1")]
fn within(x: __m128) -> __m128 {
    let other = _mm_shuffle_ps::<0b10_11_00_01>(x, x);
    let x = _mm_blend_ps::<0b1010>(_mm_add_ps(x, other), _mm_sub_ps(other, x));
    let other = _mm_shuffle_ps::<0b01_00_11_10>(x, x);
    _mm_blend_ps::<0b1100>(_mm_add_ps(x, other), _mm_sub_ps(other, x))
}
