//! Kernels over activation vectors.

mod dots;
#[cfg(test)]
mod tests;

pub(crate) use dots::{dots, time_dots};

/// Partial sums kept apart, so the loop runs in vector registers.
const LANES: usize = 16;

/// The dot product of `a` and `b`, which have the same length.
// TODO: take the scores of attention on the CPU by `dots`.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0_f32; LANES];
    let (a_blocks, a_rest) = a.as_chunks::<LANES>();
    let (b_blocks, b_rest) = b.as_chunks::<LANES>();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        for ((lane, a), b) in lanes.iter_mut().zip(a).zip(b) {
            *lane += a * b;
        }
    }
    ended(lanes, a_rest, b_rest)
}

/// The sum of the `lanes` and of the products of what is left of two vectors.
fn ended(lanes: [f32; LANES], a: &[f32], b: &[f32]) -> f32 {
    let mut sum: f32 = lanes.iter().sum();
    for (a, b) in a.iter().zip(b) {
        sum += a * b;
    }
    sum
}

/// The mean of the squares of `x`, summed in f64.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "vector lengths are far below 2^52"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the reference normalizes in f32"
)]
pub fn mean_square(x: &[f32]) -> f32 {
    let squares: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    (squares / x.len() as f64) as f32
}

/// `x` scaled to a root mean square of one, then by `weight`, into `out`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert!(x.len() == weight.len() && x.len() == out.len());
    let scale = 1.0 / (mean_square(x) + eps).sqrt();
    for ((out, x), weight) in out.iter_mut().zip(x).zip(weight) {
        *out = weight * (x * scale);
    }
}

/// The logistic function.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
