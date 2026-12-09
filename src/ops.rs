//! Kernels over activation vectors.

#[cfg(test)]
mod tests;

/// Partial sums kept apart, so the loop runs in vector registers.
const LANES: usize = 16;

/// The dot product of `a` and `b`, which have the same length.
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
    let mut sum: f32 = lanes.iter().sum();
    for (a, b) in a_rest.iter().zip(b_rest) {
        sum += a * b;
    }
    sum
}

/// `x` scaled to a root mean square of one, then by `weight`, into `out`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert!(x.len() == weight.len() && x.len() == out.len());
    let squares: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    #[expect(
        clippy::cast_precision_loss,
        reason = "vector lengths are far below 2^52"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the reference normalizes in f32"
    )]
    let mean = (squares / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((out, x), weight) in out.iter_mut().zip(x).zip(weight) {
        *out = weight * (x * scale);
    }
}
