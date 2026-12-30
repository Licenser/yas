//! Kernels over activation vectors.

mod curves;
mod dots;
#[cfg(test)]
mod tests;

pub(crate) use curves::{exp, gelu, gelu_by_tanh};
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

/// Each value of a group's key: its tokens' values of `keys`, each token `head_dim` of them,
/// weighed by a softmax of their `scores`.
#[must_use]
pub fn pool(keys: &[f32], scores: &[f32], head_dim: usize) -> Vec<f32> {
    let slots = keys.len() / head_dim;
    (0..head_dim)
        .map(|d| {
            let scores = || (0..slots).map(|s| scores[s * head_dim + d]);
            let max = scores().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = scores().map(|s| (s - max).exp()).sum();
            let weights = scores().map(|s| (s - max).exp() / total);
            (0..slots)
                .zip(weights)
                .map(|(s, w)| keys[s * head_dim + d] * w)
                .sum()
        })
        .collect()
}

/// The sum of what `of` makes of each of `values`.
fn sum(values: &[f32], of: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    let (runs, rest) = values.as_chunks::<LANES>();
    for run in runs {
        for (lane, &value) in lanes.iter_mut().zip(run) {
            *lane += of(value);
        }
    }
    lanes.iter().sum::<f32>() + rest.iter().map(|&value| of(value)).sum::<f32>()
}

/// Moves each vector of `values`, as long as `scale`, to a mean of zero and scales it to a variance of one, then
/// scales it by `scale` and moves it by `shift`.
#[expect(
    clippy::cast_precision_loss,
    reason = "vector lengths are far below 2^23"
)]
pub(crate) fn layer_norm(values: &mut [f32], scale: &[f32], shift: &[f32], eps: f32) {
    let count = scale.len() as f32;
    for values in values.chunks_exact_mut(scale.len()) {
        let mean = sum(values, |value| value) / count;
        let variance = sum(values, |value| (value - mean) * (value - mean)) / count;
        let to_one = 1.0 / (variance + eps).sqrt();
        for ((value, scale), shift) in values.iter_mut().zip(scale).zip(shift) {
            *value = (*value - mean) * to_one * scale + shift;
        }
    }
}

/// The logistic function.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
