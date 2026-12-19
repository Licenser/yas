//! The values the tests draw, and how they compare them.

use half::f16;

/// Asserts each value is within `tolerance` of the reference, relative to the larger of 1 and
/// the reference's magnitude.
pub fn assert_close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}[{i}]: got {g}, want {w}"
        );
    }
}

/// `n` values in [-scale, scale) from `seed`, the same every run.
pub fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * unit - 1.0) * scale
        })
        .collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` scaled to a root mean square of one, then by `weight`.
pub fn norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// `x` moved to a mean of zero and scaled to a variance of one, then scaled by `weight` and moved by
/// `bias`.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let variance = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let scale = 1.0 / (variance + f64::from(eps)).sqrt();
    (x.iter().zip(weight).zip(bias))
        .map(|((&v, &w), &b)| {
            #[allow(clippy::cast_possible_truncation)]
            let normed = ((f64::from(v) - mean) * scale) as f32;
            normed * w + b
        })
        .collect()
}

/// `values` rounded to f16.
pub fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().copied().map(f16::from_f32).collect()
}

/// `values` as the f16 the kernels read them in.
pub fn rounded(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| f16::from_f32(v).to_f32()).collect()
}
