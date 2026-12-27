use super::{dot, layer_norm, rms_norm};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::fixture;
use proptest::collection::vec;
use proptest::prelude::*;

/// `Σ |a·b|`, the scale a rounding error of the sum is measured against.
fn magnitude(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
        .sum()
}

proptest! {
    /// The lanes cover every element exactly once, whatever the length's remainder.
    #[test]
    fn dot_sums_every_product(pairs in vec((-4.0_f32..4.0, -4.0_f32..4.0), 0..100)) {
        let (a, b): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        let exact: f64 = a.iter().zip(&b).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        let got = f64::from(dot(&a, &b));
        prop_assert!((got - exact).abs() <= 4e-6 * magnitude(&a, &b) + 1e-30, "{got} vs {exact}");
    }
}

#[test]
fn dot_of_one_hot_picks_the_element() {
    let a: Vec<f32> = (1..=37_u8).map(f32::from).collect();
    for i in 0..a.len() {
        let mut b = vec![0.0; a.len()];
        b[i] = 1.0;
        assert_eq!(dot(&a, &b), a[i]);
    }
}

#[test]
fn rms_norm_matches_the_reference() {
    let reference = Reference::open("ops.gguf");
    let input = reference.floats("norm.input");
    let weight = reference.floats("norm.weight");
    let expected = reference.floats("norm.output");
    let mut out = vec![0.0; input.len()];
    for (x, out) in input
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<64>().0)
    {
        rms_norm(x, &weight, 1e-6, out);
    }
    assert_close(&out, &expected, 1e-6, "norm");
}

proptest! {
    /// With unit weights and no epsilon, the output has a root mean square of one, whatever the scale.
    #[test]
    fn rms_norm_gives_unit_root_mean_square(x in vec(-100.0_f32..100.0, 1..300), scale in 1e-3_f32..1e3) {
        prop_assume!(x.iter().any(|v| v.abs() > 1e-3));
        let x: Vec<f32> = x.iter().map(|v| v * scale).collect();
        let mut out = vec![0.0; x.len()];
        rms_norm(&x, &vec![1.0; x.len()], 0.0, &mut out);
        let squares: f64 = out.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        let count = f64::from(u32::try_from(out.len()).unwrap());
        prop_assert!((squares / count - 1.0).abs() < 1e-5);
    }
}

#[test]
fn layer_norm_matches_one_in_double_precision() {
    // Whole lanes and a rest, far from a mean of zero.
    let width = 37;
    let input: Vec<f32> = (fixture::values(1, 3 * width, 4.0).iter())
        .map(|value| value + 9.0)
        .collect();
    let (scale, shift) = (
        fixture::values(2, width, 2.0),
        fixture::values(3, width, 2.0),
    );
    let want: Vec<f32> = (input.chunks(width))
        .flat_map(|x| fixture::layer_norm(x, &scale, &shift, 1e-6))
        .collect();
    let mut got = input;
    layer_norm(&mut got, &scale, &shift, 1e-6);
    assert_close(&got, &want, 1e-5, "normed");
}
