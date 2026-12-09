use super::dot;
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
