use super::{exp, gelu, gelu_by_tanh, kernel_in};
use crate::instructions::Runnable;
use proptest::collection::vec;
use proptest::prelude::*;

/// GELU by a hyperbolic tangent, as it is defined.
fn by_definition(x: f64) -> f64 {
    let tangent = ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3))).tanh();
    0.5 * x * (1.0 + tangent)
}

proptest! {
    #[test]
    fn powers_of_e_are_near_the_exact_ones(x in -87.0_f32..88.0) {
        let (got, exact) = (f64::from(exp(x)), f64::from(x).exp());
        prop_assert!((got / exact - 1.0).abs() < 3e-7, "e^{x}: {got} for {exact}");
    }

    #[test]
    fn values_come_near_gelu(mut values in vec(-12.0_f32..12.0, 0..70)) {
        let exact: Vec<f64> = values.iter().map(|&x| by_definition(x.into())).collect();
        gelu_by_tanh(&mut values);
        for (got, exact) in values.into_iter().zip(exact) {
            prop_assert!((f64::from(got) - exact).abs() < 1e-6 * exact.abs().max(1.0), "{got} for {exact}");
        }
    }

    /// Timing decides which form runs, and may not decide what a picture's rows are.
    #[test]
    fn every_form_gives_the_same_bits(values in vec(-100.0_f32..100.0, 0..70)) {
        let mut forms = Runnable::all().iter().filter_map(|&on| kernel_in(on));
        let of = |kernel: fn(&mut [f32])| {
            let mut values = values.clone();
            kernel(&mut values);
            values.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let first = of(forms.next().unwrap());
        for form in forms {
            prop_assert_eq!(&of(form), &first);
        }
    }
}

#[test]
fn powers_of_e_stay_finite_and_positive() {
    for x in [f32::NEG_INFINITY, -1e9, -88.0] {
        assert!((0.0..1e-37).contains(&exp(x)), "e^{x} is {}", exp(x));
    }
    for x in [f32::INFINITY, 1e9, 89.0] {
        assert!(exp(x) > 1e38 && exp(x).is_finite(), "e^{x} is {}", exp(x));
    }
}

/// The shares of the normal distribution are those of its tables.
#[test]
fn gelu_weighs_by_the_normal_distribution() {
    for (x, share) in [
        (0.0, 0.5),
        (0.5, 0.691_462_461),
        (1.0, 0.841_344_746),
        (-1.0, 0.158_655_254),
        (-2.5, 0.006_209_665),
        (6.0, 0.999_999_999),
    ] {
        let got = f64::from(gelu(x));
        assert!((got - f64::from(x) * share).abs() < 1e-6, "{x}: {got}");
    }
}
