use super::{e2m1, e4m3, fp4, fp4_fine, fp8};
use crate::deepseek41::fixture::Reference;
use proptest::prelude::*;

/// Every finite e4m3 magnitude, by code.
fn e4m3_values() -> Vec<f32> {
    (0..=126_u8)
        .map(|code| {
            let (exponent, mantissa) = (i32::from(code >> 3), f32::from(code & 7));
            if exponent == 0 {
                mantissa * 2_f32.powi(-9)
            } else {
                (1.0 + mantissa / 8.0) * 2_f32.powi(exponent - 7)
            }
        })
        .collect()
}

/// The value of `values` nearest `x`, ties going to the even code.
fn nearest(values: &[f32], x: f32) -> f32 {
    let mut best = 0;
    for (code, value) in values.iter().enumerate() {
        let (d, b) = ((value - x.abs()).abs(), (values[best] - x.abs()).abs());
        if d < b || (d.to_bits() == b.to_bits() && code % 2 == 0) {
            best = code;
        }
    }
    values[best].copysign(x)
}

proptest! {
    /// Rounding agrees with a search of every code.
    #[test]
    fn e4m3_rounds_to_the_nearest_code(x in -1000.0_f32..1000.0) {
        prop_assert_eq!(e4m3(x).to_bits(), nearest(&e4m3_values(), x).to_bits());
    }

    #[test]
    fn small_e4m3_rounds_to_the_nearest_code(x in -0.02_f32..0.02) {
        prop_assert_eq!(e4m3(x).to_bits(), nearest(&e4m3_values(), x).to_bits());
    }

    #[test]
    fn e2m1_rounds_to_the_nearest_code(x in -6.0_f32..=6.0) {
        let grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        prop_assert_eq!(e2m1(x).to_bits(), nearest(&grid, x).to_bits());
    }
}

#[test]
fn e4m3_saturates() {
    assert_eq!(e4m3(f32::INFINITY).to_bits(), 448_f32.to_bits());
    assert_eq!(e4m3(-1e9).to_bits(), (-448_f32).to_bits());
}

#[test]
fn round_trips_match_the_reference() {
    let reference = Reference::open("ops.gguf");
    let rounds: [fn(&mut [f32]); 3] = [fp8, fp4, fp4_fine];
    for (name, round) in ["fp8", "fp4", "fp4_fine"].into_iter().zip(rounds) {
        let mut values = reference.floats(&format!("{name}.input"));
        round(&mut values);
        let expected = reference.floats(&format!("{name}.output"));
        for (i, (got, want)) in values.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{name}[{i}]: {got} vs {want}"
            );
        }
    }
}
