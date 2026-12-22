use super::{BLOCK, nearest_q2_0, to_q2_0};
use crate::model_files::NumberFormat;
use crate::quant::{WeightType, dequantize, fixture};
use half::f16;
use proptest::array::uniform32;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn decoded(bytes: &[u8]) -> Vec<f32> {
    let mut values = vec![0.0; bytes.len() / 18 * BLOCK];
    dequantize(NumberFormat::Q2_0, bytes, &mut values).unwrap();
    values
}

/// The squared error of `values` as levels -1 to 2 of `scale`, each the nearest.
fn error(values: &[f32], scale: f64) -> f64 {
    let of = |&value: &f32| {
        let value = f64::from(value);
        let level = (value / scale).round().clamp(-1.0, 2.0);
        (value - level * scale).powi(2)
    };
    values.iter().map(of).sum()
}

fn block() -> impl Strategy<Value = [f32; BLOCK]> {
    let half = || uniform32(-1.0_f32..1.0);
    (half(), half(), -8..8_i32).prop_map(|(low, high, power)| {
        std::array::from_fn(|i| [low, high][i / 32][i % 32] * 2.0_f32.powi(power))
    })
}

proptest! {
    // The scale has the least error there is, so what a drafter loses is what the format costs.
    #[test]
    fn no_other_scale_is_nearer(values in block()) {
        let bytes = nearest_q2_0(&values);
        let kept: f64 = (values.iter().zip(decoded(&bytes)))
            .map(|(&value, kept)| (f64::from(value) - f64::from(kept)).powi(2))
            .sum();
        let largest = values.iter().fold(0.0_f64, |most, &v| most.max(f64::from(v).abs()));
        let scales = (1..=2_000).map(|i| largest * f64::from(i) / 1_000.0);
        let least = (scales.flat_map(|scale| [scale, -scale]))
            .map(|scale| error(&values, scale))
            .fold(f64::INFINITY, f64::min);
        // Storing the scale in 16 bits moves it by at most 2^-11 of itself.
        let stored = values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / f64::from(1 << 21);
        prop_assert!(kept <= least + stored, "{kept} where {least} is possible");
    }

    // Weights that the format holds stay as they are.
    #[test]
    fn values_of_the_format_are_kept(levels in uniform32(any::<u16>()), scale in -1.0_f32..1.0) {
        let scale = f16::from_f32(scale).to_f32();
        let values: [f32; BLOCK] = std::array::from_fn(|i| {
            f32::from((levels[i / 2] >> (2 * (i % 2)) & 3).cast_signed() - 1) * scale
        });
        prop_assert_eq!(decoded(&nearest_q2_0(&values)), values);
    }
}

#[test]
fn zeros_stay_zeros() {
    assert_eq!(decoded(&nearest_q2_0(&[0.0; BLOCK])), [0.0; BLOCK]);
}

// The crew's pieces, however long the last, give what the blocks one by one give.
#[test]
fn a_matrix_rounds_as_its_blocks() {
    let (rows, cols) = (300, 512);
    let bytes = fixture::drawn(
        NumberFormat::Q8_0,
        rows,
        cols,
        &mut StdRng::seed_from_u64(7),
    );
    let mut values = vec![0.0; rows * cols];
    dequantize(NumberFormat::Q8_0, &bytes, &mut values).unwrap();
    let (blocks, _) = values.as_chunks::<BLOCK>();
    let want: Vec<u8> = blocks.iter().flat_map(nearest_q2_0).collect();
    let mut rounded = vec![0; want.len()];
    to_q2_0(WeightType::Q8_0, &bytes, &mut rounded).unwrap();
    assert_eq!(rounded, want);
}

#[test]
fn bytes_that_are_not_whole_blocks_are_refused() {
    // Q8_0's blocks hold 32 values: three of them are one and a half of Q2_0's.
    assert!(to_q2_0(WeightType::Q8_0, &[0; 3 * 34], &mut [0; 18]).is_err());
    assert!(to_q2_0(WeightType::Q8_0, &[0; 2 * 34], &mut [0; 36]).is_err());
    assert!(to_q2_0(WeightType::Q8_0, &[0; 2 * 34], &mut [0; 18]).is_ok());
}
