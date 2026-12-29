use super::Part;
use crate::model_files::NumberFormat;
use crate::quant::dequantize;
use crate::quant::fixture::drawn_nvfp4;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// The levels of the codes: a sign over the FP4 (E2M1) values.
const LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The value of a scale byte: UE4M3, whose top bit counts for nothing and whose NaN stands for zero.
fn scale(byte: u8) -> f32 {
    let (exponent, fraction) = (i32::from(byte >> 3 & 0xF), f32::from(byte & 7) / 8.0);
    match (exponent, byte & 7) {
        (15, 7) => 0.0,
        (0, _) => fraction * 2_f32.powi(-6),
        _ => (1.0 + fraction) * 2_f32.powi(exponent - 7),
    }
}

/// Weight `at` of matrix `number` of `expert`, whose matrices are of `weights` weights, read by itself.
fn weight(expert: &[u8], weights: usize, number: usize, at: usize) -> f32 {
    let bytes = weights / 64 * 36;
    let held = &expert[number * bytes + at / 64 * 36..][..36];
    let (run, place) = (at % 64 / 16, at % 16);
    let code = held[4 + 8 * run + place % 8] >> (place / 8 * 4) & 0xF;
    let level = LEVELS[usize::from(code & 7)] * if code > 7 { -1.0 } else { 1.0 };
    let whole = expert[3 * bytes + 4 * number..].first_chunk().unwrap();
    level * (scale(held[run]) * f32::from_le_bytes(*whole))
}

proptest! {
    /// The blocks of each matrix of an expert decode to the weights that its bytes hold.
    #[test]
    fn blocks_hold_the_weights_of_an_expert(
        shape in [1_usize..4, 1_usize..4].prop_map(|runs| runs.map(|n| 128 * n)),
        seed in any::<u64>(),
    ) {
        let expert = drawn_nvfp4(shape, &mut StdRng::seed_from_u64(seed));
        let weights = shape[0] * shape[1];
        for (number, part) in Part::of_expert(shape).unwrap().into_iter().enumerate() {
            let mut blocks = vec![0; part.size()];
            part.lay(&expert, &mut blocks);
            let mut values = vec![0.0; weights];
            dequantize(NumberFormat::NVFP4, &blocks, &mut values).unwrap();
            let want: Vec<f32> = (0..weights).map(|at| weight(&expert, weights, number, at)).collect();
            prop_assert_eq!(values, want, "matrix {}", number);
        }
    }
}

/// Rows that are not whole blocks have no such matrices.
#[test]
fn an_expert_is_of_whole_blocks() {
    assert!(Part::of_expert([128, 256]).is_some());
    for shape in [[64, 256], [128, 200], [0, 128]] {
        assert_eq!(Part::of_expert(shape), None);
    }
}
