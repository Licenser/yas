use super::{Form, Part, Planes};
use crate::model_files::NumberFormat;
use crate::quant::dequantize;
use crate::quant::fixture::{drawn_joint_q2, drawn_nvfp4};
use half::f16;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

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

/// The weight in row `row` and column `col` of a matrix of `shape` in planes, read by itself.
fn weight_in_planes(
    held: &[u8],
    [rows, cols]: [usize; 2],
    whole: f32,
    [row, col]: [usize; 2],
) -> f32 {
    let code = held[row * (cols / 2) + col / 2] >> (col % 2 * 4) & 0xF;
    let level = LEVELS[usize::from(code & 7)] * if code > 7 { -1.0 } else { 1.0 };
    let run = col / 16;
    let tile = (row / 128 * (cols / 64) + run / 4) * 512;
    let own = tile + row % 32 * 16 + row % 128 / 32 * 4 + run % 4;
    level * (scale(held[rows * cols / 2 + own]) * whole)
}

proptest! {
    /// The blocks of a matrix in planes decode to the weights that its bytes hold.
    #[test]
    fn blocks_hold_the_weights_of_a_matrix_in_planes(
        shape in [1_usize..4, 1_usize..4].prop_map(|runs| runs.map(|n| 128 * n)),
        whole in -1.0_f32..1.0,
        seed in any::<u64>(),
    ) {
        let planes = Planes::new(shape, whole).unwrap();
        let mut held = vec![0; planes.held().unwrap()];
        StdRng::seed_from_u64(seed).fill(&mut held[..]);
        let mut values = vec![0.0; shape[0] * shape[1]];
        dequantize(NumberFormat::NVFP4, &planes.blocks(&held), &mut values).unwrap();
        let places = (0..values.len()).map(|at| [at / shape[1], at % shape[1]]);
        let want: Vec<f32> = places.map(|at| weight_in_planes(&held, shape, whole, at)).collect();
        prop_assert_eq!(values, want);
    }

    /// The blocks of each matrix of an expert in `NVFP4` decode to the weights that its bytes hold.
    #[test]
    fn blocks_hold_the_weights_of_an_expert_in_nvfp4(
        shape in [1_usize..4, 1_usize..4].prop_map(|runs| runs.map(|n| 128 * n)),
        seed in any::<u64>(),
    ) {
        let expert = drawn_nvfp4(shape, &mut StdRng::seed_from_u64(seed));
        let weights = shape[0] * shape[1];
        for (number, part) in Part::of_expert(Form::Nvfp4, shape).unwrap().into_iter().enumerate() {
            let mut blocks = vec![0; part.size()];
            part.lay(&expert, &mut blocks);
            let mut values = vec![0.0; weights];
            dequantize(NumberFormat::NVFP4, &blocks, &mut values).unwrap();
            let want: Vec<f32> = (0..weights).map(|at| weight(&expert, weights, number, at)).collect();
            prop_assert_eq!(values, want, "matrix {}", number);
        }
    }
}

/// Weight `at` of row `row` of matrix `number` of `expert` in `Q2_0`, of `hidden` activations for tokens of `dim`
/// values, read by itself.
fn weight_of_2_bits(
    expert: &[u8],
    [hidden, dim]: [usize; 2],
    number: usize,
    [row, at]: [usize; 2],
) -> f32 {
    let turn = match number {
        2 => 2 * hidden * dim + row * hidden,
        _ => (2 * row + number) * dim,
    };
    let (weight, codes) = (turn + at, 3 * hidden * dim / 4);
    let level = expert[weight / 4] >> (2 * (weight % 4)) & 3;
    let scale = expert[codes + weight / 64 * 2..].first_chunk().unwrap();
    f16::from_le_bytes(*scale).to_f32() * (f32::from(level) - 1.0)
}

proptest! {
    /// The blocks of each matrix of an expert in `Q2_0` decode to the weights that its bytes hold.
    #[test]
    fn blocks_hold_the_weights_of_an_expert_in_2_bits(
        shape in [1_usize..4, 1_usize..4].prop_map(|runs| runs.map(|n| 64 * n)),
        seed in any::<u64>(),
    ) {
        let expert = drawn_joint_q2(shape, &mut StdRng::seed_from_u64(seed));
        for (number, part) in Part::of_expert(Form::Q2, shape).unwrap().into_iter().enumerate() {
            prop_assert_eq!(part.whole(), expert.len());
            let mut blocks = vec![0; part.size()];
            part.lay(&expert, &mut blocks);
            let [rows, cols] = part.shape();
            let mut values = vec![0.0; rows * cols];
            dequantize(part.kind(), &blocks, &mut values).unwrap();
            let of = |at| weight_of_2_bits(&expert, shape, number, [at / cols, at % cols]);
            let want: Vec<f32> = (0..rows * cols).map(of).collect();
            prop_assert_eq!(values, want, "matrix {}", number);
        }
    }
}

/// Rows that are not whole blocks have no such matrices.
#[test]
fn an_expert_is_of_whole_blocks() {
    for (form, shape, whole) in [
        (Form::Nvfp4, [128, 256], true),
        (Form::Nvfp4, [64, 256], false),
        (Form::Nvfp4, [128, 200], false),
        (Form::Nvfp4, [0, 128], false),
        (Form::Q2, [64, 256], true),
        (Form::Q2, [32, 256], false),
    ] {
        assert_eq!(
            Part::of_expert(form, shape).is_some(),
            whole,
            "{form:?} of {shape:?}"
        );
    }
}
