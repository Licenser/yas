use super::{in_two_bits, rounded, rounded_weights};
use crate::matrix::{Matrix, Resident};
use crate::model_files::{NumberFormat, Order};
use crate::quant::rounding::to_q2_0;
use crate::quant::{WeightType, weave};
use crate::weights::{LowRank, Weights};
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// The first rows of a matrix of any type, in either order of its blocks, round to the bits that
    /// rounding those rows alone gives, where that saves memory.
    #[test]
    fn the_first_rows_round_as_they_do_alone_where_it_saves_memory(
        kind in select(WeightType::ALL),
        cols in select(vec![96_usize, 256, 768]),
        (rows, first) in (1_usize..12, 1_usize..12),
        planar in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let layout = kind.format().layout();
        prop_assume!(cols.is_multiple_of(layout.block));
        let row = cols / layout.block * layout.bytes;
        let mut stored = vec![0; rows * row];
        StdRng::seed_from_u64(seed).fill_bytes(&mut stored);
        let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
        let mut blocks = stored.clone();
        // Files hold MXFP4 alone in planar order.
        let matrix = if planar && kind == WeightType::MXFP4 {
            weave(&stored, &mut blocks);
            Matrix::ordered(Order::Planar, kind.format(), &dims, &stored).unwrap()
        } else {
            Matrix::new(kind.format(), &dims, &stored).unwrap()
        };
        let got = rounded(&matrix, first);
        let two_bits = NumberFormat::Q2_0.layout();
        let saves = cols.is_multiple_of(two_bits.block) && row > cols / two_bits.block * two_bits.bytes;
        prop_assert_eq!(got.is_some(), saves && first <= rows);
        if let Some(got) = got {
            let mut want = vec![0; first * cols / two_bits.block * two_bits.bytes];
            to_q2_0(kind, &blocks[..first * row], &mut want).unwrap();
            prop_assert!(got == want, "the first rows' bits");
            let placed = in_two_bits(&got, cols);
            prop_assert_eq!((placed.rows(), placed.cols()), (first, cols));
        }
    }
}

/// An output that a LoRA changes gives the rows below the change, whose products a draft adds itself;
/// one that is placed already gives none.
#[test]
fn a_changed_output_rounds_as_the_weights_below_its_change() {
    let (rows, cols) = (8, 64);
    let values = (0..512_u16).map(|at| (f32::from(at) * 0.37).sin());
    let bytes: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
    let dims = [cols as u64, rows as u64];
    let output = || Weights::Mapped(Matrix::new(NumberFormat::F32, &dims, &bytes).unwrap());
    let change = LowRank::new(rows, cols, &vec![2.0; cols], &vec![3.0; rows]).unwrap();
    let plain = rounded_weights(&output(), 4);
    assert!(plain.is_some());
    assert_eq!(rounded_weights(&output().changed(change), 4), plain);
    let placed = Weights::Host(Resident::copy(output().mapped().unwrap()));
    assert_eq!(rounded_weights(&placed, 4), None);
}
