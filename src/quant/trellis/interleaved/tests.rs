use super::{Interleaved, RUN};
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn_interleaved;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Rows picked from the interleaved words are the blocks they were written from, also of a last group of fewer rows.
    #[test]
    fn rows_come_out_of_the_interleaved_words_as_blocks(
        (rows, runs) in (1_usize..90, 1_usize..13),
        from in any::<prop::sample::Index>(),
        seed in any::<u64>(),
    ) {
        for (kind, levels) in [(NumberFormat::T4_K, 32), (NumberFormat::T5_K, 64)] {
            let mut rng = StdRng::seed_from_u64(seed);
            let [blocks, held] = drawn_interleaved(kind, [rows, runs], &mut rng);
            let float = |at: usize| f32::from_le_bytes(*blocks[at..].first_chunk().unwrap());
            let table = [float(levels), float(levels + 4)];
            let of = Interleaved::new(blocks[..levels].to_vec(), table, [rows, runs]).unwrap();
            prop_assert_eq!((of.kind(), of.shape(), of.size()), (kind, [rows, runs * RUN], held.len()));
            let from = from.index(rows);
            let (first, last) = blocks.split_at(from * runs * kind.layout().bytes);
            prop_assert!(of.blocks(&held, &[from..rows, 0..from]) == [last, first].concat());
        }
    }
}

/// A table whose levels take more than 7 bits, or a middle or unit that none has, is refused, and so is a shape without
/// a whole group of rows.
#[test]
fn tables_that_do_not_multiply_are_refused() {
    let of = |levels: Vec<u8>, table, shape| Interleaved::new(levels, table, shape).is_some();
    let sound = [60.0, 0.001];
    assert!(of(vec![127; 32], sound, [3, 12]) && of(vec![0; 64], sound, [1, 256]));
    assert!(!of(vec![128; 32], sound, [3, 12]));
    assert!(!of(vec![0; 16], sound, [3, 12]) && !of(vec![0; 128], sound, [3, 12]));
    for table in [
        [-1.0, 1.0],
        [128.0, 1.0],
        [f32::NAN, 1.0],
        [60.0, 0.0],
        [60.0, f32::INFINITY],
    ] {
        assert!(!of(vec![0; 32], table, [3, 12]), "{table:?}");
    }
    for shape in [[0, 12], [3, 0], [3, 257], [usize::MAX, 12]] {
        assert!(!of(vec![0; 32], sound, shape), "{shape:?}");
    }
}
