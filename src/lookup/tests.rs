use super::{Lookup, reading_ahead};
use crate::gguf::GgmlType;
use crate::gpu::{Gpu, Lane};
use crate::matrix::Matrix;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The roomiest GPU of each architecture the machine has.
static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(|| {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap();
    (ordinals
        .into_iter()
        .map(|ordinal| Gpu::new(ordinal).unwrap()))
    .collect()
});

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Looked-up rows are the table's own in the order named, a row named twice there twice, in
    /// memory and on a GPU by either lane, also where they are read ahead.
    #[test]
    fn looked_up_rows_are_the_tables_in_the_order_named(
        (width, table, rows) in (1_usize..70, 1_usize..40).prop_flat_map(|(width, rows)| (
            Just(width),
            vec(-100.0_f32..100.0, rows * width),
            vec(0..rows, 0..600),
        )),
    ) {
        let halves: Vec<f16> = table.iter().copied().map(f16::from_f32).collect();
        let bytes: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
        let dims = [width, table.len() / width].map(|n| n as u64);
        let table = Matrix::new(GgmlType::F16, &dims, &bytes).unwrap();
        let lookup = Lookup { index: 0, table: &table, rows: &rows };
        let want: Vec<f32> = rows
            .iter()
            .flat_map(|&row| &halves[row * width..][..width])
            .map(|half| half.to_f32())
            .collect();
        let mut got = vec![0.0; lookup.values()];
        reading_ahead(&[lookup], || lookup.decode(&mut got));
        prop_assert_eq!(&got, &want);
        for (gpu, lane) in GPUS.iter().flat_map(|gpu| [(gpu, Lane::Work), (gpu, Lane::Copies)]) {
            let on_gpu = lookup.on_gpu(gpu, lane).unwrap();
            prop_assert_eq!(&gpu.download(&on_gpu).unwrap(), &want);
        }
    }
}
