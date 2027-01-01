use super::{BulkTiles, COPIED, MOST_LANES, fewest_rows};
use crate::backend::BulkBlock;
use crate::gpu::fixture::own_blackwell;
use crate::gpu::picked::PickedBy;
use crate::gpu::tests::{KINDS, rows_for};
use crate::gpu::{FEW_TOKENS, Gpu, GpuMatrix, Slice, TokenPicks, Way, int8_row_bytes};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

proptest! {
    /// Tiles share a block's threads out among their rows and fit in its shared memory, and only rows that a bulk copy
    /// does not take, or that are too wide for the memory, have none.
    #[test]
    fn tiles_fill_a_block_and_fit_in_its_memory(
        cols in (1..=128_usize).prop_map(|steps| steps * 128),
        row in 1..20_000_usize,
        warps in 1..10_000_usize,
        threads in select(vec![128_u32, 256]),
        stages in 2..=3_usize,
        times in 1..=2_usize,
        room in 0..=228_usize << 10,
    ) {
        let fewest = fewest_rows(threads);
        let rows = warps * fewest;
        let block = BulkBlock { threads, stages, times };
        if let Some(tiles) = BulkTiles::of(cols, row, block, room) {
            let (lanes, each) = (tiles.lanes as usize, tiles.rows as usize);
            prop_assert!((2 * times..=MOST_LANES).contains(&lanes) && lanes.is_power_of_two());
            prop_assert_eq!(lanes * each, threads as usize);
            prop_assert!((stages * each * row..=room).contains(&(tiles.shared as usize)));
            prop_assert!(tiles.take(rows) && (each * row).is_multiple_of(COPIED));
            prop_assert_eq!(tiles.over(rows) as usize, rows.div_ceil(each));
        } else {
            let least = stages * ((fewest * row).next_multiple_of(128) + 8);
            prop_assert!(!(fewest * row).is_multiple_of(COPIED) || least > room);
        }
    }
}

/// A matrix of `rows` rows of `cols` values of `kind`, drawn from `rng`, on `gpu`.
fn held(gpu: &Gpu, kind: NumberFormat, rows: usize, cols: usize, rng: &mut StdRng) -> GpuMatrix {
    let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
    let bytes = drawn(kind, rows, cols, rng);
    (gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())).unwrap()
}

/// `count` values within ±1.
fn values(count: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..count).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// The bits of the floats that `gpu` holds in `of`.
fn bits(gpu: &Gpu, of: &Slice<f32>) -> Vec<u32> {
    let floats = gpu.download(of).unwrap();
    floats.iter().map(|value| value.to_bits()).collect()
}

/// Asserts that `matrices` give `tokens` tokens in bulk the floats that they give with a warp to each row.
fn assert_as_by_warps(gpu: &Gpu, matrices: &[&GpuMatrix], tokens: usize, rng: &mut StdRng) {
    let (first, cols) = (matrices[0], matrices[0].cols());
    let x = gpu.upload(&values(tokens * cols, rng)).unwrap();
    let rounded = rows_for(gpu, matrices, &x, cols);
    let rounded = rounded.get(first.row_type().rounding());
    let ran = |way| {
        let outs = matrices
            .iter()
            .map(|matrix| gpu.zeros(tokens * matrix.rows()));
        let mut outs: Vec<_> = outs.map(Result::unwrap).collect();
        let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
        (gpu.one_row_products_by(way, matrices, rounded, tokens, &mut each)).unwrap();
        outs.iter().map(|out| bits(gpu, out)).collect::<Vec<_>>()
    };
    assert!(gpu.in_bulk(matrices).is_some(), "{first:?} in bulk");
    assert!(
        ran(Way::InBulk) == ran(Way::WarpARow),
        "{tokens} tokens of {matrices:?}"
    );
}

/// Matrices of every int8 type give a few tokens the same floats from copies of their rows in shared memory as from where
/// they lie, their last tiles whole or not.
#[test]
fn rows_copied_in_bulk_multiply_as_where_they_lie() {
    let Some(gpu) = own_blackwell() else {
        return;
    };
    let mut rng = StdRng::seed_from_u64(41);
    for &kind in &KINDS[1] {
        for cols in [256, 2304] {
            let on = [8, 264, 40].map(|rows| held(gpu, kind, rows, cols, &mut rng));
            for tokens in [1, 2, 3, 5, FEW_TOKENS] {
                assert_as_by_warps(gpu, &on.each_ref(), tokens, &mut rng);
            }
        }
    }
}

/// A block that refills each of its stages several times multiplies each tile once it has come.
#[test]
fn tiles_that_take_a_stage_in_turn_multiply_once_there() {
    let Some(gpu) = own_blackwell() else {
        return;
    };
    let mut rng = StdRng::seed_from_u64(42);
    let cols = 2048;
    for kind in [NumberFormat::Q8_0, NumberFormat::MXFP4] {
        let BulkBlock {
            threads, stages, ..
        } = gpu.counts().bulk;
        let fewest = fewest_rows(threads);
        let few = held(gpu, kind, fewest, cols, &mut rng);
        let (_, tiles) = gpu.in_bulk(&[&few]).unwrap();
        let taken = (2 * stages + 1) * (gpu.bulk_blocks(tiles) * tiles.rows) as usize;
        let many = held(gpu, kind, taken + fewest, cols, &mut rng);
        assert_as_by_warps(gpu, &[&many], 3, &mut rng);
    }
}

/// Matrices of two types that tokens pick from a table, some of them the same one, give the same floats from copies of
/// their rows in shared memory as from where they lie, in each run of the table.
#[test]
fn picks_copied_in_bulk_multiply_as_where_they_lie() {
    let Some(gpu) = own_blackwell() else {
        return;
    };
    let mut rng = StdRng::seed_from_u64(43);
    let (rows, cols, places, runs) = (328, 2048, 4, 2);
    let kinds = [NumberFormat::Q8_0, NumberFormat::Q5_K];
    let on: Vec<GpuMatrix> = (0..runs * places)
        .map(|place| held(gpu, kinds[place % 3 % 2], rows, cols, &mut rng))
        .collect();
    let on: Vec<&GpuMatrix> = on.iter().collect();
    let there: Vec<_> = on.iter().copied().map(Some).collect();
    let table = gpu.matrix_table(&there).unwrap();
    for (ids, tokens, per_row) in [
        (&[2, 0][..], 1, 2),
        (&[2, 0, 0, 3, 1, 0], 3, 2),
        (&[2, 0, 0, 3, 1, 0], 3, 1),
        (&[1; FEW_TOKENS], FEW_TOKENS, 1),
    ] {
        let count = ids.len();
        let x = gpu.upload(&values(count / per_row * cols, &mut rng));
        let rounded = rows_for(gpu, &on, &x.unwrap(), cols);
        let ids = gpu.upload(ids).unwrap();
        let picks = TokenPicks {
            ids: &ids,
            tokens,
            per_row,
            awaited: true,
            in_order: false,
        };
        for of in &table.kinds {
            let (bytes, block) = (of.bytes / rows, gpu.counts().bulk);
            let tiles = BulkTiles::of(cols, bytes, block, gpu.spread_shared).unwrap();
            let ran = |by| {
                let mut out = gpu.zeros(runs * count * rows).unwrap();
                let rounded: &Slice<u8> = rounded.get(of.kind.rounding());
                let read = (rounded, int8_row_bytes(cols));
                (gpu.launch_picked_by(by, (&table, of), picks, read, runs, &mut out)).unwrap();
                bits(gpu, &out)
            };
            assert!(
                ran(PickedBy::Bulk(tiles)) == ran(PickedBy::Rows),
                "{:?} for {tokens} tokens",
                of.kind
            );
        }
    }
}
