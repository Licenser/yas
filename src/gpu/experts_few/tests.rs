use super::super::tests::TOGETHER;
use super::{Launch, Sums, Tile};
use crate::gpu::fixture::some_of;
use crate::gpu::{Form, Gpu, GpuMatrix, Roundings, each_architecture, gpu_of};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Tokens of a matrix that the tiles multiply.
const TILED: usize = 40;

proptest! {
    /// A launch keeps each matrix with its place among the products and names its tokens' rows once,
    /// matrices of the most tokens first.
    #[test]
    fn launches_name_each_tokens_row_once(tokens in vec(1..40_u32, 1..200), step in 1..5_usize) {
        let mut to = 0;
        let tiles: Vec<Tile> = (0..)
            .zip(&tokens)
            .map(|(matrix, &tokens)| {
                to += tokens;
                Tile { matrix, x: 0, to: to - tokens, first: 0, tokens, kind: 0 }
            })
            .collect();
        let launch = Launch::of(tiles.clone(), |row| row * step);
        prop_assert!(launch.tiles.is_sorted_by_key(|tile| std::cmp::Reverse(tile.tokens)));
        let mut named = vec![0; launch.rows.len()];
        for tile in &launch.tiles {
            let given = tiles[usize::try_from(tile.matrix).unwrap()];
            prop_assert_eq!(Tile { first: 0, ..*tile }, given);
            for i in 0..tile.tokens {
                let at = (tile.first + i) as usize;
                prop_assert_eq!(launch.rows[at] as usize, (tile.to + i) as usize * step);
                named[at] += 1;
            }
        }
        prop_assert!(named.iter().all(|&times| times == 1));
    }
}

/// The types of which `gpu` multiplies some experts' `sums` in these launches.
fn taken(gpu: &Gpu, sums: Sums) -> Vec<NumberFormat> {
    let kernels = match sums {
        Sums::Halves => &gpu.experts_few.halves,
        Sums::Single | Sums::Grouped => &gpu.experts_few.int8,
    };
    let taken = |kind| kernels[WeightType::of(kind).unwrap() as usize].is_some();
    TOGETHER.into_iter().filter(|&kind| taken(kind)).collect()
}

/// The bits of the products of matrices of `kinds` with the first `picks` tokens of [`TILED`] each, and
/// those that the tiles give all of them.
fn few_and_tiled(
    (gpu, sums): (&Gpu, Sums),
    kinds: &[NumberFormat],
    (rows, cols): (usize, usize),
    picks: &[Index],
    seed: u64,
) -> [Vec<Vec<u32>>; 2] {
    let mut rng = StdRng::seed_from_u64(seed);
    let dims = [cols as u64, rows as u64];
    let matrix = |&kind: &NumberFormat| {
        let bytes = drawn(kind, rows, cols, &mut rng);
        gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
            .unwrap()
    };
    let on: Vec<GpuMatrix> = kinds.iter().map(matrix).collect();
    let on: Vec<&GpuMatrix> = on.iter().collect();
    let x: Vec<f32> = (0..TILED * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let form = match sums {
        Sums::Halves => Form::Half,
        Sums::Single | Sums::Grouped => Form::Int8(Roundings::taken_by(on.iter().copied())),
    };
    let x = gpu.upload(&x).unwrap();
    let x = gpu.token_rows(&x.slice(..), cols, TILED, form).unwrap();
    // Each matrix reads the tokens' rows from one of its own on.
    let listed: Vec<u32> = (0..on.len())
        .flat_map(|m| (0..TILED).map(move |i| u32::try_from((i + m) % TILED).unwrap()))
        .collect();
    let of = |picks: &[usize]| -> Vec<Vec<u32>> {
        let spans: Vec<(usize, usize)> = (0..).step_by(TILED).zip(picks.iter().copied()).collect();
        let mut out = gpu.zeros(listed.len() * rows).unwrap();
        gpu.grouped(&on, &spans, &x, Some(&listed), &mut out)
            .unwrap();
        let out = gpu.download(&out).unwrap();
        let bits = |&(first, take): &(usize, usize)| {
            (out[first * rows..(first + take) * rows].iter())
                .map(|v| v.to_bits())
                .collect()
        };
        spans.iter().map(bits).collect()
    };
    let most = |matrix: &GpuMatrix| {
        (1..TILED)
            .rfind(|&tokens| gpu.few_of(sums, matrix, tokens).is_some())
            .unwrap_or(0)
    };
    let few: Vec<usize> = on
        .iter()
        .zip(picks)
        .map(|(matrix, pick)| pick.index(most(matrix) + 1))
        .collect();
    [of(&few), of(&vec![TILED; on.len()])]
}

/// Matrices of any types with a few tokens each give the floats that the tiles give them among more.
#[track_caller]
fn assert_as_tiled(few: &[Vec<u32>], tiled: &[Vec<u32>], kinds: &[NumberFormat]) {
    for ((few, tiled), kind) in few.iter().zip(tiled).zip(kinds) {
        assert_eq!(few, &tiled[..few.len()], "{kind:?}");
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Matrices of any types that a few int8 tokens each read give the floats of the tiles, whatever rows
    /// the last block takes and wherever the columns end.
    #[test]
    fn int8_products_are_the_tiles(
        architecture in some_of(
            (each_architecture().iter())
                .filter(|gpu| !taken(gpu, Sums::Grouped).is_empty())
                .map(Gpu::architecture)
                .collect(),
        ),
        places in vec((any::<Index>(), any::<Index>()), 1..12),
        rows in 1..300_usize,
        cols in select(vec![256_usize, 512, 640, 768, 2048, 2304, 4096]),
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let taken = taken(gpu, Sums::Grouped).into_iter();
        let taken: Vec<_> = taken.filter(|kind| cols.is_multiple_of(kind.layout().block)).collect();
        let (kinds, picks): (Vec<_>, Vec<_>) =
            places.iter().map(|(kind, pick)| (*kind.get(&taken), *pick)).unzip();
        let [few, tiled] = few_and_tiled((gpu, Sums::Grouped), &kinds, (rows, cols), &picks, seed);
        assert_as_tiled(&few, &tiled, &kinds);
    }

    /// The same of f16 tokens and the f16 tiles.
    #[test]
    fn f16_products_are_the_f16_tiles(
        architecture in some_of(
            (each_architecture().iter())
                .filter(|gpu| !taken(gpu, Sums::Halves).is_empty())
                .map(Gpu::architecture)
                .collect(),
        ),
        places in vec((any::<Index>(), any::<Index>()), 1..12),
        rows in 1..300_usize,
        cols in select(vec![256_usize, 512, 2304, 2560]),
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let taken = taken(gpu, Sums::Halves);
        let (kinds, picks): (Vec<_>, Vec<_>) =
            places.iter().map(|(kind, pick)| (*kind.get(&taken), *pick)).unzip();
        let [few, tiled] = few_and_tiled((gpu, Sums::Halves), &kinds, (rows, cols), &picks, seed);
        assert_as_tiled(&few, &tiled, &kinds);
    }
}
