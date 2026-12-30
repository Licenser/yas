use super::{Reads, forms, launches, of_each, shared};
use crate::gpu::each_architecture;
use crate::gpu::{Formed, Forms, Gpu, HALF_MATRICES, Roundings, Slice, Tokens, own_with_stand_ins};
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use crate::quant::{Rounding, WeightType};
use crate::weights::{LowRank, Weights};
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Values a row of the matrices reads: a whole number of every type's blocks.
const COLS: usize = 512;

/// Int8 matrices of a type share a launch for a few tokens, those that multiply in f16 share theirs, and
/// launches the rows of a rounding that several of them read.
#[test]
fn matrices_share_launches_and_rounded_rows() {
    let [q8, q6, rotated] = [WeightType::Q8_0, WeightType::Q6_K, WeightType::S8_K].map(Reads::Int8);
    let (halves, floats) = (Reads::Halves, Reads::Floats);
    let plain = Some(Rounding::Plain);
    for (reads, tokens, places, rounding) in [
        (vec![q8, floats, q8], 1, vec![vec![0, 2], vec![1]], None),
        (
            vec![q8, floats, q6],
            1,
            vec![vec![0], vec![1], vec![2]],
            plain,
        ),
        (vec![q8, rotated], 1, vec![vec![0], vec![1]], None),
        (vec![q8, q8], 100, vec![vec![0], vec![1]], plain),
        (vec![floats, floats], 1, vec![vec![0], vec![1]], None),
        (
            vec![rotated, halves, halves, floats, halves],
            5000,
            vec![vec![0], vec![1, 2, 4], vec![3]],
            None,
        ),
        (
            vec![halves; HALF_MATRICES + 1],
            5000,
            vec![(0..HALF_MATRICES).collect(), vec![HALF_MATRICES]],
            None,
        ),
    ] {
        let launches = launches(&reads, tokens);
        assert_eq!(shared(&launches), Roundings::among(rounding), "{reads:?}");
        let got: Vec<_> = launches.into_iter().map(|launch| launch.places).collect();
        assert_eq!(got, places, "{reads:?}");
    }
}

/// Matrices that multiply many tokens in f16 in one launch give the bits each gives alone, whatever
/// their types and with tiles of rows cut short, from tokens in f32, with f16 and in the forms they read; fewer
/// tokens too where the GPU may, with float matrices that would take tiles beside one that takes rows.
#[test]
fn matrices_in_one_f16_launch_give_what_each_gives_alone() {
    let gpus: Vec<&Gpu> = each_architecture().iter().collect();
    matrices_give_what_each_gives_alone(&gpus, [130, 4, 256, 1], 1030);
    for own in own_with_stand_ins() {
        let own = own.with_f16_products(true);
        matrices_give_what_each_gives_alone(&[&own], [1400, 4, 1400, 40], 100);
    }
}

/// Checks on `gpus` that a float matrix of each of the first, third and fourth of `rows` rows and a `Q8_0` one of the
/// second give with `tokens` tokens the bits each gives alone, the tokens given in f32, with f16 and in the forms they read.
fn matrices_give_what_each_gives_alone(gpus: &[&Gpu], rows: [usize; 4], tokens: usize) {
    let mut rng = StdRng::seed_from_u64(23);
    let kinds = [
        NumberFormat::BF16,
        NumberFormat::Q8_0,
        NumberFormat::F16,
        NumberFormat::BF16,
    ];
    let bytes = [0, 1, 2, 3].map(|i| drawn(kinds[i], rows[i], COLS, &mut rng));
    let x: Vec<f32> = (0..tokens * COLS)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    for &gpu in gpus {
        let matrices = [0, 1, 2, 3].map(|i| {
            let dims = [COLS, rows[i]].map(|n| u64::try_from(n).unwrap());
            Weights::Gpu(
                gpu,
                gpu.matrix(&Matrix::new(kinds[i], &dims, &bytes[i]).unwrap())
                    .unwrap(),
            )
        });
        let x = gpu.upload(&x).unwrap();
        let alone = matrices.each_ref().map(|matrix| {
            gpu.download(&matrix.apply_on_gpu(gpu, &x).unwrap())
                .unwrap()
        });
        let both = Formed::of(gpu, &x, COLS, Forms::FLOATS | Forms::HALVES);
        let read = Formed::of(gpu, &x, COLS, forms(gpu, &matrices.each_ref(), tokens));
        for tokens in [Tokens::Floats(&x), both.tokens(), read.tokens()] {
            let got = of_each(gpu, matrices.each_ref(), tokens).unwrap();
            for (i, (got, alone)) in got.iter().zip(&alone).enumerate() {
                assert!(gpu.download(got).unwrap() == *alone, "matrix {i}");
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Matrices that read the same tokens give the bits each gives alone, whatever their types,
    /// their rows and the count of tokens, the tokens given in f32, with their int8 rows or in the
    /// forms the matrices read alone, also where one lies in memory.
    #[test]
    fn matrices_reading_the_same_tokens_give_what_each_gives_alone(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        kinds in prop::array::uniform3(select(vec![
            NumberFormat::Q8_0, NumberFormat::Q4_K, NumberFormat::IQ2_XXS, NumberFormat::S8_K, NumberFormat::BF16,
            NumberFormat::MXFP8, NumberFormat::HC8,
        ])),
        rows in [1_usize..40, 1_usize..40, 1_usize..40],
        tokens in prop_oneof![1_usize..10, 10_usize..80],
        given in 0..3,
        in_memory in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = [0, 1, 2].map(|i| drawn(kinds[i], rows[i], COLS, &mut rng));
        let matrices = [0, 1, 2].map(|i| {
            let dims = [COLS, rows[i]].map(|n| u64::try_from(n).unwrap());
            let matrix = Matrix::new(kinds[i], &dims, &bytes[i]).unwrap();
            if in_memory && i == 1 {
                Weights::Host(Resident::copy(matrix))
            } else {
                Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap())
            }
        });
        let x: Vec<f32> = (0..tokens * COLS).map(|_| rng.random_range(-1.0..1.0)).collect();
        let x = gpu.upload(&x).unwrap();
        let rounded = gpu.rounded_to_int8(&x, COLS).unwrap();
        let formed = Formed::of(gpu, &x, COLS, forms(gpu, &matrices.each_ref(), tokens));
        let tokens = match given {
            0 => Tokens::Floats(&x),
            1 => Tokens::Rounded(&x, &rounded),
            _ => formed.tokens(),
        };
        let bits = |out: &Slice<f32>| gpu.download(out).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let got = of_each(gpu, matrices.each_ref(), tokens).unwrap();
        for (i, (matrix, got)) in matrices.iter().zip(&got).enumerate() {
            let alone = matrix.apply_on_gpu(gpu, &x).unwrap();
            prop_assert_eq!(bits(got), bits(&alone), "matrix {}", i);
        }
    }

    /// A changed matrix of any type gives its own products, in int8 where it multiplies so, with the
    /// change's added, alone and beside another that reads the same tokens.
    #[test]
    fn a_change_adds_to_the_products_of_its_matrix(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        kind in select(vec![NumberFormat::Q8_0, NumberFormat::Q6_K, NumberFormat::Q4_K, NumberFormat::IQ2_XXS, NumberFormat::F16]),
        rows in 1_usize..40,
        rank in 1_usize..9,
        tokens in prop_oneof![1_usize..10, 10_usize..80],
        seed in any::<u64>(),
    ) {
        let rng = &mut StdRng::seed_from_u64(seed);
        // Small integers, so the change's products are exact.
        let mut integers = |count: usize| -> Vec<f32> {
            (0..count).map(|_| f32::from(rng.random_range(-2_i8..=2))).collect()
        };
        let (down, up) = (integers(rank * COLS), integers(rows * rank));
        let x = integers(tokens * COLS);
        let bytes = drawn(kind, rows, COLS, rng);
        let dims = [COLS, rows].map(|n| u64::try_from(n).unwrap());
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let on_gpu = || Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap());
        let (plain, mut changed) = (on_gpu(), on_gpu().changed(LowRank::new(rows, COLS, &down, &up).unwrap()));
        changed.place_change(Some(gpu)).unwrap();
        let there = gpu.upload(&x).unwrap();
        let own = gpu.download(&plain.apply_on_gpu(gpu, &there).unwrap()).unwrap();
        let dot = |row: &[f32], x: &[f32]| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
        let change = x.as_chunks::<COLS>().0.iter().flat_map(|x| {
            let low: Vec<f32> = down.as_chunks::<COLS>().0.iter().map(|row| dot(row, x)).collect();
            up.chunks_exact(rank).map(|up| dot(up, &low)).collect::<Vec<_>>()
        });
        let want: Vec<f32> = own.iter().zip(change).map(|(own, change)| own + change).collect();
        let alone = changed.apply_on_gpu(gpu, &there).unwrap();
        prop_assert_eq!(gpu.download(&alone).unwrap(), want.clone(), "alone");
        let [first, second] = of_each(gpu, [&changed, &plain], (&there).into()).unwrap();
        prop_assert_eq!(gpu.download(&first).unwrap(), want, "beside another");
        prop_assert_eq!(gpu.download(&second).unwrap(), own, "unchanged");
    }
}
