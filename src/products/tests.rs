use super::of_each;
use crate::gpu::each_architecture;
use crate::gpu::{Slice, Tokens};
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use crate::weights::{LowRank, Weights};
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Values a row of the matrices reads: a whole number of every type's blocks.
const COLS: usize = 512;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Matrices that read the same tokens give the bits each gives alone, whatever their types,
    /// their rows and the count of tokens, with and without the tokens' int8 rows, also where one
    /// lies in memory.
    #[test]
    fn matrices_reading_the_same_tokens_give_what_each_gives_alone(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        kinds in (
            select(vec![[NumberFormat::Q8_0; 2], [NumberFormat::Q4_K; 2], [NumberFormat::IQ2_XXS; 2], [NumberFormat::BF16; 2]]),
            select(vec![NumberFormat::Q8_0, NumberFormat::Q4_K, NumberFormat::BF16]),
            any::<bool>(),
        ).prop_map(|([a, b], other, mixed)| [a, b, if mixed { other } else { a }]),
        rows in [1_usize..40, 1_usize..40, 1_usize..40],
        tokens in prop_oneof![1_usize..10, 10_usize..80],
        (given, in_memory) in any::<(bool, bool)>(),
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
        let tokens = if given { Tokens::Rounded(&x, &rounded) } else { Tokens::Floats(&x) };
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
