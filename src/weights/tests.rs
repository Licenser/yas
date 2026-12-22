use super::plan::Plan;
use super::{LowRank, Weights, read_in};
use crate::deepseek41::fixture::Reference;
use crate::experts::placement::{Cut, plan_weights};
use crate::gpu::{Gpu, Ordinal, each_architecture, in_turn};
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::products::of_each;
use half::bf16;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Small integers, whose products and sums f32 holds exactly in any order.
fn integer(i: usize) -> f32 {
    [-3.0, 1.0, 4.0, -1.0, 5.0, -2.0, 6.0][i % 7]
}

#[test]
fn weights_on_the_gpu_give_the_hosts_products() {
    for gpu in in_turn() {
        let (rows, cols) = (300, 64);
        let bytes: Vec<u8> = (0..rows * cols)
            .flat_map(|i| bf16::from_f32(integer(i * 5)).to_le_bytes())
            .collect();
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(NumberFormat::BF16, &dims, &bytes).unwrap();
        let on_gpu = Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap());
        let host = Weights::Host(Resident::copy(matrix));
        assert_eq!((on_gpu.rows(), on_gpu.cols()), (rows, cols));
        assert_eq!((host.rows(), host.cols()), (rows, cols));
        let shown = format!("{on_gpu:?}");
        assert!(
            shown.contains("rows: 300") && shown.contains("cols: 64"),
            "{shown}"
        );
        for tokens in [1, 3, 9] {
            let x: Vec<f32> = (0..tokens * cols).map(|i| integer(i * 3 + 1)).collect();
            let mut want = vec![0.0; tokens * rows];
            let mut got = vec![f32::NAN; tokens * rows];
            host.apply(&x, &mut want);
            on_gpu.apply(&x, &mut got);
            assert_eq!(got, want, "{tokens} tokens");
        }
    }
}

/// Tokens on a GPU get the host's products whether the weights are in memory, on that GPU or on
/// another: another device where there is one.
#[test]
fn tokens_on_a_gpu_are_multiplied_wherever_the_weights_are() {
    for gpu in in_turn() {
        let (rows, cols) = (300, 64);
        let bytes = weights(rows, cols, 0);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(NumberFormat::BF16, &dims, &bytes).unwrap();
        let devices = Gpu::count().unwrap();
        let this = gpu.ordinal();
        let other = Gpu::new(
            (0..devices)
                .map(Ordinal)
                .find(|o| *o != this)
                .unwrap_or(this),
        )
        .unwrap();
        let all = [
            Weights::Host(Resident::copy(matrix)),
            Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap()),
            Weights::Gpu(&other, other.matrix(&matrix).unwrap()),
        ];
        for tokens in [1, 3, 9] {
            let x: Vec<f32> = (0..tokens * cols).map(|i| integer(i * 3 + 1)).collect();
            let mut want = vec![0.0; tokens * rows];
            all[0].apply(&x, &mut want);
            let on_gpu = gpu.upload(&x).unwrap();
            for weights in &all {
                let got = weights.apply_on_gpu(gpu, &on_gpu).unwrap();
                assert_eq!(
                    gpu.download(&got).unwrap(),
                    want,
                    "{tokens} tokens, {weights:?}"
                );
            }
        }
    }
}

/// `rows` × `cols` BF16 weights of small integers, from `seed` on.
fn weights(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|i| bf16::from_f32(integer(i * 5 + seed)).to_le_bytes())
        .collect()
}

#[test]
fn mapped_weights_read_in_multiply_as_before_and_others_stay() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let names = [
            "blk.0.attn_q_a.weight",
            "blk.1.ffn_down_shexp.weight",
            "output.weight",
        ];
        let matrices = names.map(|name| tiny.matrix(name));
        let mut all: Vec<Weights> = matrices.iter().map(|m| Weights::Mapped(*m)).collect();
        all.push(Weights::Gpu(gpu, gpu.matrix(&matrices[0]).unwrap()));
        read_in(tiny.gguf(), all.iter_mut()).unwrap();
        assert!(matches!(all[3], Weights::Gpu(..)));
        for (weights, matrix) in all.iter().zip(&matrices) {
            assert!(matches!(weights, Weights::Host(_)), "{weights:?}");
            let x: Vec<f32> = (0..2 * matrix.cols()).map(integer).collect();
            // The products are equal bit for bit, as the same kernel multiplies the same rows.
            let (mut want, mut got) = (
                vec![0.0; 2 * matrix.rows()],
                vec![f32::NAN; 2 * matrix.rows()],
            );
            matrix.apply(&x, &mut want);
            weights.apply(&x, &mut got);
            assert_eq!(got, want);
        }
    }
}

#[test]
#[should_panic(expected = "placed")]
fn mapped_weights_do_not_multiply() {
    let bytes = weights(1, 2, 0);
    let mapped = Weights::Mapped(Matrix::new(NumberFormat::BF16, &[2, 1], &bytes).unwrap());
    mapped.apply(&[1.0, 2.0], &mut [0.0]);
}

/// `count` small integers drawn from `rng`, whose products and sums f32 holds exactly.
fn integers(count: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut draw = || f32::from(rng.random_range(-2_i8..=2));
    (0..count).map(|_| draw()).collect()
}

/// `values` as the bytes of a BF16 matrix.
fn halves(values: &[f32]) -> Vec<u8> {
    let halves = values.iter().map(|&value| bf16::from_f32(value));
    halves.flat_map(bf16::to_le_bytes).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Changed weights give the products of the matrix that is the sum of both, for any shape, rank
    /// and count of tokens, wherever the weights and the change lie, alone and beside others that
    /// read the same tokens.
    #[test]
    fn changed_weights_multiply_as_the_sum_of_both(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        (rows, cols) in (1_usize..200, select(vec![32_usize, 96, 256])),
        rank in 1_usize..40,
        // The longest of many rows are multiplied in tiles.
        tokens in prop_oneof![4 => 1_usize..10, 3 => 10_usize..80, 1 => 1024_usize..1032],
        seed in any::<u64>(),
    ) {
        let rng = &mut StdRng::seed_from_u64(seed);
        let base = integers(rows * cols, rng);
        let (down, up) = (integers(rank * cols, rng), integers(rows * rank, rng));
        let x = integers(tokens * cols, rng);
        let mut want = Vec::with_capacity(tokens * rows);
        for x in x.chunks_exact(cols) {
            let dot = |row: &[f32], x: &[f32]| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
            let low: Vec<f32> = down.chunks_exact(cols).map(|row| dot(row, x)).collect();
            let both = base.chunks_exact(cols).zip(up.chunks_exact(rank));
            want.extend(both.map(|(base, up)| dot(base, x) + dot(up, &low)));
        }
        let bytes = halves(&base);
        let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
        let matrix = Matrix::new(NumberFormat::BF16, &dims, &bytes).unwrap();
        let change = || LowRank::new(rows, cols, &down, &up).unwrap();
        let on_gpu = || Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap());
        let mut whole = on_gpu().changed(change());
        whole.place_change(Some(gpu)).unwrap();
        prop_assert!(whole.is_on(gpu) && whole.matrix_on(gpu).is_none());
        let all = [
            Weights::Host(Resident::copy(matrix)).changed(change()),
            on_gpu().changed(change()),
            whole,
        ];
        let there = gpu.upload(&x).unwrap();
        for weights in &all {
            let mut got = vec![f32::NAN; want.len()];
            weights.apply(&x, &mut got);
            prop_assert_eq!(&got, &want, "{:?}", weights);
            let got = weights.apply_on_gpu(gpu, &there).unwrap();
            prop_assert_eq!(&gpu.download(&got).unwrap(), &want, "on the GPU, {:?}", weights);
        }
        let plain = on_gpu();
        let alone = gpu.download(&plain.apply_on_gpu(gpu, &there).unwrap()).unwrap();
        let [first, second] = of_each(gpu, [&all[2], &plain], (&there).into()).unwrap();
        prop_assert_eq!(gpu.download(&first).unwrap(), want, "beside another");
        prop_assert_eq!(gpu.download(&second).unwrap(), alone, "unchanged");
    }
}

/// A change goes where its weights are placed: onto a GPU, or into memory without one.
#[test]
fn a_change_is_placed_with_its_weights() {
    let tiny = Reference::open("tiny.gguf");
    let matrix = tiny.matrix("blk.0.attn_q_a.weight");
    let (rows, cols) = (matrix.rows(), matrix.cols());
    for gpu in in_turn() {
        for on in [Some(gpu), None] {
            let change = LowRank::new(rows, cols, &vec![1.0; cols], &vec![1.0; rows]).unwrap();
            let mut weights = [Weights::Mapped(matrix).changed(change)];
            let mut plan = Plan::new(tiny.gguf());
            let planned = plan_weights(&mut plan, on, &mut weights, Cut::Rows).unwrap();
            planned.settle(&mut plan.read().unwrap());
            let [weights] = weights;
            assert_eq!(weights.is_on(gpu), on.is_some());
            let x: Vec<f32> = (0..cols).map(integer).collect();
            let mut want = vec![0.0; rows];
            matrix.apply(&x, &mut want);
            let sum: f32 = x.iter().sum();
            let mut got = vec![f32::NAN; rows];
            weights.apply(&x, &mut got);
            for (got, want) in got.iter().zip(want) {
                assert!((got - want - sum).abs() < 1e-3, "{got} for {want} + {sum}");
            }
        }
    }
}
