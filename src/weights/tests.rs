use super::{Weights, read_in};
use crate::deepseek41::fixture::Reference;
use crate::gguf::GgmlType;
use crate::gpu::{Gpu, Ordinal, in_turn};
use crate::matrix::{Matrix, Resident};
use half::bf16;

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
        let matrix = Matrix::new(GgmlType::BF16, &dims, &bytes).unwrap();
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
        let matrix = Matrix::new(GgmlType::BF16, &dims, &bytes).unwrap();
        let devices =
            usize::try_from(cudarc::driver::result::device::get_count().unwrap()).unwrap();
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
    let mapped = Weights::Mapped(Matrix::new(GgmlType::BF16, &[2, 1], &bytes).unwrap());
    mapped.apply(&[1.0, 2.0], &mut [0.0]);
}
