use super::{Weights, read_in};
use crate::gguf::GgmlType;
use crate::gpu::Gpu;
use crate::matrix::{self, Matrix};
use half::bf16;
use std::sync::LazyLock;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// Small integers, whose products and sums f32 holds exactly in any order.
fn integer(i: usize) -> f32 {
    [-3.0, 1.0, 4.0, -1.0, 5.0, -2.0, 6.0][i % 7]
}

#[test]
fn weights_on_the_gpu_give_the_hosts_products() {
    let (rows, cols) = (300, 64);
    let bytes: Vec<u8> = (0..rows * cols)
        .flat_map(|i| bf16::from_f32(integer(i * 5)).to_le_bytes())
        .collect();
    let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
    let matrix = Matrix::new(GgmlType::BF16, &dims, &bytes).unwrap();
    let on_gpu = Weights::Gpu(&GPU, GPU.matrix(&matrix).unwrap());
    let host = Weights::Host(matrix::read_in(&[matrix]).unwrap().remove(0));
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

/// `rows` × `cols` BF16 weights of small integers, from `seed` on.
fn weights(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|i| bf16::from_f32(integer(i * 5 + seed)).to_le_bytes())
        .collect()
}

#[test]
fn mapped_weights_read_in_multiply_as_before_and_others_stay() {
    let shapes = [(3, 8), (5, 4), (2, 16)];
    let bytes: Vec<Vec<u8>> = (shapes.iter().enumerate())
        .map(|(i, &(rows, cols))| weights(rows, cols, i))
        .collect();
    let matrices: Vec<Matrix> = (shapes.iter().zip(&bytes))
        .map(|(&(rows, cols), bytes)| {
            let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
            Matrix::new(GgmlType::BF16, &dims, bytes).unwrap()
        })
        .collect();
    let mut all: Vec<Weights> = matrices.iter().map(|m| Weights::Mapped(*m)).collect();
    all.push(Weights::Gpu(&GPU, GPU.matrix(&matrices[0]).unwrap()));
    read_in(all.iter_mut()).unwrap();
    assert!(matches!(all[3], Weights::Gpu(..)));
    for (weights, matrix) in all.iter().zip(&matrices) {
        assert!(matches!(weights, Weights::Host(_)), "{weights:?}");
        let x: Vec<f32> = (0..2 * matrix.cols()).map(integer).collect();
        let (mut want, mut got) = (
            vec![0.0; 2 * matrix.rows()],
            vec![f32::NAN; 2 * matrix.rows()],
        );
        matrix.apply(&x, &mut want);
        weights.apply(&x, &mut got);
        assert_eq!(got, want);
    }
}

#[test]
#[should_panic(expected = "placed")]
fn mapped_weights_do_not_multiply() {
    let bytes = weights(1, 2, 0);
    let mapped = Weights::Mapped(Matrix::new(GgmlType::BF16, &[2, 1], &bytes).unwrap());
    mapped.apply(&[1.0, 2.0], &mut [0.0]);
}
