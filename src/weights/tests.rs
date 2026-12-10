use super::Weights;
use crate::gguf::GgmlType;
use crate::gpu::Gpu;
use crate::matrix::Matrix;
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
    let host = Weights::Host(matrix);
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
