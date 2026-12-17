use super::of_each;
use crate::gguf::GgmlType;
use crate::gpu::{Gpu, Tokens};
use crate::matrix::{Matrix, Resident};
use crate::weights::Weights;
use cudarc::driver::CudaSlice;
use half::f16;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

/// The roomiest GPU of each architecture the machine has.
static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(|| {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap();
    (ordinals
        .into_iter()
        .map(|ordinal| Gpu::new(ordinal).unwrap()))
    .collect()
});

/// Values a row of the matrices reads: a whole number of every type's blocks.
const COLS: usize = 512;

/// Random blocks of `rows` rows of `kind`, their scales within ±1.
fn drawn(kind: GgmlType, rows: usize, rng: &mut StdRng) -> Vec<u8> {
    let layout = kind.layout().unwrap();
    let mut bytes = vec![0; rows * COLS / layout.block * layout.bytes];
    rng.fill(&mut bytes[..]);
    let scales: &[usize] = match kind {
        GgmlType::Q8_0 | GgmlType::IQ2_XXS | GgmlType::BF16 => &[0],
        GgmlType::Q4_K => &[0, 2],
        other => panic!("no scales known for {other:?}"),
    };
    for block in bytes.chunks_exact_mut(layout.bytes) {
        for &at in scales {
            let scale = rng.random_range(-1.0..1.0);
            let scale = match kind {
                GgmlType::BF16 => half::bf16::from_f32(scale).to_le_bytes(),
                _ => f16::from_f32(scale).to_le_bytes(),
            };
            block[at..at + 2].copy_from_slice(&scale);
        }
    }
    bytes
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Matrices that read the same tokens give the bits each gives alone, whatever their types,
    /// their rows and the count of tokens, with and without the tokens' int8 rows, also where one
    /// lies in memory.
    #[test]
    fn matrices_reading_the_same_tokens_give_what_each_gives_alone(
        gpu in (0..GPUS.len()).prop_map(|i| &GPUS[i]),
        kinds in (
            select(vec![[GgmlType::Q8_0; 2], [GgmlType::Q4_K; 2], [GgmlType::IQ2_XXS; 2], [GgmlType::BF16; 2]]),
            select(vec![GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::BF16]),
            any::<bool>(),
        ).prop_map(|([a, b], other, mixed)| [a, b, if mixed { other } else { a }]),
        rows in [1_usize..40, 1_usize..40, 1_usize..40],
        tokens in prop_oneof![1_usize..10, 10_usize..80],
        (given, in_memory) in any::<(bool, bool)>(),
        seed in any::<u64>(),
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = [0, 1, 2].map(|i| drawn(kinds[i], rows[i], &mut rng));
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
        let bits = |out: &CudaSlice<f32>| gpu.download(out).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let got = of_each(gpu, matrices.each_ref(), tokens).unwrap();
        for (i, (matrix, got)) in matrices.iter().zip(&got).enumerate() {
            let alone = matrix.apply_on_gpu(gpu, &x).unwrap();
            prop_assert_eq!(bits(got), bits(&alone), "matrix {}", i);
        }
    }
}
