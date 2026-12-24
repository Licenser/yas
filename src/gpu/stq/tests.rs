use super::{CHUNK, MOST_PARTS, StqKernels};
use crate::gpu::GpuMatrix;
use crate::gpu::fixture::each_architecture;
use crate::matrix::Matrix;
use crate::quant::TURNED;
use crate::quant::fixture::drawn_stq;
use crate::quant::stq::{Rate, Stq};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// What a row of products that no matrix gives holds before and after.
const LEFT: f32 = 7.0;

fn rate() -> impl Strategy<Value = Rate> {
    select((0..=u8::MAX).filter_map(Rate::new).collect::<Vec<_>>())
}

/// The weights of a matrix of `rows` rows of `cols` whose `scales` are those of its columns, then of its rows.
fn decoded(rate: Rate, [rows, cols]: [usize; 2], [tiles, scales]: &[Vec<u8>; 2]) -> Vec<f32> {
    let (of_cols, of_rows) = scales.split_at(cols * size_of::<f16>());
    let mut weights = vec![0.0; rows * cols];
    let matrix = Stq::new(rate, [rows, cols], tiles, [of_rows, of_cols]).unwrap();
    matrix.decode(&mut weights);
    weights
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Matrices of any rates give the tokens listed for them, or else those at their own rows, the products of
    /// their decoded weights, but for the rounding of tokens and weights to f16, however their columns are split,
    /// and leave the rows of others alone.
    #[test]
    fn products_are_those_of_the_decoded_weights(
        sides in [1_usize..4, 1_usize..4],
        its in vec((rate(), 0_usize..3, 0_usize..45), 1..5),
        few in prop::option::of(1_usize..9),
        parts in 1..=MOST_PARTS,
        seed: u64,
    ) {
        let [rows, cols] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let count: usize = its.iter().map(|(_, gap, tokens)| gap + tokens).sum();
        let held = few.unwrap_or(count);
        let x: Vec<f32> = (0..held * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let listed: Option<Vec<u32>> = few.map(|few| {
            (0..count).map(|_| u32::try_from(rng.random_range(0..few)).unwrap()).collect()
        });
        let mut want = vec![LEFT; count * rows];
        let (mut drawn, mut spans, mut end) = (Vec::new(), Vec::new(), 0);
        for &(rate, gap, tokens) in &its {
            let parts = drawn_stq(1.0, rate, [cols, rows], rng);
            let weights = decoded(rate, [rows, cols], &parts);
            for row in end + gap..end + gap + tokens {
                let token = listed.as_ref().map_or(row, |listed| listed[row] as usize);
                let token = &x[token * cols..][..cols];
                for (out, weights) in want[row * rows..][..rows].iter_mut().zip(weights.chunks_exact(cols)) {
                    *out = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                }
            }
            drawn.push((rate, parts));
            spans.push((end + gap, tokens));
            end += gap + tokens;
        }
        for gpu in each_architecture() {
            let matrices: Vec<GpuMatrix> = (drawn.iter())
                .map(|(rate, [tiles, scales])| Matrix::stq(*rate, [cols, rows], tiles, scales).unwrap())
                .map(|matrix| gpu.matrix(&matrix).unwrap())
                .collect();
            let matrices: Vec<_> = matrices.iter().zip(spans.iter().copied()).collect();
            let mut out = gpu.upload(&vec![LEFT; count * rows]).unwrap();
            let on_gpu = gpu.upload(&x).unwrap();
            let kernels = StqKernels { gpu, functions: gpu.stq_kernels().unwrap() };
            let parts = Some(parts.min(cols / CHUNK));
            kernels.products(parts, &matrices, (&on_gpu, listed.as_deref()), &mut out).unwrap();
            let got = gpu.download(&out).unwrap();
            let mut end = 0;
            for &(first, tokens) in &spans {
                prop_assert!(got[end * rows..first * rows].iter().all(|&x| x == LEFT));
                for row in first..first + tokens {
                    let [got, want] = [&got, &want].map(|all| &all[row * rows..][..rows]);
                    let off: f32 = got.iter().zip(want).map(|(got, want)| (got - want).powi(2)).sum();
                    let all: f32 = want.iter().map(|want| want.powi(2)).sum();
                    prop_assert!(off.sqrt() < 1e-3 * all.sqrt(), "token {row}: off by {off} of {all}");
                }
                end = first + tokens;
            }
        }
    }
}
