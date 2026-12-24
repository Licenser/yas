use super::{CHUNK, MOST_PARTS, StqKernels};
use crate::gpu::fixture::Each;
use crate::quant::TURNED;
use crate::quant::stq::{Rate, Stq};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

/// The bytes of a matrix, and how many tokens of others lie before its own.
#[derive(Clone, Debug)]
struct Drawn {
    rate: Rate,
    parts: [Vec<u8>; 3],
    gap: usize,
    tokens: usize,
}

impl Drawn {
    fn new(rate: Rate, [rows, cols]: [usize; 2], rng: &mut StdRng) -> Self {
        let bytes = rows * cols / 256 * rate.tile_bytes();
        let tiles = (0..bytes).map(|_| rng.random()).collect();
        let [row_scales, col_scales] = [rows, cols].map(|count| {
            let scales = (0..count).map(|_| f16::from_f32(rng.random_range(-2.0..2.0)));
            scales.flat_map(f16::to_le_bytes).collect()
        });
        let parts = [tiles, row_scales, col_scales];
        let (gap, tokens) = (rng.random_range(0..3), 0);
        Self {
            rate,
            parts,
            gap,
            tokens,
        }
    }

    fn matrix(&self, sides: [usize; 2]) -> Stq<'_> {
        let [tiles, row_scales, col_scales] = &self.parts;
        Stq::new(self.rate, sides, tiles, [row_scales, col_scales]).unwrap()
    }
}

/// What a row of products that no matrix gives holds before and after.
const LEFT: f32 = 7.0;

static KERNELS: LazyLock<Each<StqKernels>> =
    LazyLock::new(|| Each::new(|gpu| StqKernels::new(gpu).unwrap()));

fn rate() -> impl Strategy<Value = Rate> {
    select((0..=u8::MAX).filter_map(Rate::new).collect::<Vec<_>>())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Matrices of any rates give their own tokens the products of their decoded weights, but for the rounding
    /// of tokens and weights to f16, however their columns are split, and leave the rows of others alone.
    #[test]
    fn products_are_those_of_the_decoded_weights(
        sides in [1_usize..4, 1_usize..4],
        its in vec((rate(), 0_usize..45), 1..5),
        parts in 1..=MOST_PARTS,
        seed: u64,
    ) {
        let [rows, cols] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let drawn: Vec<Drawn> = (its.into_iter())
            .map(|(rate, tokens)| Drawn { tokens, ..Drawn::new(rate, [rows, cols], rng) })
            .collect();
        let count: usize = drawn.iter().map(|drawn| drawn.gap + drawn.tokens).sum();
        let x: Vec<f32> = (0..count * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut want = vec![LEFT; count * rows];
        let (mut spans, mut end) = (Vec::new(), 0);
        for drawn in &drawn {
            let span = end + drawn.gap..end + drawn.gap + drawn.tokens;
            end = span.end;
            let mut weights = vec![0.0; rows * cols];
            drawn.matrix([rows, cols]).decode(&mut weights);
            let its = span.start * rows..span.end * rows;
            let tokens = x[span.start * cols..span.end * cols].chunks_exact(cols);
            for (out, token) in want[its].chunks_exact_mut(rows).zip(tokens) {
                for (out, weights) in out.iter_mut().zip(weights.chunks_exact(cols)) {
                    *out = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                }
            }
            spans.push(span);
        }
        for kernels in KERNELS.each() {
            let gpu = kernels.gpu;
            let matrices: Vec<_> = (drawn.iter())
                .map(|drawn| kernels.matrix(&drawn.matrix([rows, cols])).unwrap())
                .collect();
            let matrices: Vec<_> = matrices.iter().zip(spans.iter().cloned()).collect();
            let mut out = gpu.upload(&vec![LEFT; count * rows]).unwrap();
            let on_gpu = gpu.upload(&x).unwrap();
            let parts = Some(parts.min(cols / CHUNK));
            kernels.products_in(parts, &matrices, &on_gpu, &mut out).unwrap();
            let got = gpu.download(&out).unwrap();
            let mut end = 0;
            for span in &spans {
                prop_assert!(got[end * rows..span.start * rows].iter().all(|&x| x == LEFT));
                for token in span.clone() {
                    let [got, want] = [&got, &want].map(|all| &all[token * rows..][..rows]);
                    let off: f32 = got.iter().zip(want).map(|(got, want)| (got - want).powi(2)).sum();
                    let all: f32 = want.iter().map(|want| want.powi(2)).sum();
                    prop_assert!(off.sqrt() < 1e-3 * all.sqrt(), "token {token}: off by {off} of {all}");
                }
                end = span.end;
            }
        }
    }
}
