use super::cuda::{self, pooled};
use super::{
    Api, Architecture, Buffer, Bytes, Capability, CopyMemory, Download, FEW_TOKENS, Form, Gpu,
    GpuError, GpuMatrix, INLINE_FILLED, INLINE_PIECE, LANDING, MATRIX_ALIGN, MOST_MATRICES,
    Ordinal, Queue, SPAN_ALIGN, STAGE, Slice, Timing, TokenRows, Tokens, architecture,
    cuda_in_turn, each_architecture, fixture::alone, gpu_of, in_turn, int8_row_bytes, monotonic_ns,
    own_of_each_cuda_architecture, own_with_stand_ins, retrying,
};
use crate::backend::{Grouped, Levels, Many};
use crate::deepseek41::fixture::Reference;
use crate::gguf::GgmlType;
use crate::matrix::{Matrix, Region};
use crate::quant::fixture::drawn;
use crate::quant::{WeightType, int8};
use cudarc::driver::sys::{self, CUpointer_attribute};
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DriverError, result};
use half::f16;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ffi::CStr;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use std::{ptr, thread};

/// The types that hold floats, and those that hold int8 levels.
static KINDS: LazyLock<[Vec<GgmlType>; 2]> = LazyLock::new(|| {
    let all = WeightType::ALL.iter().copied();
    let (levels, floats): (Vec<_>, Vec<_>) = all.partition(|&kind| int8::product(kind).is_some());
    [floats, levels].map(|kinds| kinds.into_iter().map(WeightType::ggml).collect())
});

/// Pieces that take in all there is to copy.
const WHOLE: Bytes = Bytes(usize::MAX);

/// Copies of `matrices` within `spans` into `memory` of `gpu`, queued `piece` bytes at a time.
///
/// # Safety
///
/// As [`Gpu::lay_within`].
unsafe fn copied_within(
    gpu: &Gpu,
    spans: &[&[u8]],
    matrices: &[Matrix],
    memory: &mut CopyMemory,
    piece: Bytes,
) -> Vec<GpuMatrix> {
    // SAFETY: as the caller ensures.
    let mut arriving = unsafe { gpu.lay_within(spans, matrices, memory) }.unwrap();
    let mut left = spans.iter().map(|span| span.len()).sum();
    while !arriving.is_queued() {
        let queued = gpu.queue_piece(&mut arriving, memory, piece).unwrap();
        assert_eq!(queued, piece.min(Bytes(left)));
        left -= queued.0;
    }
    arriving.matrices(memory)
}

/// The roomiest of [`each_architecture`] that multiplies the IQ types' whole blocks at a time.
pub(super) fn gpu_in_whole_blocks() -> &'static Gpu {
    each_architecture()
        .iter()
        .find(|gpu| {
            matches!(
                gpu.levels_of(WeightType::IQ2_XXS).unwrap().grouped,
                Grouped::Whole(_)
            )
        })
        .unwrap()
}

/// Every compute capability gets the kernels that run on it: machine code of its own major version
/// up to its minor one, or PTX of an older version.
#[test]
fn capabilities_get_kernels_that_run_on_them() {
    let of = |major, minor| Architecture::of(Capability { major, minor }).ok();
    let runs = [
        ((7, 5), Architecture::Turing),
        ((8, 6), Architecture::Ampere),
        ((8, 7), Architecture::Ampere),
        ((8, 9), Architecture::Ada),
        ((9, 0), Architecture::Ampere),
        ((10, 3), Architecture::Ampere),
        ((12, 0), Architecture::Blackwell),
        ((12, 1), Architecture::Blackwell),
        ((13, 0), Architecture::Ampere),
    ];
    for ((major, minor), architecture) in runs {
        assert_eq!(of(major, minor), Some(architecture), "{major}.{minor}");
    }
    for (major, minor) in [(6, 1), (7, 0), (8, 0)] {
        assert_eq!(of(major, minor), None, "{major}.{minor}");
    }
}

/// `x`'s tokens as the GPU's int8 products take them: each 32 values scaled so that the largest
/// magnitude is 127, and rounded to the nearest level, ties to even.
fn rounded_to_int8(x: &[f32]) -> Vec<f32> {
    let group = |values: &[f32]| {
        let amax = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        let level = move |v: &f32| {
            if amax == 0.0 {
                0.0
            } else {
                (v / scale).round_ties_even() * scale
            }
        };
        values.iter().map(level).collect::<Vec<_>>()
    };
    x.as_chunks::<32>()
        .0
        .iter()
        .flat_map(|values| group(values))
        .collect()
}

/// Where `gpu`'s products `got` of `matrix` with `x` are off the decoded rows' dot products by
/// more than f32 rounding; a chunk of tokens is rounded to int8 first where `gpu` multiplies the
/// type in int8.
fn off_from_decoded(gpu: &Gpu, matrix: &Matrix, x: &[f32], got: &[f32]) -> Option<String> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let rounded;
    let x = if gpu.multiplies_in_int8(matrix.kind(), cols) {
        rounded = rounded_to_int8(x);
        &rounded
    } else {
        x
    };
    // A sum of `cols` products, in any order, is within `cols` roundings of the products'
    // magnitude of the exact sum; the decoding rounds twice more at most.
    let roundings = f64::from(u32::try_from(cols + 2).unwrap()) * f64::from(f32::EPSILON);
    let mut row = vec![0.0; cols];
    for r in 0..rows {
        matrix.row(r, &mut row);
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let got = f64::from(got[t * rows + r]);
            let sums = |(exact, magnitude): (f64, f64), (w, x): (&f32, &f32)| {
                let term = f64::from(*w) * f64::from(*x);
                (exact + term, magnitude + term.abs())
            };
            let (exact, magnitude) = row.iter().zip(token).fold((0.0, 0.0), sums);
            if (got - exact).abs() > roundings * magnitude {
                return Some(format!("{t}, {r}: {got} against {exact}"));
            }
        }
    }
    None
}

/// The GPU's products of `matrix` with `x`.
fn on_gpu(gpu: &'static Gpu, matrix: &Matrix, x: &[f32]) -> Vec<f32> {
    products_on(gpu, matrix, x)
}

/// The products of `matrix` with `x` on `gpu`.
fn products_on(gpu: &Gpu, matrix: &Matrix, x: &[f32]) -> Vec<f32> {
    let weights = gpu.matrix(matrix).unwrap();
    let input = gpu.upload(x).unwrap();
    let mut out = gpu.zeros(x.len() / matrix.cols() * matrix.rows()).unwrap();
    weights.apply(gpu, &input, &mut out).unwrap();
    gpu.download(&out).unwrap()
}

fn kind() -> impl Strategy<Value = GgmlType> {
    prop_oneof![select(&KINDS[0][..]), int8_kind()]
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Values copied into a buffer from an index on land there, and the rest of it stays.
    #[test]
    fn values_land_where_they_are_copied(
        architecture in architecture(),
        (len, at, values) in (1_usize..50).prop_flat_map(|len| (Just(len), 0..=len))
            .prop_flat_map(|(len, at)| (Just(len), Just(at), proptest::collection::vec(any::<u32>(), 0..=len - at))),
    ) {
        let gpu = gpu_of(architecture);
        let mut want = vec![7_u32; len];
        want[at..at + values.len()].copy_from_slice(&values);
        let mut buffer = gpu.upload(&vec![7_u32; len]).unwrap();
        gpu.upload_at(&values, &mut buffer, at).unwrap();
        prop_assert_eq!(gpu.download(&buffer).unwrap(), want);
    }

    /// Values of any type a kernel reads come back from the GPU as they went up.
    #[test]
    fn values_come_back_as_they_went_up(
        architecture in architecture(),
        words in proptest::collection::vec(any::<u32>(), 0..100),
        signed in proptest::collection::vec(any::<i32>(), 0..100),
    ) {
        let gpu = gpu_of(architecture);
        prop_assert_eq!(gpu.download(&gpu.upload(&words).unwrap()).unwrap(), words);
        prop_assert_eq!(gpu.download(&gpu.upload(&signed).unwrap()).unwrap(), signed);
    }

    /// Tokens never mix on the GPU: a batch gives each token what it gets beside copies of itself
    /// in a batch the same kernels take, bit for bit, however its blocks share the tokens.
    #[test]
    fn tokens_of_a_batch_multiply_as_in_any_other(
        architecture in architecture(),
        kind in kind(),
        (rows, wanted) in (1..400_usize, 1..300_usize),
        tokens in 2..300_usize,
        seed in any::<u64>(),
    ) {
        let block = kind.layout().unwrap().block;
        let cols = wanted.div_ceil(block) * block;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let gpu = gpu_of(architecture);
        let weights = gpu.matrix(&matrix).unwrap();
        let products = |x: &[f32]| {
            let mut out = gpu.zeros(x.len() / cols * rows).unwrap();
            weights.apply(gpu, &gpu.upload(x).unwrap(), &mut out).unwrap();
            gpu.download(&out).unwrap()
        };
        let batch = products(&x);
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let copies = if tokens > FEW_TOKENS { FEW_TOKENS + 1 } else { 2 };
            let pair = products(&token.repeat(copies));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let (got, want) = (&batch[t * rows..(t + 1) * rows], &pair[..rows]);
            prop_assert_eq!(bits(got), bits(want), "token {}", t);
        }
    }

    /// Tokens given with their int8 rows multiply to the bits they give alone, the rows used
    /// where the GPU multiplies the type in int8 and the floats elsewhere.
    #[test]
    fn tokens_rounded_beforehand_multiply_as_alone(
        architecture in architecture(),
        kind in kind(),
        (rows, wanted) in (1..300_usize, 1..300_usize),
        tokens in prop_oneof![Just(1_usize), 2..33_usize, 33..160_usize],
        seed in any::<u64>(),
    ) {
        // Rows round in groups of 128 columns.
        let step = kind.layout().unwrap().block.max(128);
        let cols = wanted.div_ceil(step) * step;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let gpu = gpu_of(architecture);
        let weights = gpu.matrix(&matrix).unwrap();
        let x = gpu.upload(&x).unwrap();
        let rounded = gpu.rounded_to_int8(&x, cols).unwrap();
        let mut alone = gpu.zeros(tokens * rows).unwrap();
        weights.apply(gpu, &x, &mut alone).unwrap();
        let mut given = gpu.zeros(tokens * rows).unwrap();
        weights.apply(gpu, Tokens::Rounded(&x, &rounded), &mut given).unwrap();
        let bits = |out| gpu.download(out).unwrap().iter().map(|v: &f32| v.to_bits()).collect::<Vec<_>>();
        prop_assert_eq!(bits(&given), bits(&alone));
    }

    /// The GPU's products are the decoded rows' dot products, up to f32 rounding; a chunk of
    /// tokens is rounded to int8 first where the GPU multiplies the type in int8.
    #[test]
    fn products_are_the_decoded_dot_products(
        architecture in architecture(),
        kind in kind(),
        (rows, wanted) in (1..300_usize, 1..300_usize),
        // Decoding multiplies a single token; a chunk fills tiles of 32 tokens, or of 128.
        tokens in prop_oneof![Just(1_usize), 2..33_usize, 33..160_usize],
        seed in any::<u64>(),
    ) {
        let block = kind.layout().unwrap().block;
        let cols = wanted.div_ceil(block) * block;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let gpu = gpu_of(architecture);
        let off = off_from_decoded(gpu, &matrix, &x, &products_on(gpu, &matrix, &x));
        prop_assert!(off.is_none(), "{}", off.unwrap_or_default());
    }
}

/// On each architecture, each type the GPU multiplies in int8 gives the decoded rows' dot products
/// for a chunk in narrow tiles and in wide, its rows past a block's 128.
#[test]
fn chunks_of_every_int8_type_are_the_decoded_dot_products() {
    let mut rng = StdRng::seed_from_u64(7);
    for gpu in each_architecture() {
        for (kind, tokens) in KINDS[1].iter().flat_map(|&kind| [(kind, 20), (kind, 130)]) {
            let (rows, cols) = (130, 256);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            assert!(
                gpu.multiplies_in_int8(matrix.kind(), cols),
                "{kind:?} in int8 on {gpu:?}"
            );
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let off = off_from_decoded(gpu, &matrix, &x, &products_on(gpu, &matrix, &x));
            assert!(
                off.is_none(),
                "{kind:?}, {tokens} tokens on {gpu:?}: {}",
                off.unwrap_or_default()
            );
        }
        grouped_products_are_each_matrixs_own(gpu, &mut rng);
    }
}

/// On each architecture, each of a few tokens of each type gives the products
/// a single token gives alone, bit for bit, so a pass of a few tokens reads what one-token passes
/// read.
#[test]
fn a_few_tokens_give_each_tokens_single_products() {
    let mut rng = StdRng::seed_from_u64(9);
    let shapes = [(13, 256), (130, 2304), (3, 8448)];
    for gpu in each_architecture() {
        for (kind, (rows, cols)) in KINDS.iter().flatten().flat_map(|&k| shapes.map(|s| (k, s))) {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            for tokens in [2, 5, 8] {
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let together = products_on(gpu, &matrix, &x);
                for (t, token) in x.chunks_exact(cols).enumerate() {
                    let alone = products_on(gpu, &matrix, token);
                    assert_eq!(
                        together[t * rows..(t + 1) * rows],
                        alone[..],
                        "{kind:?}, token {t} of {tokens}, {rows}x{cols} on {gpu:?}"
                    );
                }
            }
        }
    }
}

/// On each architecture, a single token of each int8 type multiplies in int8 and gives the decoded
/// rows' dot products with the token rounded to int8, whether its row leaves lanes idle or takes
/// them several steps.
#[test]
fn single_tokens_of_every_int8_type_are_int8_dot_products() {
    let mut rng = StdRng::seed_from_u64(8);
    // The last two rows are as wide as the kernels stage a token, and wider.
    let shapes = [(13, 256), (130, 2304), (9, 5120), (2, 8192), (3, 8448)];
    for gpu in each_architecture() {
        for (kind, (rows, cols)) in KINDS[1].iter().flat_map(|&k| shapes.map(|s| (k, s))) {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            assert!(
                gpu.multiplies_in_int8(matrix.kind(), cols),
                "{kind:?} in int8 on {gpu:?}"
            );
            let x: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
            let off = off_from_decoded(gpu, &matrix, &x, &products_on(gpu, &matrix, &x));
            assert!(
                off.is_none(),
                "{kind:?}, {rows} x {cols} on {gpu:?}: {}",
                off.unwrap_or_default()
            );
        }
    }
}

/// On each architecture, matrices of each int8 type in one launch each give the decoded rows' dot
/// products with their own rows of a single token or a few, rounded to int8, also when the
/// matrices' rows fill no whole block.
#[test]
fn few_tokens_of_every_int8_type_together_are_int8_dot_products() {
    let mut rng = StdRng::seed_from_u64(10);
    // 35 rows fill no block of 2, 4 or 8; 2,304 columns take lanes 0 to 3 a second step.
    let (count, rows, cols) = (3, 35, 2304);
    let dims = [cols as u64, rows as u64];
    for gpu in each_architecture() {
        for &kind in &KINDS[1] {
            let bytes: Vec<Vec<u8>> = (0..count)
                .map(|_| drawn(kind, rows, cols, &mut rng))
                .collect();
            let matrices: Vec<Matrix> = (bytes.iter())
                .map(|b| Matrix::new(kind, &dims, b).unwrap())
                .collect();
            let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
            let on: Vec<&GpuMatrix> = on.iter().collect();
            for tokens in [1, 3, FEW_TOKENS] {
                let x: Vec<f32> = (0..tokens * count * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let rounded = (gpu.rounded_to_int8(&gpu.upload(&x).unwrap(), cols)).unwrap();
                let mut out = gpu.zeros(tokens * count * rows).unwrap();
                let stride = int8_row_bytes(cols);
                (gpu.few_int8_products(&on, &rounded, stride, tokens, &mut out.slice_mut(..)))
                    .unwrap();
                let got = gpu.download(&out).unwrap();
                let each = x.chunks_exact(cols).zip(got.chunks_exact(rows));
                for (i, (x, got)) in each.enumerate() {
                    let (token, m) = (i / count, i % count);
                    let off = off_from_decoded(gpu, &matrices[m], x, got);
                    assert!(
                        off.is_none(),
                        "{kind:?}, matrix {m}, token {token} of {tokens} on {gpu:?}: {}",
                        off.unwrap_or_default()
                    );
                }
            }
        }
    }
}

fn int8_kind() -> impl Strategy<Value = GgmlType> {
    select(&KINDS[1][..])
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Matrices multiplied together, each with its own rounded row, give each the floats it gives
    /// its token alone, whatever their count, types and shape: a block runs the single-token kernel
    /// on its own matrix and row, so a matrix's sums never depend on the others.
    #[test]
    fn single_tokens_multiplied_together_are_each_matrixs_own(
        architecture in architecture(),
        kinds in prop_oneof![
            (int8_kind(), 1..=2 * MOST_MATRICES + 1).prop_map(|(kind, count)| vec![kind; count]),
            proptest::collection::vec(int8_kind(), 1..=MOST_MATRICES),
        ],
        rows in 1..40_usize,
        // A lane takes 64 columns a step, 2048 a warp.
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let count = kinds.len();
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let on: Vec<GpuMatrix> = (kinds.iter())
            .map(|&kind| {
                let bytes = drawn(kind, rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let tokens: Vec<f32> = (0..count * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&tokens).unwrap(), cols).unwrap();
        let mut out = gpu.zeros(count * rows).unwrap();
        gpu.single_int8_products(&on, &rounded, int8_row_bytes(cols), &mut out.slice_mut(..)).unwrap();
        let got = gpu.download(&out).unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (m, (matrix, token)) in on.iter().zip(tokens.chunks_exact(cols)).enumerate() {
            let mut alone = gpu.zeros(rows).unwrap();
            matrix.apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
            let want = gpu.download(&alone).unwrap();
            prop_assert_eq!(bits(&got[m * rows..(m + 1) * rows]), bits(&want), "matrix {}", m);
        }
    }

    /// Matrices of one type and width but any rows, multiplied with a few rounded rows in one
    /// launch, each give each token the floats they give it alone: a block runs the single-token
    /// kernel's sums on its matrix for every token.
    #[test]
    fn matrices_of_any_rows_reading_a_few_rows_together_give_their_own_products(
        architecture in architecture(),
        kind in int8_kind(),
        rows in proptest::collection::vec(1..40_usize, 1..=MOST_MATRICES),
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        tokens in 1..=FEW_TOKENS,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let on: Vec<GpuMatrix> = (rows.iter())
            .map(|&r| {
                let dims = [u64::try_from(cols).unwrap(), u64::try_from(r).unwrap()];
                let bytes = drawn(kind, r, cols, &mut rng);
                gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        prop_assert!(gpu.multiplies_one_row(&on, tokens));
        let all: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&all).unwrap(), cols).unwrap();
        let mut outs: Vec<Buffer<f32>> = rows.iter().map(|&r| gpu.zeros(tokens * r).unwrap()).collect();
        let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
        gpu.one_row_int8_products(&on, &rounded, tokens, &mut each).unwrap();
        let bits = |values: Vec<f32>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (m, (matrix, got)) in on.iter().zip(&outs).enumerate() {
            let got = gpu.download(got).unwrap();
            for (t, token) in all.chunks_exact(cols).enumerate() {
                let mut alone = gpu.zeros(matrix.rows()).unwrap();
                matrix.apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
                let own = got[t * matrix.rows()..(t + 1) * matrix.rows()].to_vec();
                prop_assert_eq!(bits(own), bits(gpu.download(&alone).unwrap()), "matrix {} token {}", m, t);
            }
        }
    }

    /// Matrices of mixed types that each read a span of up to [`FEW_TOKENS`] listed rows give
    /// each row the floats they give its token alone, whatever their spans and shape.
    #[test]
    fn matrices_reading_spans_of_a_few_rows_give_each_its_own_products(
        architecture in architecture(),
        each in proptest::collection::vec((int8_kind(), 1..=FEW_TOKENS), 1..6),
        rows in 1..40_usize,
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        tokens in 1..=FEW_TOKENS,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let on: Vec<GpuMatrix> = (each.iter())
            .map(|&(kind, _)| {
                let bytes = drawn(kind, rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let mut count = 0;
        let spans: Vec<(usize, usize)> = (each.iter())
            .map(|&(_, take)| {
                count += take;
                (count - take, take)
            })
            .collect();
        let listed: Vec<u32> = (0..count)
            .map(|_| rng.random_range(0..u32::try_from(tokens).unwrap()))
            .collect();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&x).unwrap(), cols).unwrap();
        let mut out = gpu.zeros(count * rows).unwrap();
        gpu.few_grouped_products(&on, &spans, &rounded, Some(&listed), &mut out).unwrap();
        let got = gpu.download(&out).unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (m, (matrix, &(first, take))) in on.iter().zip(&spans).enumerate() {
            for i in first..first + take {
                let token = listed[i] as usize;
                let mut alone = gpu.zeros(rows).unwrap();
                let x = gpu.upload(&x[token * cols..(token + 1) * cols]).unwrap();
                matrix.apply(gpu, &x, &mut alone).unwrap();
                let want = gpu.download(&alone).unwrap();
                let got = &got[i * rows..(i + 1) * rows];
                prop_assert_eq!(bits(got), bits(&want), "matrix {} row {}", m, i);
            }
        }
    }

    /// Matrices that read one rounded row, at a stride of 0, each give the floats they give that
    /// row's token alone, whatever their count, type and shape: every block reads the same row.
    #[test]
    fn matrices_reading_one_rounded_row_each_give_its_own_products(
        architecture in architecture(),
        kind in int8_kind(),
        count in 1..=MOST_MATRICES,
        rows in 1..40_usize,
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes: Vec<Vec<u8>> = (0..count).map(|_| drawn(kind, rows, cols, &mut rng)).collect();
        let on: Vec<GpuMatrix> = (bytes.iter())
            .map(|bytes| gpu.matrix(&Matrix::new(kind, &dims, bytes).unwrap()).unwrap())
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let token: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let token = gpu.upload(&token).unwrap();
        let rounded = gpu.rounded_to_int8(&token, cols).unwrap();
        let mut out = gpu.zeros(count * rows).unwrap();
        gpu.single_int8_products(&on, &rounded, 0, &mut out.slice_mut(..)).unwrap();
        let got = gpu.download(&out).unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (m, matrix) in on.iter().enumerate() {
            let mut alone = gpu.zeros(rows).unwrap();
            matrix.apply(gpu, &token, &mut alone).unwrap();
            let want = gpu.download(&alone).unwrap();
            prop_assert_eq!(bits(&got[m * rows..(m + 1) * rows]), bits(&want), "matrix {}", m);
        }
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// A single token's q8_0 products at any width are a warp's sums: each of 32 lanes adds its
    /// steps of 64 columns, 2048 apart, in turn, then the lanes add pairwise, 16 apart down to 1.
    #[test]
    fn single_q8_0_products_sum_as_a_warp(
        architecture in architecture(),
        rows in 1..40_usize,
        cols in select(vec![128_usize, 256, 512, 768, 1024, 2048, 2304, 4096]),
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes = drawn(GgmlType::Q8_0, rows, cols, &mut rng);
        let matrix = gpu.matrix(&Matrix::new(GgmlType::Q8_0, &dims, &bytes).unwrap()).unwrap();
        let token: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let token = gpu.upload(&token).unwrap();
        let rounded = gpu.download(&gpu.rounded_to_int8(&token, cols).unwrap()).unwrap();
        let (levels, scales) = rounded.split_at(cols);
        let scale = |group: usize| f32::from_le_bytes(scales[4 * group..][..4].try_into().unwrap());
        let mut out = gpu.zeros(rows).unwrap();
        matrix.apply(gpu, &token, &mut out).unwrap();
        let got: Vec<u32> = gpu.download(&out).unwrap().iter().map(|v| v.to_bits()).collect();
        let want: Vec<u32> = bytes
            .chunks_exact(cols / 32 * 34)
            .map(|row| {
                let mut lanes = [0.0_f32; 32];
                for (lane, sum) in lanes.iter_mut().enumerate() {
                    for group in (2 * lane..cols / 32).step_by(64).flat_map(|g| [g, g + 1]) {
                        let block = &row[group * 34..][..34];
                        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                        let dot: i32 = (block[2..].iter().zip(&levels[group * 32..][..32]))
                            .map(|(&q, &l)| i32::from(q.cast_signed()) * i32::from(l.cast_signed()))
                            .sum();
                        #[expect(clippy::cast_precision_loss, reason = "32 products of levels fit in 24 bits")]
                        let product = dot as f32 * scale(group);
                        *sum = product.mul_add(d, *sum);
                    }
                }
                for offset in [16, 8, 4, 2, 1] {
                    lanes = std::array::from_fn(|lane| lanes[lane] + lanes[lane ^ offset]);
                }
                lanes[0].to_bits()
            })
            .collect();
        prop_assert_eq!(got, want);
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Matrices picked on the GPU from a table give the floats the same matrices give when picked
    /// on the host, bit for bit, picks repeated and out of order, in each run of the table the
    /// picks go over: a block runs the single-token kernel on the matrix its pick names.
    #[test]
    fn matrices_picked_from_a_table_give_what_those_matrices_give(
        architecture in architecture(),
        kind in int8_kind(),
        count in 1..=MOST_MATRICES,
        runs in 1..=3_usize,
        rows in 1..40_usize,
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        picks in proptest::collection::vec(0..MOST_MATRICES, 1..=MOST_MATRICES),
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes: Vec<Vec<u8>> =
            (0..runs * count).map(|_| drawn(kind, rows, cols, &mut rng)).collect();
        let on: Vec<GpuMatrix> = (bytes.iter())
            .map(|bytes| gpu.matrix(&Matrix::new(kind, &dims, bytes).unwrap()).unwrap())
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let picks: Vec<usize> = picks.iter().map(|&p| p % count).collect();
        let n = picks.len();
        let tokens: Vec<f32> = (0..n * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&tokens).unwrap(), cols).unwrap();
        let table = gpu.matrix_table(&on.iter().copied().map(Some).collect::<Vec<_>>(), None).unwrap();
        let ids: Vec<u32> = picks.iter().map(|&p| u32::try_from(p).unwrap()).collect();
        let mut got = gpu.zeros(runs * n * rows).unwrap();
        let stride = int8_row_bytes(cols);
        let ids = gpu.upload(&ids).unwrap();
        gpu.picked_int8_products(&table, &ids, &rounded, (stride, 1), runs, &mut got).unwrap();
        let bits = |b: &Slice<f32>| gpu.download(b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let got = bits(&got);
        for run in 0..runs {
            let picked: Vec<&GpuMatrix> = picks.iter().map(|&p| on[run * count + p]).collect();
            let mut want = gpu.zeros(n * rows).unwrap();
            gpu.single_int8_products(&picked, &rounded, stride, &mut want.slice_mut(..)).unwrap();
            prop_assert_eq!(&got[run * n * rows..][..n * rows], &bits(&want)[..], "run {}", run);
        }
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// A matrix's first rows, and its rows a list names gathered in the list's order, give a
    /// token those rows' products of the whole matrix, bit for bit.
    #[test]
    fn rows_taken_from_a_matrix_multiply_as_in_the_whole(
        architecture in architecture(),
        kind in kind(),
        rows in 1..40_usize,
        cols in (1..4_usize).prop_map(|steps| steps * 256),
        first in 1..40_usize,
        listed in prop::collection::vec(any::<u32>(), 1..60),
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let first = first.min(rows);
        let listed: Vec<u32> = (listed.iter())
            .map(|&row| row % u32::try_from(rows).unwrap())
            .collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap();
        let token: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let token = gpu.upload(&token).unwrap();
        let products = |matrix: &GpuMatrix| {
            let mut out = gpu.zeros(matrix.rows()).unwrap();
            matrix.apply(gpu, &token, &mut out).unwrap();
            let got = gpu.download(&out).unwrap();
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let whole = products(&matrix);
        prop_assert_eq!(products(&matrix.first_rows(first)), &whole[..first]);
        let gathered = gpu.gathered_rows(&matrix, &listed).unwrap();
        let want: Vec<u32> = listed.iter().map(|&row| whole[row as usize]).collect();
        prop_assert_eq!(products(&gathered), want);
    }

    /// A matrix whose columns split into parts gives each token the products the whole matrix
    /// gives, up to the order of the sums, and gives it bit for bit in any batch the same kernels
    /// take: its parts hang on its shape alone.
    #[test]
    fn a_matrix_split_by_columns_multiplies_as_a_whole_in_any_batch(
        architecture in architecture(),
        kind in int8_kind(),
        rows in 1..300_usize,
        cols in (8..40_usize).prop_map(|steps| steps * 256),
        tokens in 2..200_usize,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes = drawn(kind, rows, cols, &mut rng);
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let whole = gpu.matrix(&matrix).unwrap();
        let mut split = gpu.matrix(&matrix).unwrap();
        split.split_columns();
        prop_assert!(split.column_parts > 1);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let products = |weights: &GpuMatrix, x: &[f32]| {
            let mut out = gpu.zeros(x.len() / cols * rows).unwrap();
            weights.apply(gpu, &gpu.upload(x).unwrap(), &mut out).unwrap();
            gpu.download(&out).unwrap()
        };
        let (got, want) = (products(&split, &x), products(&whole, &x));
        let scale = want.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            prop_assert!((g - w).abs() <= 1e-5 * scale, "{}: {} against {}", i, g, w);
        }
        let copies = if tokens > FEW_TOKENS { FEW_TOKENS + 1 } else { 2 };
        let pair = products(&split, &x[..cols].repeat(copies));
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        prop_assert_eq!(bits(&got[..rows]), bits(&pair[..rows]));
    }
}

/// Single tokens multiply together with any number of matrices of one shape that the GPU multiplies
/// in int8; a few tokens with as many as a launch takes, of one type.
#[test]
fn tokens_multiply_together_with_int8_matrices_of_one_shape() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(16);
        let mut matrix = |kind, rows: usize, cols: usize| {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let dims = [cols as u64, rows as u64];
            gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
                .unwrap()
        };
        let q8 = matrix(GgmlType::Q8_0, 4, 256);
        let taller = matrix(GgmlType::Q8_0, 5, 256);
        let narrower = matrix(GgmlType::Q8_0, 4, 96);
        let iq3 = matrix(GgmlType::IQ3_S, 4, 256);
        let float = matrix(GgmlType::BF16, 4, 256);
        assert!(gpu.multiplies_singles(&[&q8; 2 * MOST_MATRICES]));
        assert!(gpu.multiplies_singles(&[&q8, &iq3]));
        assert!(gpu.multiplies_few(&[&iq3; MOST_MATRICES], 3));
        assert!(!gpu.multiplies_few(&[&iq3; MOST_MATRICES + 1], 3));
        assert!(!gpu.multiplies_few(&[&q8, &iq3], 3));
        assert!(!gpu.multiplies_few(&[&iq3], FEW_TOKENS + 1));
        assert!(!gpu.multiplies_singles(&[]));
        assert!(!gpu.multiplies_singles(&[&q8, &taller]));
        assert!(!gpu.multiplies_singles(&[&narrower]));
        assert!(!gpu.multiplies_singles(&[&float]));
    }
}

/// On each architecture, grouped products that read the int8 rows a list names give the products
/// of those rows gathered in its order, the rows repeated and out of order.
#[test]
fn grouped_products_of_listed_rows_are_those_of_the_rows_gathered() {
    let mut rng = StdRng::seed_from_u64(12);
    let (rows, cols, tokens) = (130, 256, 50);
    let kinds = [
        GgmlType::IQ1_M,
        GgmlType::Q5_K,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_S,
    ];
    let bytes: Vec<Vec<u8>> = kinds
        .iter()
        .map(|&k| drawn(k, rows, cols, &mut rng))
        .collect();
    let spans = [(0, 3), (3, 140), (143, 50)];
    let listed: Vec<u32> = (0..193)
        .map(|i| i * 37 % u32::try_from(tokens).unwrap())
        .collect();
    let x: Vec<f32> = (0..tokens * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let gathered: Vec<f32> = (listed.iter())
        .flat_map(|&t| &x[t as usize * cols..(t as usize + 1) * cols])
        .copied()
        .collect();
    for gpu in each_architecture() {
        let on: Vec<GpuMatrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| {
                gpu.matrix(&Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
                    .unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let products = |x: &[f32], list: Option<&[u32]>| {
            let rounded = gpu.rounded_to_int8(&gpu.upload(x).unwrap(), cols).unwrap();
            let mut out = gpu.zeros(listed.len() * rows).unwrap();
            gpu.grouped_products(&on, &spans, &rounded, list, &mut out)
                .unwrap();
            gpu.download(&out).unwrap()
        };
        assert_eq!(
            products(&x, Some(&listed)),
            products(&gathered, None),
            "{gpu:?}"
        );
    }
}

/// Grouped int8 products of the IQ types give the decoded rows' dot products with the tokens a list
/// names, rounded to int8, within f32 rounding: in tiles of tokens part full, spans of several
/// tiles, rows past a block's 128, and `IQ2_XXS` rows only 2-byte aligned.
#[test]
fn grouped_iq_products_are_the_decoded_dot_products() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(14);
        // Three blocks a row leave IQ2_XXS rows of 198 bytes.
        let (rows, cols, tokens) = (130, 768, 60);
        let kinds = [GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ1_M];
        let spans = [(0, 33), (33, 20), (53, 129)];
        let bytes: Vec<Vec<u8>> = (kinds.iter())
            .map(|&kind| drawn(kind, rows, cols, &mut rng))
            .collect();
        let matrices: Vec<Matrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
            .collect();
        let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let listed: Vec<u32> = (0..182)
            .map(|i| u32::try_from(i * 37 % tokens).unwrap())
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&x).unwrap(), cols).unwrap();
        let mut out = gpu.zeros(listed.len() * rows).unwrap();
        gpu.grouped_products(&on, &spans, &rounded, Some(&listed), &mut out)
            .unwrap();
        let got = gpu.download(&out).unwrap();
        let x = rounded_to_int8(&x);
        let roundings = f64::from(u32::try_from(cols + 2).unwrap()) * f64::from(f32::EPSILON);
        let mut row = vec![0.0; cols];
        for (matrix, &(first, count)) in matrices.iter().zip(&spans) {
            for r in 0..rows {
                matrix.row(r, &mut row);
                for i in first..first + count {
                    let t = listed[i] as usize;
                    let token = &x[t * cols..(t + 1) * cols];
                    let terms = row
                        .iter()
                        .zip(token)
                        .map(|(w, v)| f64::from(*w) * f64::from(*v));
                    let (want, magnitude) =
                        terms.fold((0.0, 0.0), |(s, m), term| (s + term, m + term.abs()));
                    let got = f64::from(got[i * rows + r]);
                    assert!(
                        (got - want).abs() <= roundings * magnitude,
                        "{:?} {i}, {r}: {got} against {want}",
                        matrix.kind()
                    );
                }
            }
        }
    }
}

/// On each architecture, matrices of any types and widths multiplied together in the form they
/// share each give the decoded rows' dot products with the tokens a list names, or with its span of
/// them without one.
#[test]
fn matrices_multiply_together_whatever_their_types_and_width() {
    let mut rng = StdRng::seed_from_u64(15);
    let (rows, tokens) = (130, 60);
    let spans = [(0, 33), (33, 1), (34, 0), (34, 26)];
    let listed: Vec<u32> = (0..60).map(|i| i * 37 % 60).collect();
    let layers = [
        ([GgmlType::F32; 4], 160, Form::Floats),
        ([GgmlType::BF16; 4], 256, Form::Floats),
        ([GgmlType::Q8_0; 4], 160, Form::Floats),
        ([GgmlType::Q8_0; 4], 256, Form::Int8),
    ];
    let of_two = |some, other| [some, other, some, other];
    let mixed = [
        (of_two(GgmlType::F32, GgmlType::Q5_K), 256, Form::Floats),
        (of_two(GgmlType::Q8_0, GgmlType::Q5_K), 256, Form::Int8),
    ];
    for (kinds, cols, form) in layers.into_iter().chain(mixed) {
        let bytes = kinds.map(|kind| drawn(kind, rows, cols, &mut rng));
        let matrices: Vec<Matrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        for gpu in each_architecture() {
            let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
            let on: Vec<&GpuMatrix> = on.iter().collect();
            assert_eq!(gpu.form(&on), form, "{kinds:?}, {cols} wide, on {gpu:?}");
            let input = gpu.upload(&x).unwrap();
            let token_rows = gpu
                .token_rows(&input.slice(..), cols, tokens, form)
                .unwrap();
            for listed in [None, Some(&listed[..])] {
                let mut out = gpu.zeros(tokens * rows).unwrap();
                gpu.grouped(&on, &spans, &token_rows, listed, &mut out)
                    .unwrap();
                let got = gpu.download(&out).unwrap();
                for (matrix, &(first, count)) in matrices.iter().zip(&spans) {
                    let token = |at: usize| listed.map_or(at, |listed| listed[at] as usize);
                    let its: Vec<f32> = (first..first + count)
                        .flat_map(|at| &x[token(at) * cols..(token(at) + 1) * cols])
                        .copied()
                        .collect();
                    let got = &got[first * rows..(first + count) * rows];
                    let off = off_from_decoded(gpu, matrix, &its, got);
                    assert_eq!(off, None, "{kinds:?}, {cols} wide, on {gpu:?}");
                }
            }
        }
    }
}

/// Grouped f16 products of each type with f16 kernels give the dot products of the decoded rows and the tokens, both
/// rounded to f16, within f32 rounding, and lie no further from the exact products than the int8
/// products do.
#[test]
fn half_products_are_the_f16_rounded_products() {
    for gpu in in_turn().filter(|gpu| gpu.halves(WeightType::IQ3_XXS)) {
        let mut rng = StdRng::seed_from_u64(7);
        let (rows, cols) = (130, 512);
        let kinds = [GgmlType::IQ3_XXS, GgmlType::IQ1_S, GgmlType::IQ2_S];
        let spans = [(0, 20), (20, 130), (150, 33)];
        let tokens = 183;
        let bytes: Vec<Vec<u8>> = (kinds.iter())
            .map(|&kind| drawn(kind, rows, cols, &mut rng))
            .collect();
        let matrices: Vec<Matrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let input = gpu.upload(&x).unwrap();
        let mut out = gpu.zeros(tokens * rows).unwrap();
        let half = gpu
            .token_rows(&input.slice(..), cols, tokens, Form::Half)
            .unwrap();
        gpu.grouped(&on, &spans, &half, None, &mut out).unwrap();
        let half = gpu.download(&out).unwrap();
        let rounded = gpu.rounded_to_int8(&input, cols).unwrap();
        gpu.grouped_products(&on, &spans, &rounded, None, &mut out)
            .unwrap();
        let int8 = gpu.download(&out).unwrap();
        let to_half = |v: &f32| f64::from(f16::from_f32(*v).to_f32());
        let roundings = f64::from(u32::try_from(cols + 2).unwrap()) * f64::from(f32::EPSILON);
        let mut row = vec![0.0; cols];
        for (matrix, &(first, count)) in matrices.iter().zip(&spans) {
            let (mut off_half, mut off_int8) = (0.0_f64, 0.0_f64);
            for r in 0..rows {
                matrix.row(r, &mut row);
                for t in first..first + count {
                    let token = &x[t * cols..(t + 1) * cols];
                    let (mut want, mut magnitude, mut exact, mut size) = (0.0, 0.0, 0.0, 0.0);
                    for (w, v) in row.iter().zip(token) {
                        let term = to_half(w) * to_half(v);
                        want += term;
                        magnitude += term.abs();
                        let term = f64::from(*w) * f64::from(*v);
                        exact += term;
                        size += term.abs();
                    }
                    let got = f64::from(half[t * rows + r]);
                    assert!(
                        (got - want).abs() <= roundings * magnitude,
                        "{:?} {t}, {r}: {got} against {want}",
                        matrix.kind()
                    );
                    off_half = off_half.max((got - exact).abs() / size);
                    off_int8 = off_int8.max((f64::from(int8[t * rows + r]) - exact).abs() / size);
                }
            }
            assert!(
                off_half <= off_int8,
                "{:?}: f16 {off_half} against int8 {off_int8}",
                matrix.kind()
            );
        }
    }
}

/// Grouped f16 products that read the rows a list names give the products of those rows gathered
/// in its order, the rows repeated and out of order.
#[test]
fn half_products_of_listed_rows_are_those_of_the_rows_gathered() {
    for gpu in in_turn().filter(|gpu| gpu.halves(WeightType::IQ3_XXS)) {
        let mut rng = StdRng::seed_from_u64(13);
        let (rows, cols, tokens) = (130, 256, 50);
        let kinds = [GgmlType::IQ3_XXS, GgmlType::IQ1_S, GgmlType::IQ2_S];
        let bytes: Vec<Vec<u8>> = kinds
            .iter()
            .map(|&k| drawn(k, rows, cols, &mut rng))
            .collect();
        let on: Vec<GpuMatrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| {
                gpu.matrix(&Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
                    .unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let spans = [(0, 3), (3, 140), (143, 50)];
        let listed: Vec<u32> = (0..193)
            .map(|i| u32::try_from(i * 37 % tokens).unwrap())
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let gathered: Vec<f32> = (listed.iter())
            .flat_map(|&t| &x[t as usize * cols..(t as usize + 1) * cols])
            .copied()
            .collect();
        let products = |x: &[f32], list: Option<&[u32]>| {
            let x = gpu.upload(x).unwrap();
            let half = gpu
                .token_rows(&x.slice(..), cols, x.len() / cols, Form::Half)
                .unwrap();
            let mut out = gpu.zeros(listed.len() * rows).unwrap();
            gpu.grouped(&on, &spans, &half, list, &mut out).unwrap();
            gpu.download(&out).unwrap()
        };
        assert_eq!(products(&x, Some(&listed)), products(&gathered, None));
    }
}

/// Each GPU that decodes a matrix to f16 once for many tokens, with the tokens it does so from.
fn decoding() -> impl Iterator<Item = (&'static Gpu, usize)> {
    in_turn().filter_map(|gpu| match gpu.levels_of(WeightType::Q8_0).unwrap().many {
        Many::Decoded { from, .. } => Some((gpu, from)),
        Many::Tiles => None,
    })
}

/// Many tokens of the types decoded to f16 once give the dot products of the decoded rows and the
/// tokens, both rounded to f16, within f32 rounding, for tiles of rows and tokens cut short.
#[test]
fn many_tokens_multiply_the_matrix_decoded_to_f16() {
    for (gpu, from) in decoding() {
        let mut rng = StdRng::seed_from_u64(15);
        let (rows, cols, tokens) = (130, 256, from + 6);
        let to_half = |v: &f32| f64::from(f16::from_f32(*v).to_f32());
        let roundings = f64::from(u32::try_from(cols + 2).unwrap()) * f64::from(f32::EPSILON);
        for kind in [
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
        ] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let got = on_gpu(gpu, &matrix, &x);
            let mut row = vec![0.0; cols];
            for r in 0..rows {
                matrix.row(r, &mut row);
                // Every 16th token, and those of the last tile.
                for t in (0..tokens).filter(|t| t % 16 == 0 || *t >= from) {
                    let token = &x[t * cols..(t + 1) * cols];
                    let terms = row.iter().zip(token).map(|(w, v)| to_half(w) * to_half(v));
                    let (want, magnitude) =
                        terms.fold((0.0, 0.0), |(s, m), term| (s + term, m + term.abs()));
                    let got = f64::from(got[t * rows + r]);
                    assert!(
                        (got - want).abs() <= roundings * magnitude,
                        "{kind:?} {t}, {r}: {got} against {want}"
                    );
                }
            }
        }
    }
}

/// Tokens given in f16, alone or beside their floats, give the products of their floats to the
/// bit where the matrix multiplies them in f16.
#[test]
fn tokens_given_in_f16_multiply_as_their_floats() {
    for (gpu, from) in decoding() {
        let mut rng = StdRng::seed_from_u64(16);
        let (rows, cols, tokens) = (130, 256, from + 6);
        let bytes = drawn(GgmlType::Q8_0, rows, cols, &mut rng);
        let matrix = Matrix::new(GgmlType::Q8_0, &[cols as u64, rows as u64], &bytes).unwrap();
        let weights = gpu.matrix(&matrix).unwrap();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let floats = gpu.upload(&x).unwrap();
        let halves: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        let halves = gpu.upload(&halves).unwrap();
        let products = |x: Tokens| {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            weights.apply(gpu, x, &mut out).unwrap();
            let out = gpu.download(&out).unwrap();
            out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let want = products(Tokens::Floats(&floats));
        assert_eq!(products(Tokens::Halves(&halves)), want);
        assert_eq!(products(Tokens::Both(&floats, &halves)), want);
    }
}

/// Tokens halve to the nearest f16, ties to even, past a whole block of the conversion's threads.
#[test]
fn tokens_halve_to_the_nearest_f16() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(14);
        let x: Vec<f32> = (0..2053)
            .map(|_| rng.random_range(-1.0..1.0) * 2.0_f32.powi(rng.random_range(-20..16)))
            .collect();
        let input = gpu.upload(&x).unwrap();
        let TokenRows::Half(half) = gpu
            .token_rows(&input.slice(..), 1, x.len(), Form::Half)
            .unwrap()
        else {
            panic!("rows in f16");
        };
        let want: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        assert_eq!(gpu.download(&half).unwrap(), want);
    }
}

/// On each architecture, matrices of floats give the decoded rows' dot products for enough
/// tokens to multiply in tiles, their rows and tokens past a tile's.
#[test]
fn many_tokens_of_float_matrices_are_the_decoded_dot_products() {
    let mut rng = StdRng::seed_from_u64(11);
    let (rows, cols, tokens) = (130, 256, 520);
    for gpu in each_architecture() {
        for &kind in &KINDS[0] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let off = off_from_decoded(gpu, &matrix, &x, &products_on(gpu, &matrix, &x));
            assert!(
                off.is_none(),
                "{kind:?} on {gpu:?}: {}",
                off.unwrap_or_default()
            );
        }
    }
}

/// Matrices of several types multiplied together on `gpu` each give the products they give alone, or the
/// decoded rows' dot products for the types multiplied a whole block at a time, for spans of one
/// token, none, more than a narrow tile and more than a wide one.
fn grouped_products_are_each_matrixs_own(gpu: &Gpu, rng: &mut StdRng) {
    let (rows, cols) = (130, 256);
    let kinds = [
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::IQ2_XS,
        GgmlType::MXFP4,
        GgmlType::IQ3_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
        GgmlType::Q4_K,
        GgmlType::IQ4_NL,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
    ];
    let matrices: Vec<Vec<u8>> = (kinds.iter())
        .map(|&kind| drawn(kind, rows, cols, rng))
        .collect();
    let matrices: Vec<Matrix> = (kinds.iter().zip(&matrices))
        .map(|(&kind, bytes)| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
        .collect();
    let spans = [
        (0, 1),
        (1, 20),
        (21, 0),
        (21, 40),
        (61, 33),
        (94, 2),
        (96, 130),
        (226, 5),
        (231, 33),
        (264, 20),
        (284, 3),
        (287, 40),
        (327, 33),
        (360, 12),
        (372, 33),
        (405, 20),
    ];
    let tokens = 425;
    let x: Vec<f32> = (0..tokens * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
    let rounded = gpu.rounded_to_int8(&gpu.upload(&x).unwrap(), cols).unwrap();
    let mut out = gpu.zeros(tokens * rows).unwrap();
    gpu.grouped_products(
        &on.iter().collect::<Vec<_>>(),
        &spans,
        &rounded,
        None,
        &mut out,
    )
    .unwrap();
    let got = gpu.download(&out).unwrap();
    for (matrix, &(first, count)) in matrices.iter().zip(&spans) {
        let span = &x[first * cols..(first + count) * cols];
        let levels = gpu.levels_of(matrix.kind());
        if let Some(Levels {
            grouped: Grouped::Whole(_),
            ..
        }) = levels
        {
            let got = &got[first * rows..(first + count) * rows];
            let off = off_from_decoded(gpu, matrix, span, got);
            assert!(
                off.is_none(),
                "{:?}: {}",
                matrix.kind(),
                off.unwrap_or_default()
            );
            continue;
        }
        // Beside copies past the few-token kernels' reach, a span takes the tile kernels, whose sums
        // the grouped ones match.
        let alone = products_on(gpu, matrix, &span.repeat(FEW_TOKENS + 1));
        let want = &alone[..count * rows];
        let got = &got[first * rows..(first + count) * rows];
        assert_eq!(
            got,
            want,
            "{:?}, tokens {first}..{} on {gpu:?}",
            matrix.kind(),
            first + count
        );
    }
}

/// Matrices copied in spans, other bytes between them, each hold their own bytes and multiply as
/// when copied alone, one at a time and grouped.
#[test]
fn matrices_copied_in_spans_multiply_as_copied_alone() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(5);
        let (rows, cols) = (130, 256);
        let kinds = [
            GgmlType::IQ2_XXS,
            GgmlType::Q6_K,
            GgmlType::IQ1_M,
            GgmlType::Q8_0,
            GgmlType::IQ1_S,
        ];
        let (mut span, mut places) = (Vec::new(), Vec::new());
        for &kind in &kinds {
            // The bytes of a matrix the copy has no use for, up to where the next matrix may start.
            span.extend(drawn(GgmlType::Q8_0, 2, 32, &mut rng));
            span.resize(span.len().next_multiple_of(MATRIX_ALIGN), 0);
            let bytes = drawn(kind, rows, cols, &mut rng);
            places.push(span.len()..span.len() + bytes.len());
            span.extend(bytes);
        }
        let matrices: Vec<Matrix> = (kinds.iter().zip(&places))
            .map(|(&kind, at)| {
                Matrix::new(kind, &[cols as u64, rows as u64], &span[at.clone()]).unwrap()
            })
            .collect();
        // Two spans, the second starting in the bytes before the third matrix.
        let split = places[1].end.next_multiple_of(MATRIX_ALIGN);
        let spans = [&span[..split], &span[split..]];
        let mut memory = CopyMemory::new(gpu, span.len() + spans.len() * SPAN_ALIGN).unwrap();
        // SAFETY: `span` outlives the copy.
        let copies = unsafe { copied_within(gpu, &spans, &matrices, &mut memory, WHOLE) };
        let alone: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
        for ((copy, alone), matrix) in copies.iter().zip(&alone).zip(&matrices) {
            let held = gpu.stream.download(&copy.bytes()).unwrap();
            assert_eq!(held, matrix.bytes(), "{:?}", matrix.kind());
            for tokens in [1, 33] {
                let x = gpu.upload(&vec![0.5_f32; tokens * cols]).unwrap();
                let products = |weights: &GpuMatrix| {
                    let mut out = gpu.zeros(tokens * rows).unwrap();
                    weights.apply(gpu, &x, &mut out).unwrap();
                    gpu.download(&out).unwrap()
                };
                assert_eq!(products(copy), products(alone), "{:?}", matrix.kind());
            }
        }
        let tokens = 42;
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let rounded = gpu.rounded_to_int8(&gpu.upload(&x).unwrap(), cols).unwrap();
        let spans = [(0, 3), (3, 1), (4, 33), (37, 3), (40, 2)];
        let grouped = |matrices: &[GpuMatrix]| {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            gpu.grouped_products(
                &matrices.iter().collect::<Vec<_>>(),
                &spans,
                &rounded,
                None,
                &mut out,
            )
            .unwrap();
            gpu.download(&out).unwrap()
        };
        assert_eq!(grouped(&copies), grouped(&alone));
    }
}

/// Matrices whose copies are queued in pieces of any size hold the bytes they hold in memory,
/// whichever spans the pieces end in.
#[test]
fn matrices_copied_in_pieces_hold_their_bytes() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(15);
        let spans = [(); 3].map(|()| drawn(GgmlType::Q8_0, 4, 256, &mut rng));
        let matrices: Vec<Matrix> = (spans.iter())
            .map(|bytes| Matrix::new(GgmlType::Q8_0, &[256, 4], bytes).unwrap())
            .collect();
        let spans = spans.each_ref().map(Vec::as_slice);
        let size = spans[0].len();
        for piece in [1 + size / 3, size, size + 1, 2 * size].map(Bytes) {
            let mut memory = CopyMemory::default();
            // SAFETY: the spans outlive the copies.
            let copies = unsafe { copied_within(gpu, &spans, &matrices, &mut memory, piece) };
            for (copy, span) in copies.iter().zip(spans) {
                assert_eq!(
                    gpu.stream.download(&copy.bytes()).unwrap(),
                    span,
                    "{piece:?}"
                );
            }
        }
    }
}

/// A copy never writes over memory whose matrices still live, and takes it again once they are
/// gone.
#[test]
fn copies_take_their_memory_again_once_its_matrices_are_gone() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(6);
        let [a, b, c] = [(); 3].map(|()| drawn(GgmlType::Q8_0, 4, 256, &mut rng));
        let mut memory = CopyMemory::new(gpu, a.len()).unwrap();
        let mut copy = |bytes: &[u8]| {
            let matrix = Matrix::new(GgmlType::Q8_0, &[256, 4], bytes).unwrap();
            // SAFETY: the bytes outlive the copy.
            unsafe { copied_within(gpu, &[bytes], &[matrix], &mut memory, WHOLE) }.remove(0)
        };
        let held = |copy: &GpuMatrix| gpu.stream.download(&copy.bytes()).unwrap();
        let (first, second) = (copy(&a), copy(&b));
        assert_eq!((held(&first), held(&second)), (a, b));
        let taken = Arc::as_ptr(&second.memory);
        drop((first, second));
        let third = copy(&c);
        assert_eq!(held(&third), c);
        assert!(
            ptr::eq(Arc::as_ptr(&third.memory), taken),
            "the memory taken again"
        );
    }
}

/// Parts copied into matrices that share their GPU memory land each at its place in its matrix.
#[test]
fn parts_fill_matrices_that_share_their_memory() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(14);
        let (rows, cols) = (4, 256);
        let [a, b] = [(); 2].map(|()| drawn(GgmlType::Q8_0, rows, cols, &mut rng));
        let zeros = vec![0_u8; 2 * a.len()];
        let matrices = [&zeros[..a.len()], &zeros[a.len()..]]
            .map(|bytes| Matrix::new(GgmlType::Q8_0, &[cols as u64, rows as u64], bytes).unwrap());
        let mut memory = CopyMemory::new(gpu, zeros.len() + SPAN_ALIGN).unwrap();
        // SAFETY: `zeros` outlives the copy, done below.
        let copies = unsafe { copied_within(gpu, &[&zeros], &matrices, &mut memory, WHOLE) };
        gpu.synchronize().unwrap();
        let [mut first, mut second]: [GpuMatrix; 2] = copies.try_into().unwrap();
        let half = a.len() / 2;
        for (copy, bytes) in [(&mut first, &a), (&mut second, &b)] {
            for at in [half, 0] {
                // SAFETY: `bytes` outlive the copy, done below.
                unsafe { gpu.copy_part(&bytes[at..at + half], copy, at) }.unwrap();
            }
        }
        gpu.synchronize().unwrap();
        let held = |copy: &GpuMatrix| gpu.stream.download(&copy.bytes()).unwrap();
        assert_eq!((held(&first), held(&second)), (a, b));
    }
}

/// An upload of many pieces comes back whole, each piece in its place.
#[test]
fn uploads_of_many_pieces_come_back_whole() {
    for gpu in in_turn() {
        let piece = INLINE_PIECE / size_of::<u32>();
        for len in [piece - 1, piece, piece + 1, 3 * piece + 7] {
            let values: Vec<u32> = (0..u32::try_from(len).unwrap()).collect();
            let back = gpu.download(&gpu.upload(&values).unwrap()).unwrap();
            assert!(back == values, "{len} values");
        }
    }
}

/// Memory stays page-locked for CUDA's GPUs while its lock lives, and is let go when it drops.
#[test]
fn memory_is_locked_while_its_lock_lives() {
    for gpu in cuda_in_turn() {
        let mut bytes = vec![7_u8; 3 * 4096 + 5];
        assert!(!gpu.is_locked(&bytes));
        let lock = gpu.lock(&mut bytes).unwrap();
        assert!(gpu.is_locked(&bytes) && gpu.is_locked(&bytes[4096..]));
        drop(lock);
        assert!(!gpu.is_locked(&bytes));
    }
}

/// Two BF16 matrices of the same shape, drawn from `seed`.
fn two_matrices(seed: u64) -> ([u64; 2], [Vec<u8>; 2]) {
    let (rows, cols) = (48, 256);
    let mut rng = StdRng::seed_from_u64(seed);
    let bytes = [(); 2].map(|()| drawn(GgmlType::BF16, rows, cols, &mut rng));
    ([cols as u64, rows as u64], bytes)
}

/// A matrix on the GPU copied back into page-locked host memory, which the host sees read-only as
/// it sees the model's weights, reads as it was; memory a GPU has not locked is refused where its
/// copies need it locked.
#[test]
fn a_matrix_copied_back_from_the_gpu_reads_as_it_was() {
    for gpu in in_turn() {
        let (dims, [sent, held]) = two_matrices(11);
        let on_gpu = gpu
            .matrix(&Matrix::new(GgmlType::BF16, &dims, &sent).unwrap())
            .unwrap();
        let mut region =
            Region::new(&[Matrix::new(GgmlType::BF16, &dims, &held).unwrap()]).unwrap();
        region.bytes_mut().copy_from_slice(&held);
        let locked = gpu.lock(region.bytes_mut()).unwrap();
        let resident = region.seal(Some(locked)).unwrap().remove(0);
        // SAFETY: nothing reads the resident's bytes until the gpu is done.
        unsafe { gpu.copy_back(&on_gpu, resident.matrix().bytes()) }.unwrap();
        gpu.synchronize().unwrap();
        assert_eq!(resident.matrix().bytes(), sent.as_slice());
        let unlocked = vec![0_u8; sent.len()];
        // OpenCL's copies take any memory of the process.
        if gpu.is_locked(&unlocked) {
            continue;
        }
        // SAFETY: nothing reads `unlocked` until the gpu is done.
        let refused = unsafe { gpu.copy_back(&on_gpu, &unlocked) };
        assert!(matches!(refused, Err(GpuError::Unlocked)), "{refused:?}");
        gpu.synchronize().unwrap();
        assert!(unlocked.iter().all(|&byte| byte == 0));
    }
}

/// A matrix of several stages arrives whole: each stage at its place, none overwritten while the
/// GPU copies it.
#[test]
fn matrices_of_many_stages_copy_whole() {
    for gpu in in_turn() {
        // A period that divides no stage, so a stage in the wrong place shows.
        let period: Vec<u8> = (0..1_000_003)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        let (cols, row) = (32 * 1024, 34 * 1024);
        let rows = (5 * STAGE / 2).div_ceil(row);
        let bytes = period.repeat((rows * row).div_ceil(period.len()))[..rows * row].to_vec();
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(GgmlType::Q8_0, &dims, &bytes).unwrap();
        let copy = gpu.matrix(&matrix).unwrap();
        let got = gpu.stream.download(&copy.bytes()).unwrap();
        let wrong =
            (got.chunks(STAGE).zip(bytes.chunks(STAGE))).position(|(got, want)| got != want);
        assert_eq!(
            (got.len(), wrong),
            (bytes.len(), None),
            "the stage that differs"
        );
    }
}

/// Parts copied out of pinned memory, in any order, make up the matrix on the GPU.
#[test]
fn parts_copied_from_pinned_memory_make_up_the_matrix() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let matrix = tiny.matrix("output.weight");
        let bytes = matrix.bytes();
        let mut pinned = gpu.pinned(bytes.len()).unwrap();
        let staged = pinned.bytes().unwrap();
        assert!(
            staged.iter().all(|&byte| byte == 0),
            "pinned memory starts zeroed"
        );
        staged.copy_from_slice(bytes);
        let mut copy = gpu.reserve(&matrix).unwrap();
        let third = bytes.len() / 3;
        for part in [third..bytes.len(), 0..third] {
            // SAFETY: the pinned bytes stay as they are until the gpu synchronizes below.
            unsafe { gpu.copy_part(&staged[part.clone()], &mut copy, part.start) }.unwrap();
        }
        gpu.synchronize().unwrap();
        let got = gpu.stream.download(&copy.bytes()).unwrap();
        assert_eq!(got.as_slice(), bytes);
    }
}

/// Spans fall on the host's clock: in the order the stream ran them, each between the host queuing
/// it and seeing it done, and lasting as long as the GPU took.
#[test]
fn spans_fall_on_the_hosts_clock() {
    for gpu in in_turn() {
        const BYTES: usize = 64 << 20;
        // Faster than any gpu's memory, so no span of `BYTES` written can be shorter.
        const FASTEST: usize = 10_000;
        let mut buffer = gpu.zeros(BYTES / size_of::<f32>()).unwrap();
        let mut timing = Timing::default();
        let mut host = Vec::new();
        for name in [c"first", c"second"] {
            let zeroed = || gpu.stream.zero(&mut buffer.slice_mut(..));
            let called = monotonic_ns();
            timing.time(&gpu.stream, name, BYTES, zeroed).unwrap();
            let queued = monotonic_ns();
            gpu.stream.synchronize().unwrap();
            host.push((called, queued, monotonic_ns()));
            thread::sleep(Duration::from_millis(10));
        }
        let spans = timing.spans().unwrap();
        let names: Vec<_> = spans.iter().map(|span| span.name).collect();
        assert_eq!(names, [c"first", c"second"]);
        // The gpu reaches the anchor and the host then reads its clock within the first call, so spans
        // are late by that call's time at most.
        let late = host[0].1 - host[0].0;
        for (span, (called, _, done)) in spans.iter().zip(&host) {
            assert_eq!(span.bytes, BYTES);
            let shortest = u64::try_from(BYTES / FASTEST).unwrap();
            assert!(span.end - span.start >= shortest, "{span:?} too short");
            assert!(
                *called <= span.start && span.end <= done + late,
                "{span:?} called at {called}, done by {done}, {late} late at most"
            );
        }
        assert!(spans[0].end <= spans[1].start, "{spans:?}");
    }
}

#[test]
fn spans_are_reported_once() {
    for gpu in in_turn() {
        let mut buffer = gpu.zeros(1).unwrap();
        let mut timing = Timing::default();
        assert!(timing.spans().unwrap().is_empty());
        let zeroed = || gpu.stream.zero(&mut buffer.slice_mut(..));
        timing.time(&gpu.stream, c"zeroed", 4, zeroed).unwrap();
        gpu.stream.synchronize().unwrap();
        assert_eq!(timing.spans().unwrap().len(), 1);
        assert!(
            timing.anchor.is_none(),
            "the next work is timed from an anchor of its own"
        );
        assert!(timing.spans().unwrap().is_empty());
    }
}

/// A stream's wait on the GPU for a word in pinned memory that the hold's drop sets; only a test
/// run [`alone`] holds a stream, as a driver call that waits for every stream waits for the hold.
struct Hold {
    context: Arc<CudaContext>,
    word: *mut u32,
    passed: CudaEvent,
}

impl Drop for Hold {
    fn drop(&mut self) {
        // SAFETY: the word stays allocated until the stream is past its wait.
        unsafe { self.word.write_volatile(1) };
        self.passed.synchronize().unwrap();
        self.context.bind_to_thread().unwrap();
        // SAFETY: `held` allocated the word, which the wait no longer reads.
        unsafe { result::free_host(self.word.cast()) }.unwrap();
    }
}

/// Holds the work queued on `stream` after this until the hold drops, the GPU waiting so that the
/// driver's threads go on.
fn held(stream: &CudaStream) -> Hold {
    let context = stream.context().clone();
    context.bind_to_thread().unwrap();
    // SAFETY: the word is set below before the wait can read it.
    let word = unsafe { result::malloc_host(size_of::<u32>(), sys::CU_MEMHOSTALLOC_DEVICEMAP) };
    let word = word.unwrap().cast::<u32>();
    // SAFETY: the word was just allocated, and nothing reads it yet.
    unsafe { word.write_volatile(0) };
    let mut on_gpu = 0;
    // SAFETY: the word is pinned memory mapped for the GPU.
    unsafe { sys::cuMemHostGetDevicePointer_v2(&raw mut on_gpu, word.cast(), 0) }
        .result()
        .unwrap();
    let at_least = sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32;
    // SAFETY: the word outlives the wait, as the hold frees it only once the stream is past it.
    unsafe { sys::cuStreamWaitValue32_v2(stream.cu_stream(), on_gpu, 1, at_least) }
        .result()
        .unwrap();
    let passed = stream.record_event(None).unwrap();
    Hold {
        context,
        word,
        passed,
    }
}

/// Far longer than any test's work takes, so a wait for it ends only where the work hangs.
const HANG: Duration = Duration::from_secs(20);

/// Whether `done` comes true within [`HANG`].
fn within_hang(done: impl Fn() -> bool) -> bool {
    let until = Instant::now() + HANG;
    while !done() {
        if Instant::now() > until {
            return false;
        }
        thread::yield_now();
    }
    true
}

/// The names of the spans in two reports on `gpu`, one while the work `running` is held and one once
/// it is done.
fn reported_around_a_hold(gpu: &Gpu) -> [Vec<&'static CStr>; 2] {
    // A stream of its own, so other tests' work waits for none of this.
    let context = gpu.stream.cuda().stream().context();
    let stream = Queue::of_cuda(cuda::Queue::of(context.new_stream().unwrap()));
    let mut buffer = gpu.zeros(1).unwrap();
    let mut timing = Timing::default();
    let mut zeroed = || stream.zero(&mut buffer.slice_mut(..));
    timing.time(&stream, c"done", 4, &mut zeroed).unwrap();
    stream.synchronize().unwrap();
    let running = || {
        let hold = held(stream.cuda().stream());
        zeroed()?;
        Ok(hold)
    };
    let hold = timing.time(&stream, c"running", 4, running).unwrap();
    let first = timing.spans().unwrap();
    drop(hold);
    stream.synchronize().unwrap();
    [first, timing.spans().unwrap()].map(|spans| spans.iter().map(|span| span.name).collect())
}

/// A report takes the work the stream has done and leaves the rest, unfinished, to a later one.
#[test]
fn spans_wait_for_a_report_after_their_work() {
    alone(|| {
        for gpu in cuda_in_turn() {
            assert_eq!(reported_around_a_hold(gpu), [[c"done"], [c"running"]]);
        }
    });
}

/// What is free of a GPU's memory is some of all there is, and asking for it leaves the thread
/// in the CUDA context of another GPU it was in, as its work there counts on.
#[test]
fn asking_for_memory_leaves_the_thread_in_its_context() {
    for gpu in cuda_in_turn() {
        let memory = gpu.memory().unwrap();
        let some = Bytes(0) < memory.free && memory.free <= memory.total;
        assert!(some, "{memory:?}");
        assert_ne!(gpu.name().unwrap(), "");
        let count = usize::try_from(result::device::get_count().unwrap()).unwrap();
        for ordinal in (0..count)
            .map(Ordinal)
            .filter(|&ordinal| ordinal != gpu.ordinal())
        {
            let working = Gpu::new(ordinal).unwrap();
            let context = working.stream.cuda().stream().context();
            context.bind_to_thread().unwrap();
            gpu.memory().unwrap();
            let current = result::ctx::get_current().unwrap();
            assert_eq!(current, Some(context.cu_ctx()), "GPU {ordinal}");
        }
    }
}

/// Memory freed in a single token's pass goes to the next allocation of its size, zeroed when zeros
/// are asked for.
#[test]
fn a_pass_takes_the_memory_it_freed_again() {
    for gpu in own_with_stand_ins() {
        let at = |buffer: &Buffer<f32>| buffer.device_ptr(&gpu.stream).0;
        // SAFETY: the test's work is on the work's queue alone.
        let pass = unsafe { gpu.untracked() };
        let ones = gpu.upload(&[1.0f32; 1000]).unwrap();
        let freed = at(&ones);
        drop(ones);
        let zeros = gpu.zeros(1000).unwrap();
        assert_eq!(at(&zeros), freed, "the memory freed");
        assert!(gpu.download(&zeros).unwrap() == [0.0; 1000], "zeros");
        drop(zeros);
        drop(pass);
    }
}

/// Memory a pass frees stays for the next pass, and is freed once a pass goes without it or a pass
/// of many tokens comes.
#[test]
fn spare_memory_lasts_a_pass_unused() {
    for gpu in own_with_stand_ins() {
        let spare = || gpu.spare.lock().unwrap().bytes();
        let pass = |free: bool| {
            // SAFETY: the test's work is on the work's queue alone.
            let _pass = unsafe { gpu.untracked() };
            if free {
                drop(gpu.zeros(1000).unwrap());
            }
        };
        drop(gpu.zeros(1000).unwrap());
        assert_eq!(spare(), Bytes(0), "kept only in passes");
        pass(true);
        assert_eq!(spare(), Bytes(4000), "kept for the next pass");
        pass(false);
        assert_eq!(spare(), Bytes(4000), "kept through a pass");
        pass(false);
        assert_eq!(spare(), Bytes(0), "freed after a pass without it");
        pass(true);
        gpu.free_spare();
        assert_eq!(spare(), Bytes(0), "freed for many tokens");
    }
}

/// Values copied while the GPU's queues go unsynced reach work that reads them at once, though the
/// copies' queue is busy for milliseconds; the syncing resumes after.
#[test]
fn untracked_copies_reach_the_work_that_reads_them() {
    const BYTES: usize = 256 << 20;
    // A gpu of its own, as the other tests' gpu keeps its queues synced.
    for gpu in own_with_stand_ins() {
        let mut busy = gpu.copies.alloc_zeros::<u8>(BYTES).unwrap();
        let values: Vec<f32> = (0..=u16::MAX).map(f32::from).collect();
        // SAFETY: the values copied are the only ones read on the other queue.
        let untracked = unsafe { gpu.untracked() };
        for _ in 0..8 {
            gpu.copies.zero(&mut busy.slice_mut(..)).unwrap();
        }
        let copy = (gpu.copy_filled(values.len(), |to| to.copy_from_slice(&values))).unwrap();
        let got = gpu.stream.download(&copy.slice(..)).unwrap();
        drop(untracked);
        assert!(gpu.tracks(), "synced again");
        assert!(got == values, "the values as filled");
    }
}

/// Values uploaded ahead reach the work that reads them, and neither they nor the copies queued
/// after wait for the work before, also once their memory is freed.
#[test]
fn values_uploaded_ahead_pass_the_work_before() {
    let values: Vec<f32> = (0..8).flat_map(|_| 0..=u16::MAX).map(f32::from).collect();
    alone(|| {
        for gpu in own_of_each_cuda_architecture() {
            let hold = held(gpu.stream.cuda().stream());
            let fill = |to: &mut [f32]| to.copy_from_slice(&values);
            let ahead = gpu.upload_ahead(values.len(), fill).unwrap();
            let read = gpu.queue_download(&ahead).unwrap();
            gpu.copy_filled(4, |to| to.fill(1.0)).unwrap();
            let copied = gpu.mark_copies().unwrap();
            let passed = within_hang(|| copied.reached().unwrap());
            drop(hold);
            assert!(passed, "the copies waited for the work");
            assert!(read.values().unwrap() == values, "the values as filled");
        }
    });
}

/// A GPU takes in what another one's downloads brought, few values and many, while its copies are
/// behind and the other's next downloads land.
#[test]
fn values_go_from_one_gpu_to_another_as_they_landed() {
    const BUSY: usize = 256 << 20;
    let gpus: Vec<_> = own_with_stand_ins().collect();
    for from in &gpus {
        for to in &gpus {
            let mut busy = to.copies.alloc_zeros::<u8>(BUSY).unwrap();
            for len in [7, INLINE_FILLED / size_of::<f32>() + 1, 1 << 20] {
                for _ in 0..8 {
                    to.copies.zero(&mut busy.slice_mut(..)).unwrap();
                }
                let values = [1.0, 2.0, 3.0].map(|value| vec![value; len]);
                let taken = values.each_ref().map(|values| {
                    let on_gpu = from.upload(values).unwrap();
                    to.take_in(from.queue_download(&on_gpu).unwrap()).unwrap()
                });
                let got = taken.map(|taken| to.download(&taken).unwrap());
                let (from, to) = (from.ordinal(), to.ordinal());
                assert!(got == values, "{len} values from {from:?} to {to:?}");
            }
        }
    }
}

/// Queued downloads give the values the work before them wrote, of each type and length, in a run
/// of downloads of more bytes and of fewer that reuse each other's memory.
#[test]
fn queued_downloads_give_the_values_before_them() {
    for gpu in in_turn() {
        for len in [1_u32, 100, 5000, 3] {
            let values: Vec<u32> = (0..len).map(|v| v * 7 + len).collect();
            let download = gpu.queue_download(&gpu.upload(&values).unwrap()).unwrap();
            assert_eq!(download.values().unwrap(), values);
        }
        let values: Vec<f32> = (0..1000_u16).map(f32::from).collect();
        let mut on_gpu = gpu.upload(&values).unwrap();
        let download = gpu.queue_download(&on_gpu).unwrap();
        gpu.stream.zero(&mut on_gpu.slice_mut(..)).unwrap();
        assert_eq!(download.values().unwrap(), values);
    }
}

/// Uploads filled in place each hold the values they were filled with, though each later one
/// fills the same memory again, with more values and with fewer, the fewest going over in pieces.
#[test]
fn filled_uploads_hold_what_they_were_filled_with() {
    for gpu in in_turn() {
        let inline = INLINE_FILLED / size_of::<f32>();
        let fills: Vec<Vec<f32>> = (0..5_u16)
            .zip([inline + 1, 2 * inline, 10, inline, inline + 7])
            .map(|(i, len)| {
                (0..len)
                    .map(|j| f32::from(i) * 1e5 + f32::from(u16::try_from(j % 50_000).unwrap()))
                    .collect()
            })
            .collect();
        let copies: Vec<Buffer<f32>> = (fills.iter())
            .map(|values| {
                (gpu.upload_filled(values.len(), |to| to.copy_from_slice(values))).unwrap()
            })
            .collect();
        for (copy, values) in copies.iter().zip(&fills) {
            assert_eq!(&gpu.download(copy).unwrap(), values);
        }
    }
}

/// Uploads of as many values as memory was locked for, and of fewer, are filled in that memory, on
/// the work's queue and among the copies.
#[test]
fn uploads_are_filled_in_the_memory_locked_for_them() {
    for gpu in own_with_stand_ins() {
        let most = [3, 2].map(|times| times * INLINE_FILLED / size_of::<f32>());
        gpu.lock_uploads(most[0], most[1]).unwrap();
        let locked = [&gpu.filled, &gpu.copies_filled].map(|filled| {
            let mut filled = filled.lock().unwrap();
            filled.values(&gpu.stream, 1).unwrap().as_ptr()
        });
        for less in [0, 1000, 1] {
            let mut filled = [ptr::null(); 2];
            let fill = |to: &mut [f32]| filled[0] = to.as_ptr();
            gpu.upload_filled(most[0] - less, fill).unwrap();
            let fill = |to: &mut [f32]| filled[1] = to.as_ptr();
            gpu.copy_filled(most[1] - less, fill).unwrap();
            assert_eq!(filled, locked, "{less} values fewer");
        }
    }
}

/// Downloads at once, as many and as large as memory was locked for, land in that memory, though
/// smaller ones are on their way beside them.
#[test]
fn downloads_land_in_the_memory_locked_for_them() {
    const MOST: usize = 100_000;
    for gpu in own_with_stand_ins() {
        let at = |download: &Download<u8>| download.read().unwrap().as_ptr();
        let small = gpu.upload(&[0_u8; LANDING]).unwrap();
        drop(gpu.queue_download(&small).unwrap());
        gpu.lock_downloads(2, Bytes(MOST)).unwrap();
        let locked: BTreeSet<*const u8> = (gpu.landings.lock().unwrap().iter())
            .filter(|landing| landing.memory.len() == MOST)
            .map(|landing| landing.memory.as_slice().unwrap().as_ptr())
            .collect();
        for len in [MOST, MOST - 1] {
            let large = gpu.upload(&vec![0_u8; len]).unwrap();
            let beside = gpu.queue_download(&small).unwrap();
            let two = [(); 2].map(|()| gpu.queue_download(&large).unwrap());
            assert_eq!(BTreeSet::from(two.each_ref().map(at)), locked);
            assert!(!locked.contains(&at(&beside)));
        }
    }
}

/// Memory lent to copies goes back to the GPU whole once the matrices copied into it are gone.
#[test]
fn lent_memory_goes_back_whole() {
    for gpu in cuda_in_turn() {
        let Api::Cuda(cuda::Device { lent, .. }) = &gpu.api else {
            unreachable!("a CUDA GPU");
        };
        let (dims, [bytes, _]) = two_matrices(13);
        let matrix = Matrix::new(GgmlType::BF16, &dims, &bytes).unwrap();
        let mut memory = CopyMemory::lent(gpu, Bytes::mib(8)).unwrap();
        let [all, unused] = pooled(lent.0).unwrap();
        assert!(all - unused >= 8 << 20, "the memory is in use");
        // SAFETY: `bytes` outlives the copy.
        let copies = unsafe { copied_within(gpu, &[&bytes], &[matrix], &mut memory, WHOLE) };
        assert_eq!(memory.size(), Bytes::mib(8));
        drop(memory);
        let held = gpu.stream.download(&copies[0].bytes()).unwrap();
        assert_eq!(held, bytes);
        gpu.take_back().unwrap();
        assert!(pooled(lent.0).unwrap()[0] > 0, "a copy holds it");
        drop(copies);
        gpu.take_back().unwrap();
        assert_eq!(pooled(lent.0).unwrap(), [0, 0]);
    }
}

/// A mebibyte is 2^20 bytes and a gibibyte 2^30.
#[test]
fn binary_units_count_bytes() {
    assert_eq!(Bytes::mib(3), Bytes(3 * 1024 * 1024));
    assert_eq!(Bytes::gib(2), Bytes::mib(2048));
}

/// The pool the memory of `values` comes from.
fn pool_of(gpu: &'static Gpu, values: &Slice<f32>) -> sys::CUmemoryPool {
    let (at, _read) = values.device_ptr(&gpu.stream);
    let mut pool: sys::CUmemoryPool = ptr::null_mut();
    let attribute = CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE;
    // SAFETY: the driver writes the pool's handle to `pool`.
    unsafe { sys::cuPointerGetAttribute((&raw mut pool).cast(), attribute, at) }
        .result()
        .unwrap();
    pool
}

/// Lasting buffers come zeroed from the GPU's pool for them, apart from the passes' buffers.
#[test]
fn lasting_buffers_come_zeroed_from_a_pool_of_their_own() {
    for gpu in cuda_in_turn() {
        let Api::Cuda(cuda::Device { lasting: pool, .. }) = &gpu.api else {
            unreachable!("a CUDA GPU");
        };
        let lasting = gpu.lasting_zeros(1000).unwrap();
        assert_eq!(gpu.download(&lasting).unwrap(), vec![0.0; 1000]);
        let passing = gpu.zeros(1000).unwrap();
        assert_eq!(pool_of(gpu, &lasting), pool.0);
        assert_ne!(pool_of(gpu, &passing), pool.0);
    }
}

/// The driver's answer to an allocation on a full GPU.
const FULL: DriverError = DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY);

/// A driver error other than a full GPU.
const OTHER: DriverError = DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE);

/// What `retrying` does, in the order it does it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    Try,
    Wait,
    HandBack,
}

/// Allocates with `outcomes` in turn: the result, and the tries and steps taken.
fn retried(outcomes: &[Result<u32, DriverError>]) -> (Result<u32, DriverError>, Vec<Event>) {
    let mut outcomes = outcomes.iter().copied();
    let events = RefCell::new(Vec::new());
    let step = |event| {
        events.borrow_mut().push(event);
        Ok(())
    };
    let got = retrying(
        || {
            events.borrow_mut().push(Event::Try);
            (outcomes.next().expect("an outcome per try")).map_err(GpuError::Driver)
        },
        || step(Event::Wait),
        || step(Event::HandBack),
    );
    let got = got.map_err(|error| match error {
        GpuError::Driver(error) => error,
        error => panic!("{error}"),
    });
    (got, events.into_inner())
}

/// A full GPU tries again after the wait, then a last time after the hand-back; any other outcome
/// is the result.
#[test]
fn a_full_gpu_tries_again_after_the_wait_then_after_the_hand_back() {
    use Event::{HandBack, Try, Wait};
    assert_eq!(retried(&[Ok(7)]), (Ok(7), vec![Try]));
    assert_eq!(retried(&[Err(FULL), Ok(7)]), (Ok(7), vec![Try, Wait, Try]));
    let ladder = vec![Try, Wait, Try, HandBack, Try];
    assert_eq!(
        retried(&[Err(FULL), Err(FULL), Ok(7)]),
        (Ok(7), ladder.clone())
    );
    assert_eq!(
        retried(&[Err(FULL), Err(FULL), Err(FULL)]),
        (Err(FULL), ladder)
    );
    assert_eq!(retried(&[Err(OTHER)]), (Err(OTHER), vec![Try]));
    assert_eq!(
        retried(&[Err(FULL), Err(OTHER)]),
        (Err(OTHER), vec![Try, Wait, Try])
    );
}

/// An allocation's outcome: memory, a full GPU or another error.
fn outcome() -> impl Strategy<Value = Result<u32, DriverError>> {
    prop_oneof![any::<u32>().prop_map(Ok), Just(Err(FULL)), Just(Err(OTHER))]
}

proptest! {
    /// Covers every mix of outcomes the driver can give, beyond the six cases: at most three tries,
    /// the steps in order between them, and the last outcome tried as the result.
    #[test]
    fn tries_end_at_the_first_outcome_but_full_or_after_three(
        outcomes in proptest::collection::vec(outcome(), 4),
    ) {
        let tries = outcomes.iter().position(|o| *o != Err(FULL)).map_or(3, |at| at.min(2) + 1);
        let ladder = [Event::Try, Event::Wait, Event::Try, Event::HandBack, Event::Try];
        let (got, events) = retried(&outcomes);
        prop_assert_eq!(events, &ladder[..2 * tries - 1]);
        prop_assert_eq!(got, outcomes[tries - 1]);
    }
}
