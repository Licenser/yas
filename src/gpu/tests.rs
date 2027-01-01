use super::picked::Picked;
use super::{
    BLOCKS_PER_MULTIPROCESSOR, Buffer, Bytes, BytesError, Choice, CopyMemory, Download,
    EachRounding, FEW_TOKENS, Form, Formed, Forms, Gpu, GpuError, GpuMatrix, GroupedKernels,
    IN_TURN_PARTS, INLINE_FILLED, INLINE_PIECE, INT8_GROUP, INT8_TOKEN_GROUP, INT8_WIDE, Int8Tile,
    LANDING, LaunchConfig, MATRIX_ALIGN, MOST_MATRICES, Moved, OfKind, Parts, ProductsTo,
    ROWS_PER_BLOCK, Roundings, SPAN_ALIGN, STAGE, Slice, SquaredRows, TILE_COLS, TILE_ROWS,
    TILE_THREADS, TOKENS_PER_WARP, Timing, TokenPicks, TokenRows, Tokens, Way, architecture,
    each_architecture, form_blocks, gpu_of, group_blocks, idles, in_order_launch, in_turn,
    int8_row_bytes, monotonic_ns, own_with_stand_ins, packed_lanes, parts_order, reads_once,
    row_form_for, tile_for, tiles_of, token_blocks,
};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Turing};
use crate::backend::{Grouped, Many, ROW_FORMS, RowShare, TILE_TOKENS, TileForm};
use crate::deepseek41::fixture::Reference;
use crate::experts::activation::Activation;
use crate::fixture::values;
use crate::kernels::Kernel;
use crate::matrix::{Matrix, Region};
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use crate::quant::{Rounding, WeightType, int8, rotate};
use crate::rows::{Activated, Norm, RowKernels, Squares};
use half::f16;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};
use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use std::{ptr, thread};

/// The types that hold floats, and those that hold int8 levels.
pub(super) static KINDS: LazyLock<[Vec<NumberFormat>; 2]> = LazyLock::new(|| {
    let all = WeightType::ALL.iter().copied();
    let (levels, floats): (Vec<_>, Vec<_>) = all.partition(|&kind| int8::product(kind).is_some());
    [floats, levels].map(|kinds| kinds.into_iter().map(WeightType::format).collect())
});

/// The types of int8 levels whose rows can have widths that the int8 tiles do not take.
pub(super) const SMALL_BLOCKS: [NumberFormat; 8] = [
    NumberFormat::Q8_0,
    NumberFormat::MXFP4,
    NumberFormat::IQ4_NL,
    NumberFormat::Q4_0,
    NumberFormat::Q4_1,
    NumberFormat::Q5_0,
    NumberFormat::Q5_1,
    NumberFormat::Q2_0,
];

/// Pieces that take in all there is to copy.
pub(super) const WHOLE: Bytes = Bytes(usize::MAX);

/// Copies of `matrices` within `spans` into `memory` of `gpu`, queued `piece` bytes at a time.
///
/// # Safety
///
/// As [`Gpu::lay_within`].
pub(super) unsafe fn copied_within(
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

/// The type of the rows of `matrix`.
fn type_of(matrix: &Matrix) -> WeightType {
    WeightType::of(matrix.kind()).unwrap()
}

/// Where `gpu`'s products `got` of `matrix` with `x` are off the decoded rows' dot products by
/// more than f32 rounding; a chunk of tokens is rounded to int8 first where `gpu` multiplies the
/// type in int8, and both are rotated where the type's weights are.
pub(super) fn off_from_decoded(
    gpu: &Gpu,
    matrix: &Matrix,
    x: &[f32],
    got: &[f32],
) -> Option<String> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let rounded;
    let rotated = type_of(matrix).rounding() == Rounding::Rotated;
    let x = if rotated {
        let mut turned = x.to_vec();
        rotate(&mut turned);
        rounded = rounded_to_int8(&turned);
        &rounded
    } else if gpu.multiplies_in_int8(type_of(matrix), cols) {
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
        if rotated {
            rotate(&mut row);
        }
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

/// `cols`, or the next number of columns that whole blocks of `kind` fill.
fn whole(kind: NumberFormat, cols: usize) -> usize {
    cols.next_multiple_of(kind.layout().block)
}

fn kind() -> impl Strategy<Value = NumberFormat> {
    prop_oneof![select(&KINDS[0][..]), int8_kind()]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Memory that grows keeps what was written to it, the rest zeros, also past the most that it was made for; where a
    /// GPU grows it in place, it stays at its address up to there and takes whole pages.
    #[test]
    fn memory_grows_around_what_it_holds(
        architecture in architecture(),
        lens in proptest::collection::vec(1_usize..3 << 19, 1..5),
        most in 1_usize..3 << 19,
    ) {
        let gpu = gpu_of(architecture);
        let mut buffer = gpu.growing_zeros::<u32>(lens[0], most).unwrap();
        let aside = most.max(lens[0]);
        let address = |buffer: &Buffer<u32>| buffer.device_ptr(&gpu.stream).0;
        let (first, mut want) = (address(&buffer), vec![0; lens[0]]);
        for (len, mark) in lens.into_iter().zip(1..) {
            gpu.grow(&mut buffer, len).unwrap();
            want.resize(want.len().max(len), 0);
            prop_assert!(gpu.download(&buffer).unwrap() == want, "{} values", want.len());
            if let Some(page) = gpu.page().filter(|_| want.len() <= aside) {
                prop_assert_eq!(address(&buffer), first);
                prop_assert_eq!(buffer.takes().0, (4 * want.len()).next_multiple_of(page.0));
            }
            let last = want.len() - 1;
            want[last] = mark;
            gpu.upload_at(&[mark], &mut buffer, last).unwrap();
        }
    }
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
        let block = kind.layout().block;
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
        // Many tokens of a matrix in floats take one of two kernels, by how many they are.
        let floats = weights.kind().filter(|kind| gpu.floats_of(*kind).is_some());
        let tiled = |tokens| {
            floats.is_some_and(|kind| gpu.tiled_kernel(kind, rows, cols, tokens, 0).is_some())
        };
        let least = if tokens > FEW_TOKENS { FEW_TOKENS + 1 } else { 2 };
        let same = (least..tokens).find(|&copies| tiled(copies) == tiled(tokens));
        let copies = same.unwrap_or(tokens.max(least));
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let pair = products(&token.repeat(copies));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let (got, want) = (&batch[t * rows..(t + 1) * rows], &pair[..rows]);
            prop_assert_eq!(bits(got), bits(want), "token {}", t);
        }
    }

    /// Tokens in tiles that add up in order give the bits of a few at a time, which the kernel of any tokens
    /// multiplies, for rows of widths the int8 tiles do not take.
    #[test]
    fn tokens_in_tiles_in_order_multiply_as_a_few_at_a_time(
        architecture in architecture(),
        kind in select(&SMALL_BLOCKS[..]),
        rows in 1..400_usize,
        blocks in 1..20_usize,
        tokens in prop_oneof![1..17_usize, 17..150_usize],
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let tiles = gpu.levels_of(WeightType::of(kind).unwrap()).and_then(|levels| levels.in_order.as_ref());
        prop_assume!(tiles.is_some());
        let block = kind.layout().block;
        // A block more where the int8 tiles would take the width.
        let blocks = if (blocks * block).is_multiple_of(128) { blocks + 1 } else { blocks };
        let cols = blocks * block;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let weights = gpu.matrix(&matrix).unwrap();
        let mut out = gpu.zeros(tokens * rows).unwrap();
        let launch = in_order_launch(tiles.unwrap(), rows, tokens);
        let on = gpu.upload(&x).unwrap();
        weights.multiply_floats(gpu, launch, &on, &mut out, i32::try_from(tokens).unwrap()).unwrap();
        let want = x.chunks(FEW_TOKENS * cols).flat_map(|few| on_gpu(gpu, &matrix, few));
        let want: Vec<u32> = want.map(f32::to_bits).collect();
        let got: Vec<u32> = gpu.download(&out).unwrap().into_iter().map(f32::to_bits).collect();
        prop_assert_eq!(got, want);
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
        let step = kind.layout().block.max(128);
        let cols = wanted.div_ceil(step) * step;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let gpu = gpu_of(architecture);
        let weights = gpu.matrix(&matrix).unwrap();
        let x = gpu.upload(&x).unwrap();
        let rounding = weights.rounding().unwrap();
        let rounded = gpu.rounded(rounding, &x, cols).unwrap();
        let mut alone = gpu.zeros(tokens * rows).unwrap();
        weights.apply(gpu, &x, &mut alone).unwrap();
        let mut given = gpu.zeros(tokens * rows).unwrap();
        weights.apply(gpu, Tokens::with_rows(&x, &rounded, rounding), &mut given).unwrap();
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
        let block = kind.layout().block;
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
                gpu.multiplies_in_int8(type_of(&matrix), cols),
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
                gpu.multiplies_in_int8(type_of(&matrix), cols),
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

/// Each architecture's kernels read every code of `S2_E8P`, a place in the grid and the signs of its eight values, as
/// the CPU does: one token's, a few's and those of tiles.
#[test]
fn every_code_of_s2_e8p_multiplies_as_decoded() {
    let codes: Vec<u16> = (0..=u16::MAX).collect();
    let bytes: Vec<u8> = (codes.chunks(32))
        .flat_map(|codes| {
            let head = [0x00, 0x3C, 0xFF, 0xFF, 0xFF, 0xFF];
            head.into_iter()
                .chain(codes.iter().flat_map(|code| code.to_le_bytes()))
        })
        .collect();
    let matrix = Matrix::new(NumberFormat::S2_E8P, &[256, 1 << 11], &bytes).unwrap();
    let mut rng = StdRng::seed_from_u64(31);
    for gpu in each_architecture() {
        for tokens in [1, 3, 40] {
            let x: Vec<f32> = (0..tokens * matrix.cols())
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let off = off_from_decoded(gpu, &matrix, &x, &products_on(gpu, &matrix, &x));
            assert_eq!(off, None, "{tokens} tokens on {gpu:?}");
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
                let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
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

/// The int8 rows of `x`, tokens of `cols` values, by each rounding that `matrices` take.
pub(super) fn rows_for(
    gpu: &Gpu,
    matrices: &[&GpuMatrix],
    x: &Slice<f32>,
    cols: usize,
) -> EachRounding<Buffer<u8>> {
    let roundings = Roundings::taken_by(matrices.iter().copied());
    (roundings.each(|rounding| gpu.rounded(rounding, x, cols))).unwrap()
}

/// Asserts that the products of `picked` from a table of matrices of `kinds` in turn are the floats of the
/// matrices' own single-token kernels.
pub(super) fn assert_picked_as_alone(gpu: &Gpu, kinds: &[NumberFormat], picked: Picked) {
    let Picked {
        rows,
        cols,
        count,
        runs,
        tokens,
        per_row,
        awaited,
        in_order,
        ..
    } = picked;
    let places = if in_order { count / tokens } else { 16 };
    let mut rng = StdRng::seed_from_u64(7);
    let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
    let on: Vec<GpuMatrix> = (kinds.iter().cycle().take(kinds.len().max(3)))
        .map(|&kind| {
            let bytes = drawn(kind, rows, cols, &mut rng);
            gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
                .unwrap()
        })
        .collect();
    let at = |place: usize| &on[place % on.len()];
    let there: Vec<_> = (0..runs * places).map(|place| Some(at(place))).collect();
    let table = gpu.matrix_table(&there).unwrap();
    // A token picks no matrix twice.
    let picks: Vec<usize> = (0..tokens)
        .flat_map(|_| {
            if in_order {
                (0..places).collect()
            } else {
                sample(&mut rng, places, count / tokens).into_vec()
            }
        })
        .collect();
    let ids: Vec<u32> = picks.iter().map(|&p| u32::try_from(p).unwrap()).collect();
    let x: Vec<f32> = (0..count / per_row * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let rounded = rows_for(
        gpu,
        &on.iter().collect::<Vec<_>>(),
        &gpu.upload(&x).unwrap(),
        cols,
    );
    let named = TokenPicks {
        ids: &gpu.upload(&ids).unwrap(),
        tokens,
        per_row,
        awaited,
        in_order,
    };
    let mut got = gpu.zeros(runs * count * rows).unwrap();
    gpu.picked_int8_products(
        &table,
        named,
        (&rounded, int8_row_bytes(cols)),
        runs,
        &mut got,
    )
    .unwrap();
    let bits = |b: &Slice<f32>| -> Vec<u32> {
        let floats = gpu.download(b).unwrap();
        floats.iter().map(|v| v.to_bits()).collect()
    };
    for (i, got) in bits(&got).chunks_exact(rows).enumerate() {
        let (run, pick) = (i / count, i % count);
        let token = gpu.upload(&x[pick / per_row * cols..][..cols]).unwrap();
        let mut alone = gpu.zeros(rows).unwrap();
        at(run * places + picks[pick])
            .apply(gpu, &token, &mut alone)
            .unwrap();
        assert!(got == bits(&alone), "{kinds:?}, product {i}");
    }
}

fn int8_kind() -> impl Strategy<Value = NumberFormat> {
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
        let rounded = rows_for(gpu, &on, &gpu.upload(&tokens).unwrap(), cols);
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
        let rounded = gpu.rounded(on[0].rounding().unwrap(), &gpu.upload(&all).unwrap(), cols).unwrap();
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
        (kinds, takes) in (proptest::collection::vec((int8_kind(), 1..=FEW_TOKENS), 1..6))
            .prop_map(|each| each.into_iter().unzip::<_, _, Vec<_>, Vec<_>>()),
        rows in 1..40_usize,
        cols in (1..10_usize).prop_map(|steps| steps * 256),
        tokens in 1..=FEW_TOKENS,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let on: Vec<GpuMatrix> = (kinds.iter())
            .map(|&kind| {
                let bytes = drawn(kind, rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let mut count = 0;
        let spans: Vec<(usize, usize)> = (takes.iter())
            .map(|&take| {
                count += take;
                (count - take, take)
            })
            .collect();
        let listed: Vec<u32> = (0..count)
            .map(|_| rng.random_range(0..u32::try_from(tokens).unwrap()))
            .collect();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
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
        let rounded = rows_for(gpu, &on, &token, cols);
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

/// Rows past a round of all blocks' warps give each of a few tokens the floats they give it alone.
#[test]
fn rows_of_more_than_a_round_of_warps_give_their_own_products() {
    let (cols, tokens) = (2304, 5);
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(0);
        // The first matrix alone fills a round of blocks of 24 warps.
        let round = gpu.multiprocessors() as usize * 24;
        let on: Vec<GpuMatrix> = [round, 37, 400]
            .iter()
            .map(|&rows: &usize| {
                let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
                let bytes = drawn(NumberFormat::Q8_0, rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(NumberFormat::Q8_0, &dims, &bytes).unwrap())
                    .unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let all: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let floats = gpu.upload(&all).unwrap();
        let rounded = gpu
            .rounded(on[0].rounding().unwrap(), &floats, cols)
            .unwrap();
        let mut outs: Vec<Buffer<f32>> = (on.iter())
            .map(|matrix| gpu.zeros(tokens * matrix.rows()).unwrap())
            .collect();
        let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
        gpu.one_row_int8_products(&on, &rounded, tokens, &mut each)
            .unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (m, (matrix, got)) in on.iter().zip(&outs).enumerate() {
            let got = gpu.download(got).unwrap();
            for (t, token) in all.chunks_exact(cols).enumerate() {
                let mut alone = gpu.zeros(matrix.rows()).unwrap();
                matrix
                    .apply(gpu, &gpu.upload(token).unwrap(), &mut alone)
                    .unwrap();
                let own = &got[t * matrix.rows()..(t + 1) * matrix.rows()];
                let want = gpu.download(&alone).unwrap();
                assert_eq!(bits(own), bits(&want), "matrix {m} token {t}");
            }
        }
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// A single token's `q8_0` products at any width are a warp's sums: each of 32 lanes adds its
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
        let bytes = drawn(NumberFormat::Q8_0, rows, cols, &mut rng);
        let matrix = gpu.matrix(&Matrix::new(NumberFormat::Q8_0, &dims, &bytes).unwrap()).unwrap();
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

/// How many tokens it takes on Ampere and on Turing until Qwen4-35B-A3B's experts, of which each picks 8, are
/// read once: the gates and ups of a launch, then the downs.
#[cfg(feature = "cuda")]
#[test]
fn qwen4s_experts_are_read_once_from_a_few_tokens_on() {
    let least = |from: Bytes, kind: WeightType, runs: usize, cols: usize| {
        let layout = kind.format().layout();
        let picked = |tokens| Bytes(runs * tokens * 8 * (512 * 2048 / layout.block * layout.bytes));
        (1..=FEW_TOKENS).find(|&tokens| reads_once(from, cols, tokens, picked(tokens)))
    };
    let shapes = |kind| {
        [Ampere.read_once_from(), Turing.read_once_from()]
            .map(|from| [least(from, kind, 2, 2048), least(from, kind, 1, 512)].map(Option::unwrap))
    };
    assert_eq!(shapes(WeightType::Q4_K), [[3, 5], [3, 4]]);
    assert_eq!(shapes(WeightType::Q5_K), [[3, 5], [3, 4]]);
    assert_eq!(shapes(WeightType::Q6_K), [[3, 4], [2, 3]]);
    assert_eq!(shapes(WeightType::Q8_0), [[2, 3], [2, 3]]);
}

/// Packed rows leave no lanes idle at any even number of steps, which rows of a warp or a single step to a lane do at
/// some; of an odd number two lanes share the steps.
#[test]
fn packed_rows_leave_no_lanes_idle() {
    let lanes = [512, 640, 768, 2048, 2560].map(packed_lanes);
    assert_eq!(lanes, [4, 2, 2, 8, 8]);
    for steps in 1..=128_usize {
        let lanes = packed_lanes(64 * steps);
        let even = steps.is_multiple_of(lanes);
        assert!(even || steps % 2 == 1 && lanes == 2, "{steps} steps");
    }
    assert_eq!(
        [512, 640, 768, 2048, 2560].map(idles),
        [false, true, true, false, true]
    );
}

proptest! {
    /// A matrix is read for each pick where one token picks, as none of its picks repeat, and where a warp
    /// takes a row in more than one step; more tokens that pick as much each never end a shared read.
    #[test]
    fn picks_share_a_read_among_tokens_alone(
        from in 1..=64_usize,
        steps in 1..=64_usize,
        tokens in 1..FEW_TOKENS,
        picked in 1..=(64_usize << 20),
    ) {
        let once = |steps, tokens| {
            reads_once(Bytes::mib(from), 64 * steps, tokens, Bytes(tokens * picked))
        };
        prop_assert!(!once(steps, 1));
        prop_assert!(!once(32 + steps, tokens));
        prop_assert!(!once(steps, tokens) || once(steps, tokens + 1));
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Matrices that tokens pick on the GPU from a table give the floats the same matrices give when
    /// picked on the host, bit for bit, whichever tokens pick the same one, whether that is read once for
    /// them or for each, and whether a token's picks read one row or a row each, in each run of the
    /// table the picks go over.
    #[test]
    fn matrices_picked_from_a_table_give_what_those_matrices_give(
        architecture in architecture(),
        // One token's kernel of `IQ4_NL` loads its words ahead, and one launch takes all of Strata's mixed types.
        kinds in prop_oneof![
            1 => Just(vec![NumberFormat::IQ4_NL]),
            1 => Just(vec![NumberFormat::S2_E8P, NumberFormat::S3_K, NumberFormat::MXFP4]),
            1 => Just(vec![NumberFormat::S3_K, NumberFormat::S8_K, NumberFormat::MXFP4]),
            2 => proptest::collection::vec(int8_kind(), 1..4),
        ],
        count in 1..=MOST_MATRICES,
        used in 1..=MOST_MATRICES,
        // A token alone has a kernel of its own.
        tokens in prop_oneof![Just(1), 1..=FEW_TOKENS],
        once: bool,
        one_row: bool,
        awaited: bool,
        runs in 1..=2_usize,
        // Up to five blocks' rows, as a block takes 32 of four lanes each.
        rows in 1..=130_usize,
        // Rows of 4096 columns or more have a choice of kernel of their own.
        steps in prop_oneof![3 => 1..=18_usize, 1 => select(vec![32_usize, 40])],
        seed in any::<u64>(),
    ) {
        let used = used.min(count);
        let block = kinds.iter().map(|kind| kind.layout().block).max().unwrap();
        let cols = (steps * 128).next_multiple_of(block);
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let on: Vec<GpuMatrix> = (0..runs * count)
            .map(|_| {
                let kind = kinds[rng.random_range(0..kinds.len())];
                let bytes = drawn(kind, rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        // A token picks no matrix twice.
        let picks: Vec<usize> =
            (0..tokens).flat_map(|_| sample(&mut rng, count, used).into_vec()).collect();
        let n = picks.len();
        let per_row = if one_row { used } else { 1 };
        let x: Vec<f32> = (0..n / per_row * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let each: Vec<f32> =
            (0..n).flat_map(|pick| &x[pick / per_row * cols..][..cols]).copied().collect();
        let [rounded, each] =
            [x, each].map(|x| rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols));
        let table = gpu.matrix_table(&on.iter().copied().map(Some).collect::<Vec<_>>()).unwrap();
        let ids: Vec<u32> = picks.iter().map(|&p| u32::try_from(p).unwrap()).collect();
        let mut got = gpu.zeros(runs * n * rows).unwrap();
        let stride = int8_row_bytes(cols);
        let ids = gpu.upload(&ids).unwrap();
        let picked = TokenPicks { ids: &ids, tokens, per_row, awaited, in_order: false };
        gpu.picked_products(&table, picked, (&rounded, stride), runs, |_| once, &mut got).unwrap();
        let bits = |b: &Slice<f32>| gpu.download(b).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let got = bits(&got);
        for run in 0..runs {
            let picked: Vec<&GpuMatrix> = picks.iter().map(|&p| on[run * count + p]).collect();
            let mut want = gpu.zeros(n * rows).unwrap();
            gpu.single_int8_products(&picked, &each, stride, &mut want.slice_mut(..)).unwrap();
            prop_assert_eq!(&got[run * n * rows..][..n * rows], &bits(&want)[..], "run {}", run);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whichever matrices leave a table's places and take them over, its addresses on the GPU are those
    /// of a table made anew, and the memory of one that leaves is let go of at once.
    #[test]
    fn a_table_mended_is_the_one_made_anew(
        architecture in architecture(),
        // Types that one launch takes, and some of those beside one with kernels of its own.
        kinds in select(vec![
            [NumberFormat::MXFP4, NumberFormat::S2_E8P, NumberFormat::S3_K],
            [NumberFormat::S8_K, NumberFormat::S2_E8P, NumberFormat::MXFP4],
        ]),
        places in 1..40_usize,
        rounds in 1..5_usize,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let (rows, cols) = (2, 256);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes = kinds.map(|kind| drawn(kind, rows, cols, &mut rng));
        let matrix = |of: usize| gpu.matrix(&Matrix::new(kinds[of], &dims, &bytes[of]).unwrap()).unwrap();
        let maybe = |rng: &mut StdRng| rng.random_bool(0.5).then(|| matrix(rng.random_range(0..3)));
        let mut there: Vec<Option<GpuMatrix>> = (0..places).map(|_| maybe(&mut rng)).collect();
        // One of each type stays, so that a table made anew has the same types.
        there.extend((0..3).map(|of| Some(matrix(of))));
        let table = |there: &[Option<GpuMatrix>]| {
            let there: Vec<Option<&GpuMatrix>> = there.iter().map(Option::as_ref).collect();
            gpu.matrix_table(&there).unwrap()
        };
        let mut mended = table(&there);
        for _ in 0..rounds {
            let changed = rng.random_range(0..=places);
            for place in sample(&mut rng, places, changed) {
                mended.let_go(place);
                let left = there[place].take();
                prop_assert!(left.is_none_or(|left| Arc::strong_count(&left.memory) == 1));
                there[place] = maybe(&mut rng);
            }
            gpu.mend_table(&mut mended, |place| there[place].as_ref()).unwrap();
            prop_assert!(mended.is_whole());
            let [got, want] = [&mended, &table(&there)].map(|table| {
                let on_gpu = |of: &OfKind| (of.kind, gpu.download(&of.on_gpu).unwrap());
                let mixed = table.mixed.as_ref().map(|mixed| gpu.download(&mixed.on_gpu).unwrap());
                (table.kinds.iter().map(on_gpu).collect::<Vec<_>>(), mixed)
            });
            prop_assert_eq!(got, want);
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
        listed in prop::collection::vec(any::<u32>(), 0..60),
        room in 1..3_usize,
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
        let cut = matrix.first_rows(first).expect("rows one after another");
        prop_assert_eq!(products(&cut), &whole[..first]);
        let gathered = gpu.gathered_rows(&matrix, &listed, room).unwrap();
        let mut want: Vec<u32> = listed.iter().map(|&row| whole[row as usize]).collect();
        want.resize(listed.len() + room, 0.0_f32.to_bits());
        prop_assert_eq!(products(&gathered), want);
    }

    /// A matrix whose columns split into parts gives each token the products the whole matrix
    /// gives, up to the order of the sums, and gives it bit for bit in any batch the same kernels
    /// take: its parts hang on its shape alone. Parts launched in turn give the bits of parts
    /// that a kernel adds after them.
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
        split.split_columns(gpu);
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
        if let Some(kernels) = gpu.int8_of(&split).filter(|_| tokens > FEW_TOKENS) {
            let rounding = split.row_type().rounding();
            let rounded = gpu.rounded(rounding, &gpu.upload(&x).unwrap(), cols).unwrap();
            let tiled = |parts: Parts| {
                let mut out = gpu.zeros(tokens * rows).unwrap();
                let x = (&*rounded, tokens);
                let (kind, count) = (split.row_type(), u32::try_from(tokens).unwrap());
                let tile = gpu.int8_tile(kernels, kind, TileForm::Words, count);
                split.tiled_with(gpu, tile, x, parts, INT8_TOKEN_GROUP, &mut out).unwrap();
                bits(&gpu.download(&out).unwrap())
            };
            prop_assert_eq!(tiled(Parts::InTurn), tiled(Parts::Apart));
        }
    }

    /// Blocks that take their tiles in groups of token tiles give every token the floats of blocks
    /// in any other order: each block keeps rows and tokens of its own.
    #[test]
    fn blocks_in_groups_of_token_tiles_multiply_as_in_any_order(
        architecture in architecture(),
        kind in int8_kind(),
        rows in 1..300_usize,
        tokens in 257..600_usize,
        group in 2..5_u32,
        seed in any::<u64>(),
    ) {
        let (gpu, cols) = (gpu_of(architecture), 512);
        let mut rng = StdRng::seed_from_u64(seed);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let bytes = drawn(kind, rows, cols, &mut rng);
        let matrix = gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        if let Some(kernels) = gpu.int8_of(&matrix) {
            let rounding = matrix.row_type().rounding();
            let rounded = gpu.rounded(rounding, &gpu.upload(&x).unwrap(), cols).unwrap();
            let tiled = |group: u32| {
                let mut out = gpu.zeros(tokens * rows).unwrap();
                let (x, group) = ((&*rounded, tokens), NonZeroU32::new(group).unwrap());
                let (kind, count) = (matrix.row_type(), u32::try_from(tokens).unwrap());
                let tile = gpu.int8_tile(kernels, kind, TileForm::Words, count);
                matrix.tiled_with(gpu, tile, x, Parts::Apart, group, &mut out).unwrap();
                let floats = gpu.download(&out).unwrap();
                floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            prop_assert_eq!(tiled(group), tiled(1));
        }
    }

    /// Parts whose blocks fill the GPU a whole number of times take launches in turn: those leave
    /// no multiprocessor idle that a launch of all parts would use.
    #[test]
    fn parts_that_fill_the_gpu_in_whole_rounds_go_in_turn(
        parts in 2..=IN_TURN_PARTS,
        rounds in 1u32..64,
        at_once in 1u32..512,
    ) {
        prop_assert_eq!(parts_order(parts, rounds * at_once, at_once), Parts::InTurn);
    }

    /// Parts that leave the GPU unfilled keep blocks of their own, which fill more of it.
    #[test]
    fn parts_that_leave_the_gpu_unfilled_stay_apart(
        parts in 2u32..48,
        (at_once, blocks) in (2u32..512).prop_flat_map(|at_once| (Just(at_once), 1..at_once)),
    ) {
        prop_assert_eq!(parts_order(parts, blocks, at_once), Parts::Apart);
    }
}

proptest! {
    /// A row launch's blocks take every token, a warp's tokens or more each, and run at once; one each where all fit.
    #[test]
    fn whole_groups_of_tokens_share_the_blocks_that_run_at_once(
        row_blocks in 1u32..600,
        tokens in 1u32..300,
        resident in 1u32..800,
    ) {
        let blocks = group_blocks(row_blocks, tokens, resident);
        let room = resident / row_blocks;
        if tokens <= room {
            prop_assert_eq!(blocks, tokens, "a token a block");
        } else {
            // The kernels' `products` give a block the groups an even split leaves it.
            let groups = tokens.div_ceil(TOKENS_PER_WARP);
            let each = groups.div_ceil(blocks) * TOKENS_PER_WARP;
            prop_assert!(blocks * each >= tokens, "every token");
            prop_assert!(blocks <= room.max(1), "{} blocks at once", blocks);
            prop_assert!(blocks == groups || blocks == room.max(1), "as many blocks as there is room");
        }
    }
}

/// Tokens a block takes of `tokens` that `blocks` blocks share, the kernels' `token_share`.
fn token_share(tokens: u32, blocks: u32) -> u32 {
    let share = tokens.div_ceil(blocks);
    if share > TOKENS_PER_WARP {
        share.next_multiple_of(TOKENS_PER_WARP)
    } else {
        share
    }
}

proptest! {
    /// A few-token float launch's blocks take every token and run at once, one each within `alone` a multiprocessor.
    #[test]
    fn tokens_share_the_blocks_that_run_at_once(
        row_blocks in 1u32..600,
        tokens in 1u32..300,
        multiprocessors in 1u32..200,
        (alone, most) in (1u32..=BLOCKS_PER_MULTIPROCESSOR, 1u32..=TOKENS_PER_WARP),
    ) {
        let share = RowShare { alone, tokens: most };
        let blocks = token_blocks(row_blocks, tokens, multiprocessors, share);
        let each = token_share(tokens, blocks);
        prop_assert!(blocks * each >= tokens, "every token");
        prop_assert!((blocks - 1) * each < tokens, "tokens for each block");
        let room = |held: u32| (multiprocessors * held / row_blocks).max(1);
        let resident = room(BLOCKS_PER_MULTIPROCESSOR);
        prop_assert!(blocks <= resident, "{} blocks at once", blocks);
        if tokens <= room(alone) {
            prop_assert_eq!(blocks, tokens, "a token a block");
        }
        if tokens.div_ceil(most) <= resident {
            prop_assert!(each <= most, "{} tokens a block", each);
        }
    }
}

/// On a GPU of 168 blocks at once, parts take launches in turn where those were timed faster on
/// an A40, and blocks of their own where its launches' last rounds or the rereads cost more.
#[test]
fn parts_go_in_turn_where_that_was_faster() {
    for (parts, blocks, order) in [
        (2, 768, Parts::InTurn),
        (2, 3552, Parts::InTurn),
        (2, 252, Parts::Apart),
        (4, 336, Parts::InTurn),
        (4, 384, Parts::Apart),
        (6, 336, Parts::Apart),
    ] {
        assert_eq!(
            parts_order(parts, blocks, 168),
            order,
            "{parts} parts of {blocks} blocks"
        );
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
        let q8 = matrix(NumberFormat::Q8_0, 4, 256);
        let taller = matrix(NumberFormat::Q8_0, 5, 256);
        let narrower = matrix(NumberFormat::Q8_0, 4, 96);
        let iq3 = matrix(NumberFormat::IQ3_S, 4, 256);
        let float = matrix(NumberFormat::BF16, 4, 256);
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

/// Matrices of `MXFP8` or `HC8` that one launch multiplies, each with its own columns of a few tokens, give the floats
/// that each gives alone, by either length of steps, whatever their number and shape: a launch takes neither other shapes
/// nor more of them or of tokens.
#[test]
fn float_matrices_multiply_their_own_columns_together_as_alone() {
    let mut rng = StdRng::seed_from_u64(17);
    let shapes = [
        (1, 1, 128),
        (1, 130, 1408),
        (3, 130, 384),
        (8, 9, 1280),
        (8, 64, 640),
    ];
    // A row of `HC8` may end in half of the 128 columns that a warp takes at a time.
    let halves = [(1, 9, 64), (3, 17, 960)].map(|shape| (NumberFormat::HC8, shape));
    let kinds = [NumberFormat::MXFP8, NumberFormat::HC8];
    let whole = kinds.map(|kind| shapes.map(|shape| (kind, shape)));
    for gpu in each_architecture() {
        for (kind, (count, rows, cols)) in whole.into_iter().flatten().chain(halves) {
            let bytes: Vec<Vec<u8>> = (0..count)
                .map(|_| drawn(kind, rows, cols, &mut rng))
                .collect();
            let dims = [cols as u64, rows as u64];
            let matrices: Vec<Matrix> = (bytes.iter())
                .map(|bytes| Matrix::new(kind, &dims, bytes).unwrap())
                .collect();
            let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
            let on: Vec<&GpuMatrix> = on.iter().collect();
            assert!(gpu.multiplies_grouped_floats(&on, FEW_TOKENS));
            assert!(!gpu.multiplies_grouped_floats(&on, FEW_TOKENS + 1));
            assert!(!gpu.multiplies_grouped_floats(&[on[0]; MOST_MATRICES + 1], 1));
            for tokens in 1..=FEW_TOKENS {
                let x: Vec<f32> = (0..tokens * count * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let input = gpu.upload(&x).unwrap();
                let alone: Vec<Vec<u32>> = (matrices.iter().enumerate())
                    .map(|(m, matrix)| {
                        let own = x.chunks_exact(cols).skip(m).step_by(count);
                        let own: Vec<f32> = own.flatten().copied().collect();
                        let alone = products_on(gpu, matrix, &own);
                        alone.iter().map(|v| v.to_bits()).collect()
                    })
                    .collect();
                let ways = [Way::StepsAhead, Way::LongStepsAhead];
                let runs = |way: &Way| gpu.grouped_floats_kernel(*way, &on, tokens).is_some();
                for way in ways.into_iter().filter(runs) {
                    let mut out = gpu.zeros(tokens * count * rows).unwrap();
                    gpu.grouped_floats_in_way(way, &on, &input, &mut out.slice_mut(..))
                        .unwrap();
                    let got = gpu.download(&out).unwrap();
                    for (m, alone) in alone.iter().enumerate() {
                        let its = got.chunks_exact(rows).skip(m).step_by(count);
                        let its: Vec<u32> = its.flatten().map(|v| v.to_bits()).collect();
                        assert_eq!(
                            &its, alone,
                            "matrix {m} of {count} in {kind:?}, {tokens} tokens, {way:?}, {gpu:?}"
                        );
                    }
                }
            }
        }
    }
}

/// On each architecture, grouped products that read the int8 rows a list names give the products
/// of those rows gathered in its order, the rows repeated and out of order.
#[test]
fn grouped_products_of_listed_rows_are_those_of_the_rows_gathered() {
    let mut rng = StdRng::seed_from_u64(12);
    let (rows, cols, tokens) = (130, 256, 50);
    let kinds = [
        NumberFormat::IQ1_M,
        NumberFormat::Q5_K,
        NumberFormat::IQ2_XXS,
        NumberFormat::IQ1_S,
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
            let rounded = rows_for(gpu, &on, &gpu.upload(x).unwrap(), cols);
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

/// In each form of the tiles of each type that has them, products activated in the launch that multiplies
/// them are the int8 rows, bit for bit, that `activate_squared` makes of the products: by either rounding
/// or each matrix's rows by one, for spans of part of a tile and of several, and weights of zero.
#[test]
fn products_activated_in_their_launch_are_those_activated_after_it() {
    let mut rng = StdRng::seed_from_u64(21);
    let (hidden, cols, tokens) = (384, 768, 60);
    let spans = [(0, 33), (33, 128), (161, 300)];
    let picks = 461;
    let listed: Vec<u32> = (0..picks).map(|i| i * 37 % tokens).collect();
    let x: Vec<f32> = (0..tokens as usize * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let weights: Vec<f32> = (0..picks)
        .map(|pick| {
            if pick % 7 == 0 {
                0.0
            } else {
                rng.random_range(0.0..2.0)
            }
        })
        .collect();
    let by_matrix: Vec<u32> = (spans.iter().zip([1, 0, 1]))
        .flat_map(|(&(_, count), rounding)| std::iter::repeat_n(rounding, count))
        .collect();
    let of = |taken: &[Rounding]| Roundings::among(taken.iter().copied());
    let both = [Rounding::Plain, Rounding::Rotated];
    let roundings = [
        (of(&both[..1]), false),
        (of(&both[1..]), false),
        (of(&both), true),
    ];
    for gpu in in_turn() {
        let kernels = RowKernels::new(gpu).unwrap();
        let [x, weights] = [&x, &weights].map(|values| gpu.upload(values).unwrap());
        let by_matrix = gpu.upload(&by_matrix).unwrap();
        for &kind in WeightType::ALL {
            let Some(squared) =
                (gpu.levels_of(kind)).and_then(|levels| levels.int8.grouped_squared.as_ref())
            else {
                continue;
            };
            let bytes = drawn(kind.format(), hidden, cols, &mut rng);
            let matrix = Matrix::new(kind.format(), &[cols as u64, hidden as u64], &bytes).unwrap();
            let matrix = gpu.matrix(&matrix).unwrap();
            let on = [&matrix; 3];
            let rounded = rows_for(gpu, &on, &x, cols);
            let mut floats = gpu.zeros(picks as usize * hidden).unwrap();
            gpu.grouped_products(&on, &spans, &rounded, Some(&listed), &mut floats)
                .unwrap();
            // Limits that some and that none of the products reach.
            for (limit, (roundings, own)) in [0.2, 1e4]
                .into_iter()
                .flat_map(|limit| roundings.map(|by| (limit, by)))
            {
                let taken = own.then(|| by_matrix.slice(..));
                let room = || {
                    roundings
                        .each(|_| gpu.zeroed::<u8>(picks as usize * int8_row_bytes(hidden)))
                        .unwrap()
                };
                let read = |rows: EachRounding<Buffer<u8>>| {
                    both.map(|by| rows.find(by).map(|rows| gpu.download(rows).unwrap()))
                };
                let mut want = room();
                let mut products = gpu.upload(&gpu.download(&floats).unwrap()).unwrap();
                let activation = Activation::SquaredRelu { limit };
                let to = Activated::Int8(&mut want, taken.as_ref());
                kernels
                    .activate(
                        &mut products.slice_mut(..),
                        None,
                        &weights.slice(..),
                        activation,
                        to,
                    )
                    .unwrap();
                let want = read(want);
                for form in [TileForm::Words, TileForm::Ldmatrix] {
                    let Some(kernel) = squared.tiles.of(form) else {
                        continue;
                    };
                    let mut rows = room();
                    let to = ProductsTo::Squared(SquaredRows {
                        limit,
                        weights: &weights.slice(..),
                        taken: taken.as_ref(),
                        rows: &mut rows,
                    });
                    let x = |kind: WeightType| &**rounded.get(kind.rounding());
                    gpu.grouped_with(&on, &spans, &x, Some(&listed), to, |_| {
                        GroupedKernels::tiles([kernel; 2])
                    })
                    .unwrap();
                    assert!(
                        read(rows) == want,
                        "{kind:?} {form:?}, limit {limit}, {roundings:?} on {gpu:?}"
                    );
                }
            }
        }
    }
}

/// Grouped int8 products of the IQ types give the decoded rows' dot products with the tokens a list
/// names, rounded to int8, within f32 rounding: in tiles of tokens part full, spans of several
/// tiles, rows past a block's 128, and rows only 2-byte aligned.
#[test]
fn grouped_iq_products_are_the_decoded_dot_products() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(14);
        // Three blocks a row leave IQ2_XXS rows of 198 bytes.
        let (rows, cols, tokens) = (130, 768, 60);
        let kinds = [
            NumberFormat::IQ2_XXS,
            NumberFormat::IQ2_XS,
            NumberFormat::IQ1_M,
            NumberFormat::IQ3_XXS,
            NumberFormat::IQ1_S,
            NumberFormat::IQ2_S,
        ];
        let spans = [
            (0, 33),
            (33, 20),
            (53, 129),
            (182, 129),
            (311, 33),
            (344, 20),
        ];
        let bytes: Vec<Vec<u8>> = (kinds.iter())
            .map(|&kind| drawn(kind, rows, cols, &mut rng))
            .collect();
        let matrices: Vec<Matrix> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap())
            .collect();
        let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
        let on: Vec<&GpuMatrix> = on.iter().collect();
        let listed: Vec<u32> = (0..364)
            .map(|i| u32::try_from(i * 37 % tokens).unwrap())
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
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

/// Every int8 type's kernel of many matrices gives the decoded dot products, and one matrix's bits where
/// its sums add in that order: tiles part full, full and of one token, listed tokens, 130 rows.
#[test]
fn wide_tiles_of_many_matrices_give_the_decoded_dot_products_and_one_matrixs_bits() {
    let mut rng = StdRng::seed_from_u64(31);
    let (rows, cols, tokens) = (130, 256, 60);
    let spans = [(0, 70), (70, 129)];
    let listed: Vec<u32> = (0..199).map(|i| i * 37 % 60).collect();
    for gpu in in_turn() {
        for &kind in &KINDS[1] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let on = gpu.matrix(&matrix).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let rounded = rows_for(gpu, &[&on], &gpu.upload(&x).unwrap(), cols);
            let mut out = gpu.zeros(listed.len() * rows).unwrap();
            gpu.grouped_products(&[&on, &on], &spans, &rounded, Some(&listed), &mut out)
                .unwrap();
            let got = gpu.download(&out).unwrap();
            let gathered: Vec<f32> = (listed.iter())
                .flat_map(|&t| &x[t as usize * cols..(t as usize + 1) * cols])
                .copied()
                .collect();
            let off = off_from_decoded(gpu, &matrix, &gathered, &got);
            assert!(off.is_none(), "{kind:?}: {}", off.unwrap_or_default());
            let levels = gpu.levels_of(type_of(&matrix));
            let whole = levels.is_some_and(|of| matches!(of.grouped, Grouped::Whole { .. }));
            if !(whole && OWN_SUMS.contains(&kind)) {
                let alone = products_on(gpu, &matrix, &gathered);
                assert!(got == alone, "{kind:?}: other bits than one matrix's tiles");
            }
        }
    }
}

/// On each architecture, tokens rounded after a rotation have the levels of the rotated tokens, whatever
/// whole runs a row has.
#[test]
fn tokens_round_rotated_as_their_rotation_rounds() {
    let mut rng = StdRng::seed_from_u64(16);
    let tokens = 5;
    for cols in [128, 256, 384, 3072] {
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let mut turned = x.clone();
        rotate(&mut turned);
        for gpu in each_architecture() {
            let rows = |rounding, x: &[f32]| {
                let rounded = gpu
                    .rounded(rounding, &gpu.upload(x).unwrap(), cols)
                    .unwrap();
                gpu.download(&rounded).unwrap()
            };
            let (got, want) = (rows(Rounding::Rotated, &x), rows(Rounding::Plain, &turned));
            for (got, want) in got
                .chunks(int8_row_bytes(cols))
                .zip(want.chunks(int8_row_bytes(cols)))
            {
                let ((levels, scales), (want, its)) = (got.split_at(cols), want.split_at(cols));
                let near = |(a, b): (&u8, &u8)| a.cast_signed().abs_diff(b.cast_signed()) <= 1;
                assert!(levels.iter().zip(want).all(near), "{cols} wide, on {gpu:?}");
                let groups = cols / INT8_GROUP;
                let floats = |bytes: &[u8]| -> Vec<f32> {
                    bytes
                        .as_chunks()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect()
                };
                let (scales, its) = (floats(scales), floats(its));
                let near = |(a, b): (&f32, &f32)| (a - b).abs() <= 1e-5 * b.abs();
                assert!(
                    scales[..groups].iter().zip(&its[..groups]).all(near),
                    "{cols} wide, on {gpu:?}"
                );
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
    let [plain, rotated] = [Rounding::Plain, Rounding::Rotated].map(|r| Roundings::among([r]));
    let both = Roundings::among([Rounding::Plain, Rounding::Rotated]);
    let layers = [
        ([NumberFormat::F32; 4], 160, Form::Floats),
        ([NumberFormat::BF16; 4], 256, Form::Floats),
        ([NumberFormat::Q8_0; 4], 160, Form::Floats),
        ([NumberFormat::Q8_0; 4], 256, Form::Int8(plain)),
        ([NumberFormat::S3_K; 4], 256, Form::Int8(rotated)),
    ];
    let of_two = |some, other| [some, other, some, other];
    let mixed = [
        (
            of_two(NumberFormat::F32, NumberFormat::Q5_K),
            256,
            Form::Floats,
        ),
        (
            of_two(NumberFormat::Q8_0, NumberFormat::Q5_K),
            256,
            Form::Int8(plain),
        ),
        (
            of_two(NumberFormat::MXFP4, NumberFormat::S2_E8P),
            256,
            Form::Int8(both),
        ),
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
            let chosen = gpu.form(&on, tokens);
            assert_eq!(chosen, form, "{kinds:?}, {cols} wide, on {gpu:?}");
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
        let kinds = [
            NumberFormat::IQ3_XXS,
            NumberFormat::IQ1_S,
            NumberFormat::IQ2_S,
        ];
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
        let rounded = rows_for(gpu, &on, &input, cols);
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
        let kinds = [
            NumberFormat::IQ3_XXS,
            NumberFormat::IQ1_S,
            NumberFormat::IQ2_S,
        ];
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

/// The tiles of 256 tokens give every token the floats that the tiles of 128 give it, to the bit,
/// with the matrix whole or split by its columns, in one group of token tiles or one a tile, and
/// with a tile of rows cut short: two full tiles of tokens and a third of one token.
#[test]
fn tiles_of_256_tokens_multiply_as_the_tiles_of_128() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(29);
        let (rows, cols, tokens) = (130, 2048, 513);
        for &kind in &KINDS[1] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let whole = gpu.matrix(&matrix).unwrap();
            let Some(wider) = gpu.wider_of(whole.row_type()) else {
                continue;
            };
            let kernels = gpu.int8_of(&whole).unwrap();
            let tile = Int8Tile::of(kernels.wide.in_form(TileForm::Words), INT8_WIDE);
            let mut split = gpu.matrix(&matrix).unwrap();
            split.split_columns(gpu);
            assert!(split.column_parts > 1);
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let rounding = whole.row_type().rounding();
            let rounded = gpu
                .rounded(rounding, &gpu.upload(&x).unwrap(), cols)
                .unwrap();
            let x = (&*rounded, tokens);
            let bits = |out: &Slice<f32>| {
                let floats = gpu.download(out).unwrap();
                floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            for (weights, parts) in [
                (&whole, Parts::Apart),
                (&split, Parts::Apart),
                (&split, Parts::InTurn),
            ] {
                let mut want = gpu.zeros(tokens * rows).unwrap();
                weights
                    .tiled_with(gpu, tile, x, parts, INT8_TOKEN_GROUP, &mut want)
                    .unwrap();
                for group in [INT8_TOKEN_GROUP, NonZeroU32::MIN] {
                    let mut got = gpu.zeros(tokens * rows).unwrap();
                    weights
                        .tiled_with(gpu, wider, x, parts, group, &mut got)
                        .unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{kind:?}, {parts:?}, groups of {group}"
                    );
                }
            }
        }
    }
}

/// On each architecture, the tiles of 128 tokens of each int8 type give the decoded rows' dot products,
/// and the same bits in each form the type has: those of one matrix, whole or split by its columns, and
/// those of many, with a tile of rows and one of tokens cut short.
#[test]
fn the_forms_of_each_types_tiles_give_the_same_bits() {
    let mut rng = StdRng::seed_from_u64(31);
    let (rows, cols, tokens) = (130, 2048, 133);
    for gpu in each_architecture() {
        for &kind in &KINDS[1] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let whole = gpu.matrix(&matrix).unwrap();
            let mut split = gpu.matrix(&matrix).unwrap();
            split.split_columns(gpu);
            assert!(split.column_parts > 1);
            let int8 = gpu.int8_of(&whole).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let rounding = whole.row_type().rounding();
            let rounded = gpu
                .rounded(rounding, &gpu.upload(&x).unwrap(), cols)
                .unwrap();
            let products = |form: TileForm| {
                let one = |weights: &GpuMatrix, parts| {
                    let tile = Int8Tile::of(int8.wide.of(form)?, INT8_WIDE);
                    let mut out = gpu.zeros(tokens * rows).unwrap();
                    let x = (&*rounded, tokens);
                    weights
                        .tiled_with(gpu, tile, x, parts, INT8_TOKEN_GROUP, &mut out)
                        .unwrap();
                    Some(gpu.download(&out).unwrap())
                };
                let kernels = [int8.grouped_wide.of(form)?, &int8.grouped];
                let mut out = gpu.zeros(tokens * rows).unwrap();
                let spans = [(0, tokens)];
                let to = ProductsTo::Floats(&mut out);
                gpu.grouped_with(&[&whole], &spans, &|_| &*rounded, None, to, |_| {
                    GroupedKernels::tiles(kernels)
                })
                .unwrap();
                Some([
                    one(&whole, Parts::Apart)?,
                    gpu.download(&out).unwrap(),
                    one(&split, Parts::Apart)?,
                    one(&split, Parts::InTurn)?,
                ])
            };
            let of = products(TileForm::Words).unwrap();
            let off = off_from_decoded(gpu, &matrix, &x, &of[0]);
            assert!(off.is_none(), "{kind:?}: {}", off.unwrap_or_default());
            let bits = |floats: &[Vec<f32>; 4]| {
                (floats.each_ref()).map(|v| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            };
            let [one, many, apart, in_turn] = bits(&of);
            assert!(one == many && apart == in_turn, "{kind:?} on {gpu:?}");
            if let Some(other) = products(TileForm::Ldmatrix) {
                assert!(bits(&other) == bits(&of), "{kind:?} on {gpu:?}");
            }
        }
    }
}

/// Each GPU that decodes a matrix to f16 once for many tokens, with the tokens it does so from.
fn decoding() -> impl Iterator<Item = (&'static Gpu, usize)> {
    in_turn().filter_map(|gpu| match gpu.levels_of(WeightType::Q8_0).unwrap().many {
        Many::Decoded { from, .. } => Some((gpu, from)),
        Many::Tiles | Many::Wider { .. } => None,
    })
}

/// Many tokens of the types decoded to f16 once give the dot products of the decoded rows and the
/// tokens, both rounded to f16, within f32 rounding, for tiles of rows and tokens cut short and for
/// widths that the int8 tiles do not take.
#[test]
fn many_tokens_multiply_the_matrix_decoded_to_f16() {
    for (gpu, from) in decoding() {
        let mut rng = StdRng::seed_from_u64(15);
        let (rows, tokens) = (130, from + 6);
        let to_half = |v: &f32| f64::from(f16::from_f32(*v).to_f32());
        let tiled = [
            NumberFormat::Q2_K,
            NumberFormat::Q3_K,
            NumberFormat::Q4_K,
            NumberFormat::Q5_K,
            NumberFormat::Q6_K,
            NumberFormat::Q8_0,
            NumberFormat::IQ4_XS,
            NumberFormat::NVFP4,
            NumberFormat::Q4_0,
            NumberFormat::Q4_1,
            NumberFormat::Q5_0,
            NumberFormat::Q5_1,
            NumberFormat::Q2_0,
            NumberFormat::F32,
            NumberFormat::F16,
            NumberFormat::BF16,
            NumberFormat::MXFP8,
            NumberFormat::HC8,
        ];
        let off_the_tiles = [
            NumberFormat::Q8_0,
            NumberFormat::Q4_0,
            NumberFormat::Q4_1,
            NumberFormat::Q5_0,
            NumberFormat::Q5_1,
        ];
        let off_the_tiles = off_the_tiles.map(|kind| (kind, 320));
        for (kind, cols) in tiled
            .map(|kind| (kind, 256))
            .into_iter()
            .chain(off_the_tiles)
        {
            let roundings = f64::from(u32::try_from(cols + 2).unwrap()) * f64::from(f32::EPSILON);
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

/// The tiles in order take the products that fill the GPU, and leave fewer, and those of a few tokens, to the kernel
/// of any tokens.
#[test]
fn tiles_in_order_take_the_products_that_fill_the_gpu() {
    let with_tiles = |gpu: &&Gpu| gpu.levels_of(WeightType::Q8_0).unwrap().in_order.is_some();
    for gpu in in_turn().filter(with_tiles) {
        let take = |rows, tokens| {
            gpu.in_order_kernel(WeightType::Q8_0, rows, tokens)
                .is_some()
        };
        assert!(take(10_240, 16) && take(10_240, 256) && take(1_024, 1_000));
        assert!(!take(10_240, FEW_TOKENS) && !take(64, 256));
    }
}

/// Rows that end within a word, which no decoding to f16 reads, give many tokens the decoded rows' dot products.
#[test]
fn many_tokens_multiply_rows_that_end_within_a_word() {
    for (gpu, from) in decoding() {
        let mut rng = StdRng::seed_from_u64(18);
        let (rows, cols) = (3, 320);
        let bytes = drawn(NumberFormat::Q2_0, rows, cols, &mut rng);
        let matrix = Matrix::new(NumberFormat::Q2_0, &[cols as u64, rows as u64], &bytes).unwrap();
        assert!(!gpu.matrix(&matrix).unwrap().takes_halves(gpu, from));
        let x: Vec<f32> = (0..from * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let got = on_gpu(gpu, &matrix, &x);
        assert_eq!(off_from_decoded(gpu, &matrix, &x, &got), None);
    }
}

/// Tokens given for products in f32 give, however many there are, what a few of them give at a time
/// to the bit with float matrices, and the f16 products with the others.
#[test]
fn tokens_for_products_in_f32_multiply_as_a_few_at_a_time() {
    for (gpu, from) in decoding() {
        let mut rng = StdRng::seed_from_u64(17);
        // Rows enough for the tiled kernels to take the few tokens too.
        let (rows, cols, few) = (520, 256, from / 2);
        for (kind, floats) in [
            (NumberFormat::F32, true),
            (NumberFormat::F16, true),
            (NumberFormat::BF16, true),
            (NumberFormat::MXFP8, true),
            (NumberFormat::HC8, true),
            (NumberFormat::Q8_0, false),
        ] {
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let x: Vec<f32> = (0..2 * few * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let weights = gpu.matrix(&matrix).unwrap();
            let mut out = gpu.zeros(2 * few * rows).unwrap();
            let on = gpu.upload(&x).unwrap();
            weights.apply(gpu, Tokens::Full(&on), &mut out).unwrap();
            let want: Vec<f32> = if floats {
                (x.chunks_exact(few * cols))
                    .flat_map(|x| on_gpu(gpu, &matrix, x))
                    .collect()
            } else {
                on_gpu(gpu, &matrix, &x)
            };
            assert!(gpu.download(&out).unwrap() == want, "{kind:?}");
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
        let bytes = drawn(NumberFormat::Q8_0, rows, cols, &mut rng);
        let matrix = Matrix::new(NumberFormat::Q8_0, &[cols as u64, rows as u64], &bytes).unwrap();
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
        let formed = Formed::of(gpu, &floats, cols, Forms::FLOATS | Forms::HALVES);
        assert_eq!(products(formed.tokens()), want);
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

/// On each architecture, matrices of floats give the decoded rows' dot products in f32 for enough
/// tokens to multiply in tiles, their rows and tokens past a tile's.
#[test]
fn many_tokens_of_float_matrices_are_the_decoded_dot_products() {
    let mut rng = StdRng::seed_from_u64(11);
    let rows = 130;
    for gpu in each_architecture() {
        let tokens = (gpu.counts.tiled_from * gpu.multiprocessors as usize).div_ceil(rows) | 1;
        for &kind in &KINDS[0] {
            let cols = whole(kind, 96);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
            let tiled = gpu.tiled_kernel(type_of(&matrix), rows, cols, tokens, 0);
            assert!(tiled.is_some(), "{kind:?} on {gpu:?}: {tokens} tokens");
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let input = gpu.upload(&x).unwrap();
            let mut out = gpu.zeros(tokens * rows).unwrap();
            (gpu.matrix(&matrix).unwrap())
                .apply(gpu, Tokens::Full(&input), &mut out)
                .unwrap();
            let off = off_from_decoded(gpu, &matrix, &x, &gpu.download(&out).unwrap());
            assert!(
                off.is_none(),
                "{kind:?} on {gpu:?}: {}",
                off.unwrap_or_default()
            );
        }
    }
}

/// On each architecture, a matrix of many rows multiplies few tokens a warp a row, as they would
/// leave its tiles nearly empty.
#[test]
fn few_tokens_of_many_rows_leave_the_tiles() {
    for gpu in each_architecture() {
        for rows in [2560, 150_000, 1 << 24] {
            for tokens in [1, 8, 16] {
                let tiled = gpu.tiled_kernel(WeightType::F32, rows, 2560, tokens, 0);
                assert!(tiled.is_none(), "{rows} rows, {tokens} tokens on {gpu:?}");
            }
        }
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A float row product is 32 lanes' fused sums of every 32nd step, added pairwise from 16 apart to 1, in every way.
    #[test]
    fn float_products_sum_as_a_warp(
        architecture in architecture(),
        kind in select(&KINDS[0][..]),
        // Few rows leave each token blocks of its own, many make the tokens share them.
        (rows, cols) in prop_oneof![
            (1..70_usize, prop_oneof![1..200_usize, select(vec![256_usize, 768, 2304])]),
            (700..1500_usize, 1..100_usize),
        ],
        tokens in 1..20_usize,
        seed in any::<u64>(),
    ) {
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let cols = whole(kind, cols);
        let bytes = drawn(kind, rows, cols, &mut rng);
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let got: Vec<u32> = products_on(gpu, &matrix, &x).iter().map(|v| v.to_bits()).collect();
        let want = warp_sums(&matrix, &x);
        prop_assert_eq!(&got, &want);
        for (way, got) in by_ways_of_rows(gpu, &matrix, &x) {
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            prop_assert_eq!(&got, &want, "{:?}", way);
        }
    }
}

/// Every way that a few tokens' float rows go gives a row and token a warp's sums, with blocks and loads part filled.
#[test]
fn every_way_of_float_rows_sums_as_a_warp() {
    let mut rng = StdRng::seed_from_u64(18);
    // Most lanes take 41 steps of 32 columns, the first 8 a step more.
    let (rows, cols) = (45, 1_320);
    for gpu in each_architecture() {
        for &kind in &KINDS[0] {
            let cols = whole(kind, cols);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
            let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
            for tokens in [1, 2, 4] {
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let want = warp_sums(&matrix, &x);
                let all = by_ways_of_rows(gpu, &matrix, &x);
                let ahead = (all.iter()).any(|(way, _)| *way == Way::StepsAheadInHalfBlocks);
                // Those that take four values a lane load ahead for several tokens too.
                let by_four = matches!(kind, NumberFormat::MXFP8 | NumberFormat::HC8);
                assert_eq!(ahead, tokens == 1 || by_four);
                for (way, got) in all {
                    let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                    let on = gpu.architecture();
                    assert_eq!(got, want, "{way:?}, {tokens} tokens of {kind:?} on {on:?}");
                }
            }
        }
    }
}

/// The products of a matrix of floats with `x`'s tokens in each way that `gpu` multiplies rows.
fn by_ways_of_rows(gpu: &Gpu, matrix: &Matrix, x: &[f32]) -> Vec<(Way, Vec<f32>)> {
    let (rows, tokens) = (matrix.rows(), x.len() / matrix.cols());
    let weights = gpu.matrix(matrix).unwrap();
    let kind = weights.kind().unwrap();
    let input = gpu.upload(x).unwrap();
    let choice = Choice::FloatRows {
        kind: weights.kind,
        rows: weights.rows.unsigned_abs(),
        columns: weights.cols.unsigned_abs(),
    };
    let grouped = choice.ways().iter().filter_map(|&way| {
        gpu.grouped_floats_kernel(way, &[&weights], tokens)?;
        let mut out = gpu.zeros(tokens * rows).unwrap();
        gpu.grouped_floats_in_way(way, &[&weights], &input, &mut out.slice_mut(..))
            .unwrap();
        Some((way, gpu.download(&out).unwrap()))
    });
    let launches = (choice.ways().iter())
        .filter_map(|&way| Some((way, gpu.rows_in_way(way, kind, rows, tokens)?)));
    launches
        .map(|(way, (kernel, config))| {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            let (across, along, _) = config.grid_dim;
            let blocks = (kernel, (across, along), config.block_dim.0);
            let count = i32::try_from(tokens).unwrap();
            products_by(gpu, blocks, &weights, &input, &mut out, count);
            (way, gpu.download(&out).unwrap())
        })
        .chain(grouped)
        .collect()
}

/// The bits of `matrix`'s products with `x`'s tokens as a warp a row adds them, a lane taking a value at a time, or
/// four of `MXFP8` and `HC8`.
fn warp_sums(matrix: &Matrix, x: &[f32]) -> Vec<u32> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let run = match matrix.kind() {
        NumberFormat::MXFP8 | NumberFormat::HC8 => 4,
        _ => 1,
    };
    let mut row = vec![0.0; cols];
    let mut sums = vec![0; x.len() / cols * rows];
    for r in 0..rows {
        matrix.row(r, &mut row);
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let mut lanes = [0.0_f32; 32];
            for (col, (w, x)) in row.iter().zip(token).enumerate() {
                let lane = col / run % 32;
                lanes[lane] = w.mul_add(*x, lanes[lane]);
            }
            for offset in [16, 8, 4, 2, 1] {
                lanes = std::array::from_fn(|lane| lanes[lane] + lanes[lane ^ offset]);
            }
            sums[t * rows + r] = lanes[0].to_bits();
        }
    }
    sums
}

/// Each kernel of several rows a warp gives a row and token a warp's sums, with warps and groups of tokens part filled.
#[test]
fn warps_of_several_rows_sum_each_row_as_a_warp() {
    let mut rng = StdRng::seed_from_u64(17);
    // Most lanes take 6 steps of 32 columns, the first 8 a step more.
    let (rows, tokens) = (69, 21);
    for gpu in each_architecture() {
        for &kind in &KINDS[0] {
            let cols = whole(kind, 200);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
            let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let want = warp_sums(&matrix, &x);
            for (form, got) in by_warps_of_several_rows(gpu, &matrix, &x) {
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "{form} of {kind:?} on {:?}", gpu.architecture());
            }
        }
    }
}

/// The products of a matrix of floats with `x`'s tokens by each of `gpu`'s kernels of several rows a warp, the tokens
/// in one block, in two and in as many as their groups.
fn by_warps_of_several_rows(gpu: &Gpu, matrix: &Matrix, x: &[f32]) -> Vec<(String, Vec<f32>)> {
    let tokens = x.len() / matrix.cols();
    let weights = gpu.matrix(matrix).unwrap();
    let input = gpu.upload(x).unwrap();
    let floats = gpu.floats_of(weights.kind().unwrap()).unwrap();
    let Some(warp_rows) = &floats.warp_rows else {
        return Vec::new();
    };
    let count = u32::try_from(tokens).unwrap();
    (warp_rows.kernels.iter().zip(ROW_FORMS))
        .flat_map(|(kernel, form)| {
            [1, 2, count.div_ceil(form.tokens)].map(|token_blocks| (kernel, form, token_blocks))
        })
        .map(|(kernel, form, token_blocks)| {
            let rows = weights.rows.unsigned_abs();
            let row_blocks = rows.div_ceil(ROWS_PER_BLOCK * form.rows);
            let mut out = gpu.zeros(tokens * matrix.rows()).unwrap();
            let blocks = (kernel, (row_blocks, token_blocks), ROWS_PER_BLOCK * 32);
            products_by(gpu, blocks, &weights, &input, &mut out, count.cast_signed());
            let name = format!("{form:?} in {token_blocks} blocks");
            (name, gpu.download(&out).unwrap())
        })
        .collect()
}

/// The products of a matrix of floats with `x`'s tokens by each of `gpu`'s kernels of tiles.
fn by_tiles(gpu: &Gpu, matrix: &Matrix, x: &[f32]) -> Vec<(String, Vec<f32>)> {
    let (rows, tokens) = (matrix.rows(), x.len() / matrix.cols());
    let weights = gpu.matrix(matrix).unwrap();
    let input = gpu.upload(x).unwrap();
    let floats = gpu.floats_of(weights.kind().unwrap()).unwrap();
    let count = u32::try_from(tokens).unwrap();
    (floats.tiled.iter().zip(TILE_TOKENS))
        .map(|(kernel, each)| {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            let grid = (
                u32::try_from(rows.div_ceil(TILE_ROWS)).unwrap(),
                count.div_ceil(each),
            );
            let blocks = (kernel, grid, TILE_THREADS);
            products_by(gpu, blocks, &weights, &input, &mut out, count.cast_signed());
            let name = format!("{each} tokens a tile");
            (name, gpu.download(&out).unwrap())
        })
        .collect()
}

/// Each architecture's kernels read every pair of a scale and a code of `MXFP8` as the CPU does: rows of zeros but for
/// one code sum to its value in any order.
#[test]
fn every_scale_and_code_of_mxfp8_multiplies_as_decoded() {
    let (rows, cols) = (1 << 16, 128);
    let bytes: Vec<u8> = (0..=u8::MAX)
        .flat_map(|scale| (0..=u8::MAX).map(move |code| (scale, code)))
        .flat_map(|(scale, code)| {
            let mut block = [0; 132];
            block[..4].fill(scale);
            block[4 + usize::from(scale ^ code) % cols] = code;
            block
        })
        .collect();
    let matrix = Matrix::new(NumberFormat::MXFP8, &[cols as u64, rows as u64], &bytes).unwrap();
    let mut row = vec![0.0; cols];
    let values: Vec<f32> = (0..rows)
        .map(|r| {
            matrix.row(r, &mut row);
            row.iter().sum()
        })
        .collect();
    for gpu in each_architecture() {
        let ones = |tokens: usize| vec![1.0; tokens * cols];
        let mut all: Vec<_> = [1, 3]
            .map(|n| (format!("{n} tokens"), products_on(gpu, &matrix, &ones(n))))
            .into();
        all.extend(by_warps_of_several_rows(gpu, &matrix, &ones(3)));
        all.extend(by_tiles(gpu, &matrix, &ones(3)));
        for (kernel, got) in all {
            for (at, got) in got.iter().enumerate() {
                let want = values[at % rows];
                let (scale, code) = ((at % rows) >> 8, at & 0xFF);
                assert!(
                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                    "scale {scale}, code {code} by {kernel} on {:?}: {got}, not {want}",
                    gpu.architecture()
                );
            }
        }
    }
}

proptest! {
    /// A launch of several rows a warp gives its blocks every group of tokens, evenly many each, and all run at once.
    #[test]
    fn groups_of_tokens_share_the_blocks_that_run_at_once(
        form in select(&ROW_FORMS[..]),
        row_blocks in 1u32..600,
        tokens in 1u32..3000,
        multiprocessors in 1u32..200,
    ) {
        let blocks = form_blocks(form, row_blocks, tokens, multiprocessors);
        let groups = tokens.div_ceil(form.tokens);
        // The kernels' share of a block.
        let each = groups.div_ceil(blocks);
        prop_assert!(blocks * each >= groups, "every group");
        prop_assert!((blocks - 1) * each < groups, "groups for each block");
        let room = (multiprocessors * form.resident / row_blocks).max(1);
        prop_assert!(blocks <= room, "{} blocks at once", blocks);
        prop_assert_eq!(each, groups.div_ceil(room), "as few groups a block as fit");
    }

    /// More work takes warps of more rows, and a form's least tokens keep a launch from it and give it no other form.
    #[test]
    fn more_work_takes_warps_of_more_rows(
        rows in 1_usize..5000,
        tokens in 1_usize..2000,
        more in 0_usize..2000,
        (first, further, last) in (1_usize..50_000, 0_usize..50_000, 0_usize..50_000),
        least in [1_usize..12, 1_usize..12, 1_usize..12],
    ) {
        let from = [first, first + further, first + further + last];
        let by_work = row_form_for(from, [1; 3], rows, tokens);
        prop_assert_eq!(by_work.is_none(), rows * tokens < first);
        prop_assert!(row_form_for(from, [1; 3], rows, tokens + more) >= by_work);
        let form = row_form_for(from, least, rows, tokens);
        prop_assert_eq!(form, by_work.filter(|&form| tokens >= least[form]));
    }
}

/// Queues `kernel`'s products of `weights` with `x`'s `tokens` tokens, in a grid of blocks of `threads`.
fn products_by(
    gpu: &Gpu,
    (kernel, grid, threads): (&Kernel, (u32, u32), u32),
    weights: &GpuMatrix,
    x: &Slice<f32>,
    out: &mut Slice<f32>,
    tokens: i32,
) {
    let config = LaunchConfig {
        grid_dim: (grid.0, grid.1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let bytes = weights.bytes();
    let mut launch = gpu.launcher(&kernel.function);
    launch
        .arg(&bytes)
        .arg(x)
        .arg(out)
        .arg(&weights.rows)
        .arg(&weights.cols)
        .arg(&tokens);
    // SAFETY: `bytes` holds the matrix's rows, `x` `tokens` tokens of its columns, `out` an output a row and token.
    unsafe { launch.launch(config) }.unwrap();
}

/// Queues the few-token row kernel's products of `weights` with `x`'s `tokens` tokens, each block taking all.
fn rows_in_one_block(
    gpu: &Gpu,
    weights: &GpuMatrix,
    x: &Slice<f32>,
    out: &mut Slice<f32>,
    tokens: i32,
) {
    let kernel = &gpu.floats_of(weights.kind().unwrap()).unwrap().few;
    let grid = (weights.rows.unsigned_abs().div_ceil(ROWS_PER_BLOCK), 1);
    let blocks = (kernel, grid, ROWS_PER_BLOCK * 32);
    products_by(gpu, blocks, weights, x, out, tokens);
}

/// A tiled product is the sum of its steps' sums, a step the fused sum of 32 columns in turn, in tiles of every size.
#[test]
fn float_tiles_sum_a_step_at_a_time() {
    let mut rng = StdRng::seed_from_u64(13);
    let (rows, tokens) = (70, 70);
    for gpu in each_architecture() {
        for &kind in &KINDS[0] {
            let cols = whole(kind, 96);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
            let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
            let x: Vec<f32> = (0..tokens * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let mut row = vec![0.0; cols];
            let mut want = vec![0; tokens * rows];
            for r in 0..rows {
                matrix.row(r, &mut row);
                for (t, token) in x.chunks_exact(cols).enumerate() {
                    let step = |(w, x): (&[f32], &[f32])| {
                        (w.iter().zip(x)).fold(0.0_f32, |sum, (w, x)| x.mul_add(*w, sum))
                    };
                    let sum = (row.chunks(TILE_COLS).zip(token.chunks(TILE_COLS)))
                        .fold(0.0_f32, |sum, columns| sum + step(columns));
                    want[t * rows + r] = sum.to_bits();
                }
            }
            for (tile, got) in by_tiles(gpu, &matrix, &x) {
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "{tile} of {kind:?} on {:?}", gpu.architecture());
            }
        }
    }
}

/// A matrix that would take tiles gives the tiles' products a token below the count at which the backend may leave them
/// for f16, and from it on where the GPU may not; else the f16 products, its tokens given in f32 or with their f16.
#[test]
fn float_tiles_give_way_to_f16_from_the_backends_count_where_allowed() {
    let mut rng = StdRng::seed_from_u64(29);
    let bits = |values: Vec<f32>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for mut own in own_with_stand_ins() {
        for (&kind, allowed) in KINDS[0]
            .iter()
            .flat_map(|kind| [(kind, false), (kind, true)])
        {
            own = own.with_f16_products(allowed);
            let gpu: &Gpu = &own;
            let cols = whole(kind, 64);
            let floats = gpu.floats_of(WeightType::of(kind).unwrap()).unwrap();
            let Many::Decoded {
                tiled_from: Some(from),
                ..
            } = floats.many
            else {
                continue;
            };
            // Rows enough to take tiles a token below the count too.
            let rows = (gpu.counts.tiled_from * gpu.multiprocessors as usize).div_ceil(from - 1);
            let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
            let bytes = drawn(kind, rows, cols, &mut rng);
            let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
            let weights = gpu.matrix(&matrix).unwrap();
            for tokens in [from - 1, from] {
                assert!(weights.takes_tiles(gpu, tokens), "{kind:?} on {gpu:?}");
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let x = gpu.upload(&x).unwrap();
                let products = |x: Tokens| {
                    let mut out = gpu.zeros(tokens * rows).unwrap();
                    weights.apply(gpu, x, &mut out).unwrap();
                    bits(gpu.download(&out).unwrap())
                };
                let in_half = allowed && tokens >= from;
                assert_eq!(weights.multiplies_in_half(gpu, tokens), in_half);
                let want = if in_half {
                    let halves = gpu.halved(&x.slice(..), x.len()).unwrap();
                    let mut out = gpu.zeros(tokens * rows).unwrap();
                    GpuMatrix::products_in_half(gpu, &[&weights], &halves, &mut [&mut out])
                        .unwrap();
                    bits(gpu.download(&out).unwrap())
                } else {
                    products(Tokens::Full(&x))
                };
                let formed = Formed::of(gpu, &x, cols, Forms::FLOATS | Forms::HALVES);
                for given in [Tokens::Floats(&x), formed.tokens()] {
                    assert!(
                        products(given) == want,
                        "{kind:?} on {gpu:?}: {tokens} tokens, allowed: {allowed}"
                    );
                }
            }
        }
    }
}

proptest! {
    /// A launch takes the smallest tile whose tiles number at most the multiprocessors, else the largest.
    #[test]
    fn a_launch_takes_the_smallest_tiles_that_each_get_a_multiprocessor(
        rows in 1_usize..5000,
        tokens in 1_usize..3000,
        multiprocessors in 1_usize..200,
    ) {
        let at = tile_for(rows, tokens, multiprocessors);
        let alone = |each: &u32| tiles_of(*each, rows, tokens) <= multiprocessors;
        prop_assert!(!TILE_TOKENS[at + 1..].iter().any(alone), "smaller tiles fit");
        prop_assert!(alone(&TILE_TOKENS[at]) || at == 0, "{} tokens a tile", TILE_TOKENS[at]);
    }
}

/// A token has the sums it has alone among up to seven others of its warp, in rows that end in every leftover batch.
#[test]
fn float_rows_give_a_token_its_sums_among_others() {
    let mut rng = StdRng::seed_from_u64(7);
    let (rows, most) = (9, usize::try_from(TOKENS_PER_WARP).unwrap());
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for gpu in each_architecture() {
        // Most lanes take 47 and 19 steps of 32 columns, the first ones a step more.
        for (&kind, cols) in KINDS[0].iter().flat_map(|kind| [(kind, 1511), (kind, 621)]) {
            let cols = whole(kind, cols);
            let bytes = drawn(kind, rows, cols, &mut rng);
            let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
            let weights = gpu
                .matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
                .unwrap();
            let x: Vec<f32> = (0..most * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let alone: Vec<u32> = (x.chunks_exact(cols))
                .flat_map(|token| {
                    let input = gpu.upload(token).unwrap();
                    let mut out = gpu.zeros(rows).unwrap();
                    weights.apply(gpu, &input, &mut out).unwrap();
                    bits(&gpu.download(&out).unwrap())
                })
                .collect();
            for tokens in 2..=most {
                let input = gpu.upload(&x[..tokens * cols]).unwrap();
                let mut out = gpu.zeros(tokens * rows).unwrap();
                rows_in_one_block(
                    gpu,
                    &weights,
                    &input,
                    &mut out,
                    i32::try_from(tokens).unwrap(),
                );
                let got = bits(&gpu.download(&out).unwrap());
                let architecture = gpu.architecture();
                assert_eq!(
                    got,
                    alone[..tokens * rows],
                    "{tokens} tokens, {kind:?} on {architecture:?}"
                );
            }
        }
    }
}

/// The types whose whole blocks add in an order of their own; the others' add as the int8 tiles do.
const OWN_SUMS: [NumberFormat; 3] = [
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ2_XS,
    NumberFormat::IQ1_M,
];

/// The types of the matrices that are multiplied together, one of them twice.
const TOGETHER: [NumberFormat; 30] = [
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ1_M,
    NumberFormat::IQ2_XXS,
    NumberFormat::Q5_K,
    NumberFormat::Q6_K,
    NumberFormat::Q8_0,
    NumberFormat::IQ2_XS,
    NumberFormat::MXFP4,
    NumberFormat::IQ3_XXS,
    NumberFormat::IQ1_S,
    NumberFormat::IQ3_S,
    NumberFormat::IQ2_S,
    NumberFormat::Q4_K,
    NumberFormat::IQ4_NL,
    NumberFormat::Q2_K,
    NumberFormat::Q3_K,
    NumberFormat::IQ4_XS,
    NumberFormat::Q4_0,
    NumberFormat::Q4_1,
    NumberFormat::Q5_0,
    NumberFormat::Q5_1,
    NumberFormat::Q2_0,
    NumberFormat::S8_K,
    NumberFormat::S6_K,
    NumberFormat::S3_K,
    NumberFormat::S2_E8P,
    NumberFormat::Q8_F32,
    NumberFormat::T4_K,
    NumberFormat::T5_K,
    NumberFormat::NVFP4,
];

/// Matrices of several types multiplied together on `gpu` each give the products they give alone, or the
/// decoded rows' dot products for the types whose whole blocks add in an order of their own, for spans
/// of one token, none, more than a narrow tile and more than a wide one.
fn grouped_products_are_each_matrixs_own(gpu: &Gpu, rng: &mut StdRng) {
    let (rows, cols) = (130, 768);
    let matrices: Vec<Vec<u8>> = (TOGETHER.iter())
        .map(|&kind| drawn(kind, rows, cols, rng))
        .collect();
    let matrices: Vec<Matrix> = (TOGETHER.iter().zip(&matrices))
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
        (425, 33),
        (458, 7),
        (465, 18),
        (483, 5),
        (488, 35),
        (523, 33),
        (556, 20),
        (576, 33),
        (609, 5),
        (614, 40),
        (654, 34),
        (688, 5),
        (693, 33),
        (726, 40),
    ];
    assert_eq!(spans.len(), TOGETHER.len(), "a span a matrix");
    let tokens = 766;
    let x: Vec<f32> = (0..tokens * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let on: Vec<GpuMatrix> = matrices.iter().map(|m| gpu.matrix(m).unwrap()).collect();
    let on: Vec<&GpuMatrix> = on.iter().collect();
    let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
    let mut out = gpu.zeros(tokens * rows).unwrap();
    gpu.grouped_products(&on, &spans, &rounded, None, &mut out)
        .unwrap();
    let got = gpu.download(&out).unwrap();
    for (matrix, &(first, count)) in matrices.iter().zip(&spans) {
        let span = &x[first * cols..(first + count) * cols];
        let levels = gpu.levels_of(type_of(matrix));
        let whole = levels.is_some_and(|of| matches!(of.grouped, Grouped::Whole { .. }));
        if whole && OWN_SUMS.contains(&matrix.kind()) {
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
            NumberFormat::IQ2_XXS,
            NumberFormat::Q6_K,
            NumberFormat::IQ1_M,
            NumberFormat::S2_E8P,
            NumberFormat::IQ1_S,
        ];
        let (mut span, mut places) = (Vec::new(), Vec::new());
        for &kind in &kinds {
            // The bytes of a matrix the copy has no use for, up to where the next matrix may start.
            span.extend(drawn(NumberFormat::Q8_0, 2, 32, &mut rng));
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
            let held = gpu.download_view(&copy.bytes()).unwrap();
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
        let x = gpu.upload(&x).unwrap();
        let spans = [(0, 3), (3, 1), (4, 33), (37, 3), (40, 2)];
        let grouped = |matrices: &[GpuMatrix]| {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            let matrices: Vec<&GpuMatrix> = matrices.iter().collect();
            let rounded = rows_for(gpu, &matrices, &x, cols);
            gpu.grouped_products(&matrices, &spans, &rounded, None, &mut out)
                .unwrap();
            gpu.download(&out).unwrap()
        };
        assert_eq!(grouped(&copies), grouped(&alone));
    }
}

/// Matrices that lie by turns in two allocations, several in each, give the decoded rows' dot products when one call
/// multiplies them all, for spans of a few tokens and of more than a tile.
#[test]
fn matrices_of_two_allocations_multiply_together_as_decoded() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(16);
        let (kind, rows, cols) = (NumberFormat::Q6_K, 24, 256);
        let bytes = [(); 6].map(|()| drawn(kind, rows, cols, &mut rng));
        let matrix = |bytes| Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap();
        let mut memory = [CopyMemory::default(), CopyMemory::default()];
        let [first, second] = [0, 1].map(|from| {
            let its: Vec<&[u8]> = (bytes.iter().skip(from).step_by(2))
                .map(Vec::as_slice)
                .collect();
            let matrices: Vec<Matrix> = its.iter().copied().map(matrix).collect();
            // SAFETY: the bytes outlive the copy.
            unsafe { copied_within(gpu, &its, &matrices, &mut memory[from], WHOLE) }
        });
        let on: Vec<&GpuMatrix> = (first.iter().zip(&second))
            .flat_map(|(a, b)| [a, b])
            .collect();
        let shared = |a: usize, b: usize| Arc::ptr_eq(&on[a].memory, &on[b].memory);
        assert!(shared(0, 2) && shared(2, 4) && shared(1, 3) && shared(3, 5) && !shared(0, 1));
        let spans = [(0, 3), (3, 2), (5, 33), (38, 40), (78, 1), (79, 34)];
        let tokens = 113;
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
        let mut out = gpu.zeros(tokens * rows).unwrap();
        gpu.grouped_products(&on, &spans, &rounded, None, &mut out)
            .unwrap();
        let got = gpu.download(&out).unwrap();
        for (m, (bytes, (start, count))) in bytes.iter().zip(spans).enumerate() {
            let (x, got) = (&x[start * cols..], &got[start * rows..]);
            let off = off_from_decoded(gpu, &matrix(bytes), &x[..count * cols], got);
            assert!(
                off.is_none(),
                "matrix {m} on {gpu:?}: {}",
                off.unwrap_or_default()
            );
        }
    }
}

/// Matrices whose copies are queued in pieces of any size hold the bytes they hold in memory,
/// whichever spans the pieces end in.
#[test]
fn matrices_copied_in_pieces_hold_their_bytes() {
    for gpu in in_turn() {
        let mut rng = StdRng::seed_from_u64(15);
        let spans = [(); 3].map(|()| drawn(NumberFormat::Q8_0, 4, 256, &mut rng));
        let matrices: Vec<Matrix> = (spans.iter())
            .map(|bytes| Matrix::new(NumberFormat::Q8_0, &[256, 4], bytes).unwrap())
            .collect();
        let spans = spans.each_ref().map(Vec::as_slice);
        let size = spans[0].len();
        for piece in [1 + size / 3, size, size + 1, 2 * size].map(Bytes) {
            let mut memory = CopyMemory::default();
            // SAFETY: the spans outlive the copies.
            let copies = unsafe { copied_within(gpu, &spans, &matrices, &mut memory, piece) };
            for (copy, span) in copies.iter().zip(spans) {
                assert_eq!(gpu.download_view(&copy.bytes()).unwrap(), span, "{piece:?}");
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
        let [a, b, c] = [(); 3].map(|()| drawn(NumberFormat::Q8_0, 4, 256, &mut rng));
        let mut memory = CopyMemory::new(gpu, a.len()).unwrap();
        let mut copy = |bytes: &[u8]| {
            let matrix = Matrix::new(NumberFormat::Q8_0, &[256, 4], bytes).unwrap();
            // SAFETY: the bytes outlive the copy.
            unsafe { copied_within(gpu, &[bytes], &[matrix], &mut memory, WHOLE) }.remove(0)
        };
        let held = |copy: &GpuMatrix| gpu.download_view(&copy.bytes()).unwrap();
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
        let [a, b] = [(); 2].map(|()| drawn(NumberFormat::Q8_0, rows, cols, &mut rng));
        let zeros = vec![0_u8; 2 * a.len()];
        let matrices = [&zeros[..a.len()], &zeros[a.len()..]].map(|bytes| {
            Matrix::new(NumberFormat::Q8_0, &[cols as u64, rows as u64], bytes).unwrap()
        });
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
        let held = |copy: &GpuMatrix| gpu.download_view(&copy.bytes()).unwrap();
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

/// Two BF16 matrices of the same shape, drawn from `seed`.
pub(super) fn two_matrices(seed: u64) -> ([u64; 2], [Vec<u8>; 2]) {
    let (rows, cols) = (48, 256);
    let mut rng = StdRng::seed_from_u64(seed);
    let bytes = [(); 2].map(|()| drawn(NumberFormat::BF16, rows, cols, &mut rng));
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
            .matrix(&Matrix::new(NumberFormat::BF16, &dims, &sent).unwrap())
            .unwrap();
        let mut region =
            Region::new(&[Matrix::new(NumberFormat::BF16, &dims, &held).unwrap()]).unwrap();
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
        let matrix = Matrix::new(NumberFormat::Q8_0, &dims, &bytes).unwrap();
        let copy = gpu.matrix(&matrix).unwrap();
        let got = gpu.download_view(&copy.bytes()).unwrap();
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
        let got = gpu.download_view(&copy.bytes()).unwrap();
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
            timing
                .time(&gpu.stream, name, Moved::Bytes(BYTES), zeroed)
                .unwrap();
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
            assert!(matches!(span.moved, Moved::Bytes(BYTES)));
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
        timing
            .time(&gpu.stream, c"zeroed", Moved::Bytes(4), zeroed)
            .unwrap();
        // The work's own event tells that the device is past it.
        timing.queued[0].end.synchronize().unwrap();
        assert_eq!(timing.spans().unwrap().len(), 1);
        assert!(
            timing.anchor.is_none(),
            "the next work is timed from an anchor of its own"
        );
        assert!(timing.spans().unwrap().is_empty());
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

/// Memory a pass frees stays for the next two passes, and is freed once both go without it or a pass
/// of many tokens comes.
#[test]
fn spare_memory_lasts_two_passes_unused() {
    for gpu in own_with_stand_ins() {
        let spare = || gpu.spare.lock().unwrap().kept.bytes();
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
        for _ in 0..2 {
            pass(false);
            assert_eq!(spare(), Bytes(4000), "kept through a pass");
        }
        pass(false);
        assert_eq!(spare(), Bytes(0), "freed after two passes without it");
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
        let got = gpu.download_view(&copy.slice(..)).unwrap();
        drop(untracked);
        assert!(gpu.tracks(), "synced again");
        assert!(got == values, "the values as filled");
    }
}

/// Rows are normed as they were copied, in place and into new rows, though their copy waits behind milliseconds of others.
#[test]
fn rows_among_the_copies_are_normed_once_they_are_there() {
    const BUSY: usize = 256 << 20;
    const WIDTH: usize = 96;
    for gpu in own_with_stand_ins() {
        let kernels = RowKernels::new(&gpu).unwrap();
        let rows = values(7, WIDTH * 4096, 3.0);
        let weight = gpu.upload(&values(8, WIDTH, 2.0)).unwrap();
        let norm = Norm {
            weight: &weight,
            width: WIDTH,
            eps: 1e-5,
            squares: Squares::Floats,
        };
        let there = gpu.upload(&rows).unwrap();
        let want = kernels.normed_rows(&there, &norm, false).unwrap();
        let want = gpu.download(want.floats()).unwrap();
        let mut busy = gpu.copies.alloc_zeros::<u8>(BUSY).unwrap();
        let mut copied = || {
            for _ in 0..8 {
                gpu.copies.zero(&mut busy.slice_mut(..)).unwrap();
            }
            (gpu.copy_filled(rows.len(), |to| to.copy_from_slice(&rows))).unwrap()
        };
        let behind = copied();
        let new = kernels.normed_rows(&behind, &norm, false).unwrap();
        assert!(gpu.download(new.floats()).unwrap() == want, "new rows");
        let mut behind = copied();
        kernels.norm_rows(&mut behind, &norm).unwrap();
        assert!(gpu.download(&behind).unwrap() == want, "rows in place");
    }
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

/// A mebibyte is 2^20 bytes and a gibibyte 2^30.
#[test]
fn binary_units_count_bytes() {
    assert_eq!(Bytes::mib(3), Bytes(3 * 1024 * 1024));
    assert_eq!(Bytes::gib(2), Bytes::mib(2048));
}

/// Memory comes with its unit, in powers of ten or of two as that says; nothing but 0 goes without one.
#[test]
fn an_amount_of_memory_names_its_unit() {
    for (text, bytes) in [
        ("0", 0),
        ("0GB", 0),
        ("7B", 7),
        ("3KB", 3_000),
        ("3KiB", 3 << 10),
        ("300MB", 300_000_000),
        ("300MiB", 300 << 20),
        ("10GB", 10_000_000_000),
        ("10GiB", 10 << 30),
        ("2TB", 2_000_000_000_000),
        ("2TiB", 2 << 40),
        ("1.5GB", 1_500_000_000),
        ("1.5GiB", 3 << 29),
        ("0.05 gb", 50_000_000),
        ("16777215TiB", 16_777_215 << 40),
    ] {
        assert_eq!(Bytes::from_str(text), Ok(Bytes(bytes)), "{text}");
    }
    let refused = |error, texts: &[&str]| {
        for text in texts {
            assert_eq!(Bytes::from_str(text), Err(error), "{text}");
        }
    };
    refused(BytesError::Unit, &["10", "0.5"]);
    refused(BytesError::Large, &["16777216TiB", "18446744073709551616B"]);
    let others = [
        "",
        "GB",
        "10G",
        "10 apples",
        "-1GB",
        "1e3GB",
        "1.GB",
        ".5GB",
        "1.2.3GB",
    ];
    refused(BytesError::Amount, &others);
}
