use super::{Matrix, MatrixError, Resident, Split};
use crate::model_files::{NumberFormat, Order};
use crate::quant::fixture::{drawn_packed, drawn_stq, head_of_trellis};
use crate::quant::int8::{self, BLOCK, Q8Token};
use crate::quant::packed::{Packed, Side};
use crate::quant::stq::{Code, Rate, Stq};
use crate::quant::{TURNED, WeightType, dequantize};
use crate::tokens::TokenCount;
use half::{bf16, f16};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// MXFP4's levels by code, as an exponent of 128 scales them: by 1.
const MXFP4_LEVELS: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Encodes `values` as `kind`; `Q8_0` blocks take the scale that fits their largest value,
/// `MXFP4` values the nearest level at a scale of 1, `MXFP8` values the code under them at a scale of 1.
fn encode(kind: NumberFormat, values: &[f32]) -> Vec<u8> {
    match kind {
        NumberFormat::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        NumberFormat::BF16 => values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect(),
        NumberFormat::Q8_0 => values
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let max = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                let d = f16::from_f32(if max > 0.0 { max / 127.0 } else { 1.0 });
                let qs = block.iter().map(|v| {
                    // Rounded and clamped to i8's range, so the cast is exact.
                    #[expect(clippy::cast_possible_truncation, reason = "clamped to i8")]
                    let q = (v / d.to_f32()).round().clamp(-127.0, 127.0) as i8;
                    q.cast_unsigned()
                });
                d.to_le_bytes().into_iter().chain(qs).collect::<Vec<u8>>()
            })
            .collect(),
        NumberFormat::MXFP4 => values
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let code = |v: f32| {
                    let off = |c: &u8| (MXFP4_LEVELS[usize::from(*c)] - v).abs();
                    (0..16).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap()
                };
                let (low, high) = block.split_at(16);
                let qs = low.iter().zip(high).map(|(l, h)| code(*l) | code(*h) << 4);
                std::iter::once(128).chain(qs).collect::<Vec<u8>>()
            })
            .collect(),
        NumberFormat::MXFP8 => values
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|block| {
                let code = |v: &f32| {
                    let eighths = v.abs().max(2.0_f32.powi(-6)).to_bits() >> 20;
                    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
                    u8::try_from(eighths - (120 << 3)).unwrap() | sign
                };
                [127; 4]
                    .into_iter()
                    .chain(block.iter().map(code))
                    .collect::<Vec<u8>>()
            })
            .collect(),
        _ => unreachable!("tests encode F32, BF16, Q8_0, MXFP4 and MXFP8"),
    }
}

fn decode(kind: NumberFormat, bytes: &[u8], values: usize) -> Vec<f32> {
    let mut out = vec![0.0; values];
    dequantize(kind, bytes, &mut out).unwrap();
    out
}

/// A kind with a column count of whole blocks.
fn kind_and_cols() -> impl Strategy<Value = (NumberFormat, usize)> {
    prop_oneof![
        (1_usize..40).prop_map(|cols| (NumberFormat::F32, cols)),
        (1_usize..40).prop_map(|cols| (NumberFormat::BF16, cols)),
        (1_usize..4).prop_map(|blocks| (NumberFormat::Q8_0, 32 * blocks)),
        (1_usize..4).prop_map(|blocks| (NumberFormat::MXFP4, 32 * blocks)),
        (1_usize..3).prop_map(|blocks| (NumberFormat::MXFP8, 128 * blocks)),
    ]
}

/// A matrix's kind, rows, columns and bytes, and the activations of some tokens.
fn product() -> impl Strategy<Value = (NumberFormat, usize, usize, Vec<u8>, Vec<f32>)> {
    (kind_and_cols(), 1_usize..6, 1_usize..4).prop_flat_map(|((kind, cols), rows, tokens)| {
        (
            vec(-4.0_f32..4.0, rows * cols).prop_map(move |values| encode(kind, &values)),
            vec(-2.0_f32..2.0, tokens * cols),
        )
            .prop_map(move |(bytes, x)| (kind, rows, cols, bytes, x))
    })
}

/// A kind with an integer product.
fn integer_kind() -> impl Strategy<Value = NumberFormat> {
    let all = WeightType::ALL.iter().copied();
    let kinds = all.filter(|&kind| int8::product(kind).is_some());
    select(kinds.map(WeightType::format).collect::<Vec<_>>())
}

/// [`product`] for a kind with an integer product, its bytes any that a file may hold.
fn integer_product() -> impl Strategy<Value = (NumberFormat, usize, usize, Vec<u8>, Vec<f32>)> {
    (integer_kind(), 1_usize..6, 1_usize..3, 1_usize..4).prop_flat_map(
        |(kind, rows, blocks, tokens)| {
            let cols = blocks * BLOCK;
            let size = rows * cols / kind.layout().block * kind.layout().bytes;
            (vec(any::<u8>(), size), vec(-2.0_f32..2.0, tokens * cols)).prop_map(
                move |(mut bytes, x)| {
                    if let NumberFormat::T4_K | NumberFormat::T5_K = kind {
                        // Loading refuses levels above 127, which some forms read as negative.
                        for block in bytes.chunks_exact_mut(kind.layout().bytes) {
                            head_of_trellis(kind, block, 63.4, 0.01);
                        }
                    }
                    (kind, rows, cols, bytes, x)
                },
            )
        },
    )
}

/// A value's bits, every NaN alike: which NaN an operation gives is unspecified.
fn bits(value: f32) -> u32 {
    if value.is_nan() { f32::NAN } else { value }.to_bits()
}

fn dims(rows: usize, cols: usize) -> [u64; 2] {
    [cols as u64, rows as u64]
}

proptest! {
    /// An f32 matrix is the same in BF16 where each of its values is one of BF16, and has no BF16 form
    /// once one value lies between two of them.
    #[test]
    fn f32_matrices_have_a_bf16_form_where_every_value_does(
        (cols, halves) in (1..70_usize, 1..6_usize)
            .prop_flat_map(|(cols, rows)| (Just(cols), vec(any::<u16>(), rows * cols))),
        between in proptest::option::of((any::<prop::sample::Index>(), 1..=u16::MAX)),
    ) {
        let mut words: Vec<u32> = halves.iter().map(|&half| u32::from(half) << 16).collect();
        if let Some((at, low)) = between {
            words[at.index(halves.len())] |= u32::from(low);
        }
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let dims = [cols, halves.len() / cols].map(|n| u64::try_from(n).unwrap());
        let matrix = Matrix::new(NumberFormat::F32, &dims, &bytes).unwrap();
        let want = between.is_none()
            .then(|| halves.iter().flat_map(|half| half.to_le_bytes()).collect::<Vec<u8>>());
        prop_assert_eq!(matrix.in_bf16(), want);
    }

    /// Each output is its row's dot product with its token, to within f32 rounding.
    #[test]
    fn apply_multiplies_each_token_by_each_row((kind, rows, cols, bytes, x) in product()) {
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let weights = decode(kind, &bytes, rows * cols);
        let mut out = vec![f32::NAN; x.len() / cols * rows];
        matrix.apply(&x, &mut out);
        for (t, token) in x.chunks_exact(cols).enumerate() {
            for (r, row) in weights.chunks_exact(cols).enumerate() {
                let terms = row.iter().zip(token).map(|(w, x)| f64::from(*w) * f64::from(*x));
                let exact: f64 = terms.clone().sum();
                let scale: f64 = terms.map(f64::abs).sum();
                let got = f64::from(out[t * rows + r]);
                prop_assert!((got - exact).abs() <= 4e-6 * scale + 1e-30, "token {t} row {r}: {got} vs {exact}");
            }
        }
    }

    /// Tokens never mix: a batch gives each token what it gets alone, bit for bit.
    #[test]
    fn tokens_are_independent((kind, rows, cols, bytes, x) in product()) {
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let mut batch = vec![0.0; x.len() / cols * rows];
        matrix.apply(&x, &mut batch);
        for (token, expected) in x.chunks_exact(cols).zip(batch.chunks_exact(rows)) {
            let mut alone = vec![0.0; rows];
            matrix.apply(token, &mut alone);
            prop_assert_eq!(alone, expected);
        }
    }

    /// A run of rows gives, a row's products together, what `apply` gives those rows, bit for bit.
    #[test]
    fn runs_of_rows_give_the_products_of_apply(
        ((kind, rows, cols, bytes, x), (first, count)) in prop_oneof![product(), integer_product()]
            .prop_flat_map(|case| {
                let rows = case.1;
                (Just(case), (0..rows).prop_flat_map(move |first| (Just(first), 1..=rows - first)))
            }),
    ) {
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let tokens = x.len() / cols;
        let mut whole = vec![f32::NAN; tokens * rows];
        matrix.apply(&x, &mut whole);
        let mut run = vec![f32::NAN; count * tokens];
        matrix.products(first, &matrix.prepare(&x), &mut run);
        for (i, products) in run.chunks_exact(tokens).enumerate() {
            for (t, product) in products.iter().enumerate() {
                prop_assert_eq!(bits(*product), bits(whole[t * rows + first + i]), "row {} token {}", first + i, t);
            }
        }
    }

    /// Tasks hold each row once, in order, and a thread's share of the work left within its limits.
    #[test]
    fn tasks_are_shares_of_the_work_left(
        threads in prop_oneof![1_usize..4, 4_usize..64],
        shapes in vec((1_usize..2000, 1_usize..12, 1_usize..40), 1..5),
    ) {
        let bytes = vec![0; 2000 * 12 * 34];
        let matrices: Vec<_> = (shapes.iter())
            .map(|&(rows, blocks, tokens)| {
                let bytes = &bytes[..rows * blocks * 34];
                (Matrix::new(NumberFormat::Q8_0, &dims(rows, 32 * blocks), bytes).unwrap(), TokenCount::of(tokens))
            })
            .collect();
        let row = |at: usize| shapes[at].1 * 34 * (shapes[at].2 + 1);
        let mut left: usize = (0..shapes.len()).map(|at| shapes[at].0 * row(at)).sum();
        let equal = left.div_ceil(threads * super::TASKS_PER_THREAD);
        let (least, most) = ((equal / 4).max(16 << 10), equal.max(256 << 10));
        let tasks = Split::of(left, threads).cut(&matrices);
        for (at, (matrix, _)) in matrices.iter().enumerate() {
            let of_matrix: Vec<_> = (tasks.iter().filter(|task| task.0 == at)).map(|task| task.1.clone()).collect();
            let held: Vec<usize> = of_matrix.iter().cloned().flatten().collect();
            prop_assert_eq!(held, (0..matrix.rows()).collect::<Vec<_>>());
            for (task, rows) in of_matrix.iter().enumerate() {
                let (work, share) = (rows.len() * row(at), left / threads);
                prop_assert!(work <= share.max(least).min(most).max(row(at)), "{rows:?} of {at}");
                let last = task + 1 == of_matrix.len();
                prop_assert!(last || work + row(at) > share.min(most).max(least), "{rows:?} of {at}");
                left -= work;
            }
        }
        prop_assert!(tasks.is_sorted_by_key(|task| task.0));
    }

    /// Rows with an integer product multiply each token quantized to 8 bits.
    #[test]
    fn integer_rows_multiply_quantized_tokens(
        (kind, rows, cols, bytes, x) in integer_product(),
    ) {
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let mut out = vec![f32::NAN; x.len() / cols * rows];
        matrix.apply(&x, &mut out);
        let kind = WeightType::of(kind).unwrap();
        let product = int8::product(kind).unwrap().quickest(TokenCount(1));
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let token = Q8Token::of(kind, token);
            for (r, row) in bytes.chunks_exact(bytes.len() / rows).enumerate() {
                let mut alone = [f32::NAN];
                product.multiply(row, std::slice::from_ref(&token), &mut alone);
                prop_assert_eq!(bits(out[t * rows + r]), bits(alone[0]), "token {} row {}", t, r);
            }
        }
    }

    /// Matrix `m` of a stack, row `r`, is the `m * rows + r`th row of the tensor's bytes.
    #[test]
    fn stacks_split_at_matrix_boundaries(
        (kind, cols) in kind_and_cols(),
        rows in 1_usize..4,
        count in 1_usize..4,
    ) {
        let values: Vec<f32> = (0..count * rows * cols).map(|i| f32::from(u8::try_from(i % 97).unwrap()) - 48.0).collect();
        let bytes = encode(kind, &values);
        let expected = decode(kind, &bytes, values.len());
        let stack = Matrix::stack(kind, &[cols as u64, rows as u64, count as u64], &bytes).unwrap();
        prop_assert_eq!(stack.len(), count);
        let mut row = vec![0.0; cols];
        for (m, matrix) in stack.iter().enumerate() {
            prop_assert_eq!((matrix.rows(), matrix.cols()), (rows, cols));
            for r in 0..rows {
                matrix.row(r, &mut row);
                let at = (m * rows + r) * cols;
                prop_assert_eq!(&row[..], &expected[at..at + cols]);
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A matrix in STQ or EXL3 gives the bits of its format's products, whole or summed task by task and finished then,
    /// whether its scales lie apart from its tiles, as in a file, or right behind them, as in memory.
    #[test]
    fn a_matrix_in_stq_multiplies_wherever_its_scales_lie(
        code in select(Code::all().collect::<Vec<_>>()),
        [cols, rows] in [1..3_usize, 1..4].prop_map(|runs| runs.map(|runs| runs * TURNED)),
        count in 1_usize..4,
        seed in any::<u64>(),
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let [tiles, scales] = drawn_stq(1.0, code, [cols, rows], &mut rng);
        let x: Vec<f32> = (0..count * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let (of_cols, of_rows) = scales.split_at(2 * cols);
        let stq = Stq::new(code, [rows, cols], &tiles, [of_rows, of_cols]).unwrap();
        let mut want = vec![0.0; count * rows];
        stq.products(0, &stq.prepare(&x), &mut want);

        let matrix = Matrix::stq(code, [cols, rows], &tiles, &scales).unwrap();
        prop_assert_eq!(matrix.size().0, tiles.len() + scales.len());
        prop_assert_eq!(matrix.parts().collect::<Vec<_>>(), [&tiles[..], &scales]);
        let placed = Resident::copy(matrix);
        prop_assert_eq!(placed.matrix().bytes(), [&tiles[..], &scales].concat());
        for matrix in [matrix, placed.matrix()] {
            let mut got = vec![0.0; want.len()];
            matrix.apply(&x, &mut got);
            for (r, want) in want.chunks_exact(count).enumerate() {
                for (t, want) in want.iter().enumerate() {
                    prop_assert_eq!(bits(got[t * rows + r]), bits(*want));
                }
            }
            let (each, tokens) = (TokenCount::of(count), matrix.prepare(&x));
            let mut by_task = vec![f32::NAN; want.len()];
            for (_, rows) in Split::of(0, 1).cut(&[(matrix, each)]).into_iter().rev() {
                matrix.sums(rows.start, &tokens, &mut by_task[rows.start * count..rows.end * count]);
            }
            matrix.finish(0, count, &mut by_task);
            let mut spread = vec![f32::NAN; want.len()];
            matrix.spread(count, &tokens, &mut spread);
            for got in [by_task, spread] {
                prop_assert!(got.iter().zip(&want).all(|(a, b)| bits(*a) == bits(*b)));
            }
        }
    }
}

proptest! {
    // Each case multiplies 300 KiB of work twice.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A product in several tasks over the crew gives the bits of one on the calling thread alone.
    #[test]
    fn the_crew_gives_the_bits_of_one_thread(
        kind in prop_oneof![select(vec![NumberFormat::F32, NumberFormat::BF16, NumberFormat::MXFP8, NumberFormat::HC8]), integer_kind()],
        (blocks, count, more) in (1_usize..3, 1_usize..6, 1_usize..40),
        seed in any::<u64>(),
    ) {
        let cols = blocks * BLOCK;
        let row = cols / kind.layout().block * kind.layout().bytes;
        // More work than the largest task, whatever the number of threads.
        let rows = (300 << 10) / (row * (count + 1)) + more;
        let mut rng = StdRng::seed_from_u64(seed);
        let bytes: Vec<u8> = (0..rows * row).map(|_| rng.random()).collect();
        let x: Vec<f32> = (0..count * cols).map(|_| rng.random_range(-2.0..2.0)).collect();
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let each = TokenCount::of(count);
        prop_assert!(Split::new([(matrix, each)]).cut(&[(matrix, each)]).len() > 1);
        let tokens = matrix.prepare(&x);
        let [mut alone, mut spread] = [0, 1].map(|_| vec![f32::NAN; rows * count]);
        matrix.products(0, &tokens, &mut alone);
        matrix.spread(count, &tokens, &mut spread);
        let bits = |out: &[f32]| out.iter().copied().map(bits).collect::<Vec<_>>();
        prop_assert_eq!(bits(&alone), bits(&spread));
    }
}

/// Each limit of a task counts: of 4 threads, by an equal split's task and the work left, in KiB.
#[test]
fn a_task_is_a_share_of_the_work_left_within_limits() {
    for (per_task, left, task) in [
        (16, 800, 200),
        (16, 40, 16),
        (128, 40, 32),
        (16, 8000, 256),
        (512, 8000, 512),
    ] {
        let split = Split {
            threads: 4,
            per_task: per_task << 10,
        };
        assert_eq!(split.share(left << 10), task << 10, "{split:?}, {left} KiB");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// The first runs of a matrix in STQ or EXL3 give the bits of its first products; rows that are not whole runs of
    /// it, and those of other formats, are none.
    #[test]
    fn the_first_runs_of_a_matrix_give_its_first_products(
        code in select(Code::all().collect::<Vec<_>>()),
        (runs, first) in (1..4_usize, 0..5_usize),
        off in 0..2_usize,
        seed in any::<u64>(),
    ) {
        let (cols, rows, first) = (TURNED, runs * TURNED, first * TURNED + off);
        let mut rng = StdRng::seed_from_u64(seed);
        let [tiles, scales] = drawn_stq(1.0, code, [cols, rows], &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let matrix = Matrix::stq(code, [cols, rows], &tiles, &scales).unwrap();
        let got = matrix.first_runs(first);
        prop_assert_eq!(got.is_some(), off == 0 && (1..=rows).contains(&first));
        if let Some(got) = got {
            let products = |matrix: Matrix| {
                let mut out = vec![0.0; matrix.rows()];
                matrix.apply(&x, &mut out);
                out.into_iter().map(bits).collect::<Vec<_>>()
            };
            prop_assert_eq!(&products(got)[..], &products(matrix)[..first]);
        }
        let floats = vec![0; rows * cols * 4];
        let plain = Matrix::new(NumberFormat::F32, &[cols as u64, rows as u64], &floats).unwrap();
        prop_assert!(plain.first_runs(TURNED).is_none());
    }
}

#[test]
fn a_matrix_in_stq_has_a_scale_to_each_column_and_row() {
    let rate = Rate::new(24).unwrap();
    let tiles = vec![0; 2 * 64 * rate.tile_bytes()];
    for (scales, fits) in [
        (2 * 384, true),
        (2 * 383, false),
        (2 * 256, false),
        (0, false),
    ] {
        let scales = vec![0; scales];
        let matrix = Matrix::stq(rate, [256, 128], &tiles, &scales);
        assert_eq!(matrix.is_ok(), fits, "{} bytes of scales", scales.len());
    }
}

#[test]
fn shapes_must_fit_the_bytes() {
    let bytes = encode(NumberFormat::Q8_0, &[1.0; 64]);
    assert!(Matrix::new(NumberFormat::Q8_0, &[32, 2], &bytes).is_ok());
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[32, 3], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[16, 4], &bytes),
        Err(MatrixError::Blocks { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[0, 1], &[]),
        Err(MatrixError::Blocks { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[32, 2, 2], &bytes),
        Err(MatrixError::Dimensions { .. })
    ));
    assert!(matches!(
        Matrix::stack(NumberFormat::Q8_0, &[32, 2], &bytes),
        Err(MatrixError::Dimensions { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[32, 0], &[]),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::stack(NumberFormat::Q8_0, &[32, 1, 0], &[]),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::stack(NumberFormat::Q8_0, &[32, 1 << 40, 1 << 40], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_0, &[32, u64::MAX], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::Q8_1, &[32, 1], &[0; 36]),
        Err(MatrixError::Unsupported(NumberFormat::Q8_1))
    ));
    assert!(matches!(
        Matrix::new(NumberFormat::F8_E4M3, &[32, 1], &[0; 32]),
        Err(MatrixError::LookedUp(NumberFormat::F8_E4M3))
    ));
}

/// The two matrices of a packed expert take the memory of their blocks, share one part of a file, and are copied as
/// blocks; bytes that no such expert takes are refused.
#[test]
fn packed_matrices_are_copied_as_blocks() {
    let shape = [512, 256];
    let expert = drawn_packed(shape, &mut StdRng::seed_from_u64(31));
    let packed = [Side::Up, Side::Down].map(|side| Packed::new(side, shape).unwrap());
    let matrices = packed.map(|packed| Matrix::of_expert(Order::Packed(packed), &expert).unwrap());
    let parts: Vec<&[u8]> = Matrix::parts_of(&matrices).collect();
    assert_eq!(parts, [&expert[..]]);
    for (packed, matrix) in packed.into_iter().zip(matrices) {
        let mut blocks = vec![0; packed.unpacked()];
        packed.unpack(&expert, &mut blocks).unwrap();
        assert_eq!([matrix.rows(), matrix.cols()], packed.shape());
        assert_eq!(matrix.size().0, blocks.len());
        assert!(Resident::copy(matrix).matrix().bytes() == blocks);
        let short = Matrix::of_expert(Order::Packed(packed), &expert[1..]);
        assert!(matches!(short, Err(MatrixError::Length { .. })));
    }
}
