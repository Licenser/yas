use super::{Job, Matrix, MatrixError, multiply_all};
use crate::gguf::GgmlType;
use crate::quant::dequantize;
use crate::quant::int8::{self, BLOCK, Q8Token};
use half::{bf16, f16};
use proptest::collection::vec;
use proptest::prelude::*;

/// MXFP4's levels by code, as an exponent of 128 scales them: by 1.
const MXFP4_LEVELS: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Encodes `values` as `kind`; `Q8_0` blocks take the scale that fits their largest value,
/// `MXFP4` values the nearest level at a scale of 1.
fn encode(kind: GgmlType, values: &[f32]) -> Vec<u8> {
    match kind {
        GgmlType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => values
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
        GgmlType::MXFP4 => values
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
        _ => unreachable!("tests encode F32, BF16, Q8_0 and MXFP4"),
    }
}

fn decode(kind: GgmlType, bytes: &[u8], values: usize) -> Vec<f32> {
    let mut out = vec![0.0; values];
    dequantize(kind, bytes, &mut out).unwrap();
    out
}

/// A kind with a column count of whole blocks.
fn kind_and_cols() -> impl Strategy<Value = (GgmlType, usize)> {
    prop_oneof![
        (1_usize..40).prop_map(|cols| (GgmlType::F32, cols)),
        (1_usize..40).prop_map(|cols| (GgmlType::BF16, cols)),
        (1_usize..4).prop_map(|blocks| (GgmlType::Q8_0, 32 * blocks)),
        (1_usize..4).prop_map(|blocks| (GgmlType::MXFP4, 32 * blocks)),
    ]
}

/// A matrix's kind, rows, columns and bytes, and the activations of some tokens.
fn product() -> impl Strategy<Value = (GgmlType, usize, usize, Vec<u8>, Vec<f32>)> {
    (kind_and_cols(), 1_usize..6, 1_usize..4).prop_flat_map(|((kind, cols), rows, tokens)| {
        (
            vec(-4.0_f32..4.0, rows * cols).prop_map(move |values| encode(kind, &values)),
            vec(-2.0_f32..2.0, tokens * cols),
        )
            .prop_map(move |(bytes, x)| (kind, rows, cols, bytes, x))
    })
}

/// [`product`] for a kind with an integer product, its bytes any.
fn integer_product() -> impl Strategy<Value = (GgmlType, usize, usize, Vec<u8>, Vec<f32>)> {
    let kind = prop_oneof![
        Just(GgmlType::IQ2_XXS),
        Just(GgmlType::IQ2_XS),
        Just(GgmlType::IQ1_M),
        Just(GgmlType::MXFP4),
        Just(GgmlType::IQ3_XXS),
        Just(GgmlType::IQ1_S),
        Just(GgmlType::IQ3_S),
        Just(GgmlType::IQ2_S),
        Just(GgmlType::Q6_K),
        Just(GgmlType::Q4_K),
        Just(GgmlType::Q5_K),
    ];
    (kind, 1_usize..6, 1_usize..3, 1_usize..4).prop_flat_map(|(kind, rows, blocks, tokens)| {
        let cols = blocks * BLOCK;
        let size = rows * cols / kind.layout().unwrap().block * kind.layout().unwrap().bytes;
        (vec(any::<u8>(), size), vec(-2.0_f32..2.0, tokens * cols))
            .prop_map(move |(bytes, x)| (kind, rows, cols, bytes, x))
    })
}

/// A value's bits, every NaN alike: which NaN an operation gives is unspecified.
fn bits(value: f32) -> u32 {
    if value.is_nan() { f32::NAN } else { value }.to_bits()
}

fn dims(rows: usize, cols: usize) -> [u64; 2] {
    [cols as u64, rows as u64]
}

proptest! {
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

    /// One job over several matrices gives each the products it gives alone, bit for bit.
    #[test]
    fn jobs_together_give_their_products_alone(
        cases in vec(prop_oneof![product(), integer_product()], 1..6),
    ) {
        let matrices: Vec<Matrix> = cases
            .iter()
            .map(|(kind, rows, cols, bytes, _)| Matrix::new(*kind, &dims(*rows, *cols), bytes).unwrap())
            .collect();
        let tokens: Vec<_> = matrices.iter().zip(&cases).map(|(m, case)| m.prepare(&case.4)).collect();
        let mut alone: Vec<Vec<f32>> = Vec::new();
        let mut together: Vec<Vec<f32>> = Vec::new();
        for ((matrix, tokens), (_, rows, cols, _, x)) in matrices.iter().zip(&tokens).zip(&cases) {
            let mut out = vec![f32::NAN; x.len() / cols * rows];
            matrix.products(0, tokens, &mut out);
            alone.push(out);
            together.push(vec![f32::NAN; x.len() / cols * rows]);
        }
        let jobs = matrices.iter().zip(&tokens).zip(&mut together);
        multiply_all(jobs.map(|((matrix, tokens), out)| Job { matrix: *matrix, tokens, out }).collect());
        let all = |runs: &[Vec<f32>]| runs.iter().flatten().map(|v| bits(*v)).collect::<Vec<_>>();
        prop_assert_eq!(all(&together), all(&alone));
    }

    /// Rows with an integer product multiply each token quantized to 8 bits.
    #[test]
    fn integer_rows_multiply_quantized_tokens(
        (kind, rows, blocks, bytes, x) in (
            prop_oneof![Just(GgmlType::IQ2_XXS), Just(GgmlType::IQ2_XS), Just(GgmlType::IQ1_M), Just(GgmlType::MXFP4), Just(GgmlType::IQ3_XXS), Just(GgmlType::IQ1_S), Just(GgmlType::IQ3_S), Just(GgmlType::IQ2_S), Just(GgmlType::Q6_K), Just(GgmlType::Q4_K), Just(GgmlType::Q5_K)],
            1_usize..5,
            1_usize..3,
            1_usize..4,
        )
            .prop_flat_map(|(kind, rows, blocks, tokens)| {
                let layout = kind.layout().unwrap();
                let size = rows * blocks * BLOCK / layout.block * layout.bytes;
                (Just(kind), Just(rows), Just(blocks), vec(any::<u8>(), size), vec(-2.0_f32..2.0, tokens * blocks * BLOCK))
            }),
    ) {
        let cols = blocks * BLOCK;
        let matrix = Matrix::new(kind, &dims(rows, cols), &bytes).unwrap();
        let mut out = vec![f32::NAN; x.len() / cols * rows];
        matrix.apply(&x, &mut out);
        let product = int8::product(kind).unwrap();
        for (t, token) in x.chunks_exact(cols).enumerate() {
            let token = Q8Token::of(kind, token);
            for (r, row) in bytes.chunks_exact(bytes.len() / rows).enumerate() {
                let mut alone = [f32::NAN];
                product(row, std::slice::from_ref(&token), &mut alone);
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

#[test]
fn shapes_must_fit_the_bytes() {
    let bytes = encode(GgmlType::Q8_0, &[1.0; 64]);
    assert!(Matrix::new(GgmlType::Q8_0, &[32, 2], &bytes).is_ok());
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[32, 3], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[16, 4], &bytes),
        Err(MatrixError::Blocks { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[0, 1], &[]),
        Err(MatrixError::Blocks { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[64], &bytes),
        Err(MatrixError::Dimensions { .. })
    ));
    assert!(matches!(
        Matrix::stack(GgmlType::Q8_0, &[32, 2], &bytes),
        Err(MatrixError::Dimensions { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[32, 0], &[]),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::stack(GgmlType::Q8_0, &[32, 1, 0], &[]),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::stack(GgmlType::Q8_0, &[32, 1 << 40, 1 << 40], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q8_0, &[32, u64::MAX], &bytes),
        Err(MatrixError::Length { .. })
    ));
    assert!(matches!(
        Matrix::new(GgmlType::Q4_0, &[32, 1], &bytes[..18]),
        Err(MatrixError::Unsupported(GgmlType::Q4_0))
    ));
}
