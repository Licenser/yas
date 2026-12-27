use super::Fp8Rows;
use crate::gpu::{Gpu, GpuMatrix, Stacked, multiplies_in_fp8, own_ada};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use half::f16;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

/// The largest value of E4M3, and its least of full precision.
const MOST: f64 = 448.0;
pub(in crate::gpu) const NORMAL: f64 = 1.0 / 64.0;

/// The magnitude of each code of E4M3 without its sign: four bits of exponent, the least for steps of 2^-9, and three of
/// mantissa.
static MAGNITUDES: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let of = |code: i32| match (code / 8, code % 8) {
        (0, eighths) => f64::from(eighths) / 512.0,
        (exponent, eighths) => f64::from(8 + eighths) / 8.0 * 2_f64.powi(exponent - 7),
    };
    (0..0x7F).map(of).collect()
});

/// The value of E4M3 nearest `x`, that of the even code where two are as near.
pub(in crate::gpu) fn nearest(x: f64) -> f64 {
    let magnitude = x.abs().min(MOST);
    let above = MAGNITUDES.partition_point(|&value| value < magnitude);
    let below = above.saturating_sub(1);
    let [low, high] = [below, above].map(|code| MAGNITUDES[code]);
    let up = match (magnitude - low).total_cmp(&(high - magnitude)) {
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => above.is_multiple_of(2),
        std::cmp::Ordering::Greater => true,
    };
    (if up { high } else { low }).copysign(x)
}

/// The value that `code` stands for.
fn value(code: u8) -> f64 {
    let magnitude = MAGNITUDES[usize::from(code & 0x7F)];
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// The least power of two that `row`'s values divided by are all within E4M3's, and those rounded; none of a row of zeros.
pub(in crate::gpu) fn rounded(row: &[f64]) -> Option<(f64, Vec<f64>)> {
    let most = row.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
    let mut scale = 2_f64.powi(-200);
    while most > scale * MOST {
        scale *= 2.0;
    }
    (most > 0.0).then(|| (scale, row.iter().map(|v| nearest(v / scale)).collect()))
}

/// Checks that `rows` hold `want`'s rows of `cols` values, rounded.
fn check_rows(gpu: &Gpu, rows: &Fp8Rows, want: &[f64], cols: usize) -> Result<(), TestCaseError> {
    let codes = gpu.download(&rows.codes).unwrap();
    let scales = gpu.download(&rows.scales).unwrap();
    prop_assert_eq!([codes.len(), scales.len() * cols], [want.len(); 2]);
    for ((codes, scale), row) in codes.chunks(cols).zip(scales).zip(want.chunks(cols)) {
        let got: Vec<f64> = codes.iter().map(|&code| value(code)).collect();
        match rounded(row) {
            Some((power, values)) => {
                prop_assert_eq!(f64::from(scale).to_bits(), power.to_bits());
                prop_assert_eq!(got, values);
            }
            None => prop_assert!(got.iter().all(|&v| v == 0.0)),
        }
    }
    Ok(())
}

/// Checks products of `matrix` with `x`, of every 16th token and the last tile's, against those of the rows and tokens
/// rounded to FP8, a matrix not in MXFP8 to f16 first.
fn check_products(matrix: &Matrix, x: &[f32], got: &[f32]) {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let tokens = x.len() / cols;
    let half = |v: &f32| f64::from(f16::from_f32(*v).to_f32());
    // The scale beside each value, 0 of a row of zeros.
    let in_fp8 = |row: Vec<f64>| rounded(&row).unwrap_or_else(|| (0.0, vec![0.0; cols]));
    let sampled = (0..tokens).filter(|t| t % 16 == 0 || *t >= tokens / 128 * 128);
    let inputs: Vec<_> = (sampled.map(|t| (t, &x[t * cols..][..cols])))
        .map(|(t, token)| (t, in_fp8(token.iter().map(half).collect())))
        .collect();
    let roundings = f64::from(u32::try_from(cols + 4).unwrap()) * f64::from(f32::EPSILON);
    let mut row = vec![0.0; cols];
    for r in 0..rows {
        matrix.row(r, &mut row);
        let exact = matrix.kind() == NumberFormat::MXFP8;
        let wide = |v: &f32| if exact { f64::from(*v) } else { half(v) };
        let (row_scale, weights) = in_fp8(row.iter().map(wide).collect());
        for (t, (scale, values)) in &inputs {
            let (mut want, mut within) = (0.0, 0.0);
            for (w, v) in weights.iter().zip(values) {
                let (term, below) = (w * v, w.abs() < NORMAL || v.abs() < NORMAL);
                want += term;
                // The tensor cores may take a value below the least of full precision as 0.
                within += term.abs() * if below { 1.0 } else { roundings };
            }
            let (want, within) = (want * scale * row_scale, within * scale * row_scale);
            let got = f64::from(got[t * rows + r]);
            assert!(
                (got - want).abs() <= within,
                "{:?} {t}, {r}: {got} against {want}",
                matrix.kind()
            );
        }
    }
}

/// `tokens` rows of `cols` values, those of a row within a magnitude of its own.
fn some_tokens(tokens: usize, cols: usize, rng: &mut StdRng) -> Vec<f32> {
    let row = |_| {
        let most = 2_f32.powi(rng.random_range(-6..6));
        (0..cols)
            .map(|_| most * rng.random_range(-1.0..1.0_f32))
            .collect::<Vec<_>>()
    };
    (0..tokens).flat_map(row).collect()
}

/// The matrix of `rows` rows of `cols` values that `bytes` hold in `kind`.
fn matrix_of(kind: NumberFormat, rows: usize, cols: usize, bytes: &[u8]) -> Matrix<'_> {
    Matrix::new(kind, &[cols as u64, rows as u64], bytes).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A row of any f16 numbers takes the least power of two that keeps its largest within 448, and each of its values the
    /// nearest of E4M3, whose magnitudes below 2^-6 lie 2^-9 apart.
    #[test]
    fn rows_of_f16_round_to_the_nearest_fp8(
        runs in 1_usize..600,
        rows in 1_usize..5,
        // The exponents that a row's values spread over.
        spread in 0_u32..31,
        seed in any::<u64>(),
    ) {
        let Some(gpu) = own_ada() else { return Ok(()) };
        let mut rng = StdRng::seed_from_u64(seed);
        let cols = 8 * runs;
        let halves: Vec<f16> = (0..rows * cols)
            .map(|_| {
                let exponent = u16::try_from(rng.random_range(0..=spread)).unwrap().min(30);
                f16::from_bits(rng.random::<u16>() & 0x83FF | exponent << 10)
            })
            .collect();
        let kernels = gpu.fp8().unwrap().expect("products in FP8");
        let got = Fp8Rows::of_halves(gpu, kernels, &gpu.upload(&halves).unwrap(), cols).unwrap();
        let want: Vec<f64> = halves.iter().map(|v| v.to_f64()).collect();
        check_rows(gpu, &got, &want, cols)?;
    }

    /// A matrix in MXFP8 keeps its values, but for those below 2^-6 of its row's power of two, which take the nearest.
    #[test]
    fn rows_of_mxfp8_keep_their_values(blocks in 1_usize..40, rows in 1_usize..5, seed in any::<u64>()) {
        let Some(gpu) = own_ada() else { return Ok(()) };
        let (kind, cols) = (NumberFormat::MXFP8, 128 * blocks);
        let bytes = drawn(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
        let matrix = matrix_of(kind, rows, cols, &bytes);
        let mut want = vec![0.0; rows * cols];
        for (r, row) in want.chunks_mut(cols).enumerate() {
            matrix.row(r, row);
        }
        let kernels = gpu.fp8().unwrap().expect("products in FP8");
        let on_gpu = gpu.matrix(&matrix).unwrap();
        let got = Fp8Rows::of_matrices(gpu, kernels, &[&on_gpu], 1).unwrap();
        let wide: Vec<f64> = want.iter().copied().map(f64::from).collect();
        check_rows(gpu, &got, &wide, cols)?;
        let codes = gpu.download(&got.codes).unwrap();
        let scales = gpu.download(&got.scales).unwrap();
        for ((codes, scale), row) in codes.chunks(cols).zip(scales).zip(wide.chunks(cols)) {
            let scale = f64::from(scale);
            for (&code, &want) in codes.iter().zip(row).filter(|(_, want)| want.abs() >= scale * NORMAL) {
                prop_assert_eq!((value(code) * scale).to_bits(), want.to_bits());
            }
        }
    }
}

/// Long passes through a matrix of each type that Ada's own kernels multiply in FP8 give the products of the rows and
/// tokens rounded so, for tiles of rows and tokens cut short.
#[test]
fn many_tokens_multiply_the_matrix_rounded_to_fp8() {
    let Some(gpu) = own_ada() else { return };
    let mut rng = StdRng::seed_from_u64(19);
    let (rows, tokens, cols) = (131, 1_030, 256);
    let kinds = WeightType::ALL.iter().copied();
    for kind in kinds
        .filter(|&kind| multiplies_in_fp8(kind))
        .map(WeightType::format)
    {
        let bytes = drawn(kind, rows, cols, &mut rng);
        let matrix = matrix_of(kind, rows, cols, &bytes);
        let x = some_tokens(tokens, cols, &mut rng);
        let mut out = gpu.zeros(tokens * rows).unwrap();
        let weights = gpu.matrix(&matrix).unwrap();
        (weights.apply(gpu, &gpu.upload(&x).unwrap(), &mut out)).unwrap();
        check_products(&matrix, &x, &gpu.download(&out).unwrap());
    }
}

/// Matrices of several types and heights in one launch each give their own products, as the rows of one matrix do in
/// launches of some of the tokens each.
#[test]
fn matrices_beside_each_other_multiply_in_fp8() {
    let Some(gpu) = own_ada() else { return };
    let mut rng = StdRng::seed_from_u64(20);
    let (tokens, cols) = (1_024, 384);
    let shapes = [
        (NumberFormat::MXFP8, 200),
        (NumberFormat::BF16, 1),
        (NumberFormat::MXFP8, 7),
        (NumberFormat::F16, 128),
    ];
    let bytes = shapes.map(|(kind, rows)| drawn(kind, rows, cols, &mut rng));
    let matrices: Vec<_> = (shapes.iter().zip(&bytes))
        .map(|(&(kind, rows), bytes)| matrix_of(kind, rows, cols, bytes))
        .collect();
    let on_gpu: Vec<_> = (matrices.iter())
        .map(|matrix| gpu.matrix(matrix).unwrap())
        .collect();
    let all: Vec<_> = on_gpu.iter().collect();
    let x = some_tokens(tokens, cols, &mut rng);
    let halves: Vec<f16> = x.iter().copied().map(f16::from_f32).collect();
    let on_card = gpu.upload(&halves).unwrap();
    let mut outs: Vec<_> = (shapes.iter())
        .map(|(_, rows)| gpu.zeros(tokens * rows).unwrap())
        .collect();
    let mut each: Vec<_> = outs.iter_mut().map(|out| &mut **out).collect();
    GpuMatrix::products_from_half(gpu, &all, &on_card, &mut each).unwrap();
    let outs: Vec<_> = outs.iter().map(|out| gpu.download(out).unwrap()).collect();
    for (matrix, got) in matrices.iter().zip(&outs) {
        check_products(matrix, &x, got);
    }
    let mut rows = Stacked::new(&all);
    let height = rows.rows();
    let mut stacked = gpu.zeros(tokens * height).unwrap();
    // The first tokens and the others apart, by rows decoded once.
    for of in [0..128, 128..tokens] {
        let some = gpu.upload(&halves[of.start * cols..of.end * cols]).unwrap();
        let out = stacked.slice_mut(of.start * height..of.end * height);
        rows.multiply(gpu, &some, out).unwrap();
    }
    let stacked = gpu.download(&stacked).unwrap();
    let mut above = 0;
    for ((_, rows), got) in shapes.iter().zip(&outs) {
        for t in 0..tokens {
            let part = &stacked[t * height + above..][..*rows];
            assert_eq!(
                part,
                &got[t * rows..][..*rows],
                "token {t}, from row {above}"
            );
        }
        above += rows;
    }
}
