use super::Fp8Rows;
use crate::backend::Scaled;
use crate::gpu::fixture::own_in_fp8;
use crate::gpu::{Choice, Gpu, GpuMatrix, Kind, Ranked, Stacked, Way, multiplies_in_fp8};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use crate::tokens::TokenCount;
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

/// The columns of a row of `cols` that share a power of two.
pub(in crate::gpu) fn sharing(scaled: Scaled, cols: usize) -> usize {
    match scaled {
        Scaled::ByRow => cols,
        Scaled::ByColumns => 32,
    }
}

/// `row` in FP8, each `columns` values times a power of two of their own: beside each value's power the value of E4M3
/// nearest it. The power is the least by which all of them are within E4M3's, and 0 where they are all 0.
pub(in crate::gpu) fn in_fp8(row: &[f64], columns: usize) -> Vec<(f64, f64)> {
    let share = |values: &[f64]| {
        let most = values.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
        let mut scale = 2_f64.powi(-200);
        while most > scale * MOST {
            scale *= 2.0;
        }
        let of = |v: &f64| match most {
            0.0 => (0.0, 0.0),
            _ => (scale, nearest(v / scale)),
        };
        values.iter().map(of).collect::<Vec<_>>()
    };
    row.chunks(columns).flat_map(share).collect()
}

/// The powers of two that the values of `rows`, each of `cols`, are times.
fn powers(rows: &[u32], scaled: Scaled, cols: usize) -> Vec<f64> {
    let of_row = |words: &[u32]| -> Vec<f64> {
        let power = |col: usize| match scaled {
            Scaled::ByRow => f64::from(f32::from_bits(words[0])),
            Scaled::ByColumns => {
                let [word, byte] = [col / 128, col % 128 / 32];
                2_f64.powi(i32::from(words[word].to_le_bytes()[byte]) - 127)
            }
        };
        (0..cols).map(power).collect()
    };
    rows.chunks(scaled.words(cols)).flat_map(of_row).collect()
}

/// The power of two and the value of E4M3 of each of the `rows` on the GPU, of `cols` values.
fn stored(gpu: &Gpu, rows: &Fp8Rows, scaled: Scaled, cols: usize) -> Vec<(f64, f64)> {
    let codes = gpu.download(&rows.codes).unwrap();
    let powers = powers(&gpu.download(&rows.scales).unwrap(), scaled, cols);
    assert_eq!(powers.len(), codes.len(), "a power a value");
    powers
        .into_iter()
        .zip(codes.into_iter().map(value))
        .collect()
}

/// Checks that `got` are the values of rows of `cols` that `want` gives, times their powers unless they are all 0.
fn check_rows(
    got: &[(f64, f64)],
    want: &[f64],
    columns: usize,
    cols: usize,
) -> Result<(), TestCaseError> {
    prop_assert_eq!(got.len(), want.len());
    let want = want.chunks(cols).flat_map(|row| in_fp8(row, columns));
    for (&(power, value), (its_power, its_value)) in got.iter().zip(want) {
        prop_assert!(value - its_value == 0.0, "{} for {}", value, its_value);
        if its_power != 0.0 {
            prop_assert_eq!(power.to_bits(), its_power.to_bits());
        }
    }
    Ok(())
}

/// The powers of two and the values that the blocks of `bytes` hold, 32 values a scale: of E4M3 in MXFP8, and in MXFP4 of
/// E2M1.
fn held(kind: NumberFormat, bytes: &[u8]) -> Vec<(f64, f64)> {
    let power = |scale: u8| 2_f64.powi(i32::from(scale) - 127);
    if kind == NumberFormat::MXFP4 {
        let of_block = |block: &[u8]| -> Vec<(f64, f64)> {
            let (low, high) = (
                block[1..].iter().map(|b| b & 15),
                block[1..].iter().map(|b| b >> 4),
            );
            low.chain(high)
                .map(|code| (power(block[0]), of_four_bits(code)))
                .collect()
        };
        let (blocks, _) = bytes.as_chunks::<17>();
        return blocks.iter().flat_map(|block| of_block(block)).collect();
    }
    let of_block = |block: &[u8]| -> Vec<(f64, f64)> {
        let (scales, codes) = block.split_at(4);
        let of = |(at, &code): (usize, &u8)| (power(scales[at / 32]), value(code));
        codes.iter().enumerate().map(of).collect()
    };
    let (blocks, _) = bytes.as_chunks::<132>();
    blocks.iter().flat_map(|block| of_block(block)).collect()
}

/// The value of E2M1 that `code` stands for: a sign, two bits of exponent and one of mantissa.
fn of_four_bits(code: u8) -> f64 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

/// The part of `bytes`, those of `rows` rows, that holds row `r`.
fn row_of(bytes: &[u8], rows: usize, r: usize) -> &[u8] {
    let width = bytes.len() / rows;
    &bytes[r * width..][..width]
}

/// Checks that `got` is the product of a row's `weights` with a token's `values`, both in FP8, but for rounding its sum.
fn check_product(weights: &[(f64, f64)], values: &[(f64, f64)], got: f32, of: &str) {
    let roundings = f64::from(u32::try_from(values.len() + 4).unwrap()) * f64::from(f32::EPSILON);
    let (mut want, mut within) = (0.0, 0.0);
    for ((its, w), (scale, v)) in weights.iter().zip(values) {
        let (term, below) = (w * v * its * scale, w.abs() < NORMAL || v.abs() < NORMAL);
        want += term;
        // The tensor cores may take a value below the least of full precision as 0.
        within += term.abs() * if below { 1.0 } else { roundings };
    }
    let got = f64::from(got);
    assert!((got - want).abs() <= within, "{of}: {got} against {want}");
}

/// Checks products of `matrix` with `x`, of every 16th token and the last tile's, against those of the rows and tokens in
/// FP8 as `scaled` has them, a matrix not in MXFP8 rounded to f16 first.
fn check_products(scaled: Scaled, matrix: &Matrix, x: &[f32], got: &[f32]) {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let (tokens, columns) = (x.len() / cols, sharing(scaled, cols));
    let half = |v: &f32| f64::from(f16::from_f32(*v).to_f32());
    let in_fp8 = |row: Vec<f64>| in_fp8(&row, columns);
    let sampled = (0..tokens).filter(|t| t % 16 == 0 || *t >= tokens / 128 * 128);
    let inputs: Vec<_> = (sampled.map(|t| (t, &x[t * cols..][..cols])))
        .map(|(t, token)| (t, in_fp8(token.iter().map(half).collect())))
        .collect();
    let mut row = vec![0.0; cols];
    for r in 0..rows {
        matrix.row(r, &mut row);
        let weights = match (matrix.kind(), scaled) {
            (NumberFormat::MXFP8, Scaled::ByColumns) => {
                held(matrix.kind(), row_of(matrix.bytes(), rows, r))
            }
            (NumberFormat::MXFP8, Scaled::ByRow) => {
                in_fp8(row.iter().copied().map(f64::from).collect())
            }
            _ => in_fp8(row.iter().map(half).collect()),
        };
        for (t, values) in &inputs {
            let of = format!("{:?}, token {t}, row {r}", matrix.kind());
            check_product(&weights, values, got[t * rows + r], &of);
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

    /// Any f16 numbers that share a power of two take the least that keeps the largest within 448, and each the nearest
    /// value of E4M3, whose magnitudes below 2^-6 lie 2^-9 apart.
    #[test]
    fn rows_of_f16_round_to_the_nearest_fp8(
        shares in 1_usize..150,
        rows in 1_usize..5,
        // The exponents that a row's values spread over.
        spread in 0_u32..31,
        seed in any::<u64>(),
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let cols = 32 * shares;
        let halves: Vec<f16> = (0..rows * cols)
            .map(|_| {
                let exponent = u16::try_from(rng.random_range(0..=spread)).unwrap().min(30);
                f16::from_bits(rng.random::<u16>() & 0x83FF | exponent << 10)
            })
            .collect();
        let want: Vec<f64> = halves.iter().map(|v| v.to_f64()).collect();
        for gpu in own_in_fp8() {
            let kernels = gpu.fp8().unwrap().expect("products in FP8");
            let on_gpu = gpu.upload(&halves).unwrap();
            let got = Fp8Rows::of_halves(gpu, kernels, &on_gpu, cols).unwrap();
            let got = stored(gpu, &got, kernels.scaled, cols);
            check_rows(&got, &want, sharing(kernels.scaled, cols), cols)?;
        }
    }

    /// A matrix in MXFP8 keeps its codes and scales where 32 columns share one, and where a row does its values, but for
    /// those below 2^-6 of its power of two, which take the nearest.
    #[test]
    fn rows_of_mxfp8_keep_their_values(blocks in 1_usize..40, rows in 1_usize..5, seed in any::<u64>()) {
        let (kind, cols) = (NumberFormat::MXFP8, 128 * blocks);
        let bytes = drawn(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
        let matrix = matrix_of(kind, rows, cols, &bytes);
        let mut want = vec![0.0; rows * cols];
        for (r, row) in want.chunks_mut(cols).enumerate() {
            matrix.row(r, row);
        }
        let wide: Vec<f64> = want.iter().copied().map(f64::from).collect();
        for gpu in own_in_fp8() {
            let kernels = gpu.fp8().unwrap().expect("products in FP8");
            let on_gpu = gpu.matrix(&matrix).unwrap();
            let got = Fp8Rows::of_matrices(gpu, kernels, &[&on_gpu], 1).unwrap();
            let got = stored(gpu, &got, kernels.scaled, cols);
            if kernels.scaled == Scaled::ByColumns {
                prop_assert_eq!(&got, &held(kind, &bytes));
                continue;
            }
            check_rows(&got, &wide, cols, cols)?;
            for (&(power, code), &want) in got.iter().zip(&wide) {
                if want.abs() >= power * NORMAL {
                    prop_assert_eq!((code * power).to_bits(), want.to_bits());
                }
            }
        }
    }
}

/// Long passes through a matrix of each type that Ada's and Blackwell's own kernels multiply in FP8 give the products of
/// the rows and tokens rounded so, for tiles of rows and tokens cut short.
#[test]
fn many_tokens_multiply_the_matrix_rounded_to_fp8() {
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
        for gpu in own_in_fp8() {
            let mut out = gpu.zeros(tokens * rows).unwrap();
            let weights = gpu.matrix(&matrix).unwrap();
            (weights.apply(gpu, &gpu.upload(&x).unwrap(), &mut out)).unwrap();
            let scaled = gpu.fp8().unwrap().expect("products in FP8").scaled;
            check_products(scaled, &matrix, &x, &gpu.download(&out).unwrap());
        }
    }
}

/// Matrices of several types and heights in one launch each give their own products, as the rows of one matrix do in
/// launches of some of the tokens each.
#[test]
fn matrices_beside_each_other_multiply_in_fp8() {
    for gpu in own_in_fp8() {
        beside_each_other(gpu);
    }
}

fn beside_each_other(gpu: &Gpu) {
    let mut rng = StdRng::seed_from_u64(20);
    let (tokens, cols) = (1_024, 384);
    let scaled = gpu.fp8().unwrap().expect("products in FP8").scaled;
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
        check_products(scaled, matrix, &x, got);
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

/// Experts multiply pieces of 16 and 32 of their tokens to the bits of whole spans, which end within a piece, a narrow
/// tile and a wide one.
#[test]
fn experts_give_the_bits_of_whole_spans_in_pieces() {
    let (rows, cols) = (130, 256);
    let mut rng = StdRng::seed_from_u64(23);
    let kinds = [WeightType::MXFP8, WeightType::MXFP4];
    for (gpu, kind) in own_in_fp8().flat_map(|gpu| kinds.map(|kind| (gpu, kind))) {
        let bytes = drawn(kind.format(), rows, cols, &mut rng);
        let on = matrix_of(kind.format(), rows, cols, &bytes);
        let on = gpu.matrix(&on).unwrap();
        for tokens in [17_usize, 33, 97, 200] {
            if !gpu.groups_in_fp8(kind, cols, tokens) {
                continue;
            }
            let x = some_tokens(tokens, cols, &mut rng);
            let halves: Vec<f16> = x.into_iter().map(f16::from_f32).collect();
            let halves = gpu.upload(&halves).unwrap();
            let x = gpu.rows_in_fp8(&halves.slice(..), cols, tokens).unwrap();
            let choice = Choice::PromptExpertsInFp8 {
                kind: Kind::Rows(kind),
                rows: on.rows.unsigned_abs(),
                columns: on.cols.unsigned_abs(),
            };
            let ways = [Way::Tiles, Way::PiecesOf16Tokens, Way::PiecesOf32Tokens];
            let [whole, of_16, of_32] = ways.map(|way| {
                let ranked = Ranked {
                    tokens: TokenCount(1 << tokens.ilog2()),
                    ways: vec![way],
                    begun: Way::Tiles,
                };
                gpu.know_choices([(choice, vec![ranked])]);
                let mut out = gpu.zeros(tokens * rows).unwrap();
                gpu.grouped_fp8_products(&[&on], &[(0, tokens)], &x, None, &mut out)
                    .unwrap();
                let out = gpu.download(&out).unwrap();
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            });
            assert!(whole == of_16, "{kind:?}, {tokens} tokens in 16s");
            assert!(whole == of_32, "{kind:?}, {tokens} tokens in 32s");
        }
    }
}

/// Experts in MXFP8 and MXFP4 multiplied together give the products of their weights as they are with the tokens in FP8
/// that each one's list names: for one token, part of a tile, some tiles and none, of matrices whose rows start at any 4
/// bytes and do not fill the last tile.
#[test]
fn experts_multiply_their_tokens_in_fp8() {
    let (rows, cols, tokens) = (131, 384, 40);
    let (one, two) = (NumberFormat::MXFP8, NumberFormat::MXFP4);
    let kinds = [one, two, two, one, two, one];
    let spans = [(0, 1), (1, 17), (18, 130), (148, 300), (448, 97), (545, 0)];
    let mut rng = StdRng::seed_from_u64(22);
    let bytes = kinds.map(|kind| drawn(kind, rows, cols, &mut rng));
    let x = some_tokens(tokens, cols, &mut rng);
    let listed: Vec<u32> = (0..545).map(|at| at * 37 % 40).collect();
    let halves: Vec<f16> = x.iter().copied().map(f16::from_f32).collect();
    let wide: Vec<f64> = halves.iter().map(|v| v.to_f64()).collect();
    let values: Vec<_> = wide.chunks(cols).map(|token| in_fp8(token, 32)).collect();
    let weights: Vec<Vec<_>> = (kinds.iter().zip(&bytes))
        .map(|(&kind, bytes)| {
            (0..rows)
                .map(|r| held(kind, row_of(bytes, rows, r)))
                .collect()
        })
        .collect();
    for gpu in own_in_fp8().filter(|gpu| gpu.groups_in_fp8(WeightType::MXFP8, cols, tokens)) {
        let matrices: Vec<_> = (kinds.iter().zip(&bytes))
            .map(|(&kind, bytes)| gpu.matrix(&matrix_of(kind, rows, cols, bytes)).unwrap())
            .collect();
        let on: Vec<_> = matrices.iter().collect();
        let halves = gpu.upload(&halves).unwrap();
        let on_gpu = gpu.rows_in_fp8(&halves.slice(..), cols, tokens).unwrap();
        let mut out = gpu.zeros(listed.len() * rows).unwrap();
        (gpu.grouped_fp8_products(&on, &spans, &on_gpu, Some(&listed), &mut out)).unwrap();
        let got = gpu.download(&out).unwrap();
        for ((kind, weights), (first, count)) in kinds.iter().zip(&weights).zip(spans) {
            for at in first..first + count {
                let token = listed[at] as usize;
                for (r, weights) in weights.iter().enumerate() {
                    let of = format!("{kind:?}, token {at}, row {r}");
                    check_product(weights, &values[token], got[at * rows + r], &of);
                }
            }
        }
    }
}
