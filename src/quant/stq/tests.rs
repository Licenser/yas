use super::product::{self, Kernel, Rounding, portable, rounded, rounding_in};
use super::{Code, Rate, SIDE, Stq, StqError, Tokens, UNITS, tile, weight};
use crate::instructions::Runnable;
use crate::model_files::NumberFormat;
use crate::quant::{TURNED, dequantize};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;

/// A tile at each rate in order, and the f16 of its weights, a row of outputs to each input, from sushi's
/// `exl3_pair1_tiles.safetensors`.
const TILES: &[u8] = include_bytes!("../testdata/STQ.tiles");
const HALVES: &[u8] = include_bytes!("../testdata/STQ.halves");

/// A table's row of random bytes at each rate in order, and the values that Aether's `engram_row_f32` decodes it to.
const ROWS: &[u8] = include_bytes!("../testdata/PAIR1.rows");
const ROW_VALUES: &[u8] = include_bytes!("../testdata/PAIR1.values");

/// Every kernel for tiles in `code` that this CPU runs, the portable one first.
fn kernels(code: Code) -> Vec<Kernel> {
    let sets = Runnable::all().iter().copied();
    let kernels = sets.flat_map(|on| product::kernels(on, code));
    kernels.map(|(_, kernel)| *kernel).collect()
}

fn rates() -> impl Iterator<Item = Rate> {
    (0..=u8::MAX).filter_map(Rate::new)
}

fn code() -> impl Strategy<Value = Code> {
    select(Code::all().collect::<Vec<_>>())
}

fn half(bytes: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]).to_f32()
}

#[test]
fn a_rate_is_an_even_count_of_words_from_24_to_64() {
    let expected = (24..=64).step_by(2).map(|words| 2 * words);
    assert!(rates().map(Rate::tile_bytes).eq(expected));
}

#[test]
fn tiles_decode_bit_for_bit_as_their_makers_decode_them() {
    let mut tiles = TILES;
    for (rate, halves) in rates().zip(HALVES.chunks(2 * SIDE * SIDE)) {
        let codes = tiles.split_off(..rate.tile_bytes()).unwrap();
        for (row, weights) in tile(rate, codes, weight).iter().enumerate() {
            for (col, got) in weights.iter().enumerate() {
                let want = half(halves, SIDE * col + row);
                assert_eq!(got.to_bits(), want.to_bits(), "{rate:?} at {row}, {col}");
            }
        }
    }
    assert_eq!(tiles, [0_u8; 0]);
}

/// The values of `rows` rows of a table at `rate` in `bytes`.
fn table_rows(rate: Rate, bytes: &[u8], rows: usize) -> Vec<f32> {
    let mut values = vec![f32::NAN; rows * 256];
    dequantize(NumberFormat::PAIR1(rate), bytes, &mut values).unwrap();
    values
}

#[test]
fn rows_of_a_table_decode_bit_for_bit_as_aether_decodes_them() {
    let mut rows = ROWS;
    for (rate, values) in rates().zip(ROW_VALUES.chunks(4 * 256)) {
        let row = rows.split_off(..rate.tile_bytes() + 2).unwrap();
        let got = table_rows(rate, row, 1);
        for (at, (got, want)) in got.iter().zip(values.as_chunks().0).enumerate() {
            let want = f32::from_le_bytes(*want);
            assert_eq!(got.to_bits(), want.to_bits(), "{rate:?} at {at}");
        }
    }
    assert_eq!(rows, [0_u8; 0]);
}

/// The bytes of a matrix, and the place of a weight in it.
#[derive(Clone, Debug)]
struct Case {
    code: Code,
    rows: usize,
    cols: usize,
    tiles: Vec<u8>,
    row_scales: Vec<u8>,
    col_scales: Vec<u8>,
    at: (usize, usize),
}

fn scales(count: usize) -> impl Strategy<Value = Vec<u8>> {
    let scale = (-2.0_f32..2.0).prop_map(|scale| f16::from_f32(scale).to_le_bytes());
    vec(scale, count).prop_map(|scales| scales.concat())
}

fn case() -> impl Strategy<Value = Case> {
    let sides = (1_usize..3).prop_map(|runs| runs * TURNED);
    (code(), sides.clone(), sides).prop_flat_map(|(code, rows, cols)| {
        let bytes = rows * cols / (SIDE * SIDE) * code.tile_bytes();
        let parts = (vec(any::<u8>(), bytes), scales(rows), scales(cols));
        (parts, (0..rows, 0..cols)).prop_map(move |((tiles, row_scales, col_scales), at)| Case {
            code,
            rows,
            cols,
            tiles,
            row_scales,
            col_scales,
            at,
        })
    })
}

/// The tiles of two rows across a run.
fn tiles() -> impl Strategy<Value = (Code, Vec<u8>)> {
    code().prop_flat_map(|code| {
        let bytes = 2 * TURNED / SIDE * code.tile_bytes();
        (Just(code), vec(any::<u8>(), bytes))
    })
}

/// Which tile of a matrix of `cols` columns holds the weight at `row` and `col`: those of two rows of tiles lie side by
/// side in STQ, column by column, and those of a row one after another in EXL3.
fn tile_of(code: Code, [row, col]: [usize; 2], cols: usize) -> usize {
    let (row, col, across) = (row / SIDE, col / SIDE, cols / SIDE);
    match code {
        Code::Stq(_) => 2 * (row / 2 * across + col) + row % 2,
        Code::Exl3(_) => row * across + col,
    }
}

impl Case {
    fn matrix(&self) -> Result<Stq<'_>, StqError> {
        let scales = [&self.row_scales[..], &self.col_scales];
        Stq::new(self.code, [self.rows, self.cols], &self.tiles, scales)
    }

    /// The runs of rows and columns that hold the weight at `at`, before they are rotated and scaled.
    fn stored(&self) -> Vec<[f32; TURNED]> {
        let (row, col) = self.at;
        let (top, left) = (row / TURNED * TURNED, col / TURNED * TURNED);
        let bytes = self.code.tile_bytes();
        let mut run = vec![[0.0; TURNED]; TURNED];
        for i in (0..TURNED).step_by(SIDE) {
            for j in (0..TURNED).step_by(SIDE) {
                let number = tile_of(self.code, [top + i, left + j], self.cols);
                let weights = self.code.weights(&self.tiles[number * bytes..][..bytes]);
                for (to, weights) in run[i..].iter_mut().zip(weights) {
                    to[j..j + SIDE].copy_from_slice(&weights);
                }
            }
        }
        run
    }
}

/// The entry of the normalised Walsh-Hadamard matrix at `i` and `j`.
fn turn(i: usize, j: usize) -> f64 {
    let size = 128.0_f64.sqrt().recip();
    if (i & j).count_ones().is_multiple_of(2) {
        size
    } else {
        -size
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A weight is the sum over its run of rows and its run of columns that the rotations say, times the scales
    /// of its row and its column.
    #[test]
    fn a_matrix_is_rotated_and_scaled_on_both_sides(case in case()) {
        let mut decoded = vec![f32::NAN; case.rows * case.cols];
        case.matrix().unwrap().decode(&mut decoded);
        let (row, col) = case.at;
        let mut sum = 0.0;
        for (i, weights) in case.stored().iter().enumerate() {
            for (j, weight) in weights.iter().enumerate() {
                sum += turn(row % TURNED, i) * f64::from(*weight) * turn(col % TURNED, j);
            }
        }
        let scale = half(&case.row_scales, row) * half(&case.col_scales, col);
        let want = sum * f64::from(scale);
        let got = f64::from(decoded[row * case.cols + col]);
        prop_assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }

    /// A weight is its units rounded to the f16 that it is stored as.
    #[test]
    fn units_round_to_the_weights((code, tiles) in tiles()) {
        for bytes in tiles.chunks_exact(code.tile_bytes()) {
            let (units, weights) = (code.units(bytes), code.weights(bytes));
            for (&units, weight) in units.as_flattened().iter().zip(weights.as_flattened()) {
                // STQ stores a weight over `UNITS`.
                let stored = if let Code::Stq(_) = code { UNITS } else { 1.0 };
                let value = (code.unit() * f32::from(i16::try_from(units).unwrap()) + code.least()) / stored;
                let value = f16::from_f32(value).to_f32() * stored;
                // Either zero is the same weight.
                prop_assert_eq!((value + 0.0).to_bits(), (weight + 0.0).to_bits());
            }
        }
    }

    /// A token of a single one gives its input's weights before they are rounded to f16.
    #[test]
    fn kernels_multiply_the_weights((code, tiles) in tiles()) {
        let one_at = |col: usize| (0..TURNED).map(move |i| f32::from(u8::from(i == col)));
        let ones: Vec<f32> = (0..TURNED).flat_map(one_at).collect();
        let tokens = Tokens::new(code, &ones, TURNED);
        let bytes = code.tile_bytes();
        for kernel in kernels(code) {
            let mut out = vec![f32::NAN; 2 * SIDE * TURNED];
            kernel(code, &tiles, &tokens, &mut out);
            tokens.add_least(&mut out);
            for (at, got) in out.iter().enumerate() {
                let (row, col) = (at / TURNED, at % TURNED);
                let number = tile_of(code, [row, col], TURNED);
                let units = code.units(&tiles[number * bytes..][..bytes])[row % SIDE][col % SIDE];
                let want = code.unit() * f32::from(i16::try_from(units).unwrap()) + code.least();
                prop_assert!((got - want).abs() < 1e-5, "{got} for {want} at {row}, {col}");
            }
        }
    }

    /// Products are those of the decoded weights, but for the rounding of tokens to integers and of weights to
    /// f16, and every kernel gives the same ones.
    #[test]
    fn products_are_those_of_the_decoded_weights(
        case in case(),
        count in 1_usize..12,
        values in vec(-1.0_f32..1.0, 12 * 2 * TURNED),
        first in 0_usize..2,
    ) {
        let matrix = case.matrix().unwrap();
        let first = first * TURNED % case.rows;
        let mut weights = vec![0.0; case.rows * case.cols];
        matrix.decode(&mut weights);
        let x = &values[..count * case.cols];
        let tokens = matrix.prepare(x);
        let products = |kernel| {
            let mut out = vec![f32::NAN; (case.rows - first) * count];
            matrix.products_by(kernel, first, &tokens, &mut out);
            out
        };
        let got = products(portable);
        for kernel in kernels(case.code) {
            prop_assert_eq!(&got, &products(kernel));
        }
        let (mut off, mut all) = (0.0, 0.0);
        for (weights, products) in weights.chunks_exact(case.cols).skip(first).zip(got.chunks_exact(count)) {
            for (token, got) in x.chunks_exact(case.cols).zip(products) {
                let want: f32 = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                off += (got - want).powi(2);
                all += want.powi(2);
            }
        }
        prop_assert!(off.sqrt() < 1e-3 * all.sqrt(), "off by {off} of {all}");
    }

    /// Rows of a table decode together as each does alone.
    #[test]
    fn rows_of_a_table_decode_by_themselves(
        (rate, rows) in (select(rates().collect::<Vec<_>>()), 1_usize..4).prop_flat_map(|(rate, rows)| {
            let row = vec(any::<u8>(), rate.tile_bytes()).prop_map(|tile| [&tile[..], &[0, 0x3C]].concat());
            (Just(rate), vec(row, rows))
        })
    ) {
        let alone: Vec<f32> = rows.iter().flat_map(|row| table_rows(rate, row, 1)).collect();
        prop_assert_eq!(table_rows(rate, &rows.concat(), rows.len()), alone);
    }

    /// Every rounding gives a run the same values and the same scale, one of zeros too.
    #[test]
    fn runs_are_rounded_alike(
        code in code(),
        run in vec(-1.0_f32..1.0, TURNED),
        size in select(vec![0.0, 1e-30, 1.0, 1e30]),
    ) {
        let run: Vec<f32> = run.iter().map(|x| x * size).collect();
        let by = |round: Rounding| {
            let mut values = [i16::MIN; TURNED];
            let scale = round(code, run.as_array().unwrap(), &mut values);
            (values, scale.to_bits())
        };
        for on in Runnable::all() {
            if let Some(round) = rounding_in(*on) {
                prop_assert_eq!(by(round), by(rounded), "{}", on.set());
            }
        }
    }

    /// Bytes that are not those of the matrix are refused.
    #[test]
    fn other_sizes_are_refused(case in case(), part in 0..3) {
        let mut case = case;
        let part = match part {
            0 => &mut case.tiles,
            1 => &mut case.row_scales,
            _ => &mut case.col_scales,
        };
        part.pop();
        let refused = matches!(case.matrix(), Err(StqError::Length { .. }));
        prop_assert!(refused);
    }
}

#[test]
fn sides_are_whole_runs() {
    let rate = Rate::new(24).unwrap();
    for sides in [[0, 128], [128, 0], [64, 128], [128, 192]] {
        let refused = Stq::new(rate, sides, &[], [&[], &[]]);
        assert!(matches!(refused, Err(StqError::Sides { .. })), "{sides:?}");
    }
}
