use super::super::stq::SIDE;
use super::{Bits, Ring, tile, weight};
use crate::model_files::NumberFormat;
use crate::quant::dequantize;
use half::f16;

/// A tile with each count of bits in order, and the f16 of its weights, row by row, from Basalt's converter by
/// `testdata/generate_exl3.py`.
const TILES: &[u8] = include_bytes!("../testdata/EXL3.tiles");
const HALVES: &[u8] = include_bytes!("../testdata/EXL3.halves");

#[test]
fn two_weights_take_eleven_counts_of_bits() {
    let known: Vec<u8> = (0..=u8::MAX)
        .filter(|&bits| Bits::new(bits).is_some())
        .collect();
    assert_eq!(known, [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
}

#[test]
fn tiles_decode_bit_for_bit_as_basalts_converter_decodes_them() {
    let mut tiles = TILES;
    let halves = HALVES.as_chunks::<2>().0.chunks(SIDE * SIDE);
    assert_eq!(halves.len(), Bits::ALL.len());
    for (bits, halves) in Bits::ALL.into_iter().zip(halves) {
        let codes = tiles.split_off(..bits.tile_bytes()).unwrap();
        let got = tile(bits, codes, weight);
        for (at, (got, want)) in got.as_flattened().iter().zip(halves).enumerate() {
            let want = f16::from_le_bytes(*want).to_f32();
            assert_eq!(got.to_bits(), want.to_bits(), "{bits:?} at {at}");
        }
    }
    assert_eq!(tiles, [0_u8; 0]);
}

/// A row of 48 values with steps of each count of bits in order, and its values, from Basalt's converter by
/// `testdata/generate_exl3.py`.
const ROWS: &[u8] = include_bytes!("../testdata/EXL3R.rows");
const VALUES: &[u8] = include_bytes!("../testdata/EXL3R.values");

#[test]
fn rows_of_tables_decode_bit_for_bit_as_basalts_converter_decodes_them() {
    let mut rows = ROWS;
    let values = VALUES.as_chunks::<4>().0.chunks(48);
    assert_eq!(values.len(), 8);
    for (bits, values) in (1..).zip(values) {
        let ring = Ring::new(bits, 48).unwrap();
        let row = rows.split_off(..ring.row_bytes()).unwrap();
        // Twice, as the lengths tell how many rows there are.
        let mut got = [0.0; 2 * 48];
        dequantize(NumberFormat::EXL3R(ring), &row.repeat(2), &mut got).unwrap();
        let want = values.iter().map(|value| f32::from_le_bytes(*value));
        for (at, (got, want)) in got.iter().zip(want.clone().chain(want)).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "{bits} bits, value {at}");
        }
    }
    assert_eq!(rows, [0_u8; 0]);
}

#[test]
fn rows_of_tables_are_of_whole_words_and_one_to_eight_bits() {
    for (bits, width) in [(0, 160), (9, 160), (8, 0), (8, 24), (8, 1 << 16)] {
        assert_eq!(
            Ring::new(bits, width),
            None,
            "{width} values of {bits} bits"
        );
    }
    let bytes = |bits| Ring::new(bits, 160).unwrap().row_bytes();
    assert_eq!([1, 3, 8].map(bytes), [22, 62, 162]);
}
