use super::super::stq::SIDE;
use super::{Bits, tile, weight};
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
