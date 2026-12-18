use super::{QuantError, WeightType, decoder_of, dequantize};
use crate::gguf::GgmlType;
use proptest::collection::vec;
use proptest::prelude::*;

/// Blocks, and the values gguf-py decodes them to, written by `testdata/generate.py`.
const VECTORS: [(GgmlType, &[u8], &[u8]); 24] = [
    (
        GgmlType::F16,
        include_bytes!("testdata/F16.blocks"),
        include_bytes!("testdata/F16.values"),
    ),
    (
        GgmlType::BF16,
        include_bytes!("testdata/BF16.blocks"),
        include_bytes!("testdata/BF16.values"),
    ),
    (
        GgmlType::Q8_0,
        include_bytes!("testdata/Q8_0.blocks"),
        include_bytes!("testdata/Q8_0.values"),
    ),
    (
        GgmlType::Q5_K,
        include_bytes!("testdata/Q5_K.blocks"),
        include_bytes!("testdata/Q5_K.values"),
    ),
    (
        GgmlType::Q6_K,
        include_bytes!("testdata/Q6_K.blocks"),
        include_bytes!("testdata/Q6_K.values"),
    ),
    (
        GgmlType::IQ2_XXS,
        include_bytes!("testdata/IQ2_XXS.blocks"),
        include_bytes!("testdata/IQ2_XXS.values"),
    ),
    (
        GgmlType::IQ2_XS,
        include_bytes!("testdata/IQ2_XS.blocks"),
        include_bytes!("testdata/IQ2_XS.values"),
    ),
    (
        GgmlType::IQ1_M,
        include_bytes!("testdata/IQ1_M.blocks"),
        include_bytes!("testdata/IQ1_M.values"),
    ),
    (
        GgmlType::MXFP4,
        include_bytes!("testdata/MXFP4.blocks"),
        include_bytes!("testdata/MXFP4.values"),
    ),
    (
        GgmlType::IQ3_XXS,
        include_bytes!("testdata/IQ3_XXS.blocks"),
        include_bytes!("testdata/IQ3_XXS.values"),
    ),
    (
        GgmlType::IQ1_S,
        include_bytes!("testdata/IQ1_S.blocks"),
        include_bytes!("testdata/IQ1_S.values"),
    ),
    (
        GgmlType::IQ3_S,
        include_bytes!("testdata/IQ3_S.blocks"),
        include_bytes!("testdata/IQ3_S.values"),
    ),
    (
        GgmlType::IQ2_S,
        include_bytes!("testdata/IQ2_S.blocks"),
        include_bytes!("testdata/IQ2_S.values"),
    ),
    (
        GgmlType::Q2_K,
        include_bytes!("testdata/Q2_K.blocks"),
        include_bytes!("testdata/Q2_K.values"),
    ),
    (
        GgmlType::Q3_K,
        include_bytes!("testdata/Q3_K.blocks"),
        include_bytes!("testdata/Q3_K.values"),
    ),
    (
        GgmlType::Q4_K,
        include_bytes!("testdata/Q4_K.blocks"),
        include_bytes!("testdata/Q4_K.values"),
    ),
    (
        GgmlType::IQ4_NL,
        include_bytes!("testdata/IQ4_NL.blocks"),
        include_bytes!("testdata/IQ4_NL.values"),
    ),
    (
        GgmlType::IQ4_XS,
        include_bytes!("testdata/IQ4_XS.blocks"),
        include_bytes!("testdata/IQ4_XS.values"),
    ),
    (
        GgmlType::Q4_0,
        include_bytes!("testdata/Q4_0.blocks"),
        include_bytes!("testdata/Q4_0.values"),
    ),
    (
        GgmlType::Q4_1,
        include_bytes!("testdata/Q4_1.blocks"),
        include_bytes!("testdata/Q4_1.values"),
    ),
    (
        GgmlType::Q5_0,
        include_bytes!("testdata/Q5_0.blocks"),
        include_bytes!("testdata/Q5_0.values"),
    ),
    (
        GgmlType::Q5_1,
        include_bytes!("testdata/Q5_1.blocks"),
        include_bytes!("testdata/Q5_1.values"),
    ),
    (
        GgmlType::Q2_0,
        include_bytes!("testdata/Q2_0.blocks"),
        include_bytes!("testdata/Q2_0.values"),
    ),
    (
        GgmlType::F8_E4M3,
        include_bytes!("testdata/F8_E4M3.blocks"),
        include_bytes!("testdata/F8_E4M3.values"),
    ),
];

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn decode(kind: GgmlType, bytes: &[u8]) -> Vec<f32> {
    let layout = kind.layout().unwrap();
    let mut out = vec![0.0; bytes.len() / layout.bytes * layout.block];
    dequantize(kind, bytes, &mut out).unwrap();
    out
}

#[test]
fn decoders_decode_as_dequantize_does() {
    for (kind, blocks, _) in VECTORS {
        let mut out = decode(kind, blocks);
        let expected = out.clone();
        out.fill(f32::NAN);
        decoder_of(kind).unwrap()(blocks, &mut out);
        assert_eq!(out, expected, "{kind}");
    }
}

#[test]
fn e4m3_values_of_all_ones_are_no_numbers() {
    let decoded = decode(GgmlType::F8_E4M3, &[0x7F, 0xFF]);
    assert!(decoded.iter().all(|value| value.is_nan()));
}

#[test]
fn types_that_no_place_multiplies_are_none_of_weights() {
    for kind in [GgmlType::Q8_1, GgmlType::I32, GgmlType::F8_E4M3] {
        assert_eq!(WeightType::of(kind), None);
    }
}

#[test]
fn blocks_decode_bit_for_bit_as_gguf_py_decodes_them() {
    for (kind, blocks, values) in VECTORS {
        let expected = floats(values);
        let decoded = decode(kind, blocks);
        assert_eq!(decoded.len(), expected.len(), "{kind}");
        for (i, (got, want)) in decoded.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{kind} value {i}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn f32_is_copied() {
    let values = [1.5_f32, -0.0, f32::INFINITY, 3.25e-20];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(decode(GgmlType::F32, &bytes), values);
}

#[test]
fn lengths_must_match_whole_blocks() {
    let mut out = vec![0.0; 32];
    assert!(matches!(
        dequantize(GgmlType::Q8_0, &[0; 33], &mut out),
        Err(QuantError::Length { .. })
    ));
    assert!(matches!(
        dequantize(GgmlType::Q8_0, &[0; 34], &mut out[..31]),
        Err(QuantError::Length { .. })
    ));
    assert!(matches!(
        dequantize(GgmlType::I32, &[0; 4], &mut out[..1]),
        Err(QuantError::Unsupported(GgmlType::I32))
    ));
}

/// Byte offsets of the f16 super-block scales each type multiplies all its values by.
fn scale_offsets(kind: GgmlType) -> &'static [usize] {
    match kind {
        GgmlType::Q2_K => &[80, 82],
        GgmlType::Q3_K => &[108],
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
        GgmlType::Q6_K => &[208],
        _ => &[0],
    }
}

/// A block of `kind` whose scales are small powers of two, so doubling them is exact.
fn scaled_block(kind: GgmlType) -> impl Strategy<Value = Vec<u8>> {
    let size = kind.layout().unwrap().bytes;
    (vec(any::<u8>(), size), vec(-8_i32..8, 2)).prop_map(move |(mut block, exponents)| {
        for (&at, exponent) in scale_offsets(kind).iter().zip(exponents) {
            let scale = half::f16::from_f32(2.0_f32.powi(exponent));
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
        block
    })
}

fn doubled(kind: GgmlType, mut block: Vec<u8>) -> Vec<u8> {
    for &at in scale_offsets(kind) {
        let scale = half::f16::from_le_bytes([block[at], block[at + 1]]);
        let twice = half::f16::from_f32(scale.to_f32() * 2.0);
        block[at..at + 2].copy_from_slice(&twice.to_le_bytes());
    }
    block
}

fn scaled_kind() -> impl Strategy<Value = (GgmlType, Vec<u8>)> {
    prop_oneof![
        Just(GgmlType::Q8_0),
        Just(GgmlType::Q2_K),
        Just(GgmlType::Q3_K),
        Just(GgmlType::Q4_K),
        Just(GgmlType::Q5_K),
        Just(GgmlType::Q6_K),
        Just(GgmlType::IQ2_XXS),
        Just(GgmlType::IQ2_XS),
        Just(GgmlType::IQ3_XXS),
        Just(GgmlType::IQ1_S),
        Just(GgmlType::IQ3_S),
        Just(GgmlType::IQ2_S),
        Just(GgmlType::IQ4_NL),
        Just(GgmlType::IQ4_XS),
        Just(GgmlType::Q4_0),
        Just(GgmlType::Q4_1),
        Just(GgmlType::Q5_0),
        Just(GgmlType::Q5_1),
        Just(GgmlType::Q2_0),
    ]
    .prop_flat_map(|kind| (Just(kind), scaled_block(kind)))
}

proptest! {
    /// Every value of a block is its quantized level times the super-block scale.
    #[test]
    fn values_scale_with_the_super_block_scale((kind, block) in scaled_kind()) {
        let once = decode(kind, &block);
        let twice = decode(kind, &doubled(kind, block));
        for (a, b) in once.iter().zip(&twice) {
            prop_assert_eq!((a * 2.0).to_bits(), b.to_bits(), "{}", kind);
        }
    }

    /// Blocks decode on their own: a run of blocks decodes as each block does alone.
    #[test]
    fn blocks_decode_independently(blocks in vec(vec(any::<u8>(), 56), 1..4)) {
        let joined: Vec<u8> = blocks.concat();
        let together = decode(GgmlType::IQ1_M, &joined);
        let alone: Vec<f32> = blocks.iter().flat_map(|b| decode(GgmlType::IQ1_M, b)).collect();
        prop_assert_eq!(together.len(), alone.len());
        for (a, b) in together.iter().zip(&alone) {
            prop_assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// An `MXFP4` block's exponent is a power of two: one more doubles every value, from the
    /// subnormal scales of exponents 0 and 1 on.
    #[test]
    fn mxfp4_values_double_with_the_exponent(mut block in vec(any::<u8>(), 17), e in 0_u8..252) {
        block[0] = e;
        let once = decode(GgmlType::MXFP4, &block);
        block[0] = e + 1;
        let twice = decode(GgmlType::MXFP4, &block);
        for (a, b) in once.iter().zip(&twice) {
            prop_assert_eq!((a * 2.0).to_bits(), b.to_bits());
        }
    }
}
