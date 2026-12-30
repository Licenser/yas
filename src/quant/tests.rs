use super::exl3::Ring;
use super::stq::Rate;
use super::{QuantError, TURNED, WeightType, decoder_of, dequantize, rotate, weave};
use crate::model_files::NumberFormat;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;

/// Blocks, and the values gguf-py decodes them to, written by `testdata/generate.py`.
const VECTORS: [(NumberFormat, &[u8], &[u8]); 24] = [
    (
        NumberFormat::F16,
        include_bytes!("testdata/F16.blocks"),
        include_bytes!("testdata/F16.values"),
    ),
    (
        NumberFormat::BF16,
        include_bytes!("testdata/BF16.blocks"),
        include_bytes!("testdata/BF16.values"),
    ),
    (
        NumberFormat::Q8_0,
        include_bytes!("testdata/Q8_0.blocks"),
        include_bytes!("testdata/Q8_0.values"),
    ),
    (
        NumberFormat::Q5_K,
        include_bytes!("testdata/Q5_K.blocks"),
        include_bytes!("testdata/Q5_K.values"),
    ),
    (
        NumberFormat::Q6_K,
        include_bytes!("testdata/Q6_K.blocks"),
        include_bytes!("testdata/Q6_K.values"),
    ),
    (
        NumberFormat::IQ2_XXS,
        include_bytes!("testdata/IQ2_XXS.blocks"),
        include_bytes!("testdata/IQ2_XXS.values"),
    ),
    (
        NumberFormat::IQ2_XS,
        include_bytes!("testdata/IQ2_XS.blocks"),
        include_bytes!("testdata/IQ2_XS.values"),
    ),
    (
        NumberFormat::IQ1_M,
        include_bytes!("testdata/IQ1_M.blocks"),
        include_bytes!("testdata/IQ1_M.values"),
    ),
    (
        NumberFormat::MXFP4,
        include_bytes!("testdata/MXFP4.blocks"),
        include_bytes!("testdata/MXFP4.values"),
    ),
    (
        NumberFormat::IQ3_XXS,
        include_bytes!("testdata/IQ3_XXS.blocks"),
        include_bytes!("testdata/IQ3_XXS.values"),
    ),
    (
        NumberFormat::IQ1_S,
        include_bytes!("testdata/IQ1_S.blocks"),
        include_bytes!("testdata/IQ1_S.values"),
    ),
    (
        NumberFormat::IQ3_S,
        include_bytes!("testdata/IQ3_S.blocks"),
        include_bytes!("testdata/IQ3_S.values"),
    ),
    (
        NumberFormat::IQ2_S,
        include_bytes!("testdata/IQ2_S.blocks"),
        include_bytes!("testdata/IQ2_S.values"),
    ),
    (
        NumberFormat::Q2_K,
        include_bytes!("testdata/Q2_K.blocks"),
        include_bytes!("testdata/Q2_K.values"),
    ),
    (
        NumberFormat::Q3_K,
        include_bytes!("testdata/Q3_K.blocks"),
        include_bytes!("testdata/Q3_K.values"),
    ),
    (
        NumberFormat::Q4_K,
        include_bytes!("testdata/Q4_K.blocks"),
        include_bytes!("testdata/Q4_K.values"),
    ),
    (
        NumberFormat::IQ4_NL,
        include_bytes!("testdata/IQ4_NL.blocks"),
        include_bytes!("testdata/IQ4_NL.values"),
    ),
    (
        NumberFormat::IQ4_XS,
        include_bytes!("testdata/IQ4_XS.blocks"),
        include_bytes!("testdata/IQ4_XS.values"),
    ),
    (
        NumberFormat::Q4_0,
        include_bytes!("testdata/Q4_0.blocks"),
        include_bytes!("testdata/Q4_0.values"),
    ),
    (
        NumberFormat::Q4_1,
        include_bytes!("testdata/Q4_1.blocks"),
        include_bytes!("testdata/Q4_1.values"),
    ),
    (
        NumberFormat::Q5_0,
        include_bytes!("testdata/Q5_0.blocks"),
        include_bytes!("testdata/Q5_0.values"),
    ),
    (
        NumberFormat::Q5_1,
        include_bytes!("testdata/Q5_1.blocks"),
        include_bytes!("testdata/Q5_1.values"),
    ),
    (
        NumberFormat::Q2_0,
        include_bytes!("testdata/Q2_0.blocks"),
        include_bytes!("testdata/Q2_0.values"),
    ),
    (
        NumberFormat::F8_E4M3,
        include_bytes!("testdata/F8_E4M3.blocks"),
        include_bytes!("testdata/F8_E4M3.values"),
    ),
];

/// Blocks of rotated values and the f16 each stands for before it is rotated back, from the self-check that a
/// Strata file holds of its own formats.
const ROTATED: [(NumberFormat, &[u8], &[u8]); 4] = [
    (
        NumberFormat::S8_K,
        include_bytes!("testdata/S8_K.blocks"),
        include_bytes!("testdata/S8_K.halves"),
    ),
    (
        NumberFormat::S6_K,
        include_bytes!("testdata/S6_K.blocks"),
        include_bytes!("testdata/S6_K.halves"),
    ),
    (
        NumberFormat::S3_K,
        include_bytes!("testdata/S3_K.blocks"),
        include_bytes!("testdata/S3_K.halves"),
    ),
    (
        NumberFormat::S2_E8P,
        include_bytes!("testdata/S2_E8P.blocks"),
        include_bytes!("testdata/S2_E8P.halves"),
    ),
];

#[test]
fn rotated_blocks_decode_as_strata_decodes_them() {
    for (kind, blocks, halves) in ROTATED {
        let mut decoded = decode(kind, blocks);
        rotate(&mut decoded);
        let (halves, _) = halves.as_chunks::<2>();
        assert_eq!(decoded.len(), halves.len(), "{kind}");
        for (i, (got, want)) in decoded.iter().zip(halves).enumerate() {
            let want = half::f16::from_le_bytes(*want).to_f32();
            let off = (got - want).abs();
            assert!(off <= 1e-4, "{kind} value {i}: got {got}, want {want}");
        }
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn decode(kind: NumberFormat, bytes: &[u8]) -> Vec<f32> {
    let layout = kind.layout();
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
    let decoded = decode(NumberFormat::F8_E4M3, &[0x7F, 0xFF]);
    assert!(decoded.iter().all(|value| value.is_nan()));
}

#[test]
fn types_that_no_place_multiplies_are_none_of_weights() {
    let rows = NumberFormat::PAIR1(Rate::new(48).unwrap());
    let rings = NumberFormat::EXL3R(Ring::new(8, 160).unwrap());
    for kind in [
        NumberFormat::Q8_1,
        NumberFormat::I32,
        NumberFormat::F8_E4M3,
        rows,
        rings,
    ] {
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
    assert_eq!(decode(NumberFormat::F32, &bytes), values);
}

#[test]
fn lengths_must_match_whole_blocks() {
    let mut out = vec![0.0; 32];
    assert!(matches!(
        dequantize(NumberFormat::Q8_0, &[0; 33], &mut out),
        Err(QuantError::Length { .. })
    ));
    assert!(matches!(
        dequantize(NumberFormat::Q8_0, &[0; 34], &mut out[..31]),
        Err(QuantError::Length { .. })
    ));
    assert!(matches!(
        dequantize(NumberFormat::I32, &[0; 4], &mut out[..1]),
        Err(QuantError::Unsupported(NumberFormat::I32))
    ));
}

/// Byte offsets of the f16 super-block scales each type multiplies all its values by.
fn scale_offsets(kind: NumberFormat) -> &'static [usize] {
    match kind {
        NumberFormat::Q2_K => &[80, 82],
        NumberFormat::Q3_K => &[108],
        NumberFormat::Q4_K | NumberFormat::Q5_K | NumberFormat::Q4_1 | NumberFormat::Q5_1 => {
            &[0, 2]
        }
        NumberFormat::Q6_K => &[208],
        _ => &[0],
    }
}

/// A block of `kind` whose scales are small powers of two, so doubling them is exact.
fn scaled_block(kind: NumberFormat) -> impl Strategy<Value = Vec<u8>> {
    let size = kind.layout().bytes;
    (vec(any::<u8>(), size), vec(-8_i32..8, 2)).prop_map(move |(mut block, exponents)| {
        for (&at, exponent) in scale_offsets(kind).iter().zip(exponents) {
            let scale = half::f16::from_f32(2.0_f32.powi(exponent));
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
        block
    })
}

fn doubled(kind: NumberFormat, mut block: Vec<u8>) -> Vec<u8> {
    for &at in scale_offsets(kind) {
        let scale = half::f16::from_le_bytes([block[at], block[at + 1]]);
        let twice = half::f16::from_f32(scale.to_f32() * 2.0);
        block[at..at + 2].copy_from_slice(&twice.to_le_bytes());
    }
    block
}

fn scaled_kind() -> impl Strategy<Value = (NumberFormat, Vec<u8>)> {
    prop_oneof![
        Just(NumberFormat::Q8_0),
        Just(NumberFormat::Q2_K),
        Just(NumberFormat::Q3_K),
        Just(NumberFormat::Q4_K),
        Just(NumberFormat::Q5_K),
        Just(NumberFormat::Q6_K),
        Just(NumberFormat::IQ2_XXS),
        Just(NumberFormat::IQ2_XS),
        Just(NumberFormat::IQ3_XXS),
        Just(NumberFormat::IQ1_S),
        Just(NumberFormat::IQ3_S),
        Just(NumberFormat::IQ2_S),
        Just(NumberFormat::IQ4_NL),
        Just(NumberFormat::IQ4_XS),
        Just(NumberFormat::Q4_0),
        Just(NumberFormat::Q4_1),
        Just(NumberFormat::Q5_0),
        Just(NumberFormat::Q5_1),
        Just(NumberFormat::Q2_0),
        Just(NumberFormat::S8_K),
        Just(NumberFormat::S6_K),
        Just(NumberFormat::S3_K),
        Just(NumberFormat::S2_E8P),
    ]
    .prop_flat_map(|kind| (Just(kind), scaled_block(kind)))
}

/// `x` times the normalised Walsh-Hadamard matrix, run by run: entry (i, j) is negative where i and j share an
/// odd number of set bits.
fn turned(x: &[f32]) -> Vec<f32> {
    let entry = |i: usize, j: usize| {
        if (i & j).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let run = |run: &[f32; TURNED]| {
        let run = *run;
        (0..TURNED).map(move |i| {
            let sum: f64 = run
                .iter()
                .enumerate()
                .map(|(j, x)| entry(i, j) * f64::from(*x))
                .sum();
            #[expect(clippy::cast_possible_truncation, reason = "a sum of few f32")]
            let value = (sum / 128.0_f64.sqrt()) as f32;
            value
        })
    };
    x.as_chunks().0.iter().flat_map(run).collect()
}

proptest! {
    /// A rotation is the product with the matrix it is named for, and a second one undoes it.
    #[test]
    fn a_rotation_is_its_own_inverse(x in (1_usize..4).prop_flat_map(|runs| vec(-1.0_f32..1.0, runs * TURNED))) {
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        let mut values = x.clone();
        rotate(&mut values);
        prop_assert!(near(&values, &turned(&x)));
        rotate(&mut values);
        prop_assert!(near(&values, &x));
    }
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

    /// The f32 scale is taken as it is, where f16 would round it.
    #[test]
    fn q8_f32_values_are_their_levels_times_the_scale(scale in -1.0_f32..1.0, levels in vec(any::<i8>(), 256)) {
        let mut block = scale.to_le_bytes().to_vec();
        block.extend(levels.iter().map(|level| level.cast_unsigned()));
        let values: Vec<f32> = levels.iter().map(|&level| f32::from(level) * scale).collect();
        prop_assert_eq!(decode(NumberFormat::Q8_F32, &block), values);
    }

    /// Each 16 values of an `NVFP4` block are their E2M1 numbers times their UE4M3 scale and the block's f32 one.
    #[test]
    fn nvfp4_values_are_their_numbers_times_both_scales(
        whole in -1.0_f32..1.0,
        scales in vec(0..0x7F_u8, 8),
        codes in vec(any::<u8>(), 64),
    ) {
        let numbers = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let block = [&whole.to_le_bytes()[..], &scales, &codes].concat();
        for (at, value) in decode(NumberFormat::NVFP4, &block).into_iter().enumerate() {
            let (of_32, place) = (at / 32, at % 32);
            let code = codes[16 * of_32 + place % 16] >> (4 * (place / 16)) & 0xF;
            let sign = if code < 8 { 1.0 } else { -1.0 };
            let (exponent, mantissa) = (i32::from(scales[at / 16] >> 3), f32::from(scales[at / 16] & 7) / 8.0);
            let scale = match exponent {
                0 => mantissa * 2.0_f32.powi(-6),
                _ => (1.0 + mantissa) * 2.0_f32.powi(exponent - 7),
            };
            let want = sign * numbers[usize::from(code % 8)] * scale * whole;
            prop_assert!((value - want).abs() <= 2.0 * f32::EPSILON * want.abs(), "{at}: {value} for {want}");
        }
    }

    /// Each 32 values of an `HC8` block are its levels times their scale.
    #[test]
    fn hc8_values_are_their_levels_times_the_scale_of_32(
        scales in [-1.0_f32..1.0, -1.0_f32..1.0],
        levels in vec(any::<i8>(), 64),
    ) {
        let scales = scales.map(f16::from_f32);
        let mut block = scales.map(f16::to_le_bytes).concat();
        block.extend(levels.iter().map(|level| level.cast_unsigned()));
        let values = levels.iter().enumerate().map(|(at, &level)| f32::from(level) * scales[at / 32].to_f32());
        prop_assert_eq!(decode(NumberFormat::HC8, &block), values.collect::<Vec<_>>());
    }

    /// Each 32 values of an `MXFP8` block are its E4M3 codes times two to the power of their scale less 127.
    #[test]
    fn mxfp8_values_are_their_codes_times_the_scale_of_32(scales in vec(0_u8..255, 4), codes in vec(any::<u8>(), 128)) {
        let block = [&scales[..], &codes[..]].concat();
        let values = decode(NumberFormat::MXFP8, &block);
        let unscaled = decode(NumberFormat::F8_E4M3, &codes);
        for (at, (value, code)) in values.iter().zip(unscaled).enumerate() {
            let scale = 2.0_f64.powi(i32::from(scales[at / 32]) - 127);
            // The product is a value of f32, infinite past its range.
            #[expect(clippy::cast_possible_truncation, reason = "the product is a value of f32")]
            let want = (f64::from(code) * scale) as f32;
            prop_assert!(value.to_bits() == want.to_bits() || value.is_nan() && want.is_nan());
        }
    }

    /// Blocks decode on their own: a run of blocks decodes as each block does alone.
    #[test]
    fn blocks_decode_independently(blocks in vec(vec(any::<u8>(), 56), 1..4)) {
        let joined: Vec<u8> = blocks.concat();
        let together = decode(NumberFormat::IQ1_M, &joined);
        let alone: Vec<f32> = blocks.iter().flat_map(|b| decode(NumberFormat::IQ1_M, b)).collect();
        prop_assert_eq!(together.len(), alone.len());
        for (a, b) in together.iter().zip(&alone) {
            prop_assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// `MXFP4` codes that lie two neighbours a byte before every exponent weave into blocks of the same
    /// values, zeros where the exponent is all ones.
    #[test]
    fn planes_weave_into_blocks_of_their_values(
        codes in vec(0_usize..16, 32..=128),
        exponents in vec(prop_oneof![Just(u8::MAX), 100_u8..150], 4),
    ) {
        let codes = &codes[..codes.len() / 32 * 32];
        let exponents = &exponents[..codes.len() / 32];
        let pair = |two: &[usize]| u8::try_from(two[0] | two[1] << 4).unwrap();
        let planes: Vec<u8> = codes.chunks(2).map(pair).chain(exponents.iter().copied()).collect();
        let mut blocks = vec![0xFF; planes.len()];
        weave(&planes, &mut blocks);
        let levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0_f32];
        let value = |(at, &code): (usize, &usize)| match exponents[at / 32] {
            u8::MAX => 0.0,
            exponent => {
                let size = levels[code % 8] * 2_f32.powi(i32::from(exponent) - 127);
                if code < 8 { size } else { -size }
            }
        };
        let want: Vec<f32> = codes.iter().enumerate().map(value).collect();
        prop_assert_eq!(decode(NumberFormat::MXFP4, &blocks), want);
    }

    /// An `MXFP4` block's exponent is a power of two: one more doubles every value, from the
    /// subnormal scales of exponents 0 and 1 on.
    #[test]
    fn mxfp4_values_double_with_the_exponent(mut block in vec(any::<u8>(), 17), e in 0_u8..252) {
        block[0] = e;
        let once = decode(NumberFormat::MXFP4, &block);
        block[0] = e + 1;
        let twice = decode(NumberFormat::MXFP4, &block);
        for (a, b) in once.iter().zip(&twice) {
            prop_assert_eq!((a * 2.0).to_bits(), b.to_bits());
        }
    }
}
