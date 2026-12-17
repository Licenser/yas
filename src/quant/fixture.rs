//! Matrices of every type for the tests, encoded from values or drawn at random.

use crate::gguf::GgmlType;
use half::{bf16, f16};
use rand::RngExt;
use rand::rngs::StdRng;

/// `values` as the bytes of a matrix of `kind`.
fn encoded(kind: GgmlType, values: &[f32]) -> Vec<u8> {
    match kind {
        GgmlType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        GgmlType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        other => panic!("no encoder for {other:?}"),
    }
}

/// Byte offsets of the f16 scales in a block of `kind`, which must stay finite.
fn scales(kind: GgmlType) -> &'static [usize] {
    match kind {
        GgmlType::Q8_0
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ3_XXS
        | GgmlType::IQ1_S
        | GgmlType::IQ3_S
        | GgmlType::IQ2_S
        | GgmlType::IQ4_NL => &[0],
        GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
        GgmlType::Q6_K => &[208],
        GgmlType::IQ1_M | GgmlType::MXFP4 => &[],
        other => panic!("no scales known for {other:?}"),
    }
}

/// `rows` rows of `cols` values of `kind` drawn from `rng`: floats spread over magnitudes, or
/// random blocks whose scales lie within ±1, `MXFP4`'s from 2^-8 to 1.
pub fn drawn(kind: GgmlType, rows: usize, cols: usize, rng: &mut StdRng) -> Vec<u8> {
    drawn_within(1.0, kind, rows, cols, rng)
}

/// [`drawn`] with its floats and scales times `bound`, a power of two below it for `MXFP4`.
pub fn drawn_within(
    bound: f32,
    kind: GgmlType,
    rows: usize,
    cols: usize,
    rng: &mut StdRng,
) -> Vec<u8> {
    let layout = kind.layout().unwrap();
    if layout.block == 1 {
        let mut value =
            || bound * rng.random_range(-1.0..1.0) * 2.0_f32.powi(rng.random_range(-4..5));
        return encoded(kind, &(0..rows * cols).map(|_| value()).collect::<Vec<_>>());
    }
    #[allow(clippy::cast_possible_truncation)]
    let exponent = bound.log2().floor() as i8;
    let mut bytes = vec![0; rows * cols / layout.block * layout.bytes];
    rng.fill(&mut bytes[..]);
    for block in bytes.chunks_exact_mut(layout.bytes) {
        for &at in scales(kind) {
            let scale = f16::from_f32(rng.random_range(-bound..bound));
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
        if kind == GgmlType::IQ1_M {
            // The scale's four nibbles top the block's last four 16-bit words.
            let scale = f16::from_f32(rng.random_range(-bound..bound)).to_bits();
            for i in 0..4 {
                let at = 48 + 2 * i;
                let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0FFF;
                let word = word | (scale >> (4 * i) & 0xF) << 12;
                block[at..at + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        if kind == GgmlType::MXFP4 {
            // The block's scale is two to the power of its first byte less 128.
            block[0] = (120 + block[0] % 9).saturating_add_signed(exponent);
        }
    }
    bytes
}
