//! Rows in 4 bits as `DeepSeek` rounds its compressed keys: a sign and an e2m1 magnitude a value, two a
//! byte, then the e4m3 scale of every [`SCALED`] of them, as the kernels of every architecture read them.

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

/// The values that share a scale.
pub const SCALED: usize = 16;

/// The largest magnitude before its scale.
const MOST: f32 = 6.0;

/// Both values of each byte, before their scale.
static PAIRS: [[f32; 2]; 256] = pairs();

/// The bytes a row of `dim` values takes, whole words.
#[must_use]
pub const fn row_bytes(dim: usize) -> usize {
    (dim / 2 + dim / SCALED).next_multiple_of(4)
}

/// Rounds `row` into `out`: each group by the scale that fits its largest magnitude, as kernel.py's
/// `fp4_act_quant` does.
///
/// # Panics
///
/// When the row is not whole groups of [`SCALED`], or `out` not [`row_bytes`] long.
pub fn write(row: &[f32], out: &mut [u8]) {
    let (groups, rest) = row.as_chunks::<SCALED>();
    assert!(rest.is_empty(), "whole groups");
    assert_eq!(out.len(), row_bytes(row.len()), "a row's bytes");
    let (values, scales) = out.split_at_mut(row.len() / 2);
    let values = values.as_chunks_mut::<{ SCALED / 2 }>().0;
    for ((group, bytes), code) in groups.iter().zip(values).zip(scales) {
        let largest = group.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
        *code = scale_code(largest.max(MOST / 512.0) / MOST);
        let scale = scale(*code);
        for (byte, [low, high]) in bytes.iter_mut().zip(group.as_chunks::<2>().0) {
            *byte = value_code(low / scale) | value_code(high / scale) << 4;
        }
    }
}

/// Reads the row in `bytes` to `out`.
///
/// # Panics
///
/// When `bytes` is not the [`row_bytes`] of `out`.
pub fn read(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), row_bytes(out.len()), "a row's bytes");
    let (values, scales) = bytes.split_at(out.len() / 2);
    let groups = out.as_chunks_mut::<SCALED>().0.iter_mut();
    let values = values.as_chunks::<{ SCALED / 2 }>().0;
    for ((group, bytes), &code) in groups.zip(values).zip(scales) {
        let scale = scale(code);
        for (out, &byte) in group.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
            *out = PAIRS[usize::from(byte)].map(|value| value * scale);
        }
    }
}

const fn pairs() -> [[f32; 2]; 256] {
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut pairs = [[0.0; 2]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut half = 0;
        while half < 2 {
            let code = byte >> (4 * half) & 15;
            let magnitude = MAGNITUDES[code & 7];
            pairs[byte][half] = if code < 8 { magnitude } else { -magnitude };
            half += 1;
        }
        byte += 1;
    }
    pairs
}

/// The code of the e4m3 value nearest a positive `x`, ties to even, at most 448.
fn scale_code(x: f32) -> u8 {
    rounded_code::<3>(x.min(448.0), 7, 512.0)
}

/// The value of an e4m3 `code`.
fn scale(code: u8) -> f32 {
    match code >> 3 {
        0 => f32::from(code) / 512.0,
        _ => f32::from_bits((u32::from(code) << 20) + (120 << 23)),
    }
}

/// The sign and the code of the e2m1 value nearest `x`, ties to even, at most 6.
fn value_code(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 3;
    sign | rounded_code::<1>(x.abs().min(MOST), 1, 2.0)
}

/// The code of the value nearest `x`, ties to even, of a small float with `MANTISSA` bits and exponents
/// from `bias` below zero on, `steps` of whose subnormals make one.
fn rounded_code<const MANTISSA: u32>(x: f32, bias: u32, subnormals: f32) -> u8 {
    let code = if x < 2.0 / f32::from(1_u16 << bias) {
        // Subnormals and the exponent after them lie evenly apart.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most 16 subnormals"
        )]
        let step = (x * subnormals).round_ties_even() as u32;
        step
    } else {
        let (float, shift) = (x.to_bits(), 23 - MANTISSA);
        let odd = float >> shift & 1;
        // A carry of the mantissa moves into the exponent.
        ((float + (1 << (shift - 1)) - 1 + odd) >> shift) - ((127 - bias) << MANTISSA)
    };
    u8::try_from(code).expect("a code in a byte")
}
