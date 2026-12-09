//! The reference's rounding of activations to fp8 and fp4 and back: kernel.py's `act_quant` and
//! `fp4_act_quant` written back in place, which the model was trained to expect.

#[cfg(test)]
mod tests;

const FP8_MAX: f32 = 448.0;
const FP4_MAX: f32 = 6.0;
/// The smallest normal e4m3 magnitude; below it codes are multiples of 2^-9.
const E4M3_MIN_NORMAL: f32 = 1.0 / 64.0;

/// Rounds blocks of 32 values to e4m3, each block scaled by the power of two that fits its
/// largest magnitude under 448.
///
/// # Panics
///
/// When `values` is not whole blocks.
pub fn fp8(values: &mut [f32]) {
    let (blocks, rest) = values.as_chunks_mut::<32>();
    assert!(rest.is_empty(), "blocks of 32");
    for block in blocks {
        let scale = pow2_ceil(amax(block).max(1e-4) * (1.0 / FP8_MAX));
        for value in block {
            *value = e4m3((*value / scale).clamp(-FP8_MAX, FP8_MAX)) * scale;
        }
    }
}

/// Rounds blocks of 32 values to e2m1, each block scaled by the power of two that fits its
/// largest magnitude under 6; the indexer's queries and keys.
///
/// # Panics
///
/// When `values` is not whole blocks.
pub fn fp4(values: &mut [f32]) {
    let (blocks, rest) = values.as_chunks_mut::<32>();
    assert!(rest.is_empty(), "blocks of 32");
    for block in blocks {
        let scale = pow2_ceil(amax(block).max(FP4_MAX * f32::MIN_POSITIVE) * (1.0 / FP4_MAX));
        round_e2m1(block, scale);
    }
}

/// Rounds blocks of 16 values to e2m1, each block scaled by an e4m3 scale that fits its largest
/// magnitude to 6; the compressed key-value cache.
///
/// # Panics
///
/// When `values` is not whole blocks.
pub fn fp4_fine(values: &mut [f32]) {
    let (blocks, rest) = values.as_chunks_mut::<16>();
    assert!(rest.is_empty(), "blocks of 16");
    for block in blocks {
        let scale = e4m3(amax(block).max(FP4_MAX / 512.0) / FP4_MAX);
        round_e2m1(block, scale);
    }
}

fn round_e2m1(block: &mut [f32], scale: f32) {
    for value in block {
        *value = e2m1((*value / scale).clamp(-FP4_MAX, FP4_MAX)) * scale;
    }
}

fn amax(block: &[f32]) -> f32 {
    block.iter().fold(0.0, |max, value| max.max(value.abs()))
}

/// `2^ceil(log2(x))` of a positive normal `x`, read off its bits as kernel.py does.
fn pow2_ceil(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = bits >> 23 & 0xFF;
    let up = u32::from(bits & 0x7F_FFFF != 0);
    f32::from_bits((exponent + up) << 23)
}

/// The e4m3 value nearest `x`, ties to even; magnitudes past 448 saturate.
fn e4m3(x: f32) -> f32 {
    let magnitude = x.abs();
    let rounded = if magnitude >= FP8_MAX {
        FP8_MAX
    } else if magnitude < E4M3_MIN_NORMAL {
        (magnitude * 512.0).round_ties_even() / 512.0
    } else {
        // Keeps 3 of the 23 mantissa bits; a carry moves into the exponent.
        let bits = magnitude.to_bits();
        let odd = bits >> 20 & 1;
        f32::from_bits((bits + 0x7_FFFF + odd) & !0xF_FFFF)
    };
    rounded.copysign(x)
}

/// The e2m1 value nearest `x`, ties to even, for `|x|` up to 6.
fn e2m1(x: f32) -> f32 {
    let magnitude = x.abs();
    let step = if magnitude < 2.0 {
        0.5
    } else if magnitude < 4.0 {
        1.0
    } else {
        2.0
    };
    ((magnitude / step).round_ties_even() * step).copysign(x)
}
