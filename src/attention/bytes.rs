//! Heads of keys and values in 8 bits: a signed byte a value, then the f16 scale of every
//! [`SCALED`] of them, as the kernels of every architecture write and read them.

#[cfg(test)]
mod tests;

use half::f16;

/// The values that share a scale.
pub const SCALED: usize = 32;

/// The largest level a byte takes, on either side of zero.
const MOST: f32 = 127.0;

/// The bytes a head of `dim` values takes.
#[must_use]
pub const fn head_bytes(dim: usize) -> usize {
    dim + dim / SCALED * size_of::<f16>()
}

/// Writes `head` to `out`, each value the nearest of the levels its group's largest spans.
///
/// # Panics
///
/// When the head is not whole groups of [`SCALED`], or `out` not [`head_bytes`] long.
pub fn write(head: &[f32], out: &mut [u8]) {
    assert!(head.len().is_multiple_of(SCALED), "whole groups");
    assert_eq!(out.len(), head_bytes(head.len()), "a head's bytes");
    let (levels, scales) = out.split_at_mut(head.len());
    let groups = head
        .as_chunks::<SCALED>()
        .0
        .iter()
        .zip(levels.as_chunks_mut::<SCALED>().0);
    for ((values, levels), scale) in groups.zip(scales.as_chunks_mut::<2>().0) {
        let largest = values.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
        let step = f16::from_f32(largest / MOST);
        *scale = step.to_le_bytes();
        let step = step.to_f32();
        for (level, value) in levels.iter_mut().zip(values) {
            let nearest = if step == 0.0 {
                0.0
            } else {
                (value / step).round_ties_even().clamp(-MOST, MOST)
            };
            #[allow(clippy::cast_possible_truncation, reason = "a level fits a byte")]
            let signed = nearest as i8;
            *level = signed.cast_unsigned();
        }
    }
}

/// Reads the head in `bytes` to `out`.
///
/// # Panics
///
/// When `bytes` is not the [`head_bytes`] of `out`.
pub fn read(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), head_bytes(out.len()), "a head's bytes");
    let (levels, scales) = bytes.split_at(out.len());
    let groups = levels
        .as_chunks::<SCALED>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<SCALED>().0);
    for ((levels, values), &scale) in groups.zip(scales.as_chunks::<2>().0) {
        let step = f16::from_le_bytes(scale).to_f32();
        for (value, level) in values.iter_mut().zip(levels) {
            *value = f32::from(level.cast_signed()) * step;
        }
    }
}
