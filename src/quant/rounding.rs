//! Rounds weights to coarser types, which loses precision.

use super::{QuantError, WeightType, decoder};
use crate::gguf::GgmlType;
use crate::threads;
use half::f16;

/// Values in a block of `Q2_0`.
const BLOCK: usize = 64;

/// Bytes of a block of `Q2_0`.
const BYTES: usize = 18;

/// Values a thread rounds at a time, whole blocks of every type.
const PIECE: usize = 1 << 16;

/// Rounds the weights in `bytes`, of type `from`, to `Q2_0` in `out`, spread over the engine's crew.
///
/// # Errors
///
/// [`QuantError::Length`] when `bytes` are not whole blocks of both types or `out` does not hold
/// exactly their values.
pub fn to_q2_0(from: WeightType, bytes: &[u8], out: &mut [u8]) -> Result<(), QuantError> {
    let kind = from.ggml();
    let layout = kind.layout().ok_or(QuantError::Unsupported(kind))?;
    let values = bytes.len() / layout.bytes * layout.block;
    if !bytes.len().is_multiple_of(layout.bytes) || !values.is_multiple_of(BLOCK) {
        return Err(QuantError::Length {
            kind,
            bytes: bytes.len(),
            values,
        });
    }
    if out.len() != values / BLOCK * BYTES {
        return Err(QuantError::Length {
            kind: GgmlType::Q2_0,
            bytes: out.len(),
            values,
        });
    }
    let decode = decoder(from);
    let pieces = (bytes.chunks(PIECE / layout.block * layout.bytes))
        .zip(out.chunks_mut(PIECE / BLOCK * BYTES))
        .collect();
    threads::crew().for_each(pieces, |(bytes, out): (&[u8], &mut [u8])| {
        let mut values = vec![0.0; bytes.len() / layout.bytes * layout.block];
        decode(bytes, &mut values);
        let (blocks, _) = values.as_chunks::<BLOCK>();
        let (rounded, _) = out.as_chunks_mut::<BYTES>();
        for (values, rounded) in blocks.iter().zip(rounded) {
            *rounded = nearest_q2_0(values);
        }
    });
    Ok(())
}

/// The block of `Q2_0` with the least squared error from `values`.
fn nearest_q2_0(values: &[f32; BLOCK]) -> [u8; BYTES] {
    // The magnitude above the sign, so the integers sort by magnitude.
    let mut sorted = values.map(|value| value.to_bits().rotate_left(1));
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let sorted = sorted.map(|bits| f32::from_bits(bits.rotate_right(1)));
    let (up, down) = (Fit::best(&sorted, 1.0), Fit::best(&sorted, -1.0));
    let scale = if down.over(&up) {
        -down.scale()
    } else {
        up.scale()
    };
    #[allow(clippy::cast_possible_truncation)]
    let scale = f16::from_f64(scale.clamp(-65_504.0, 65_504.0));
    let mut block = [0; BYTES];
    block[..2].copy_from_slice(&scale.to_le_bytes());
    let scale = scale.to_f32();
    let (fours, _) = values.as_chunks::<4>();
    for (byte, four) in block[2..].iter_mut().zip(fours) {
        for (at, value) in four.iter().enumerate() {
            *byte |= level(*value, scale) << (2 * at);
        }
    }
    block
}

/// The level of `scale` nearest to `value`, stored 1 above its own.
fn level(value: f32, scale: f32) -> u8 {
    if scale == 0.0 {
        return 1;
    }
    let level = value / scale;
    u8::from(level > -0.5) + u8::from(level > 0.5) + u8::from(level > 1.5)
}

/// Levels given to a block's values: their sums tell the best scale and how much of the values it meets.
#[derive(Clone, Copy, Default)]
struct Fit {
    /// Of the values times their levels.
    products: f64,
    /// Of the levels squared.
    squares: f64,
}

impl Fit {
    /// The levels with the least error at any scale of the sign of `sign`, of values `sorted` by
    /// falling magnitude. As the scale shrinks, a value takes level 1 once it is half the scale, and
    /// one of that sign level 2 once it is one and a half times it: every choice of levels that is
    /// nearest at some scale comes up in turn.
    fn best(sorted: &[f32; BLOCK], sign: f32) -> Self {
        let (mut now, mut best) = (Self::default(), Self::default());
        let mut twos = sorted.iter().map(|value| value * sign).peekable();
        for one in sorted.iter().map(|value| value.abs()).chain([0.0]) {
            while let Some(two) = twos.next_if(|two| two.abs() > 3.0 * one) {
                if two > 0.0 {
                    now.add(two, 3.0);
                    best = if now.over(&best) { now } else { best };
                }
            }
            now.add(one, 1.0);
            best = if now.over(&best) { now } else { best };
        }
        best
    }

    /// Raises a value of magnitude `value` by a level, its level's square by `square`.
    fn add(&mut self, value: f32, square: f64) {
        self.products += f64::from(value);
        self.squares += square;
    }

    /// Whether these levels leave less error than `other`, each at its best scale.
    fn over(&self, other: &Self) -> bool {
        self.products.powi(2) * other.squares.max(1.0)
            > other.products.powi(2) * self.squares.max(1.0)
    }

    fn scale(&self) -> f64 {
        self.products / self.squares.max(1.0)
    }
}

#[cfg(test)]
mod tests;
