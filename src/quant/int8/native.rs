//! The operations of the integer products in scalar arithmetic, for any CPU.

use super::{Product, Q8Token, SUB, Simd, products_in};
use crate::gguf::GgmlType;
use half::f16;

/// Scalar arithmetic, a sub-block's bytes in an array.
pub(super) struct Native;

impl Simd for Native {
    type Bytes = [i8; SUB];
    type Scales = [i32; 2];
    type Total = i32;

    unsafe fn words(words: [u64; 4]) -> [i8; SUB] {
        let mut bytes = [0; SUB];
        for (eight, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *eight = word.to_le_bytes().map(u8::cast_signed);
        }
        bytes
    }

    unsafe fn load(values: &[i8; SUB]) -> [i8; SUB] {
        *values
    }

    unsafe fn sign(values: [i8; SUB], signs: [i8; SUB]) -> [i8; SUB] {
        std::array::from_fn(|i| match signs[i].signum() {
            -1 => values[i].wrapping_neg(),
            0 => 0,
            _ => values[i],
        })
    }

    unsafe fn abs(bytes: [i8; SUB]) -> [i8; SUB] {
        bytes.map(|b| b.unsigned_abs().cast_signed())
    }

    unsafe fn shifts(high: u16) -> [i8; SUB] {
        std::array::from_fn(|i| {
            if (high >> (4 * (i / 8) + 3)) & 1 == 0 {
                1
            } else {
                -1
            }
        })
    }

    unsafe fn eighths(levels: [i8; SUB], shifts: [i8; SUB]) -> [i8; SUB] {
        std::array::from_fn(|i| levels[i].wrapping_mul(8).wrapping_add(shifts[i]))
    }

    unsafe fn scales(low: u8, high: u8) -> [i32; 2] {
        [low, high].map(|s| 2 * i32::from(s) + 1)
    }

    unsafe fn zero() -> i32 {
        0
    }

    unsafe fn add(total: i32, magnitudes: [i8; SUB], values: [i8; SUB], scales: [i32; 2]) -> i32 {
        let half = |h: usize| -> i32 {
            let span = h * SUB / 2..(h + 1) * SUB / 2;
            let pairs = magnitudes[span.clone()].iter().zip(&values[span]);
            pairs
                .map(|(&m, &v)| i32::from(m.cast_unsigned()) * i32::from(v))
                .sum()
        };
        total + scales[0] * half(0) + scales[1] * half(1)
    }

    unsafe fn sum(total: i32) -> i32 {
        total
    }

    unsafe fn half(bits: u16) -> f32 {
        f16::from_bits(bits).to_f32()
    }
}

products_in!(Native);
