//! The operations of the integer products in scalar arithmetic, for any CPU.

use super::{Lift, Product, Q8Token, SUB, Signs, Simd, each, integers, products_in, scaled_total};
use crate::quant::{WeightType, trellis};
use half::f16;

/// Scalar arithmetic, a sub-block's bytes in an array.
pub(super) struct Native;

impl Simd for Native {
    const SCALAR: bool = true;

    type Bytes = [i8; SUB];
    type Scales = [i32; 2];
    type BlockScales = [[i32; 2]; 8];
    type Total = i32;
    /// The sums of the first 16 products and of the last.
    type Pairs = [i32; 2];
    type Fours = [[i32; 2]; 4];

    unsafe fn words(words: [u64; 4]) -> [i8; SUB] {
        std::array::from_fn(|i| words[i / 8].to_le_bytes()[i % 8].cast_signed())
    }

    unsafe fn words_at(words: [&u64; 4]) -> [i8; SUB] {
        // SAFETY: any CPU has these operations.
        unsafe { Self::words(words.map(|word| *word)) }
    }

    unsafe fn half_words_at(halves: [&u32; 8]) -> [i8; SUB] {
        std::array::from_fn(|i| halves[i / 4].to_le_bytes()[i % 4].cast_signed())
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

    unsafe fn signs(bytes: [u8; 8], signs: &Signs) -> [i8; SUB] {
        let mut out = [1; SUB];
        for (eight, at) in out.as_chunks_mut::<8>().0.iter_mut().zip(0..) {
            for i in 0..7 {
                let j = 8 * at + i;
                if bytes[usize::from(signs.bytes[j])] & signs.bits[j] != 0 {
                    eight[i] = -1;
                    eight[7] = -eight[7];
                }
            }
        }
        out
    }

    unsafe fn abs(bytes: [i8; SUB]) -> [i8; SUB] {
        bytes.map(|b| b.unsigned_abs().cast_signed())
    }

    unsafe fn plus(levels: [i8; SUB], deltas: [i8; SUB]) -> [i8; SUB] {
        std::array::from_fn(|i| levels[i].wrapping_add(deltas[i]))
    }

    unsafe fn record_scale(record: [u8; 8]) -> [i32; 2] {
        [2 * i32::from(record[7] >> 4) + 1; 2]
    }

    unsafe fn nibble_scales(bytes: [u8; 8]) -> [[i32; 2]; 8] {
        bytes.map(|b| [b & 0xF, b >> 4].map(|s| 2 * i32::from(s) + 1))
    }

    unsafe fn scales_of(block: [[i32; 2]; 8], ib: usize) -> [i32; 2] {
        block[ib]
    }

    unsafe fn times(scales: [[i32; 2]; 8], by: i16) -> [[i32; 2]; 8] {
        scales.map(|halves| halves.map(|scale| scale * i32::from(by)))
    }

    unsafe fn spread(four: u32) -> [i8; SUB] {
        std::array::from_fn(|i| four.to_le_bytes()[i / 8].cast_signed())
    }

    unsafe fn indices(low: &[u8; 32], high: &[u8; 16]) -> [u32; 16] {
        let index =
            |k: usize| u32::from(low[k]) | u32::from((high[k / 2] >> (4 * (k % 2))) & 7) << 8;
        std::array::from_fn(|two| index(2 * two) | index(2 * two + 1) << 16)
    }

    unsafe fn raised_scales(words: [u8; 8], high: &[u8; 16]) -> ([[i32; 2]; 8], [i16; 32]) {
        let odd = |j: usize| {
            let word = u16::from_le_bytes([words[2 * (j / 4)], words[2 * (j / 4) + 1]]);
            2 * ((word >> (3 * (j % 4))) & 7).cast_signed() + 1
        };
        let minimum = |i: usize| {
            let half = i % 8 * 2 + i / 8 % 2;
            let nibble = high[half] >> (4 * (i / 16));
            odd(half) * if nibble & 8 == 0 { 7 } else { 9 }
        };
        let eights = |j| 8 * i32::from(odd(j));
        (
            std::array::from_fn(|ib| [eights(2 * ib), eights(2 * ib + 1)]),
            std::array::from_fn(minimum),
        )
    }

    unsafe fn zero() -> i32 {
        0
    }

    unsafe fn less<const N: usize>(minimums: &[i16; N], sums: &[i16; N]) -> i32 {
        -(minimums.iter().zip(sums))
            .map(|(&minimum, &sum)| i32::from(minimum) * i32::from(sum))
            .sum::<i32>()
    }

    unsafe fn off(scales: [[i32; 2]; 8], sums: &[i16; 16]) -> i32 {
        let product = |(i, &sum): (usize, &i16)| scales[i % 8][i / 8] * i32::from(sum);
        sums.iter().enumerate().map(product).sum()
    }

    unsafe fn add(total: i32, levels: [i8; SUB], values: [i8; SUB], scales: [i32; 2]) -> i32 {
        let (levels, values) = (levels.as_chunks().0, values.as_chunks().0);
        let half = |h: usize| scales[h] * sum_of_16(&levels[h], &values[h]);
        total + half(0) + half(1)
    }

    unsafe fn sum(total: i32) -> i32 {
        total
    }

    unsafe fn half(bits: u16) -> f32 {
        f16::from_bits(bits).to_f32()
    }

    unsafe fn first_half([low, high, ..]: [u8; 4]) -> f32 {
        f16::from_le_bytes([low, high]).to_f32()
    }

    unsafe fn split(codes: &[u8; 16]) -> [i8; SUB] {
        std::array::from_fn(|i| (codes[i % 16] >> (4 * (i / 16)) & 0xF).cast_signed())
    }

    unsafe fn nibble_levels(codes: &[u8; 16], table: &[i8; 16]) -> [i8; SUB] {
        std::array::from_fn(|i| {
            let code = codes[i % 16] >> (4 * (i / 16));
            table[usize::from(code & 0xF)]
        })
    }

    // TODO: at one token a loop over the whole block in one function is 2 to 5% faster for `MXFP4`, `NVFP4`, `S3_K`, `T4_K`
    // and `T5_K`; from two tokens on this is the faster one.
    unsafe fn pairs(levels: [i8; SUB], values: [i8; SUB]) -> [i32; 2] {
        /// A function of its own, as the compiler puts its loops on vectors in few of its callers.
        #[inline(never)]
        fn apart(levels: &[i8; 16], values: &[i8; 16]) -> i32 {
            sum_of_16(levels, values)
        }
        let (levels, values) = (levels.as_chunks().0, values.as_chunks().0);
        [apart(&levels[0], &values[0]), apart(&levels[1], &values[1])]
    }

    unsafe fn fours<const LARGEST: u8>(sums: [[i32; 2]; 4]) -> [[i32; 2]; 4] {
        sums
    }

    unsafe fn no_fours() -> [[i32; 2]; 4] {
        [[0; 2]; 4]
    }

    unsafe fn scaled_sums(sums: &[i16; 8], d: &[f32; 8]) -> f32 {
        scaled_total(&[each(*sums, i32::from)], std::array::from_ref(d))
    }

    #[expect(
        clippy::inline_always,
        reason = "keeps the sums of a loop's tokens on vectors"
    )]
    #[inline(always)]
    unsafe fn scaled<const H: usize>(
        fours: [[[i32; 2]; 4]; 2],
        _: Option<Lift>,
        _: &[[i16; 8]; H],
        d: &[[f32; 8]; H],
    ) -> f32 {
        const { assert!(H == 1 || H == 2) }
        let totals = std::array::from_fn(|half| {
            std::array::from_fn(|ib| {
                let sums = fours[ib / 4][ib % 4];
                if H == 1 {
                    sums[0] + sums[1]
                } else {
                    sums[half]
                }
            })
        });
        scaled_total::<H>(&totals, d)
    }

    unsafe fn word_indices(low: &[u8; 32], words: &[u8; 16]) -> [u32; 16] {
        let index = |k: usize| {
            let word = u16::from_le_bytes([words[2 * (k / 4)], words[2 * (k / 4) + 1]]);
            u32::from(low[k]) | u32::from((word >> (3 * (k % 4))) & 7) << 8
        };
        std::array::from_fn(|two| index(2 * two) | index(2 * two + 1) << 16)
    }

    unsafe fn raised_word_scales(words: &[u8; 16]) -> ([[i32; 2]; 8], [i16; 8]) {
        let top = |ib: usize| words[2 * ib + 1];
        let odd = |ib| 2 * i16::from((top(ib) >> 4) & 7) + 1;
        let minimum = |ib| odd(ib) * if top(ib) & 0x80 == 0 { 7 } else { 9 };
        (
            std::array::from_fn(|ib| [8 * i32::from(odd(ib)); 2]),
            std::array::from_fn(minimum),
        )
    }

    unsafe fn bit_signs(bits: [u8; 4]) -> [i8; SUB] {
        std::array::from_fn(|j| {
            if (bits[j / 8] >> (j % 8)) & 1 == 0 {
                1
            } else {
                -1
            }
        })
    }

    unsafe fn odd_bit_signs(record: [u8; 8]) -> [i8; SUB] {
        let [_, a, _, b, _, c, _, d] = record;
        // SAFETY: any CPU has these operations.
        unsafe { Self::bit_signs([a, b, c, d]) }
    }

    unsafe fn raised(levels: [i8; SUB], bits: [u8; 4], by: i8) -> [i8; SUB] {
        std::array::from_fn(|j| levels[j] + by * (bits[j / 8] >> (j % 8) & 1).cast_signed())
    }

    unsafe fn bit_pairs(bytes: [u8; 8]) -> [i8; SUB] {
        std::array::from_fn(|j| (bytes[j / 4] >> (2 * (j % 4)) & 3).cast_signed())
    }

    unsafe fn nibbles(bytes: &[u8; 16]) -> [i8; SUB] {
        std::array::from_fn(|j| (bytes[j / 2] >> (4 * (j % 2)) & 0xF).cast_signed())
    }

    unsafe fn bits(bytes: &[u8; SUB], from: usize, mask: u8) -> [i8; SUB] {
        bytes.map(|b| ((b >> from) & mask).cast_signed())
    }

    unsafe fn topped(low: [i8; SUB], high: [i8; SUB]) -> [i8; SUB] {
        std::array::from_fn(|i| low[i] | high[i] << 4)
    }

    unsafe fn byte_scales(bytes: &[u8; 16]) -> [[i32; 2]; 8] {
        let scale = |i: usize| 8 * i32::from(bytes[i].cast_signed());
        std::array::from_fn(|ib| [scale(2 * ib), scale(2 * ib + 1)])
    }

    unsafe fn sub_scales(bytes: [u8; 8]) -> [[i32; 2]; 8] {
        bytes.map(|b| [8 * i32::from(b.cast_signed()); 2])
    }

    unsafe fn nine_bit_indices(low: &[u8; 64], high: [u8; 8]) -> [u16; 64] {
        std::array::from_fn(|k| u16::from(low[k]) | u16::from((high[k / 8] >> (k % 8)) & 1) << 8)
    }

    unsafe fn named<const LEVELS: usize>(block: &[u8], ib: usize) -> [i8; SUB] {
        let numbers = trellis::numbers::<LEVELS>(block, ib);
        std::array::from_fn(|i| {
            let t = 4 * (i % 8) + i / 8;
            let bit = |(j, word): (usize, &u32)| usize::from(word >> t & 1 == 1) << j;
            let number: usize = numbers.iter().enumerate().map(bit).sum();
            block[number].cast_signed()
        })
    }
}

/// The sum of the products of 16 signed `levels` with `values`, two at a time as vectors add them.
#[inline]
fn sum_of_16(levels: &[i8; 16], values: &[i8; 16]) -> i32 {
    let mut pairs = [0; 8];
    let twos = (levels.as_chunks::<2>().0.iter()).zip(values.as_chunks::<2>().0);
    for (pair, (levels, values)) in pairs.iter_mut().zip(twos) {
        *pair = i32::from(levels[0]) * i32::from(values[0])
            + i32::from(levels[1]) * i32::from(values[1]);
    }
    pairs.iter().sum()
}

products_in!(
    #[inline]
    Native
);
