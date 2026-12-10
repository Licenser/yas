//! The integer products in AVX2 vectors: each sub-block's 32 weights decoded into one vector,
//! then multiplied with each token's.

use super::{BLOCK, GROUP, Product, Q8Token, SUB, add_block, quantized};
use crate::gguf::GgmlType;
use crate::quant::grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use crate::quant::{f16_at, iq1_m_scales, u16_at};
use std::arch::x86_64::{
    __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_set1_epi16, _mm_shuffle_epi32, _mm256_abs_epi8,
    _mm256_add_epi8, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set_epi64x,
    _mm256_set_m128i, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_sign_epi8,
};

/// Each of ggml's sign patterns as bytes for `_mm256_sign_epi8`: -1 where a bit is set, 1 elsewhere.
static SIGNS: [u64; 128] = {
    let mut signs = [0; 128];
    let mut i = 0;
    while i < 128 {
        let mut j = 0;
        while j < 8 {
            let byte: u64 = if KSIGNS_IQ2XS[i] & (1 << j) == 0 {
                0x01
            } else {
                0xFF
            };
            signs[i] |= byte << (8 * j);
            j += 1;
        }
        i += 1;
    }
    signs
};

/// The integer product for rows of `kind`, if it has one; for CPUs with AVX2 only.
pub(super) fn product(kind: GgmlType) -> Option<Product> {
    // SAFETY: `super::product` hands these out only where the CPU has AVX2.
    Some(match kind {
        GgmlType::IQ2_XXS => |row, tokens, out| unsafe { iq2_xxs(row, tokens, out) },
        GgmlType::IQ2_XS => |row, tokens, out| unsafe { iq2_xs(row, tokens, out) },
        GgmlType::IQ1_M => |row, tokens, out| unsafe { iq1_m(row, tokens, out) },
        _ => return None,
    })
}

/// [`Q8Token::new`], compiled for AVX2.
#[target_feature(enable = "avx2")]
pub(super) fn quantize(x: &[f32]) -> Q8Token {
    quantized(x)
}

/// A sub-block as `_mm256_maddubs_epi16` takes it: the weights' magnitudes, bytes whose signs
/// are the weights', and the scale of each half in 16-bit lanes.
struct Weights {
    magnitudes: __m256i,
    signs: __m256i,
    scales: __m256i,
}

/// Fills `out` as the scalar products do; `scale` gives a block's f16 scale and `decode` its
/// sub-blocks.
#[target_feature(enable = "avx2")]
fn products<const B: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> f32,
    decode: impl Fn(&[u8; B], usize) -> Weights,
) {
    let (blocks, _) = row.as_chunks::<B>();
    for (tokens, out) in tokens.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        let mut sums = [0.0_f32; GROUP];
        for (b, block) in blocks.iter().enumerate() {
            let mut totals = [_mm256_setzero_si256(); GROUP];
            for ib in 0..BLOCK / SUB {
                let weights = decode(block, ib);
                for (total, token) in totals.iter_mut().zip(tokens) {
                    let values = &token.values.as_chunks::<SUB>().0[b * BLOCK / SUB + ib];
                    // SAFETY: `values` holds the 32 bytes read.
                    let q8 = unsafe { _mm256_loadu_si256(values.as_ptr().cast()) };
                    let signed = _mm256_sign_epi8(q8, weights.signs);
                    let pairs = _mm256_maddubs_epi16(weights.magnitudes, signed);
                    *total = _mm256_add_epi32(*total, _mm256_madd_epi16(pairs, weights.scales));
                }
            }
            let d = scale(block);
            for ((sum, total), token) in sums.iter_mut().zip(totals).zip(tokens) {
                add_block(sum, d, token.scales[b], lanes(total));
            }
        }
        for (out, sum) in out.iter_mut().zip(sums) {
            *out = sum * 0.125;
        }
    }
}

/// The sum of the eight 32-bit lanes of `v`.
#[target_feature(enable = "avx2")]
fn lanes(v: __m256i) -> i32 {
    let halves = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b0100_1110>(halves));
    _mm_cvtsi128_si32(_mm_add_epi32(
        pairs,
        _mm_shuffle_epi32::<0b1011_0001>(pairs),
    ))
}

/// Scales for the 16 values of each half of a sub-block.
#[target_feature(enable = "avx2")]
fn halves(low: u8, high: u8) -> __m256i {
    let lane = |s: u8| _mm_set1_epi16(2 * i16::from(s) + 1);
    _mm256_set_m128i(lane(high), lane(low))
}

/// Four 64-bit words, the first in the lowest lane.
#[target_feature(enable = "avx2")]
fn words(word: impl Fn(usize) -> u64) -> __m256i {
    let lane = |l| word(l).cast_signed();
    _mm256_set_epi64x(lane(3), lane(2), lane(1), lane(0))
}

#[target_feature(enable = "avx2")]
fn iq2_xxs(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 66]| f16_at(block, 0);
    products(row, tokens, out, scale, |block, ib| {
        let q = &block[2 + 8 * ib..10 + 8 * ib];
        let signs = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        Weights {
            magnitudes: words(|l| IQ2XXS_GRID[usize::from(q[l])]),
            signs: words(|l| SIGNS[((signs >> (7 * l)) & 127) as usize]),
            scales: _mm256_set1_epi16(2 * i16::from(q[7] >> 4) + 1),
        }
    });
}

#[target_feature(enable = "avx2")]
fn iq2_xs(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 74]| f16_at(block, 0);
    products(row, tokens, out, scale, |block, ib| {
        let q = |l: usize| u16_at(block, 2 + 2 * (4 * ib + l));
        let scales = block[66 + ib];
        Weights {
            magnitudes: words(|l| IQ2XS_GRID[usize::from(q(l) & 511)]),
            signs: words(|l| SIGNS[usize::from(q(l) >> 9)]),
            scales: halves(scales & 0xF, scales >> 4),
        }
    });
}

#[target_feature(enable = "avx2")]
fn iq1_m(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 56]| iq1_m_scales(block).1;
    products(row, tokens, out, scale, |block, ib| {
        let high = |l: usize| u16::from(block[32 + 2 * ib + l / 2] >> (4 * (l % 2)));
        let levels = words(|l| {
            IQ1S_GRID[usize::from(u16::from(block[4 * ib + l]) | ((high(l) << 8) & 0x700))]
        });
        let shifts = words(|l| {
            if high(l) & 0x08 == 0 {
                0x0101_0101_0101_0101
            } else {
                u64::MAX
            }
        });
        let twice = _mm256_add_epi8(levels, levels);
        let four = _mm256_add_epi8(twice, twice);
        let weights = _mm256_add_epi8(_mm256_add_epi8(four, four), shifts);
        let s = u16_at(block, 48 + 2 * (ib / 2)) >> (6 * (ib % 2));
        let [low, high] = [s & 7, (s >> 3) & 7].map(|s| s.to_le_bytes()[0]);
        let scales = halves(low, high);
        Weights {
            magnitudes: _mm256_abs_epi8(weights),
            signs: weights,
            scales,
        }
    });
}
