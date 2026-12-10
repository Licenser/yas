//! Products of quantized rows with activations quantized to 8 bits, summed in integers.

use super::grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use super::{f16_at, iq1_m_scales, u16_at};
use crate::gguf::GgmlType;

/// Values per activation block: the super-block of every type with an integer product.
pub const BLOCK: usize = 256;

/// One token's activations, quantized to 8 bits in blocks of [`BLOCK`] values, each with a scale.
#[derive(Clone, Debug)]
pub struct Q8Token {
    values: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8Token {
    /// `x` in whole blocks, each scaled so its largest magnitude quantizes to 127.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    #[must_use]
    pub fn new(x: &[f32]) -> Self {
        let (blocks, rest) = x.as_chunks::<BLOCK>();
        assert!(rest.is_empty(), "tokens are whole blocks of {BLOCK} values");
        let mut values = Vec::with_capacity(x.len());
        let scales = blocks
            .iter()
            .map(|block| {
                let max = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
                // The scale bounds every value to ±127, and the cast saturates past it.
                #[expect(clippy::cast_possible_truncation, reason = "within i8 by the scale")]
                values.extend(block.iter().map(|v| (v * inverse).round_ties_even() as i8));
                max / 127.0
            })
            .collect();
        Self { values, scales }
    }
}

/// Fills `out` with the products of a row, whole blocks of one type, with tokens of as many
/// values, one product per token.
pub type Product = fn(&[u8], &[Q8Token], &mut [f32]);

/// The integer product for rows of `kind`, if it has one.
#[must_use]
pub fn product(kind: GgmlType) -> Option<Product> {
    Some(match kind {
        GgmlType::IQ2_XXS => |row, tokens, out| products(row, tokens, out, iq2_xxs),
        GgmlType::IQ2_XS => |row, tokens, out| products(row, tokens, out, iq2_xs),
        GgmlType::IQ1_M => |row, tokens, out| products(row, tokens, out, iq1_m),
        _ => return None,
    })
}

/// Tokens whose sums are kept together, so each sub-block is decoded once for all of them.
const GROUP: usize = 8;

/// Values in a sub-block, the unit a block is decoded in.
const SUB: usize = 32;

/// A sub-block's weights as integers, and the scales of its two halves, in eighths.
struct Sub {
    weights: [i8; SUB],
    scales: [i32; 2],
}

/// Fills `out` with the products of `row` with `tokens`; `decode` gives a block's f16 scale
/// and its sub-blocks.
fn products<const B: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    decode: fn(&[u8; B]) -> (f32, [Sub; BLOCK / SUB]),
) {
    let (blocks, _) = row.as_chunks::<B>();
    for (tokens, out) in tokens.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        let mut sums = [0.0_f32; GROUP];
        for (b, block) in blocks.iter().enumerate() {
            let (d, decoded) = decode(block);
            let mut totals = [0_i32; GROUP];
            for (ib, sub) in decoded.iter().enumerate() {
                let at = b * BLOCK + ib * SUB;
                for (total, token) in totals.iter_mut().zip(tokens) {
                    let values = &token.values[at..at + SUB];
                    let halves = [0, 1].map(|h| {
                        let half = h * SUB / 2..(h + 1) * SUB / 2;
                        let pairs = sub.weights[half.clone()].iter().zip(&values[half]);
                        pairs
                            .map(|(&w, &q)| i32::from(w) * i32::from(q))
                            .sum::<i32>()
                    });
                    *total += sub.scales[0] * halves[0] + sub.scales[1] * halves[1];
                }
            }
            for ((sum, total), token) in sums.iter_mut().zip(totals).zip(tokens) {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "rounds as the vector kernels do"
                )]
                let total = total as f32;
                *sum += d * token.scales[b] * total;
            }
        }
        for (out, sum) in out.iter_mut().zip(sums) {
            *out = sum * 0.125;
        }
    }
}

/// Eight grid magnitudes, signed by the bits of `signs`.
fn signed(grid: u64, signs: u8) -> [i8; 8] {
    let magnitudes = grid.to_le_bytes();
    std::array::from_fn(|j| {
        let weight = magnitudes[j].cast_signed();
        if signs & (1 << j) == 0 {
            weight
        } else {
            -weight
        }
    })
}

/// Per 32 values, four grid indices and a word of 7-bit sign indices topped by a 4-bit scale.
fn iq2_xxs(block: &[u8; 66]) -> (f32, [Sub; 8]) {
    let subs = std::array::from_fn(|ib| {
        let q = &block[2 + 8 * ib..10 + 8 * ib];
        let signs = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        let mut weights = [0; SUB];
        for (l, eight) in weights.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let sign = KSIGNS_IQ2XS[((signs >> (7 * l)) & 127) as usize];
            *eight = signed(IQ2XXS_GRID[usize::from(q[l])], sign);
        }
        let scale = 2 * i32::from(q[7] >> 4) + 1;
        Sub {
            weights,
            scales: [scale; 2],
        }
    });
    (f16_at(block, 0), subs)
}

/// Per 8 values, a 9-bit grid index and a 7-bit sign index; per 16, a 4-bit scale.
fn iq2_xs(block: &[u8; 74]) -> (f32, [Sub; 8]) {
    let subs = std::array::from_fn(|ib| {
        let mut weights = [0; SUB];
        for (l, eight) in weights.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let q = u16_at(block, 2 + 2 * (4 * ib + l));
            *eight = signed(
                IQ2XS_GRID[usize::from(q & 511)],
                KSIGNS_IQ2XS[usize::from(q >> 9)],
            );
        }
        let scales = block[66 + ib];
        Sub {
            weights,
            scales: [scales & 0xF, scales >> 4].map(|s| 2 * i32::from(s) + 1),
        }
    });
    (f16_at(block, 0), subs)
}

/// Per 8 values, an 11-bit index of levels in {-1, 0, 1} and the sign of an eighth added to
/// them; per 16, a 3-bit scale. Weights count eighths, so the shift is ±1.
fn iq1_m(block: &[u8; 56]) -> (f32, [Sub; 8]) {
    let (sc, d) = iq1_m_scales(block);
    let subs = std::array::from_fn(|ib| {
        let mut weights = [0; SUB];
        for (l, eight) in weights.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let high = u16::from(block[32 + 2 * ib + l / 2] >> (4 * (l % 2)));
            let index = u16::from(block[4 * ib + l]) | ((high << 8) & 0x700);
            let shift = if high & 0x08 == 0 { 1 } else { -1 };
            let levels = IQ1S_GRID[usize::from(index)].to_le_bytes();
            *eight = levels.map(|level| 8 * level.cast_signed() + shift);
        }
        let s = sc[ib / 2] >> (6 * (ib % 2));
        Sub {
            weights,
            scales: [s & 7, (s >> 3) & 7].map(|s| 2 * i32::from(s) + 1),
        }
    });
    (d, subs)
}

#[cfg(test)]
mod tests;
