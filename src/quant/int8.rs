//! Products of quantized rows with activations quantized to 8 bits, summed in integers.

use super::grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use super::u16_at;
use crate::gguf::GgmlType;

#[cfg(target_arch = "x86_64")]
mod avx2;
mod native;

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
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { avx2::quantize(x) };
        }
        quantized(x)
    }
}

/// [`Q8Token::new`], inlined where it is compiled for the CPU's vector units.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn quantized(x: &[f32]) -> Q8Token {
    let (blocks, rest) = x.as_chunks::<BLOCK>();
    assert!(rest.is_empty(), "tokens are whole blocks of {BLOCK} values");
    let mut values = vec![0; x.len()];
    let mut scales = vec![0.0; blocks.len()];
    let quantized = values
        .as_chunks_mut::<BLOCK>()
        .0
        .iter_mut()
        .zip(&mut scales);
    for (block, (values, scale)) in blocks.iter().zip(quantized) {
        let mut max = 0.0_f32;
        for v in block {
            max = max.max(v.abs());
        }
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        for (q, v) in values.iter_mut().zip(block) {
            // The scale bounds every value to ±127, and the cast saturates past it.
            #[expect(clippy::cast_possible_truncation, reason = "within i8 by the scale")]
            let rounded = (v * inverse).round_ties_even() as i8;
            *q = rounded;
        }
        *scale = max / 127.0;
    }
    Q8Token { values, scales }
}

/// Fills `out` with the products of a row, whole blocks of one type, with tokens of as many
/// values, one product per token.
pub type Product = fn(&[u8], &[Q8Token], &mut [f32]);

/// The integer product for rows of `kind`, if it has one: in vectors where the CPU has them.
#[must_use]
pub fn product(kind: GgmlType) -> Option<Product> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
        return avx2::product(kind);
    }
    native::product(kind)
}

/// Tokens whose sums are kept together, so each sub-block is decoded once for all of them.
const GROUP: usize = 8;

/// Values in a sub-block, the unit a block is decoded in.
const SUB: usize = 32;

/// The operations the products are written in, one implementation per instruction set.
///
/// # Safety
///
/// Each method runs only on a CPU with its implementation's instruction set.
trait Simd {
    /// A sub-block's 32 bytes.
    type Bytes: Copy;
    /// The scales of a sub-block's two halves.
    type Scales: Copy;
    /// Integer sums of products, kept over a block's sub-blocks.
    type Total: Copy;

    /// The bytes of four words, the first word's first.
    unsafe fn words(words: [u64; 4]) -> Self::Bytes;
    /// A token's 32 values.
    unsafe fn load(values: &[i8; SUB]) -> Self::Bytes;
    /// `values`, negated where `signs` is negative and zero where it is.
    unsafe fn sign(values: Self::Bytes, signs: Self::Bytes) -> Self::Bytes;
    /// The magnitudes of `bytes`.
    unsafe fn abs(bytes: Self::Bytes) -> Self::Bytes;
    /// Per 8 values, 1 where bit 3 of their nibble of `high` is clear and -1 where it is set.
    unsafe fn shifts(high: u16) -> Self::Bytes;
    /// Eight times `levels` plus `shifts`.
    unsafe fn eighths(levels: Self::Bytes, shifts: Self::Bytes) -> Self::Bytes;
    /// Odd scales `2 low + 1` and `2 high + 1` for the two halves.
    unsafe fn scales(low: u8, high: u8) -> Self::Scales;
    /// Sums of nothing.
    unsafe fn zero() -> Self::Total;
    /// `total` plus the products of unsigned `magnitudes` with `values`, each half times its scale.
    unsafe fn add(
        total: Self::Total,
        magnitudes: Self::Bytes,
        values: Self::Bytes,
        scales: Self::Scales,
    ) -> Self::Total;
    /// The sum of `total`'s lanes.
    unsafe fn sum(total: Self::Total) -> i32;
    /// The f16 of `bits` as an f32.
    unsafe fn half(bits: u16) -> f32;
}

/// A sub-block's weights, as magnitudes and bytes whose signs are the weights', and the scales of
/// its two halves, in eighths.
struct Weights<S: Simd> {
    magnitudes: S::Bytes,
    signs: S::Bytes,
    scales: S::Scales,
}

/// Each of ggml's sign patterns as bytes: -1 where a bit is set, 1 elsewhere.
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

/// Fills `out` with the products of `row` with `tokens`; `scale` gives a block's f16 scale and
/// `decode` its sub-blocks.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products<S: Simd, const B: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16,
    decode: impl Fn(&[u8; B], usize) -> Weights<S>,
) {
    if let ([token], [out]) = (tokens, &mut *out) {
        // SAFETY: the CPU has `S`'s instruction set.
        // Moved in, so each closure inlines into the instruction set's wrapper.
        *out = unsafe { single(row, token, scale, decode) };
        return;
    }
    let (blocks, _) = row.as_chunks::<B>();
    for (tokens, out) in tokens.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        let mut sums = [0.0_f32; GROUP];
        for (b, block) in blocks.iter().enumerate() {
            // SAFETY: the CPU has `S`'s instruction set, as for each call below.
            let mut totals = [unsafe { S::zero() }; GROUP];
            for ib in 0..BLOCK / SUB {
                let weights = decode(block, ib);
                for (total, token) in totals.iter_mut().zip(tokens) {
                    let values = &token.values.as_chunks::<SUB>().0[b * BLOCK / SUB + ib];
                    *total = unsafe {
                        let signed = S::sign(S::load(values), weights.signs);
                        S::add(*total, weights.magnitudes, signed, weights.scales)
                    };
                }
            }
            // SAFETY: the CPU has `S`'s instruction set.
            let d = unsafe { S::half(scale(block)) };
            for ((sum, total), token) in sums.iter_mut().zip(totals).zip(tokens) {
                add_block(sum, d, token.scales[b], unsafe { S::sum(total) });
            }
        }
        for (out, sum) in out.iter_mut().zip(sums) {
            *out = sum * 0.125;
        }
    }
}

/// The product of `row` with a single token, as [`products`] gives it, its sums kept in registers.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn single<S: Simd, const B: usize>(
    row: &[u8],
    token: &Q8Token,
    scale: impl Fn(&[u8; B]) -> u16,
    decode: impl Fn(&[u8; B], usize) -> Weights<S>,
) -> f32 {
    let (blocks, _) = row.as_chunks::<B>();
    let (values, _) = token.values.as_chunks::<BLOCK>();
    let mut sum = 0.0;
    for ((block, values), &x_scale) in blocks.iter().zip(values).zip(&token.scales) {
        // SAFETY: the CPU has `S`'s instruction set, as for each call below.
        let mut total = unsafe { S::zero() };
        for (ib, values) in values.as_chunks::<SUB>().0.iter().enumerate() {
            let weights = decode(block, ib);
            total = unsafe {
                let signed = S::sign(S::load(values), weights.signs);
                S::add(total, weights.magnitudes, signed, weights.scales)
            };
        }
        let d = unsafe { S::half(scale(block)) };
        add_block(&mut sum, d, x_scale, unsafe { S::sum(total) });
    }
    sum * 0.125
}

/// Adds a block's integer `total`, scaled by the block's scale `d` and the token's `scale`, to
/// `sum`: in one order for every kernel, so they agree bit for bit.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn add_block(sum: &mut f32, d: f32, scale: f32, total: i32) {
    #[expect(clippy::cast_precision_loss, reason = "rounds alike in every kernel")]
    let total = total as f32;
    *sum += d * scale * total;
}

/// The `N` bytes of `block` from `at` on, in a read of their own, so the indices made of them stay
/// in scalar registers.
fn alone<const N: usize>(block: &[u8], at: usize) -> [u8; N] {
    let bytes: &[u8; N] = block[at..at + N].try_into().expect("N bytes");
    // SAFETY: `bytes` is a valid, aligned reference.
    unsafe { std::ptr::read_volatile(bytes) }
}

/// Products of `IQ2_XXS` rows: per 32 values, four grid indices and a word of 7-bit sign indices
/// topped by a 4-bit scale.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq2_xxs<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 66]| u16_at(block, 0);
    let decode = |block: &[u8; 66], ib: usize| {
        let q = &block[2 + 8 * ib..10 + 8 * ib];
        let signs = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        let scale = q[7] >> 4;
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::words(std::array::from_fn(|l| IQ2XXS_GRID[usize::from(q[l])])),
                signs: S::words(std::array::from_fn(|l| {
                    SIGNS[((signs >> (7 * l)) & 127) as usize]
                })),
                scales: S::scales(scale, scale),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, decode) }
}

/// Products of `IQ2_XS` rows: per 8 values, a 9-bit grid index and a 7-bit sign index; per 16, a
/// 4-bit scale.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq2_xs<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 74]| u16_at(block, 0);
    let decode = |block: &[u8; 74], ib: usize| {
        let q = |l: usize| u16::from_le_bytes(alone(block, 2 + 2 * (4 * ib + l)));
        let scales = block[66 + ib];
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::words(std::array::from_fn(|l| IQ2XS_GRID[usize::from(q(l) & 511)])),
                signs: S::words(std::array::from_fn(|l| SIGNS[usize::from(q(l) >> 9)])),
                scales: S::scales(scales & 0xF, scales >> 4),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, decode) }
}

/// Products of `IQ1_M` rows: per 8 values, an 11-bit index of levels in {-1, 0, 1} and the sign of
/// an eighth added to them; per 16, a 3-bit scale. Weights count eighths, so the shift is ±1.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq1_m<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // The f16 scale's four nibbles top the block's four scale words.
    let scale = |block: &[u8; 56]| {
        let sc = |i: usize| u16_at(block, 48 + 2 * i);
        (sc(0) >> 12) | ((sc(1) >> 8) & 0x00F0) | ((sc(2) >> 4) & 0x0F00) | (sc(3) & 0xF000)
    };
    let decode = |block: &[u8; 56], ib: usize| {
        let high = u16::from_le_bytes(alone(block, 32 + 2 * ib));
        let lows: [u8; 4] = alone(block, 4 * ib);
        let index = |l: usize| usize::from(lows[l]) | usize::from((high >> (4 * l)) & 7) << 8;
        let s = u16_at(block, 48 + 2 * (ib / 2)) >> (6 * (ib % 2));
        let [low, high_scale] = [s & 7, (s >> 3) & 7].map(|s| s.to_le_bytes()[0]);
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::words(std::array::from_fn(|l| IQ1S_GRID[index(l)]));
            let weights = S::eighths(levels, S::shifts(high));
            Weights::<S> {
                magnitudes: S::abs(weights),
                signs: weights,
                scales: S::scales(low, high_scale),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, decode) }
}

/// Defines `product`, the integer product for rows of a kind in `$simd`'s operations, compiled
/// with `$feature`s enabled.
macro_rules! products_in {
    ($simd:ty $(, $feature:literal)*) => {
        /// The integer product for rows of `kind` in these operations, if it has one.
        pub(super) fn product(kind: GgmlType) -> Option<Product> {
            $(#[target_feature(enable = $feature)])*
            unsafe fn iq2_xxs(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
                // SAFETY: compiled with the instruction set the operations use.
                unsafe { super::iq2_xxs::<$simd>(row, tokens, out) }
            }
            $(#[target_feature(enable = $feature)])*
            unsafe fn iq2_xs(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
                // SAFETY: compiled with the instruction set the operations use.
                unsafe { super::iq2_xs::<$simd>(row, tokens, out) }
            }
            $(#[target_feature(enable = $feature)])*
            unsafe fn iq1_m(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
                // SAFETY: compiled with the instruction set the operations use.
                unsafe { super::iq1_m::<$simd>(row, tokens, out) }
            }
            // SAFETY: `super::product` hands these out only where the CPU has the instruction set.
            Some(match kind {
                GgmlType::IQ2_XXS => |row, tokens, out| unsafe { iq2_xxs(row, tokens, out) },
                GgmlType::IQ2_XS => |row, tokens, out| unsafe { iq2_xs(row, tokens, out) },
                GgmlType::IQ1_M => |row, tokens, out| unsafe { iq1_m(row, tokens, out) },
                _ => return None,
            })
        }
    };
}
use products_in;

#[cfg(test)]
mod tests;
