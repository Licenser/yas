//! Products of quantized rows with activations quantized to 8 bits, summed in integers.

use super::grids::{E8P_GRID, IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KVALUES_IQ4NL};
use super::{
    MXFP4_LEVELS, Minimums, Rounding, WeightType, e8m0_half, rotate, trellis, u16_at, ue4m3_half,
};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::hint::black_box;
use std::ops::Neg;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
mod as_avx2;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod avx_vnni;
mod blocks;
mod forms;
mod native;
#[cfg(target_arch = "x86_64")]
mod sse41;

pub use blocks::Q8Blocks;
pub use forms::{Products, product};

/// Values per activation block: the super-block of every type with an integer product.
pub const BLOCK: usize = 256;

/// One token's activations, quantized to 8 bits in blocks of [`BLOCK`] values, each with a scale.
#[derive(Clone, Debug)]
pub struct Q8Token {
    values: Vec<i8>,
    scales: Vec<f32>,
    /// The sum of the values above each minimum of the type they multiply.
    sums: Vec<i16>,
}

impl Q8Token {
    /// `x` in whole blocks, each scaled so its largest magnitude quantizes to 127.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    #[must_use]
    pub fn new(x: &[f32]) -> Self {
        quantizing()(x, Minimums::None)
    }

    /// `x` as the product of rows of `kind` takes it.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    #[must_use]
    pub fn of(kind: WeightType, x: &[f32]) -> Self {
        match kind.rounding() {
            Rounding::Plain => quantizing()(x, kind.minimums()),
            Rounding::Rotated => {
                let mut rotated = x.to_vec();
                rotate(&mut rotated);
                quantizing()(&rotated, kind.minimums())
            }
        }
    }
}

/// Quantizes a token's whole blocks of values, with the sums that a type with such minimums takes.
type Quantize = fn(&[f32], Minimums) -> Q8Token;

/// The quickest [`Quantize`] on this CPU.
fn quantizing() -> Quantize {
    static QUICKEST: OnceLock<Quantize> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        let x: Vec<f32> = (0..16_i16)
            .cycle()
            .take(16 * BLOCK)
            .map(f32::from)
            .collect();
        let forms = Runnable::forms(quantize_in);
        quickest::raced(HostKernel::RoundTokens, &forms, |quantize| {
            black_box(quantize(black_box(&x), Minimums::Of32));
        })
    })
}

/// [`Quantize`] as compiled for a set of this CPU, unless that of an earlier set serves it too.
fn quantize_in(on: Runnable) -> Option<Quantize> {
    Some(match on.set() {
        InstructionSet::Portable => |x, minimums| quantized(x, minimums),
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            // SAFETY: the CPU has SSE4.1.
            X86::Sse41 => |x, minimums| unsafe { sse41::quantize(x, minimums) },
            // SAFETY: the CPU has AVX2.
            X86::Avx2 => |x, minimums| unsafe { avx2::quantize(x, minimums) },
            // SAFETY: the CPU has AVX-512.
            X86::Avx512 => |x, minimums| unsafe { avx512::quantize(x, minimums) },
            X86::Avx
            | X86::AvxF16c
            | X86::AvxFma
            | X86::AvxVnni
            | X86::Avx512Vnni
            | X86::Avx512Vbmi => return None,
        },
    })
}

/// The sum of each `N` of `values`, inlined where it is compiled for the CPU's vector units.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn sums<const N: usize>(values: &[i8]) -> Vec<i16> {
    let sum = |values: &[i8; N]| values.iter().map(|&v| i16::from(v)).sum();
    values.as_chunks::<N>().0.iter().map(sum).collect()
}

/// The sums of each 8 of a block's values, in `sums` one after another, in the order [`Simd::raised_scales`] gives minimums:
/// of the first 8 values of each sub-block's first half, then of its second half, then of the last 8 alike.
fn eights(sums: &[i16]) -> Vec<i16> {
    let mut ordered = vec![0; sums.len()];
    let blocks = sums.as_chunks::<{ BLOCK / 8 }>().0.iter();
    for (sums, ordered) in blocks.zip(ordered.as_chunks_mut::<{ BLOCK / 8 }>().0) {
        *ordered = std::array::from_fn(|i| sums[i % 8 * 4 + i / 8 % 2 * 2 + i / 16]);
    }
    ordered
}

/// What raising levels by 1 adds to each of a block's halves of sub-blocks, to take off: their `sums`, negated, of every
/// first half and then of every last.
fn halves_off(sums: &[i16]) -> Vec<i16> {
    let mut off = vec![0; sums.len()];
    let blocks = sums.as_chunks::<{ BLOCK / 16 }>().0.iter();
    for (sums, off) in blocks.zip(off.as_chunks_mut::<{ BLOCK / 16 }>().0) {
        *off = std::array::from_fn(|i| -sums[i % 8 * 2 + i / 8]);
    }
    off
}

/// [`Quantize`] in portable code, inlined where it is compiled for the CPU's vector units.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn quantized(x: &[f32], minimums: Minimums) -> Q8Token {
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
        // The largest of each lane, which vectors find side by side.
        let mut lanes = [0.0_f32; 16];
        for values in block.as_chunks::<16>().0 {
            for (max, v) in lanes.iter_mut().zip(values) {
                *max = if v.abs() > *max { v.abs() } else { *max };
            }
        }
        let max = lanes.into_iter().fold(0.0, f32::max);
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        for (q, v) in values.iter_mut().zip(block) {
            // Cut, as the inverse of a tiny largest value is infinite, to values whose negatives are bytes too.
            let step = (v * inverse).clamp(-127.0, 127.0);
            // Added to 1.5 * 2^23, it leaves the integer nearest to it, ties to even, in the low bits.
            let [low, ..] = (step + 12_582_912.0).to_bits().to_le_bytes();
            *q = low.cast_signed();
        }
        *scale = max / 127.0;
    }
    let sums = match minimums {
        Minimums::None => Vec::new(),
        Minimums::Of8 => eights(&sums::<8>(&values)),
        Minimums::Of16 => sums::<16>(&values),
        Minimums::Of32 => sums::<32>(&values),
        Minimums::RaisedHalves => halves_off(&sums::<16>(&values)),
        Minimums::Raised => sums::<32>(&values).into_iter().map(Neg::neg).collect(),
    };
    Q8Token {
        values,
        scales,
        sums,
    }
}

/// Fills `out` with the products of a row, whole blocks of one type, with tokens of as many
/// values made by [`Q8Token::of`] for the type, one product per token.
pub type Product = fn(&[u8], &[Q8Token], &mut [f32]);

/// Tokens whose sums are kept together, so each sub-block is decoded once for all of them.
const GROUP: usize = 8;

/// Values in a sub-block, the unit a block is decoded in.
const SUB: usize = 32;

/// Fills `$out` by groups of `$tokens`: `$counted` where `$simd` has a loop for the count, else `$any`.
macro_rules! by_count {
    ($simd:ident, |$tokens:ident, $out:ident| $counted:expr, $any:expr) => {
        const { assert!(GROUP == 8, "a loop for each count") }
        for ($tokens, $out) in $tokens.chunks(GROUP).zip($out.chunks_mut(GROUP)) {
            by_count!(1 2 3 4 5 6 7 8: $simd, $tokens, $out, $counted, $any);
        }
    };
    ($($n:literal)*: $simd:ident, $tokens:ident, $out:ident, $counted:expr, $any:expr) => {
        match $tokens.len() {
            $($n if !$simd::SCALAR => {
                let $tokens = $tokens.first_chunk::<$n>().expect("a group's tokens");
                $out.copy_from_slice(&$counted);
            })*
            _ => $any,
        }
    };
}

/// What `to` gives for each of `of`, compiled where it is called, which an array's `map` may not be.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn each<T: Copy, R: Copy, const N: usize>(of: [T; N], to: impl Fn(T) -> R) -> [R; N] {
    let mut given = [to(of[0]); N];
    for (given, of) in given.iter_mut().zip(of) {
        *given = to(of);
    }
    given
}

/// The operations the products are written in, one implementation per instruction set.
///
/// # Safety
///
/// Each method runs only on a CPU with its implementation's instruction set.
trait Simd: Sized {
    /// Whether one loop takes any count of tokens and multiplies levels of either sign, in place of a loop for each count
    /// that multiplies magnitudes or raised levels.
    const SCALAR: bool = false;
    /// A sub-block's 32 bytes.
    type Bytes: Copy;
    /// The scales of a sub-block's two halves.
    type Scales: Copy;
    /// The scales of the halves of a block's sub-blocks.
    type BlockScales: Copy;
    /// Integer sums of products, kept over a block's sub-blocks.
    type Total: Copy;
    /// The sums of a sub-block's products, at most 16 neighbours' in each.
    type Pairs: Copy;
    /// The sums of the products of four sub-blocks.
    type Fours: Copy;

    /// The bytes of four words, the first word's first.
    unsafe fn words(words: [u64; 4]) -> Self::Bytes;
    /// [`Simd::words`] of four words in memory, each read straight into its place.
    unsafe fn words_at(words: [&u64; 4]) -> Self::Bytes;
    /// The bytes of eight halves of words in memory, the first's first, each read straight into its place.
    unsafe fn half_words_at(halves: [&u32; 8]) -> Self::Bytes;
    /// A token's 32 values.
    unsafe fn load(values: &[i8; SUB]) -> Self::Bytes;
    /// `values`, negated where `signs` is negative and zero where it is.
    unsafe fn sign(values: Self::Bytes, signs: Self::Bytes) -> Self::Bytes;
    /// A sub-block's signs, a byte negative for each negative weight and positive for the others:
    /// of each eight weights, the first seven's are bits of `record` at the places of `signs`,
    /// and the last's makes their count even.
    unsafe fn signs(record: [u8; 8], signs: &Signs) -> Self::Bytes;
    /// The magnitudes of `bytes`.
    unsafe fn abs(bytes: Self::Bytes) -> Self::Bytes;
    /// `levels` plus `deltas`, byte by byte.
    unsafe fn plus(levels: Self::Bytes, deltas: Self::Bytes) -> Self::Bytes;
    /// The odd scale `2 s + 1` of both halves, from the 4-bit `s` atop `record`.
    unsafe fn record_scale(record: [u8; 8]) -> Self::Scales;
    /// Per sub-block, the odd scales `2 s + 1` of its halves, from a byte each: the first half's
    /// `s` in its low nibble, the second's in its high nibble.
    unsafe fn nibble_scales(bytes: [u8; 8]) -> Self::BlockScales;
    /// The scales of sub-block `ib`'s halves.
    unsafe fn scales_of(block: Self::BlockScales, ib: usize) -> Self::Scales;
    /// `scales`, each `by` times as large.
    unsafe fn times(scales: Self::BlockScales, by: i16) -> Self::BlockScales;
    /// Each byte of `four`, for 8 values.
    unsafe fn spread(four: u32) -> Self::Bytes;
    /// Per 8 values of a block, the grid index: its byte of `low`, topped by the low 3 bits of its
    /// nibble of `high`; two to a word, the first in its low half.
    unsafe fn indices(low: &[u8; 32], high: &[u8; 16]) -> [u32; 16];
    /// Per sub-block, the odd scales `2 s + 1` of its halves times 8, from four 3-bit scales `s` to each 16-bit word of
    /// `words`, two per sub-block in order; and per 8 values, in the order of [`eights`], their odd scale times 7, or
    /// times 9 where bit 3 of their nibble of `high` is set.
    unsafe fn raised_scales(words: [u8; 8], high: &[u8; 16]) -> (Self::BlockScales, [i16; 32]);
    /// Sums of nothing.
    unsafe fn zero() -> Self::Total;
    /// Nothing less the products of `minimums` with `sums`.
    unsafe fn less<const N: usize>(minimums: &[i16; N], sums: &[i16; N]) -> Self::Total;
    /// The products of a block's `scales` with the `sums` of its halves in the order of [`halves_off`].
    unsafe fn off(scales: Self::BlockScales, sums: &[i16; 16]) -> Self::Total;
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
    /// The f16 in the first two of `bytes` as an f32, all four read so that the load waits for no
    /// register.
    unsafe fn first_half(bytes: [u8; 4]) -> f32;
    /// The low nibbles of `codes`, a byte each, then their high nibbles.
    unsafe fn split(codes: &[u8; 16]) -> Self::Bytes;
    /// `table`'s entries for the low nibbles of `codes`, then for their high nibbles.
    unsafe fn nibble_levels(codes: &[u8; 16], table: &[i8; 16]) -> Self::Bytes;
    /// The products of unsigned `magnitudes` with `values`, each two neighbours' summed.
    unsafe fn pairs(magnitudes: Self::Bytes, values: Self::Bytes) -> Self::Pairs;
    /// The sums over four sub-blocks of `pairs` of magnitudes of `LARGEST` at most.
    unsafe fn fours<const LARGEST: u8>(pairs: [Self::Pairs; 4]) -> Self::Fours;
    /// [`Simd::fours`] of nothing.
    unsafe fn no_fours() -> Self::Fours;
    /// [`scaled_total`] of the sums of eight sub-blocks, from those of the first four and of the last: with an `H` of 2
    /// of those of each one's first 16 values, then of its last. Where levels lie above the weights by `lift`, of the
    /// weights' sums by the block's [`raises`].
    unsafe fn scaled<const H: usize>(
        fours: [Self::Fours; 2],
        lift: Option<Lift>,
        raises: &[[i16; 8]; H],
        d: &[[f32; 8]; H],
    ) -> f32;
    /// [`scaled_total`] of eight `sums` with the scales `d`.
    unsafe fn scaled_sums(sums: &[i16; 8], d: &[f32; 8]) -> f32;
    /// Per 8 values of a block, the grid index: its byte of `low`, topped by 3 bits of its
    /// sub-block's 16-bit word of `words`, the sub-block's first 8 values taking bits 0 to 2; two
    /// to a word as [`Simd::indices`] gives them.
    unsafe fn word_indices(low: &[u8; 32], words: &[u8; 16]) -> [u32; 16];
    /// Per sub-block, the odd scale `2 s + 1` of both halves times 8, from bits 12 to 14 of its 16-bit word of `words`;
    /// and that scale times 7, or times 9 where bit 15 is set.
    unsafe fn raised_word_scales(words: &[u8; 16]) -> (Self::BlockScales, [i16; 8]);
    /// A sub-block's signs from a bit each, the first byte's lowest first: a byte -1 for each set
    /// bit and 1 for each clear one.
    unsafe fn bit_signs(bits: [u8; 4]) -> Self::Bytes;
    /// [`Simd::bit_signs`] of the second, fourth, sixth and eighth byte of `record`.
    unsafe fn odd_bit_signs(record: [u8; 8]) -> Self::Bytes;
    /// `levels`, `by` more where a value's bit of `bits` is set, the first byte's lowest first.
    unsafe fn raised(levels: Self::Bytes, bits: [u8; 4], by: i8) -> Self::Bytes;
    /// The pairs of bits of `bytes`, a byte each, the lowest of each byte first.
    unsafe fn bit_pairs(bytes: [u8; 8]) -> Self::Bytes;
    /// The nibbles of `bytes`, a byte each, the low one of each byte first.
    unsafe fn nibbles(bytes: &[u8; 16]) -> Self::Bytes;
    /// Per byte of `bytes`, its bits from bit `from` on that `mask` keeps.
    unsafe fn bits(bytes: &[u8; SUB], from: usize, mask: u8) -> Self::Bytes;
    /// `low`, 4 bits a byte, topped by the bits of `high`.
    unsafe fn topped(low: Self::Bytes, high: Self::Bytes) -> Self::Bytes;
    /// Per sub-block, its halves' signed scales of a byte each, times 8.
    unsafe fn byte_scales(bytes: &[u8; 16]) -> Self::BlockScales;
    /// Per sub-block, a signed scale of a byte for both halves, times 8.
    unsafe fn sub_scales(bytes: [u8; 8]) -> Self::BlockScales;
    /// Per 4 values of a block, the grid index: its byte of `low`, topped by its bit of `high`, the
    /// first byte's lowest first.
    unsafe fn nine_bit_indices(low: &[u8; 64], high: [u8; 8]) -> [u16; 64];
    /// Per value of sub-block `ib`, that of the `LEVELS` bytes `block` starts with which its number names, as
    /// [`trellis::numbers`] gives them.
    unsafe fn named<const LEVELS: usize>(block: &[u8], ib: usize) -> Self::Bytes;
    /// [`products`], a sub-block at a time unless the set sums more of them at once.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn products<const B: usize, U>(
        row: &[u8],
        tokens: &[Q8Token],
        out: &mut [f32],
        scale: impl Fn(&[u8; B]) -> u16 + Copy,
        unpack: impl Fn(&[u8; B]) -> U + Copy,
        decode: impl Fn(&[u8; B], &U, usize) -> Weights<Self> + Copy,
        start: impl Fn(&U, &Q8Token, usize) -> Self::Total + Copy,
    ) {
        // The closures are moved in, so each inlines into the instruction set's wrapper.
        by_count!(
            Self,
            // SAFETY: the CPU has the instruction set.
            |tokens, out| unsafe { products_of(row, tokens, scale, unpack, decode, start) },
            // SAFETY: the CPU has the instruction set.
            unsafe { products_of_any(row, tokens, out, scale, unpack, decode, start) }
        );
    }
    /// [`scaled_blocks`] with `H` scales for each sub-block, four sub-blocks at a time unless the set sums them
    /// otherwise.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn scaled_blocks<const B: usize, const N: usize, const H: usize, const LARGEST: u8>(
        row: &[u8],
        tokens: &[Q8Token],
        out: &mut [f32],
        lift: Option<Lift>,
        scales: impl Fn(&[[u8; B]; N]) -> [[f32; 8]; H] + Copy,
        levels: impl Fn(&[[u8; B]; N], usize) -> Self::Bytes + Copy,
    ) {
        let weights = move |blocks: &[[u8; B]; N], ib: usize| match lift {
            // SAFETY: the CPU has the instruction set.
            Some(lift) => unsafe { lift.weights::<Self>(levels(blocks, ib)) },
            None => levels(blocks, ib),
        };
        by_count!(
            Self,
            // SAFETY: the CPU has the instruction set.
            |tokens, out| unsafe {
                scaled_blocks_of::<Self, B, N, H, LARGEST, _>(row, tokens, lift, scales, levels)
            },
            // SAFETY: the CPU has the instruction set.
            unsafe {
                scaled_blocks_of_any::<Self, B, N, H, LARGEST>(row, tokens, out, scales, weights);
            }
        );
    }
}

/// A sub-block's weights, as magnitudes and bytes whose signs are the weights', if any may be negative, and the scales
/// of its two halves, in eighths.
struct Weights<S: Simd> {
    magnitudes: S::Bytes,
    signs: Option<S::Bytes>,
    scales: S::Scales,
}

/// [`IQ1S_GRID`], each level raised by 1 to 0, 1 or 2.
static IQ1S_RAISED: [u64; 2048] = {
    let mut grid = [0; 2048];
    let mut i = 0;
    while i < 2048 {
        let mut bytes = IQ1S_GRID[i].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            bytes[j] = bytes[j].wrapping_add(1);
            j += 1;
        }
        grid[i] = u64::from_le_bytes(bytes);
        i += 1;
    }
    grid
};

/// Where a sub-block's sign bits lie in its 8-byte record: per weight, the byte holding its bit
/// and the bit, the byte 0x80 for each eighth weight, whose sign has none.
pub(super) struct Signs {
    bytes: [u8; SUB],
    bits: [u8; SUB],
}

impl Signs {
    /// The places of seven bits from bit `first + stride l` of the record on, for each eight
    /// weights `l`.
    const fn at(first: usize, stride: usize) -> Self {
        let (mut bytes, mut bits) = ([0x80; SUB], [1; SUB]);
        let mut j = 0;
        while j < SUB {
            if j % 8 < 7 {
                let bit = first + stride * (j / 8) + j % 8;
                #[expect(clippy::cast_possible_truncation, reason = "a record has 8 bytes")]
                let byte = (bit / 8) as u8;
                bytes[j] = byte;
                bits[j] = 1 << (bit % 8);
            }
            j += 1;
        }
        Signs { bytes, bits }
    }
}

/// `IQ2_XXS` signs: four 7-bit indices in the record's last 28 bits but its top four.
static IQ2_XXS_SIGNS: Signs = Signs::at(32, 7);

/// `IQ2_XS` signs: each 16-bit word's top seven bits.
static IQ2_XS_SIGNS: Signs = Signs::at(9, 16);

/// Fills `out` with the products of `row` with `tokens`; `scale` gives a block's f16 scale,
/// `unpack` what its sub-blocks share and `decode` its sub-blocks.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products<S: Simd, const B: usize, U>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> U + Copy,
    decode: impl Fn(&[u8; B], &U, usize) -> Weights<S> + Copy,
) {
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { S::products(row, tokens, out, scale, unpack, decode, |_, _, _| S::zero()) }
}

/// What a block's sub-blocks share where its levels are raised by some: what `unpack` gives, and the scales that many
/// times as large.
struct Lifted<S: Simd, U> {
    shared: U,
    scales: S::BlockScales,
    raise: S::BlockScales,
}

/// The [`products`] of `row` with `tokens` by levels that `levels` gives raised by `RAISE`, so that none is negative. What
/// the raise adds is taken off a block at a time. `unpack` gives what a block's sub-blocks share, and their scales.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn lifted_products<S: Simd, const RAISE: i8, const B: usize, U>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> (U, S::BlockScales) + Copy,
    levels: impl Fn(&[u8; B], &U, usize) -> S::Bytes + Copy,
) {
    let unpack = |block: &[u8; B]| {
        let (shared, scales) = unpack(block);
        // SAFETY: the CPU has `S`'s instruction set.
        let raise = unsafe { S::times(scales, i16::from(RAISE)) };
        Lifted::<S, U> {
            shared,
            scales,
            raise,
        }
    };
    let decode = |block: &[u8; B], unpacked: &Lifted<S, U>, ib: usize| Weights::<S> {
        magnitudes: levels(block, &unpacked.shared, ib),
        signs: None,
        // SAFETY: the CPU has `S`'s instruction set.
        scales: unsafe { S::scales_of(unpacked.scales, ib) },
    };
    let start = |unpacked: &Lifted<S, U>, token: &Q8Token, b: usize| {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::off(unpacked.raise, &token.sums.as_chunks::<16>().0[b]) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { S::products(row, tokens, out, scale, unpack, decode, start) }
}

/// The [`products`] of `row` with a group of any count of tokens.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products_of_any<S: Simd, const B: usize, U>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16,
    unpack: impl Fn(&[u8; B]) -> U,
    decode: impl Fn(&[u8; B], &U, usize) -> Weights<S>,
    start: impl Fn(&U, &Q8Token, usize) -> S::Total,
) {
    let (blocks, _) = row.as_chunks::<B>();
    let mut sums = [0.0_f32; GROUP];
    for (b, block) in blocks.iter().enumerate() {
        let unpacked = unpack(block);
        // SAFETY: the CPU has `S`'s instruction set, as for each call below.
        let mut totals = [unsafe { S::zero() }; GROUP];
        for (total, token) in totals.iter_mut().zip(tokens) {
            *total = start(&unpacked, token, b);
        }
        for ib in 0..BLOCK / SUB {
            let Weights {
                magnitudes,
                signs,
                scales,
            } = decode(block, &unpacked, ib);
            let levels = signs.map_or(magnitudes, |signs| unsafe { S::sign(magnitudes, signs) });
            for (total, token) in totals.iter_mut().zip(tokens) {
                let values = &token.values.as_chunks::<SUB>().0[b * BLOCK / SUB + ib];
                *total = unsafe { S::add(*total, levels, S::load(values), scales) };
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

/// The [`products`] of `row` with `N` tokens, whose sums stay in registers.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products_of<S: Simd, const B: usize, U, const N: usize>(
    row: &[u8],
    tokens: &[Q8Token; N],
    scale: impl Fn(&[u8; B]) -> u16,
    unpack: impl Fn(&[u8; B]) -> U,
    decode: impl Fn(&[u8; B], &U, usize) -> Weights<S>,
    start: impl Fn(&U, &Q8Token, usize) -> S::Total,
) -> [f32; N] {
    let (blocks, _) = row.as_chunks::<B>();
    // TODO: for two and four tokens an array's `map` in `each`'s place makes `IQ3_S` 7 to 22% faster with SSE4.1, but costs
    // `IQ2_S` and `IQ3_S` 2% with AVX2.
    // TODO: find what holds `IQ1_S` in RAM at 739 billion products a second for four tokens; by `map` some runs reach 780.
    // Cut to the row's blocks, so a block's index has one bound for all tokens.
    let values = each(tokens.each_ref(), |t| {
        &t.values.as_chunks::<BLOCK>().0[..blocks.len()]
    });
    let scales = each(tokens.each_ref(), |t| &t.scales[..blocks.len()]);
    let mut sums = [0.0; N];
    for (b, block) in blocks.iter().enumerate() {
        // Looked up first, so no check of a bound stands between the decoded weights and their use.
        let values = each(values, |values| values[b].as_chunks::<SUB>().0);
        let scales = each(scales, |scales| &scales[b]);
        let unpacked = unpack(block);
        // SAFETY: the CPU has `S`'s instruction set.
        let mut totals = [unsafe { S::zero() }; N];
        // A loop is inlined, which an array's `map` may not be.
        for (total, token) in totals.iter_mut().zip(tokens) {
            *total = start(&unpacked, token, b);
        }
        // The sub-blocks written out, so each one's offsets are constants.
        macro_rules! sub_blocks {
            ($($ib:literal)*) => {$(
                let weights = decode(block, &unpacked, $ib);
                for (total, values) in totals.iter_mut().zip(values) {
                    // SAFETY: the CPU has `S`'s instruction set.
                    *total = unsafe {
                        let values = S::load(&values[$ib]);
                        let signed = weights.signs.map_or(values, |signs| S::sign(values, signs));
                        S::add(*total, weights.magnitudes, signed, weights.scales)
                    };
                }
            )*};
        }
        sub_blocks!(0 1 2 3 4 5 6 7);
        // SAFETY: the CPU has `S`'s instruction set.
        let d = unsafe { S::half(scale(block)) };
        for ((sum, total), scale) in sums.iter_mut().zip(totals).zip(scales) {
            // SAFETY: the CPU has `S`'s instruction set.
            add_block(sum, d, *scale, unsafe { S::sum(total) });
        }
    }
    each(sums, |sum| sum * 0.125)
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
    apart::<[u8; N]>(block[at..at + N].try_into().expect("N bytes"))
}

/// The 8 bytes of `block` from `at` on.
fn eight(block: &[u8], at: usize) -> [u8; 8] {
    *block[at..].first_chunk().expect("8 bytes")
}

/// The 32 signed bytes of `block` from `at` on.
fn signed_at(block: &[u8], at: usize) -> &[i8; SUB] {
    let bytes = block[at..].first_chunk::<SUB>().expect("32 bytes");
    // SAFETY: both types are of a byte, and any bits are an i8.
    unsafe { &*std::ptr::from_ref(bytes).cast() }
}

/// `value` in every byte.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn all<S: Simd>(value: i8) -> S::Bytes {
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { S::spread(u32::from_ne_bytes([value.cast_unsigned(); 4])) }
}

/// `value`, in a read of its own, so it stays out of the vectors it was written from.
fn apart<T: Copy>(value: &T) -> T {
    // SAFETY: `value` is a valid, aligned reference.
    unsafe { std::ptr::read_volatile(value) }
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
    let decode = |block: &[u8; 66], (): &(), ib: usize| {
        let record = block[2 + 8 * ib..10 + 8 * ib]
            .first_chunk::<8>()
            .expect("8 bytes");
        let index = |l: usize| usize::from(apart(&record[l]));
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::words_at(std::array::from_fn(|l| &IQ2XXS_GRID[index(l)])),
                signs: Some(S::signs(*record, &IQ2_XXS_SIGNS)),
                scales: S::record_scale(*record),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, |_| (), decode) }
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
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 74]| unsafe {
        S::nibble_scales(*block.last_chunk::<8>().expect("8 bytes of scales"))
    };
    let decode = |block: &[u8; 74], scales: &S::BlockScales, ib: usize| {
        let q = |l: usize| u16::from_le_bytes(alone(block, 2 + 2 * (4 * ib + l)));
        let record = block[2 + 8 * ib..10 + 8 * ib]
            .first_chunk::<8>()
            .expect("8 bytes");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::words_at(std::array::from_fn(|l| {
                    &IQ2XS_GRID[usize::from(q(l) & 511)]
                })),
                signs: Some(S::signs(*record, &IQ2_XS_SIGNS)),
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, unpack, decode) }
}

/// A block's parts where its levels are raised by 1: the grid indices, read [`apart`] by its sub-blocks, the scales times
/// 8, and what each of `N` minimums takes off, a level's raise less or plus an eighth.
struct Raised<S: Simd, const N: usize> {
    indices: [u32; 16],
    scales: S::BlockScales,
    minimums: [i16; N],
}

/// [`products`] of blocks with grid indices of 11 bits for levels in {-1, 0, 1}, shifted by an eighth, as `unpack` gives
/// them raised.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn raised<S: Simd, const B: usize, const N: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> Raised<S, N> + Copy,
) {
    let decode = |_: &[u8; B], unpacked: &Raised<S, N>, ib: usize| {
        // SAFETY: each index is 11 bits, within the grid.
        let eight = |index: u32| unsafe { IQ1S_RAISED.get_unchecked(index as usize) };
        let [first, last] = [0, 1].map(|half| apart(&unpacked.indices[2 * ib + half]));
        let words = [first & 0xFFFF, first >> 16, last & 0xFFFF, last >> 16].map(eight);
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let magnitudes = S::words_at(words);
            Weights::<S> {
                // Through memory in scalar code, where products with words in registers stay off vectors.
                magnitudes: if S::SCALAR {
                    *black_box(&magnitudes)
                } else {
                    magnitudes
                },
                signs: None,
                scales: S::scales_of(unpacked.scales, ib),
            }
        }
    };
    let start = |unpacked: &Raised<S, N>, token: &Q8Token, b: usize| {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::less(&unpacked.minimums, &token.sums.as_chunks::<N>().0[b]) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { S::products(row, tokens, out, scale, unpack, decode, start) }
}

/// Products of `IQ1_M` rows: per 8 values, an 11-bit index of levels in {-1, 0, 1} and the sign of
/// an eighth added to them; per 16, a 3-bit scale.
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
    let unpack = |block: &[u8; 56]| {
        let (low, rest) = block
            .split_first_chunk::<32>()
            .expect("32 bytes of indices");
        let (high, words) = rest.split_first_chunk::<16>().expect("16 bytes of nibbles");
        let words = words.first_chunk::<8>().expect("8 bytes of scales");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let (scales, minimums) = S::raised_scales(*words, high);
            Raised::<S, 32> {
                indices: S::indices(low, high),
                scales,
                minimums,
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { raised(row, tokens, out, scale, unpack) }
}

/// A token block's part of a row of blocks of 32 values: its 8 blocks' integer totals `totals`, or `H` totals of each,
/// times their scales of `d`, summed in one order for every kernel.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn scaled_total<const H: usize>(totals: &[[i32; 8]; H], d: &[[f32; 8]; H]) -> f32 {
    // A sum with -0.0 is the other term, bit for bit.
    let mut scaled = [-0.0_f32; 8];
    for (totals, d) in totals.iter().zip(d) {
        for ((scaled, &total), d) in scaled.iter_mut().zip(totals).zip(d) {
            #[expect(clippy::cast_precision_loss, reason = "a total is under 2^19, exact")]
            let total = total as f32;
            *scaled += total * d;
        }
    }
    let pairs: [f32; 4] = std::array::from_fn(|i| scaled[i] + scaled[i + 4]);
    (pairs[0] + pairs[2]) + (pairs[1] + pairs[3])
}

/// How a type's weights lie whose levels are never negative: each is `steps` times its level less `raise`.
#[derive(Clone, Copy)]
struct Lift {
    steps: i8,
    raise: i8,
}

impl Lift {
    /// Levels that are the weights.
    const NONE: Self = Self::by(0);

    /// Levels `raise` above the weights.
    const fn by(raise: i8) -> Self {
        Self { steps: 1, raise }
    }

    /// The weights whose levels are `levels`.
    ///
    /// # Safety
    ///
    /// The CPU has `S`'s instruction set.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn weights<S: Simd>(self, levels: S::Bytes) -> S::Bytes {
        if self.raise == 0 {
            return levels;
        }
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let steps = if self.steps == 2 {
                S::plus(levels, levels)
            } else {
                levels
            };
            S::plus(steps, all::<S>(-self.raise))
        }
    }
}

/// For each of the first `blocks` blocks of `token`, the sums of [`Minimums::Raised`] or [`Minimums::RaisedHalves`], if
/// levels lie above the weights.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn raises<const H: usize>(lift: Option<Lift>, token: &Q8Token, blocks: usize) -> &[[[i16; 8]; H]] {
    if raised_by(lift) == 0 {
        return &[];
    }
    &token.sums.as_chunks::<8>().0.as_chunks::<H>().0[..blocks]
}

/// How far levels lie above the weights.
#[expect(
    clippy::inline_always,
    reason = "is known where its caller is compiled"
)]
#[inline(always)]
const fn raised_by(lift: Option<Lift>) -> i8 {
    match lift {
        Some(Lift { raise, .. }) => raise,
        None => 0,
    }
}

/// Products of rows of blocks of `B` bytes, `N` to 256 values, with levels of `LARGEST` at most: the weights' own, or as
/// `lift` tells.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn scaled_blocks<S: Simd, const B: usize, const N: usize, const LARGEST: u8>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    lift: Option<Lift>,
    // Gives the scale of each 32 of the 256 values.
    scales: impl Fn(&[[u8; B]; N]) -> [f32; 8] + Copy,
    // Gives the levels of a sub-block.
    levels: impl Fn(&[[u8; B]; N], usize) -> S::Bytes + Copy,
) {
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        let scales = move |blocks: &[[u8; B]; N]| [scales(blocks)];
        S::scaled_blocks::<B, N, 1, LARGEST>(row, tokens, out, lift, scales, levels);
    }
}

/// The products of [`scaled_blocks`] of a group of any count of tokens.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn scaled_blocks_of_any<
    S: Simd,
    const B: usize,
    const N: usize,
    const H: usize,
    const LARGEST: u8,
>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scales: impl Fn(&[[u8; B]; N]) -> [[f32; 8]; H],
    weights: impl Fn(&[[u8; B]; N], usize) -> S::Bytes,
) {
    let (spans, _) = row.as_chunks::<B>().0.as_chunks::<N>();
    let mut sums = [0.0_f32; GROUP];
    for (b, blocks) in spans.iter().enumerate() {
        let d = scales(blocks);
        let weights: [S::Bytes; 8] = std::array::from_fn(|ib| weights(blocks, ib));
        for (sum, token) in sums.iter_mut().zip(tokens) {
            let values = &token.values.as_chunks::<SUB>().0.as_chunks::<8>().0[b];
            // SAFETY: the CPU has `S`'s instruction set.
            let total = unsafe {
                let pairs = |ib: usize| S::pairs(weights[ib], S::load(&values[ib]));
                let fours = [
                    S::fours::<LARGEST>([pairs(0), pairs(1), pairs(2), pairs(3)]),
                    S::fours::<LARGEST>([pairs(4), pairs(5), pairs(6), pairs(7)]),
                ];
                S::scaled(fours, None, &[[0; 8]; H], &d)
            };
            *sum += token.scales[b] * total;
        }
    }
    out.copy_from_slice(&sums[..out.len()]);
}

/// The levels of four sub-blocks, their magnitudes and whether any may be negative.
struct Four<S: Simd> {
    levels: [S::Bytes; 4],
    magnitudes: [S::Bytes; 4],
    signed: bool,
}

impl<S: Simd> Four<S> {
    /// # Safety
    ///
    /// The CPU has `S`'s instruction set.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn of(levels: [S::Bytes; 4], signed: bool) -> Self {
        let [a, b, c, d] = levels;
        let magnitudes = if signed {
            // SAFETY: the CPU has `S`'s instruction set.
            unsafe { [S::abs(a), S::abs(b), S::abs(c), S::abs(d)] }
        } else {
            levels
        };
        Four {
            levels,
            magnitudes,
            signed,
        }
    }

    /// The sums of the products with a token's `values`, for levels of `LARGEST` at most.
    ///
    /// # Safety
    ///
    /// The CPU has `S`'s instruction set.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn products<const LARGEST: u8>(&self, values: &[[i8; SUB]; 4]) -> S::Fours {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            S::fours::<LARGEST>([
                self.pairs(0, values),
                self.pairs(1, values),
                self.pairs(2, values),
                self.pairs(3, values),
            ])
        }
    }

    /// The products of sub-block `ib` with a token's `values`, each two neighbours' summed.
    ///
    /// # Safety
    ///
    /// The CPU has `S`'s instruction set.
    #[expect(
        clippy::inline_always,
        reason = "takes on the vector units of its caller"
    )]
    #[inline(always)]
    unsafe fn pairs(&self, ib: usize, values: &[[i8; SUB]; 4]) -> S::Pairs {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let values = S::load(&values[ib]);
            let signed = if self.signed {
                S::sign(values, self.levels[ib])
            } else {
                values
            };
            S::pairs(self.magnitudes[ib], signed)
        }
    }
}

/// The products of [`scaled_blocks`] with `T` tokens, whose sums stay in registers.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn scaled_blocks_of<
    S: Simd,
    const B: usize,
    const N: usize,
    const H: usize,
    const LARGEST: u8,
    const T: usize,
>(
    row: &[u8],
    tokens: &[Q8Token; T],
    lift: Option<Lift>,
    scales: impl Fn(&[[u8; B]; N]) -> [[f32; 8]; H],
    levels: impl Fn(&[[u8; B]; N], usize) -> S::Bytes,
) -> [f32; T] {
    let (spans, _) = row.as_chunks::<B>().0.as_chunks::<N>();
    // Runs `$then` for each token, unrolled so that the sums stay in registers.
    macro_rules! each_token {
        (|$t:ident| $then:expr) => { each_token!(0 1 2 3 4 5 6 7: |$t| $then) };
        ($($at:literal)*: |$t:ident| $then:expr) => {
            $(if $at < T {
                let $t = $at;
                $then;
            })*
        };
    }
    // Cut to the row's spans, so a span's index has one bound for all tokens.
    let values = each(tokens.each_ref(), |t| {
        &t.values.as_chunks::<{ BLOCK / 2 }>().0.as_chunks::<2>().0[..spans.len()]
    });
    let token_scales = each(tokens.each_ref(), |t| &t.scales[..spans.len()]);
    let raises = each(tokens.each_ref(), |t| raises::<H>(lift, t, spans.len()));
    let mut sums = [0.0; T];
    for (b, blocks) in spans.iter().enumerate() {
        let values = each(values, |values| &values[b]);
        let half = |t: usize, half: usize| -> &[[i8; SUB]; 4] {
            values[t][half]
                .as_chunks()
                .0
                .first_chunk()
                .expect("half a block's values")
        };
        let d = scales(blocks);
        // SAFETY: the CPU has `S`'s instruction set, as for each call below.
        let mut firsts = [unsafe { S::no_fours() }; T];
        // Four sub-blocks at a time, as many as leave registers for a token's sums.
        let four = unsafe {
            Four::<S>::of(
                [
                    levels(blocks, 0),
                    levels(blocks, 1),
                    levels(blocks, 2),
                    levels(blocks, 3),
                ],
                lift.is_none(),
            )
        };
        each_token!(|t| firsts[t] = unsafe { four.products::<LARGEST>(half(t, 0)) });
        let four = unsafe {
            Four::<S>::of(
                [
                    levels(blocks, 4),
                    levels(blocks, 5),
                    levels(blocks, 6),
                    levels(blocks, 7),
                ],
                lift.is_none(),
            )
        };
        each_token!(|t| {
            let fours = unsafe { [firsts[t], four.products::<LARGEST>(half(t, 1))] };
            let raises = match raised_by(lift) {
                0 => &[[0; 8]; H],
                _ => &raises[t][b],
            };
            sums[t] += token_scales[t][b] * unsafe { S::scaled(fours, lift, raises, &d) };
        });
    }
    sums
}

/// [`scaled_blocks`] of blocks of `B` bytes and 32 values: `scale` gives a block's scale and `levels` its levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn small_blocks<S: Simd, const B: usize, const LARGEST: u8>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    lift: Option<Lift>,
    scale: impl Fn(&[u8; B]) -> f32 + Copy,
    levels: impl Fn(&[u8; B]) -> S::Bytes + Copy,
) {
    let scales = move |[a, b, c, d, e, f, g, h]: &[[u8; B]; 8]| {
        [
            scale(a),
            scale(b),
            scale(c),
            scale(d),
            scale(e),
            scale(f),
            scale(g),
            scale(h),
        ]
    };
    let levels = move |blocks: &[[u8; B]; 8], ib: usize| levels(&blocks[ib]);
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, B, 8, LARGEST>(row, tokens, out, lift, scales, levels) }
}

/// The 16 bytes of codes that end `block`, after its scale of `B - 16` bytes.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn codes<const B: usize>(block: &[u8; B]) -> &[u8; 16] {
    block.last_chunk().expect("16 bytes of codes")
}

/// [`e8m0_half`] of each exponent.
static E8M0_HALVES: [f32; 256] = {
    let mut halves = [0.0; 256];
    let mut e = 0;
    while e < 256 {
        #[expect(clippy::cast_possible_truncation, reason = "under 256")]
        let exponent = e as u8;
        halves[e] = e8m0_half(exponent);
        e += 1;
    }
    halves
};

/// What the levels of [`MXFP4_RAISED`] lie above those of [`MXFP4_LEVELS`], the largest of them.
const MXFP4_RAISE: i8 = 12;

/// [`MXFP4_LEVELS`], each raised to 0 or more.
static MXFP4_RAISED: [i8; 16] = {
    let mut levels = MXFP4_LEVELS;
    let mut i = 0;
    while i < 16 {
        levels[i] += MXFP4_RAISE;
        i += 1;
    }
    levels
};

/// Products of `MXFP4` rows: per 32 values, an E8M0 exponent and 4-bit codes of signed levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn mxfp4<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 17]| E8M0_HALVES[usize::from(block[0])];
    // SAFETY: the CPU has `S`'s instruction set.
    let levels = |block: &[u8; 17]| unsafe { S::nibble_levels(codes(block), &MXFP4_RAISED) };
    let lift = Lift::by(MXFP4_RAISE);
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { small_blocks::<S, 17, 24>(row, tokens, out, Some(lift), scale, levels) }
}

/// The scale of each sub-block's first 16 values, and of its last, from the `NVFP4` blocks of 256 values.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn nvfp4_scales(blocks: &[[u8; 76]; 2]) -> [[f32; 8]; 2] {
    let [first, second] = each(blocks.each_ref(), |block| {
        let d = f32::from_le_bytes(alone(block, 0));
        each(eight(block, 4), |scale| ue4m3_half(scale) * d)
    });
    let of = |half: usize| {
        std::array::from_fn(|ib| match ib {
            0..4 => first[2 * ib + half],
            _ => second[2 * (ib - 4) + half],
        })
    };
    [of(0), of(1)]
}

/// Products of `NVFP4` rows: [`mxfp4`]'s codes; per 16, a UE4M3 scale in units of the block's f32 one.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn nvfp4<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let levels = |blocks: &[[u8; 76]; 2], ib: usize| {
        let codes = blocks[ib / 4][12 + 16 * (ib % 4)..].first_chunk();
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::nibble_levels(codes.expect("16 bytes of codes"), &MXFP4_RAISED) }
    };
    let lift = Lift::by(MXFP4_RAISE);
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { S::scaled_blocks::<76, 2, 2, 24>(row, tokens, out, Some(lift), nvfp4_scales, levels) }
}

/// Products of `IQ4_NL` rows: per 32 values, an f16 scale and 4-bit codes of signed levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq4_nl<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scale = |block: &[u8; 18]| unsafe { S::first_half(alone(block, 0)) };
    // SAFETY: the CPU has `S`'s instruction set.
    let levels = |block: &[u8; 18]| unsafe { S::nibble_levels(codes(block), &KVALUES_IQ4NL) };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { small_blocks::<S, 18, 127>(row, tokens, out, None, scale, levels) }
}

/// The signed scales of an `IQ4_XS` block's sub-blocks from the 6 bits of each in its `head`, 32 above
/// them: after the block's own scale 2 top bits each, then a low nibble each.
fn iq4_xs_scales(head: [u8; 8]) -> [u8; 8] {
    let head = u64::from_le_bytes(head);
    let mut tops = head >> 16 & 0xFFFF;
    tops = (tops | tops << 24) & 0x0000_00FF_0000_00FF;
    tops = (tops | tops << 12) & 0x000F_000F_000F_000F;
    tops = (tops | tops << 6) & 0x0303_0303_0303_0303;
    let mut nibbles = head >> 32;
    nibbles = (nibbles | nibbles << 16) & 0x0000_FFFF_0000_FFFF;
    nibbles = (nibbles | nibbles << 8) & 0x00FF_00FF_00FF_00FF;
    nibbles = (nibbles | nibbles << 4) & 0x0F0F_0F0F_0F0F_0F0F;
    less_32(nibbles | tops << 4).to_le_bytes()
}

/// Products of `IQ4_XS` rows: [`iq4_nl`]'s codes; per 32, a signed scale, which counts eighths as the
/// sums do.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq4_xs<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 136]| u16_at(block, 0);
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 136]| unsafe { S::sub_scales(iq4_xs_scales(alone::<8>(block, 0))) };
    let decode = |block: &[u8; 136], scales: &S::BlockScales, ib: usize| {
        let codes = block[8 + 16 * ib..]
            .first_chunk::<16>()
            .expect("16 bytes of codes");
        // TODO: raised by 127, pairs of products reach 60,960 and need sums of 32 bits, as VNNI's of four products.
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::nibble_levels(codes, &KVALUES_IQ4NL);
            Weights::<S> {
                magnitudes: S::abs(levels),
                signs: Some(levels),
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, unpack, decode) }
}

/// Adds to each of `out` a token's product with the `minimum` under each block of 32 values of a row.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn plus_minimums<S: Simd, const B: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    minimum: impl Fn(&[u8; B]) -> f32,
) {
    let (spans, _) = row.as_chunks::<B>().0.as_chunks::<{ BLOCK / SUB }>();
    for (b, blocks) in spans.iter().enumerate() {
        let minimums: [f32; 8] = std::array::from_fn(|ib| minimum(&blocks[ib]));
        for (out, token) in out.iter_mut().zip(tokens) {
            // SAFETY: the CPU has `S`'s instruction set.
            let sum = unsafe { S::scaled_sums(&token.sums.as_chunks::<8>().0[b], &minimums) };
            *out += token.scales[b] * sum;
        }
    }
}

/// Products of `Q4_0` rows: per 32 values, an f16 scale and 4-bit levels, 8 above their own.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q4_0<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scale = |block: &[u8; 18]| unsafe { S::first_half(alone(block, 0)) };
    // SAFETY: the CPU has `S`'s instruction set.
    let levels = |block: &[u8; 18]| unsafe { S::split(codes(block)) };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { small_blocks::<S, 18, 15>(row, tokens, out, Some(Lift::by(8)), scale, levels) }
}

/// Products of `Q4_1` rows: per 32 values, an f16 scale, an f16 minimum and 4-bit levels above it.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q4_1<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let half = |block: &[u8; 20], at: usize| unsafe { S::first_half(alone(block, at)) };
    // SAFETY: the CPU has `S`'s instruction set.
    let levels = |block: &[u8; 20]| unsafe { S::split(codes(block)) };
    let scale = |block: &[u8; 20]| half(block, 0);
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        small_blocks::<S, 20, 15>(row, tokens, out, Some(Lift::NONE), scale, levels);
        plus_minimums::<S, _>(row, tokens, out, |block| half(block, 2));
    }
}

/// Products of `Q5_0` rows: those of [`q4_0`] with a fifth bit atop each level, so 16 above its own.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q5_0<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scale = |block: &[u8; 22]| unsafe { S::first_half(alone(block, 0)) };
    // SAFETY: the CPU has `S`'s instruction set.
    let levels =
        |block: &[u8; 22]| unsafe { S::raised(S::split(codes(block)), alone(block, 2), 16) };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { small_blocks::<S, 22, 31>(row, tokens, out, Some(Lift::by(16)), scale, levels) }
}

/// Products of `Q5_1` rows: those of [`q4_1`] with a fifth bit atop each level.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q5_1<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let half = |block: &[u8; 24], at: usize| unsafe { S::first_half(alone(block, at)) };
    // SAFETY: the CPU has `S`'s instruction set.
    let levels =
        |block: &[u8; 24]| unsafe { S::raised(S::split(codes(block)), alone(block, 4), 16) };
    let scale = |block: &[u8; 24]| half(block, 0);
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        small_blocks::<S, 24, 31>(row, tokens, out, Some(Lift::NONE), scale, levels);
        plus_minimums::<S, _>(row, tokens, out, |block| half(block, 2));
    }
}

/// Products of `Q2_0` rows: per 64 values, an f16 scale and 2-bit levels, 1 above their own.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q2_0<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scales = |blocks: &[[u8; 18]; 4]| unsafe {
        twice_each(
            blocks
                .each_ref()
                .map(|block| S::first_half(alone(block, 0))),
        )
    };
    let levels = |blocks: &[[u8; 18]; 4], ib: usize| {
        let codes = eight(&blocks[ib / 2], 2 + 8 * (ib % 2));
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::bit_pairs(codes);
            if S::SCALAR {
                S::plus(levels, all::<S>(-1))
            } else {
                levels
            }
        }
    };
    let lift = (!S::SCALAR).then_some(Lift::by(1));
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 18, 4, 3>(row, tokens, out, lift, scales, levels) }
}

/// Products of `Q8_0` rows: per 32 values, an f16 scale and 8-bit signed levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q8_0<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scale = |block: &[u8; 34]| unsafe { S::first_half(alone(block, 0)) };
    let levels = |block: &[u8; 34]| {
        if S::SCALAR {
            // SAFETY: as below.
            return unsafe { S::load(signed_at(block, 2)) };
        }
        // As words, which the compiler reads in an order that one token's products take 7 to 10% less time by.
        let (words, _) = block[2..].as_chunks::<8>();
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::words(std::array::from_fn(|w| u64::from_le_bytes(words[w]))) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { small_blocks::<S, 34, 128>(row, tokens, out, None, scale, levels) }
}

/// Products of `Q8_F32` rows: per 256 values, an f32 scale and 8-bit signed levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q8_f32<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scales = |[block]: &[[u8; 260]; 1]| {
        let (scale, _) = block.split_first_chunk().expect("a scale and levels");
        [f32::from_le_bytes(*scale); 8]
    };
    let levels = |[block]: &[[u8; 260]; 1], ib: usize| {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::load(signed_at(block, 4 + SUB * ib)) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 260, 1, 128>(row, tokens, out, None, scales, levels) }
}

/// Each of `scales` for two sub-blocks.
const fn twice_each([a, b, c, d]: [f32; 4]) -> [f32; 8] {
    [a, a, b, b, c, c, d, d]
}

/// The sub-blocks' scales of a block that starts `d: f16, scales: [u8; 4]`, in steps of `d * step`.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn quarter_scales<S: Simd>(block: &[u8], step: f32) -> [f32; 8] {
    // SAFETY: the CPU has `S`'s instruction set.
    let d = unsafe { S::first_half(alone(block, 0)) };
    let steps: [u8; 4] = alone(block, 2);
    twice_each(steps.map(|steps| d * (f32::from(steps) * step)))
}

/// Products of `S8_K` rows: per 256 values, an f16 scale, 8 bits of it to each 64, and 8-bit signed levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn s8_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scales = |[block]: &[[u8; 262]; 1]| unsafe { quarter_scales::<S>(block, 1.0 / 255.0) };
    let levels = |[block]: &[[u8; 262]; 1], ib: usize| {
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::load(signed_at(block, 6 + SUB * ib)) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 262, 1, 128>(row, tokens, out, None, scales, levels) }
}

/// `S6_K` levels, 31.5 above their weights' and counted twice under half the scale.
const S6_K_LIFT: Lift = Lift {
    steps: 2,
    raise: 63,
};

/// Products of `S6_K` rows: those of [`s8_k`] with 6-bit levels 31.5 above their weights', their low nibbles
/// in `ql` and two bits in `qh`, taken twice under half the scale.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn s6_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scales = |[block]: &[[u8; 198]; 1]| unsafe { quarter_scales::<S>(block, 0.5 / 255.0) };
    let levels = |[block]: &[[u8; 198]; 1], ib: usize| {
        let low = block[6 + 16 * ib..]
            .first_chunk::<16>()
            .expect("16 bytes of low nibbles");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let high = S::bit_pairs(eight(block, 134 + 8 * ib));
            S::topped(S::nibbles(low), high)
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 198, 1, 63>(row, tokens, out, Some(S6_K_LIFT), scales, levels) }
}

/// `S3_K` levels, 3.5 above their weights' and counted twice under half the scale.
const S3_K_LIFT: Lift = Lift { steps: 2, raise: 7 };

/// Products of `S3_K` rows: those of [`s6_k`] with 3-bit levels 3.5 above their weights', two bits of each in
/// `ql` and one in `qh`.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn s3_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scales = |[block]: &[[u8; 102]; 1]| unsafe { quarter_scales::<S>(block, 0.5 / 255.0) };
    let levels = |[block]: &[[u8; 102]; 1], ib: usize| {
        let tops = *block[70 + 4 * ib..]
            .first_chunk()
            .expect("4 bytes of top bits");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe { S::raised(S::bit_pairs(eight(block, 6 + 8 * ib)), tops, 4) }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 102, 1, 7>(row, tokens, out, Some(S3_K_LIFT), scales, levels) }
}

/// Products of `S2_E8P` rows: those of [`s8_k`] with the magnitudes of eight values from a grid and a sign bit to
/// each.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn s2_e8p<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    let scales = |[block]: &[[u8; 70]; 1]| unsafe { quarter_scales::<S>(block, 1.0 / 255.0) };
    let levels = |[block]: &[[u8; 70]; 1], ib: usize| {
        let record = eight(block, 6 + 8 * ib);
        let index = |w: usize| usize::from(apart(&block[6 + 8 * ib + 2 * w]));
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let magnitudes = S::words_at(std::array::from_fn(|w| &E8P_GRID[index(w)]));
            let weights = S::sign(magnitudes, S::odd_bit_signs(record));
            if S::SCALAR {
                weights
            } else {
                S::plus(weights, all::<S>(4))
            }
        }
    };
    let lift = (!S::SCALAR).then_some(Lift::by(4));
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { scaled_blocks::<S, 70, 1, 8>(row, tokens, out, lift, scales, levels) }
}

/// [`IQ3XXS_GRID`](super::grids::IQ3XXS_GRID) doubled, so that `IQ3_XXS` weights count eighths
/// of the block scale as `IQ2_XXS` weights do.
static IQ3XXS_DOUBLED: [u32; 256] = {
    let mut grid = [0; 256];
    let mut i = 0;
    while i < 256 {
        grid[i] = super::grids::IQ3XXS_GRID[i] * 2;
        i += 1;
    }
    grid
};

/// Products of `IQ3_XXS` rows: per 32 values, eight grid indices and a word of 7-bit sign indices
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
unsafe fn iq3_xxs<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 98]| u16_at(block, 0);
    let decode = |block: &[u8; 98], (): &(), ib: usize| {
        // The 8 bytes ending in the sub-block's word, which ends an `IQ2_XXS` record too.
        let record = block[62 + 4 * ib..70 + 4 * ib]
            .first_chunk::<8>()
            .expect("8 bytes");
        let indices = &block[2 + 8 * ib..10 + 8 * ib];
        let four = |k: usize| &IQ3XXS_DOUBLED[usize::from(apart(&indices[k]))];
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::half_words_at(std::array::from_fn(four)),
                signs: Some(S::signs(*record, &IQ2_XXS_SIGNS)),
                scales: S::record_scale(*record),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, |_| (), decode) }
}

/// Products of `IQ1_S` rows: per 8 values, an 11-bit index of levels in {-1, 0, 1}; per 32, a 3-bit
/// scale and the sign of an eighth added to them.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq1_s<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 50]| u16_at(block, 0);
    let unpack = |block: &[u8; 50]| {
        let (low, words) = block[2..]
            .split_first_chunk::<32>()
            .expect("32 bytes of indices");
        let words = words.first_chunk::<16>().expect("16 bytes of words");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let (scales, minimums) = S::raised_word_scales(words);
            Raised::<S, 8> {
                indices: S::word_indices(low, words),
                scales,
                minimums,
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { raised(row, tokens, out, scale, unpack) }
}

/// [`grids::IQ3S_GRID`](super::grids::IQ3S_GRID) in eighths: each magnitude times 8, at most 120.
static IQ3S_EIGHTHS: [u32; 512] = {
    let mut grid = [0; 512];
    let mut i = 0;
    while i < 512 {
        grid[i] = super::grids::IQ3S_GRID[i] * 8;
        i += 1;
    }
    grid
};

/// Each of the eight nibbles of `four`, the first byte's low nibble first, in both nibbles of a
/// byte of its own.
fn nibbles_doubled(four: [u8; 4]) -> [u8; 8] {
    let mut x = u64::from(u32::from_le_bytes(four));
    x = (x | x << 16) & 0x0000_FFFF_0000_FFFF;
    x = (x | x << 8) & 0x00FF_00FF_00FF_00FF;
    x = (x | x << 4) & 0x0F0F_0F0F_0F0F_0F0F;
    (x * 0x11).to_le_bytes()
}

/// An `IQ3_S` block's parts per [`Simd::nine_bit_indices`] and [`Simd::nibble_scales`], the
/// indices read [`apart`] by its sub-blocks.
struct Iq3s<S: Simd> {
    indices: [u16; 64],
    scales: S::BlockScales,
}

/// Products of `IQ3_S` rows: per 4 values, a grid index topped by a bit of its own; per value, a
/// sign bit; per 32, a 4-bit scale `s`. Weights count eighths, so both halves take the odd scale
/// `2 s + 1`.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq3_s<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 110]| u16_at(block, 0);
    let unpack = |block: &[u8; 110]| {
        let low = block[2..66]
            .first_chunk::<64>()
            .expect("64 bytes of indices");
        let high = *block[66..74]
            .first_chunk::<8>()
            .expect("8 bytes of top bits");
        let scales = *block.last_chunk::<4>().expect("4 bytes of scales");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Iq3s::<S> {
                indices: S::nine_bit_indices(low, high),
                scales: S::nibble_scales(nibbles_doubled(scales)),
            }
        }
    };
    let decode = |block: &[u8; 110], unpacked: &Iq3s<S>, ib: usize| {
        // SAFETY: each index is 9 bits, within the grid.
        let four = |k: usize| unsafe {
            IQ3S_EIGHTHS.get_unchecked(usize::from(apart(&unpacked.indices[8 * ib + k])))
        };
        let signs = block[74 + 4 * ib..78 + 4 * ib]
            .first_chunk::<4>()
            .expect("4 bytes");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::half_words_at(std::array::from_fn(four)),
                signs: Some(S::bit_signs(*signs)),
                scales: S::scales_of(unpacked.scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, unpack, decode) }
}

/// Products of `IQ2_S` rows: per 8 values, a 10-bit grid index, its low byte in `qs` and two bits
/// in `qh`, and a byte of signs; per 16, a 4-bit scale.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn iq2_s<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 82]| u16_at(block, 0);
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 82]| unsafe {
        S::nibble_scales(*block.last_chunk::<8>().expect("8 bytes of scales"))
    };
    let decode = |block: &[u8; 82], scales: &S::BlockScales, ib: usize| {
        let (low, high) = (
            alone::<4>(block, 2 + 4 * ib),
            usize::from(apart(&block[66 + ib])),
        );
        let index = |l: usize| usize::from(low[l]) | (high << (8 - 2 * l) & 0x300);
        let signs = alone(block, 34 + 4 * ib);
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            Weights::<S> {
                magnitudes: S::words_at(std::array::from_fn(|l| {
                    &super::grids::IQ2S_GRID[index(l)]
                })),
                signs: Some(S::bit_signs(signs)),
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { products(row, tokens, out, scale, unpack, decode) }
}

/// Products of `Q6_K` rows: per value, a 6-bit level, its low nibble in `ql` and two bits in `qh`;
/// per 16, a signed 8-bit scale, which counts eighths as the sums do.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q6_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 210]| u16_at(block, 208);
    let unpack = |block: &[u8; 210]| {
        let scales = block[192..208]
            .first_chunk::<16>()
            .expect("16 bytes of scales");
        // SAFETY: the CPU has `S`'s instruction set.
        ((), unsafe { S::byte_scales(scales) })
    };
    let levels = |block: &[u8; 210], (): &(), ib: usize| {
        // Each half of the block holds four sub-blocks: two in the low nibbles, two in the high.
        let (half, quarter) = (ib / 4, ib % 4);
        let low = block[64 * half + 32 * (quarter % 2)..]
            .first_chunk::<SUB>()
            .expect("32 bytes of low nibbles");
        let high = block[128 + 32 * half..]
            .first_chunk::<SUB>()
            .expect("32 bytes of high bits");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            S::topped(
                S::bits(low, 4 * (quarter / 2), 0xF),
                S::bits(high, 2 * quarter, 3),
            )
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { lifted_products::<S, 32, _, _>(row, tokens, out, scale, unpack, levels) }
}

/// Per sub-block, the 6-bit scale and the 6-bit minimum packed in `q`: the first four's in a byte
/// each, the others' low nibbles in the last four bytes and their top bits atop the first eight.
fn scales_and_minimums(q: [u8; 12]) -> [[u8; 8]; 2] {
    let word = |i: usize| u32::from_le_bytes([q[i], q[i + 1], q[i + 2], q[i + 3]]);
    let (sixes, nibbles, pairs) = (0x3F3F_3F3F, 0x0F0F_0F0F, 0x0303_0303);
    let eight = |firsts: u32, lasts: u32| {
        let lasts = lasts & nibbles | (firsts >> 6 & pairs) << 4;
        (u64::from(firsts & sixes) | u64::from(lasts) << 32).to_le_bytes()
    };
    [eight(word(0), word(8)), eight(word(4), word(8) >> 4)]
}

/// Takes from each of `out` a token's product with the row's minimums, `N` to a block, which
/// `minimums` gives with their f16 unit.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn less_minimums<S: Simd, const B: usize, const N: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    minimums: impl Fn(&[u8; B]) -> (u16, [u8; N]),
) {
    // TODO: a loop for each of 2 to 4 tokens: 5 to 11% less on rows of 4,096, up to 5% more on 768.
    let (blocks, _) = row.as_chunks::<B>();
    for (b, block) in blocks.iter().enumerate() {
        let (unit, minimums) = minimums(block);
        // SAFETY: the CPU has `S`'s instruction set.
        let unit = unsafe { S::half(unit) };
        let minimums = each(minimums, i16::from);
        for (out, token) in out.iter_mut().zip(tokens) {
            // SAFETY: the CPU has `S`'s instruction set.
            let less = unsafe { S::sum(S::less(&minimums, &token.sums.as_chunks::<N>().0[b])) };
            add_block(out, -unit, token.scales[b], -less);
        }
    }
}

/// Products of `Q2_K` rows: per value, a 2-bit level; per 16, a 4-bit scale, which counts eighths as
/// the sums do, and a 4-bit minimum under the levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q2_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let packed = |block: &[u8; 84]| *block.first_chunk::<16>().expect("16 bytes of scales");
    let minimums = |block: &[u8; 84]| (u16_at(block, 82), packed(block).map(|b| b >> 4));
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 84]| unsafe { S::byte_scales(&packed(block).map(|b| b & 0xF)) };
    let decode = |block: &[u8; 84], scales: &S::BlockScales, ib: usize| {
        let four = block[16 + 32 * (ib / 4)..]
            .first_chunk::<SUB>()
            .expect("32 bytes of levels");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::bits(four, 2 * (ib % 4), 3);
            Weights::<S> {
                magnitudes: levels,
                signs: None,
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        products(row, tokens, out, |block| u16_at(block, 80), unpack, decode);
        less_minimums::<S, _, _>(row, tokens, out, minimums);
    }
}

/// Each byte of `sixes`, at most 63, less 32.
fn less_32(sixes: u64) -> u64 {
    // The top bit set in each byte keeps its subtraction within it.
    ((sixes | 0x8080_8080_8080_8080) - 0x2020_2020_2020_2020) ^ 0x8080_8080_8080_8080
}

/// The signed scales of a `Q3_K` block's 16 sub-blocks of 16 values from the 6 bits of each packed in
/// `q`, 32 above them: the low nibbles in the first eight bytes, the top bits in the last four.
fn scales_less_32(q: [u8; 12]) -> [u8; 16] {
    let nibbles = u64::from_le_bytes(*q.first_chunk().expect("8 bytes of nibbles"));
    let tops = u32::from_le_bytes(*q.last_chunk().expect("4 bytes of top bits"));
    let eight = |nibbles: u64, tops: u32| {
        let pairs = u64::from(tops & 0x0303_0303) | u64::from(tops >> 2 & 0x0303_0303) << 32;
        less_32(nibbles & 0x0F0F_0F0F_0F0F_0F0F | pairs << 4)
    };
    let (first, second) = (eight(nibbles, tops), eight(nibbles >> 4, tops >> 4));
    (u128::from(first) | u128::from(second) << 64).to_le_bytes()
}

/// Products of `Q3_K` rows: per value, a 3-bit level 4 above its weight's, two bits as `Q2_K`'s and
/// its top one in `hmask`; per 16, a signed scale, which counts eighths as the sums do.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q3_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let scale = |block: &[u8; 110]| u16_at(block, 108);
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 110]| {
        ((), unsafe {
            S::byte_scales(&scales_less_32(alone::<12>(block, 96)))
        })
    };
    let levels = |block: &[u8; 110], (): &(), ib: usize| {
        let tops = block.first_chunk::<SUB>().expect("32 bytes of top bits");
        let four = block[32 + 32 * (ib / 4)..]
            .first_chunk::<SUB>()
            .expect("32 bytes of low bits");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let twice = |bytes| S::plus(bytes, bytes);
            S::plus(
                S::bits(four, 2 * (ib % 4), 3),
                twice(twice(S::bits(tops, ib, 1))),
            )
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { lifted_products::<S, 4, _, _>(row, tokens, out, scale, unpack, levels) }
}

/// Products of `Q4_K` rows: per value, a 4-bit level; per 32, a 6-bit scale, which counts eighths
/// as the sums do, and a 6-bit minimum under the levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q4_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let packed = |block: &[u8; 144]| alone::<12>(block, 4);
    let minimums = |block: &[u8; 144]| {
        let [_, minimums] = scales_and_minimums(packed(block));
        (u16_at(block, 2), minimums)
    };
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 144]| unsafe {
        let [scales, _] = scales_and_minimums(packed(block));
        S::sub_scales(scales)
    };
    let decode = |block: &[u8; 144], scales: &S::BlockScales, ib: usize| {
        let low = block[16 + 32 * (ib / 2)..]
            .first_chunk::<SUB>()
            .expect("32 bytes of levels");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::bits(low, 4 * (ib % 2), 0xF);
            Weights::<S> {
                magnitudes: levels,
                signs: None,
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        products(row, tokens, out, |block| u16_at(block, 0), unpack, decode);
        less_minimums::<S, _, _>(row, tokens, out, minimums);
    }
}

/// Products of `Q5_K` rows: those of [`q4_k`] with a fifth bit atop each level, a byte of `qh`
/// holding one for each of eight values 32 apart.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn q5_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    let packed = |block: &[u8; 176]| alone::<12>(block, 4);
    let minimums = |block: &[u8; 176]| {
        let [_, minimums] = scales_and_minimums(packed(block));
        (u16_at(block, 2), minimums)
    };
    // SAFETY: the CPU has `S`'s instruction set.
    let unpack = |block: &[u8; 176]| unsafe {
        let [scales, _] = scales_and_minimums(packed(block));
        S::sub_scales(scales)
    };
    let decode = |block: &[u8; 176], scales: &S::BlockScales, ib: usize| {
        let high = block[16..]
            .first_chunk::<SUB>()
            .expect("32 bytes of fifth bits");
        let low = block[48 + 32 * (ib / 2)..]
            .first_chunk::<SUB>()
            .expect("32 bytes of levels");
        // SAFETY: the CPU has `S`'s instruction set.
        unsafe {
            let levels = S::topped(S::bits(low, 4 * (ib % 2), 0xF), S::bits(high, ib, 1));
            Weights::<S> {
                magnitudes: levels,
                signs: None,
                scales: S::scales_of(*scales, ib),
            }
        }
    };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        products(row, tokens, out, |block| u16_at(block, 0), unpack, decode);
        less_minimums::<S, _, _>(row, tokens, out, minimums);
    }
}

/// Products of rows of blocks of `B` bytes whose values name one of `LEVELS` levels by a trellis; per 32, a scale and
/// a minimum under the levels.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn trellis_coded<S: Simd, const B: usize, const LEVELS: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
) {
    // TODO: take the numbers of all 256 values at once: one token's rows take 4 to 5 times as long as Q4_K's.
    let scales = |[block]: &[[u8; B]; 1]| trellis::scales::<LEVELS>(block);
    // SAFETY: the CPU has `S`'s instruction set.
    let levels = |[block]: &[[u8; B]; 1], ib: usize| unsafe { S::named::<LEVELS>(block, ib) };
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe {
        scaled_blocks::<S, B, 1, 127>(row, tokens, out, Some(Lift::NONE), scales, levels);
        less_trellis_minimums::<S, B, LEVELS>(row, tokens, out);
    }
}

/// Takes from each of `out` a token's product with what the levels of [`trellis_coded`] rows lie above.
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn less_trellis_minimums<S: Simd, const B: usize, const LEVELS: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
) {
    for (b, block) in row.as_chunks::<B>().0.iter().enumerate() {
        let minimums = trellis::minimums::<LEVELS>(block, &trellis::scales::<LEVELS>(block));
        for (out, token) in out.iter_mut().zip(tokens) {
            // SAFETY: the CPU has `S`'s instruction set.
            let sum = unsafe { S::scaled_sums(&token.sums.as_chunks::<8>().0[b], &minimums) };
            *out -= token.scales[b] * sum;
        }
    }
}

/// Products of `T4_K` rows, by [`trellis_coded`].
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn t4_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { trellis_coded::<S, 176, 32>(row, tokens, out) }
}

/// Products of `T5_K` rows, by [`trellis_coded`].
///
/// # Safety
///
/// The CPU has `S`'s instruction set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn t5_k<S: Simd>(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
    // SAFETY: the CPU has `S`'s instruction set.
    unsafe { trellis_coded::<S, 240, 64>(row, tokens, out) }
}

/// `$product`, compiled with `$features`: one token compiled apart, so its constants stay in registers.
macro_rules! integers {
    (#[$features:meta] $($product:tt)+) => {{
        #[$features]
        unsafe fn one(row: &[u8], token: &Q8Token, out: &mut f32) {
            use std::slice::{from_mut, from_ref};
            // SAFETY: compiled with the instruction set the operations use.
            unsafe { $($product)+(row, from_ref(token), from_mut(out)) }
        }
        #[$features]
        unsafe fn several(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
            // SAFETY: compiled with the instruction set the operations use.
            unsafe { $($product)+(row, tokens, out) }
        }
        // SAFETY: `forms` hands these out only where the CPU has the instruction set.
        |row, tokens, out| unsafe {
            if let ([token], [out]) = (tokens, &mut *out) {
                one(row, token, out);
            } else {
                several(row, tokens, out);
            }
        }
    }};
}
use integers;

/// The integer product of each type in `$simd`'s operations, compiled with `$features`.
macro_rules! products_in {
    (#[$features:meta] $simd:ident) => {
        products_in!(#[$features] $simd: IQ2_XXS IQ2_XS IQ1_M Q2_K Q3_K Q4_K Q5_K Q6_K IQ3_XXS IQ1_S IQ3_S
            IQ2_S IQ4_XS Q8_0 MXFP4 NVFP4 IQ4_NL Q4_0 Q4_1 Q5_0 Q5_1 Q2_0 S8_K S6_K S3_K S2_E8P Q8_F32
            T4_K T5_K);
    };
    (#[$features:meta] $simd:ident: $($kind:ident)*) => {
        pastey::paste! {
            /// The integer product for rows of `kind`, if they hold levels.
            pub(super) fn product(kind: WeightType) -> Option<Product> {
                let product: Product = match kind {
                    WeightType::F32 | WeightType::F16 | WeightType::BF16 | WeightType::MXFP8 | WeightType::HC8 => {
                        return None;
                    }
                    $(WeightType::$kind => integers!(#[$features] super::[<$kind:lower>]::<$simd>),)*
                };
                Some(product)
            }
        }
    };
}
use products_in;

#[cfg(test)]
mod speeds;
#[cfg(test)]
mod tests;
