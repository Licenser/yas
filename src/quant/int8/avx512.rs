//! The integer products in 512-bit vectors, two sub-blocks' weights side by side in one.

mod decoded;

use super::as_avx2::{as_avx2, decoding_as_avx2};
use super::avx2::{Avx2, scaled_halves};
use super::{
    BLOCK, Lift, Minimums, Product, Q8Token, SUB, Signs, Simd, Weights, add_block, each, integers,
    quantized, raised_by, raises,
};
use crate::quant::WeightType;
use std::arch::x86_64::{
    __m256i, __m512i, __mmask64, _mm_add_epi32, _mm_storeu_si128, _mm256_add_epi32,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_permute2x128_si256,
    _mm256_permutevar8x32_epi32, _mm256_setr_epi32, _mm256_setzero_si256, _mm512_abs_epi8,
    _mm512_add_epi32, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_dpbusd_epi32,
    _mm512_dpwssd_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_loadu_si512,
    _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_mask_sub_epi8, _mm512_movepi8_mask,
    _mm512_reduce_add_epi32, _mm512_set1_epi16, _mm512_setzero_si512, _mm512_unpackhi_epi32,
    _mm512_unpackhi_epi64, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_zextsi256_si512,
};

/// AVX-512 with its instructions for bytes and words, and `VNNI` ones where that is set. `GROUP` tokens at most
/// share the decoded weights.
pub(super) struct Avx512<const VNNI: bool, const GROUP: usize>;

/// Tokens that share the decoded weights at most, unless they come by 16.
const EIGHT: usize = 8;

/// Tokens whose sums the 32 registers hold beside the weights.
const SIXTEEN: usize = 16;

/// The values of two sub-blocks.
const TWO: usize = 2 * SUB;

/// Two sub-blocks' weights.
struct Two {
    levels: Levels,
    /// The scale of each half of a sub-block, in eighths, at each two of its values.
    scales: __m512i,
}

/// Two sub-blocks' levels.
#[derive(Clone, Copy)]
struct Levels {
    magnitudes: __m512i,
    /// Which are negative.
    negative: __mmask64,
}

impl Levels {
    /// The levels whose signed bytes are `levels`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn of(levels: __m512i) -> Self {
        Self {
            magnitudes: _mm512_abs_epi8(levels),
            negative: _mm512_movepi8_mask(levels),
        }
    }

    /// Levels none of which is negative.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn unsigned(magnitudes: __m512i) -> Self {
        Self {
            magnitudes,
            negative: 0,
        }
    }

    /// `values`, negated where the level is negative. `signed` tells whether any may be.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn signed(self, values: &[i8; TWO], signed: bool) -> __m512i {
        // SAFETY: `values` holds the 64 bytes read.
        let values = unsafe { _mm512_loadu_si512(values.as_ptr().cast()) };
        if signed {
            _mm512_mask_sub_epi8(values, self.negative, _mm512_setzero_si512(), values)
        } else {
            values
        }
    }
}

/// `first` and then `second`.
#[inline]
#[target_feature(enable = "avx512f")]
fn both(first: __m256i, second: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(first), second)
}

/// Two sub-blocks that were decoded apart.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn joined<const VNNI: bool, const GROUP: usize>(
    first: &Weights<Avx512<VNNI, GROUP>>,
    second: &Weights<Avx512<VNNI, GROUP>>,
) -> Two {
    Two {
        levels: Levels {
            magnitudes: both(first.magnitudes, second.magnitudes),
            negative: (first.signs.zip(second.signs)).map_or(0, |(first, second)| {
                _mm512_movepi8_mask(both(first, second))
            }),
        },
        scales: both(first.scales, second.scales),
    }
}

/// Gives sub-blocks `2 at` and `2 at + 1` as `decode` gives each. The closure has the features of this function.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,f16c,fma")]
fn two_by_two<const VNNI: bool, const GROUP: usize, const B: usize, U>(
    decode: impl Fn(&[u8; B], &U, usize) -> Weights<Avx512<VNNI, GROUP>> + Copy,
) -> impl Fn(&[u8; B], &U, usize) -> Two + Copy {
    move |block, unpacked, at| {
        joined(
            &decode(block, unpacked, 2 * at),
            &decode(block, unpacked, 2 * at + 1),
        )
    }
}

/// [`two_by_two`] of the levels of a span's sub-blocks. `signed` tells whether any may be negative.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,f16c,fma")]
fn levels_two_by_two<const B: usize, const N: usize>(
    signed: bool,
    levels: impl Fn(&[[u8; B]; N], usize) -> __m256i + Copy,
) -> impl Fn(&[[u8; B]; N]) -> [Levels; 4] + Copy {
    move |blocks| {
        each_two(|at| {
            let levels = both(levels(blocks, 2 * at), levels(blocks, 2 * at + 1));
            if signed {
                Levels::of(levels)
            } else {
                Levels::unsigned(levels)
            }
        })
    }
}

/// `total` plus the products of `magnitudes` with `values`, each half of a sub-block times its scale. A pair of
/// products is 128 times 128 twice at most and never positive there, so it fits 16 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn add(total: __m512i, magnitudes: __m512i, values: __m512i, scales: __m512i) -> __m512i {
    let pairs = _mm512_maddubs_epi16(magnitudes, values);
    _mm512_add_epi32(total, _mm512_madd_epi16(pairs, scales))
}

// TODO: raised levels would save `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S` the signs per token here, as the
// sums' start costs nothing more where the total is added in one instruction; time it on a CPU with VNNI.
/// [`add`], its second step in one instruction.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn add_vnni(total: __m512i, magnitudes: __m512i, values: __m512i, scales: __m512i) -> __m512i {
    _mm512_dpwssd_epi32(total, _mm512_maddubs_epi16(magnitudes, values), scales)
}

/// The products of `magnitudes` with `values`, each four neighbours' summed.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn quads(magnitudes: __m512i, values: __m512i) -> __m512i {
    let pairs = _mm512_maddubs_epi16(magnitudes, values);
    _mm512_madd_epi16(pairs, _mm512_set1_epi16(1))
}

// TODO: no sum saturates here, so `Q8_0`, `Q8_F32` and `S8_K` raised by 128 and `IQ4_NL` by 127 would fit, without
// magnitudes and signs; time it on a CPU with VNNI.
/// [`quads`] in one instruction.
#[inline]
#[target_feature(enable = "avx512f,avx512vnni")]
fn quads_vnni(magnitudes: __m512i, values: __m512i) -> __m512i {
    _mm512_dpbusd_epi32(_mm512_setzero_si512(), magnitudes, values)
}

/// In each 128 bits, the sums there of `a`, `b`, `c` and `d`.
#[inline]
#[target_feature(enable = "avx512f")]
fn four_sums([a, b, c, d]: [__m512i; 4]) -> __m512i {
    let first = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    let last = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    _mm512_add_epi32(
        _mm512_unpacklo_epi64(first, last),
        _mm512_unpackhi_epi64(first, last),
    )
}

/// The sum of each of `totals`.
#[inline]
#[target_feature(enable = "avx512f")]
fn sums<const N: usize>(totals: [__m512i; N]) -> [i32; N] {
    let mut sums = [0; N];
    let (fours, rest) = totals.as_chunks::<4>();
    let (firsts, lasts) = sums.as_chunks_mut::<4>();
    for (four, sums) in fours.iter().zip(firsts) {
        let lanes = four_sums(*four);
        let halves = _mm256_add_epi32(
            _mm512_castsi512_si256(lanes),
            _mm512_extracti64x4_epi64::<1>(lanes),
        );
        let four = _mm_add_epi32(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256::<1>(halves),
        );
        // SAFETY: the sums are as many as the vector holds.
        unsafe { _mm_storeu_si128(sums.as_mut_ptr().cast(), four) };
    }
    for (total, sum) in rest.iter().zip(lasts) {
        *sum = _mm512_reduce_add_epi32(*total);
    }
    sums
}

/// [`Simd::scaled`] of eight sub-blocks, whose products are summed in part in `quads`, two sub-blocks' in each.
#[inline]
#[target_feature(enable = "avx512f")]
fn scaled_quads<const H: usize>(
    quads: [__m512i; 4],
    lift: Option<Lift>,
    raises: &[[i16; 8]; H],
    d: &[[f32; 8]; H],
) -> f32 {
    let lanes = four_sums(quads);
    let (firsts, seconds) = (
        _mm512_castsi512_si256(lanes),
        _mm512_extracti64x4_epi64::<1>(lanes),
    );
    // Each of the first of each two sub-blocks, then of the second of each: their first 16 values, and their last.
    let halves = [
        _mm256_permute2x128_si256::<0x20>(firsts, seconds),
        _mm256_permute2x128_si256::<0x31>(firsts, seconds),
    ];
    let of_halves = if H == 1 {
        [_mm256_add_epi32(halves[0], halves[1]); 2]
    } else {
        halves
    };
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let [first, last] = of_halves;
    let in_order = [
        _mm256_permutevar8x32_epi32(first, order),
        _mm256_permutevar8x32_epi32(last, order),
    ];
    scaled_halves(in_order, lift, raises, d)
}

impl<const VNNI: bool, const GROUP: usize> Simd for Avx512<VNNI, GROUP> {
    type Total = __m256i;
    type Pairs = __m256i;
    type Fours = __m256i;

    decoding_as_avx2!();

    as_avx2! {
        zero() -> __m256i;
        add(total: __m256i, magnitudes: __m256i, values: __m256i, scales: __m256i) -> __m256i;
        sum(total: __m256i) -> i32;
        pairs(magnitudes: __m256i, values: __m256i) -> __m256i;
        no_fours() -> __m256i;
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scaled<const H: usize>(
        fours: [__m256i; 2],
        lift: Option<Lift>,
        raises: &[[i16; 8]; H],
        d: &[[f32; 8]; H],
    ) -> f32 {
        // SAFETY: the CPU has AVX2.
        unsafe { Avx2::scaled(fours, lift, raises, d) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fours<const LARGEST: u8>(pairs: [__m256i; 4]) -> __m256i {
        // SAFETY: the CPU has AVX2.
        unsafe { Avx2::fours::<LARGEST>(pairs) }
    }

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
        start: impl Fn(&U, &Q8Token, usize) -> __m256i + Copy,
    ) {
        // SAFETY: the CPU has AVX-512, with VNNI where that is set.
        unsafe {
            let decode = two_by_two(decode);
            products_above::<VNNI, GROUP, true, B, U>(
                row, tokens, out, scale, unpack, decode, start,
            );
        }
    }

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
        levels: impl Fn(&[[u8; B]; N], usize) -> __m256i + Copy,
    ) {
        // SAFETY: the CPU has AVX-512, with VNNI where that is set.
        unsafe {
            let levels = levels_two_by_two(lift.is_none(), levels);
            blocks_of_halves::<VNNI, GROUP, B, N, H>(row, tokens, out, lift, scales, levels);
        }
    }
}

/// [`super::products`] by weights that `decode` gives for two sub-blocks at once. `SIGNED` tells whether any may be
/// negative.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products<const VNNI: bool, const GROUP: usize, const SIGNED: bool, const B: usize, U>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> U + Copy,
    decode: impl Fn(&[u8; B], &U, usize) -> Two + Copy,
) {
    // SAFETY: the CPU has the instruction sets.
    unsafe {
        products_above::<VNNI, GROUP, SIGNED, B, U>(
            row,
            tokens,
            out,
            scale,
            unpack,
            decode,
            |_, _, _| _mm256_setzero_si256(),
        );
    }
}

/// [`products`] with each total of a token's block from what `start` gives on.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products_above<
    const VNNI: bool,
    const GROUP: usize,
    const SIGNED: bool,
    const B: usize,
    U,
>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> U + Copy,
    decode: impl Fn(&[u8; B], &U, usize) -> Two + Copy,
    start: impl Fn(&U, &Q8Token, usize) -> __m256i + Copy,
) {
    for (tokens, out) in tokens.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        // A loop for each count, so that the sums stay in registers.
        macro_rules! of {
            ($($n:literal)*) => {
                match tokens.len() {
                    $($n if ($n == SIXTEEN) == (GROUP == SIXTEEN) => {
                        let tokens = tokens.first_chunk::<$n>().expect("a group's tokens");
                        // SAFETY: the CPU has the instruction sets.
                        let sums = unsafe {
                            products_of::<VNNI, SIGNED, B, U, $n>(row, tokens, scale, unpack, decode, start)
                        };
                        out.copy_from_slice(&sums);
                    })*
                    count => unreachable!("groups of {GROUP} tokens, not {count}"),
                }
            };
        }
        of!(1 2 3 4 5 6 7 8 16);
    }
}

/// The [`products`] of `row` with `N` tokens.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn products_of<const VNNI: bool, const SIGNED: bool, const B: usize, U, const N: usize>(
    row: &[u8],
    tokens: &[Q8Token; N],
    scale: impl Fn(&[u8; B]) -> u16,
    unpack: impl Fn(&[u8; B]) -> U,
    decode: impl Fn(&[u8; B], &U, usize) -> Two,
    start: impl Fn(&U, &Q8Token, usize) -> __m256i,
) -> [f32; N] {
    let (blocks, _) = row.as_chunks::<B>();
    // Cut to the row's blocks, so a block's index has one bound for all tokens.
    let values = each(tokens.each_ref(), |t| {
        &t.values.as_chunks::<BLOCK>().0[..blocks.len()]
    });
    let scales = each(tokens.each_ref(), |t| &t.scales[..blocks.len()]);
    let mut out = [0.0; N];
    for (b, block) in blocks.iter().enumerate() {
        let values = each(values, |values| values[b].as_chunks::<TWO>().0);
        let scales = each(scales, |scales| &scales[b]);
        let unpacked = unpack(block);
        // SAFETY: the CPU has the instruction sets, as for each call below.
        let mut totals = [unsafe { _mm512_setzero_si512() }; N];
        // A loop is inlined, which an array's `map` may not be.
        for (total, token) in totals.iter_mut().zip(tokens) {
            *total = unsafe { _mm512_zextsi256_si512(start(&unpacked, token, b)) };
        }
        // Written out, so that each two sub-blocks' offsets are constants.
        macro_rules! twos {
            ($($at:literal)*) => {$(
                let Two { levels, scales } = decode(block, &unpacked, $at);
                for (total, values) in totals.iter_mut().zip(values) {
                    *total = unsafe {
                        let signed = levels.signed(&values[$at], SIGNED);
                        if VNNI {
                            add_vnni(*total, levels.magnitudes, signed, scales)
                        } else {
                            add(*total, levels.magnitudes, signed, scales)
                        }
                    };
                }
            )*};
        }
        twos!(0 1 2 3);
        let d = unsafe { Avx2::half(scale(block)) };
        let totals = unsafe { sums(totals) };
        for ((out, total), scale) in out.iter_mut().zip(totals).zip(scales) {
            add_block(out, d, *scale, total);
        }
    }
    each(out, |sum| sum * 0.125)
}

/// What `of` gives for each two of a block's sub-blocks.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn each_two(of: impl Fn(usize) -> Levels) -> [Levels; 4] {
    [of(0), of(1), of(2), of(3)]
}

/// [`super::scaled_blocks`] by levels that `levels` gives for each two of a span's sub-blocks.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn scaled_blocks<const VNNI: bool, const GROUP: usize, const B: usize, const N: usize>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    lift: Option<Lift>,
    scales: impl Fn(&[[u8; B]; N]) -> [f32; 8] + Copy,
    levels: impl Fn(&[[u8; B]; N]) -> [Levels; 4] + Copy,
) {
    let scales = move |blocks: &[[u8; B]; N]| [scales(blocks)];
    // SAFETY: the CPU has the instruction sets.
    unsafe {
        blocks_of_halves::<VNNI, GROUP, B, N, 1>(row, tokens, out, lift, scales, levels);
    }
}

/// [`scaled_blocks`] with `H` scales for each sub-block.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn blocks_of_halves<
    const VNNI: bool,
    const GROUP: usize,
    const B: usize,
    const N: usize,
    const H: usize,
>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    lift: Option<Lift>,
    scales: impl Fn(&[[u8; B]; N]) -> [[f32; 8]; H] + Copy,
    levels: impl Fn(&[[u8; B]; N]) -> [Levels; 4] + Copy,
) {
    let (spans, _) = row.as_chunks::<B>().0.as_chunks::<N>();
    for (tokens, out) in tokens.chunks(GROUP).zip(out.chunks_mut(GROUP)) {
        out.fill(0.0);
        for (b, blocks) in spans.iter().enumerate() {
            let d = scales(blocks);
            let levels = levels(blocks);
            for (sum, token) in out.iter_mut().zip(tokens) {
                let values = token.values.as_chunks::<BLOCK>().0[b].as_chunks::<TWO>().0;
                let quads = |at: usize| {
                    // SAFETY: the CPU has the instruction sets.
                    unsafe {
                        let signed = levels[at].signed(&values[at], lift.is_none());
                        if VNNI {
                            quads_vnni(levels[at].magnitudes, signed)
                        } else {
                            quads(levels[at].magnitudes, signed)
                        }
                    }
                };
                let raises = match raised_by(lift) {
                    0 => &[[0; 8]; H],
                    _ => &raises(lift, token, spans.len())[b],
                };
                let quads = [quads(0), quads(1), quads(2), quads(3)];
                // SAFETY: the CPU has AVX-512.
                *sum += token.scales[b] * unsafe { scaled_quads(quads, lift, raises, &d) };
            }
        }
    }
}

/// The integer products in `$set` of rows of `$kind`, compiled with `$features`, with VNNI where `$vnni` is true; none of
/// `$others`.
macro_rules! products_in_512 {
    (
        #[$features:meta]
        $set:ident: $vnni:literal, $($kind:ident by $product:ident)*, none of $others:pat
    ) => {
        pub(super) mod $set {
            use super::{EIGHT, Product, Q8Token, SIXTEEN, WeightType, decoded, integers};

            /// The integer product for rows of `kind`, if it has one here.
            pub(in crate::quant::int8) fn product(kind: WeightType) -> Option<Product> {
                Some(match kind {
                    $(WeightType::$kind => $kind,)*
                    $others => return None,
                })
            }

            /// [`product`] with each 16 tokens sharing the decoded weights, for the tokens left over as there.
            pub(in crate::quant::int8) fn sixteens(kind: WeightType) -> Option<Product> {
                Some(match kind {
                    $(WeightType::$kind => {
                        #[$features]
                        unsafe fn sixteens(row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
                            // SAFETY: compiled with the instruction sets.
                            unsafe { decoded::$product::<$vnni, SIXTEEN>(row, tokens, out) }
                        }
                        |row, tokens, out| {
                            let whole = tokens.len() - tokens.len() % SIXTEEN;
                            let (tokens, rest) = tokens.split_at(whole);
                            let (out, last) = out.split_at_mut(whole);
                            // SAFETY: `forms` hands these out only where the CPU has the instruction sets.
                            unsafe { sixteens(row, tokens, out) };
                            if !rest.is_empty() {
                                $kind(row, rest, last);
                            }
                        }
                    })*
                    $others => return None,
                })
            }

            $(const $kind: Product =
                integers!(#[$features] decoded::$product::<$vnni, EIGHT>);)*
        }
    };
}

/// [`products_in_512`] for each type of weights that holds levels.
macro_rules! all_products_in_512 {
    (#[$features:meta] $set:ident: $vnni:literal) => {
        products_in_512!(
            #[$features]
            $set: $vnni,
            IQ2_XXS by iq2_xxs IQ2_XS by iq2_xs IQ1_M by iq1_m Q2_K by q2_k Q3_K by q3_k Q4_K by q4_k Q5_K by q5_k
            Q6_K by q6_k IQ3_XXS by iq3_xxs IQ1_S by iq1_s IQ3_S by iq3_s IQ2_S by iq2_s IQ4_XS by iq4_xs Q8_0 by q8_0
            MXFP4 by mxfp4 NVFP4 by nvfp4 IQ4_NL by iq4_nl Q4_0 by q4_0 Q4_1 by q4_1 Q5_0 by q5_0 Q5_1 by q5_1
            Q2_0 by q2_0 S8_K by s8_k S6_K by s6_k S3_K by s3_k S2_E8P by s2_e8p Q8_F32 by q8_f32 T4_K by t4_k
            T5_K by t5_k,
            none of WeightType::F32 | WeightType::F16 | WeightType::BF16 | WeightType::MXFP8 | WeightType::HC8
        );
    };
}

all_products_in_512!(
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,f16c,fma")]
    plain: false
);

all_products_in_512!(
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,f16c,fma")]
    vnni: true
);

products_in_512!(
    #[target_feature(
        enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,avx2,f16c,fma"
    )]
    vbmi: true,
    T4_K by t4_k_vbmi T5_K by t5_k_vbmi,
    none of _
);

/// [`Quantize`](super::Quantize), compiled for AVX-512.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) fn quantize(x: &[f32], minimums: Minimums) -> Q8Token {
    quantized(x, minimums)
}
