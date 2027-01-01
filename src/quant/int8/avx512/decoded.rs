//! The integer product of each type of weights with two sub-blocks decoded at once in a 512-bit vector.

use super::super::avx2::Avx2;
use super::super::{
    self as int8, E8M0_HALVES, Lift, MXFP4_RAISE, MXFP4_RAISED, Q8Token, S3_K_LIFT, S6_K_LIFT, SUB,
    Simd, alone, codes, eight, iq4_xs_scales, less_minimums, less_trellis_minimums, nvfp4_scales,
    plus_minimums, quarter_scales, scales_and_minimums, scales_less_32, u16_at,
};
use super::{
    Avx512, Levels, TWO, Two, blocks_of_halves, both, each_two, products, products_above,
    scaled_blocks,
};
use crate::quant::grids::KVALUES_IQ4NL;
use crate::quant::trellis;
use std::arch::x86_64::{
    __m128i, __m256i, __m512i, __mmask8, __mmask64, _mm_cvtsi32_si128, _mm_loadu_si128,
    _mm_set1_epi16, _mm256_cvtph_ps, _mm256_loadu_si256, _mm256_maskz_permutexvar_epi32,
    _mm256_or_si256, _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_sll_epi32, _mm256_srl_epi32, _mm256_storeu_ps, _mm256_xor_si256,
    _mm512_add_epi32, _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_broadcast_i64x4,
    _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepu8_epi16, _mm512_cvtepu8_epi32,
    _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_mask_add_epi8, _mm512_mask_blend_epi8,
    _mm512_mask_shuffle_epi8, _mm512_mullo_epi16, _mm512_or_si512, _mm512_permutex2var_epi32,
    _mm512_permutexvar_epi8, _mm512_permutexvar_epi16, _mm512_set1_epi8, _mm512_set1_epi32,
    _mm512_setr_epi32, _mm512_setr_epi64, _mm512_shuffle_epi8, _mm512_shuffle_i64x2,
    _mm512_slli_epi16, _mm512_slli_epi32, _mm512_srli_epi16, _mm512_srlv_epi16, _mm512_srlv_epi32,
    _mm512_srlv_epi64, _mm512_test_epi8_mask,
};

/// The `N` bytes of `block` from `at` on.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn part<const N: usize>(block: &[u8], at: usize) -> &[u8; N] {
    block[at..].first_chunk().expect("a part of the block")
}

/// The 64 bytes.
#[inline]
#[target_feature(enable = "avx512f")]
fn load(bytes: &[u8; TWO]) -> __m512i {
    // SAFETY: `bytes` holds the 64 bytes read.
    unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
}

/// The 32 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn load_half(bytes: &[u8; SUB]) -> __m256i {
    // SAFETY: `bytes` holds the 32 bytes read.
    unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

/// The 16 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn load_quarter(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` holds the 16 bytes read.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// `first` in each word of the first half and `second` in each of the second.
#[inline]
#[target_feature(enable = "avx512f")]
fn halves(first: usize, second: usize) -> __m512i {
    let words = |value: usize| u16::try_from(value).expect("a word").cast_signed();
    both(
        _mm256_set1_epi16(words(first)),
        _mm256_set1_epi16(words(second)),
    )
}

/// The bits of `bytes` that `mask` keeps from bit `from` on, and in the second half `step` bits further on.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn bits(bytes: __m512i, from: usize, step: usize, mask: i8) -> __m512i {
    let shifted = _mm512_srlv_epi16(bytes, halves(from, from + step));
    _mm512_and_si512(shifted, _mm512_set1_epi8(mask))
}

/// The scales of sub-blocks `2 at` and `2 at + 1` from a block's, as [`Avx2`] holds them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn scales_at(block: __m256i, at: usize) -> __m512i {
    let words = |at: usize| _mm_set1_epi16(i16::try_from(at).expect("16 scales"));
    let of = |ib: usize| _mm256_set_m128i(words(ib + 8), words(ib));
    let places = both(of(2 * at), of(2 * at + 1));
    _mm512_permutexvar_epi16(places, _mm512_castsi256_si512(block))
}

/// The low nibbles of the first 16 of `codes`, a byte each, their high nibbles, and so those of the last 16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn split(codes: __m256i) -> __m512i {
    let codes = _mm512_castsi256_si512(codes);
    let twice = _mm512_shuffle_i64x2::<0b01_01_00_00>(codes, codes);
    let nibbles = _mm512_srlv_epi64(twice, _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4));
    _mm512_and_si512(nibbles, _mm512_set1_epi8(0x0F))
}

/// `table`'s entries for each of the nibbles that [`split`] gives of `codes`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn nibble_levels(codes: __m256i, table: &[i8; 16]) -> __m512i {
    // SAFETY: `table` holds the 16 bytes read.
    let table = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
    _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), split(codes))
}

/// The 16 bytes of codes that end each of the two blocks from `2 at` on.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn block_codes<const B: usize>(blocks: &[[u8; B]; 8], at: usize) -> __m256i {
    let [first, second] = [2 * at, 2 * at + 1].map(|ib| load_quarter(codes(&blocks[ib])));
    _mm256_set_m128i(second, first)
}

/// [`split`] of [`block_codes`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn block_nibbles<const B: usize>(blocks: &[[u8; B]; 8], at: usize) -> __m512i {
    split(block_codes(blocks, at))
}

/// [`nibble_levels`] of [`block_codes`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn block_levels<const B: usize>(blocks: &[[u8; B]; 8], at: usize, table: &[i8; 16]) -> __m512i {
    nibble_levels(block_codes(blocks, at), table)
}

/// `levels`, `by` more where a value's bit of `bits` is set.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn raised(levels: __m512i, bits: __mmask64, by: i8) -> __m512i {
    _mm512_mask_add_epi8(levels, bits, levels, _mm512_set1_epi8(by))
}

/// The pairs of bits of `bytes`, a byte each, the lowest of each byte first.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn bit_pairs(bytes: &[u8; 16]) -> __m512i {
    // Each byte in the low halves of two words, of which the first keeps pairs 0 and 1 and the second 2 and 3.
    let once = _mm512_cvtepu8_epi32(load_quarter(bytes));
    let twice = _mm512_or_si512(once, _mm512_slli_epi32::<16>(once));
    let nibbles = _mm512_and_si512(twice, _mm512_set1_epi32(0x00F0_000F));
    // The first word takes its pairs to bits 4 and 12, the second too.
    let lifted = _mm512_mullo_epi16(nibbles, _mm512_set1_epi32(0x0041_0410));
    _mm512_srli_epi16::<4>(_mm512_and_si512(lifted, _mm512_set1_epi8(0x30)))
}

/// The scale of each block of 32 values, an f16 at its byte `at`.
#[inline]
#[target_feature(enable = "avx,f16c")]
fn half_scales<const B: usize>(blocks: &[[u8; B]; 8], at: usize) -> [f32; 8] {
    let bits: [u16; 8] = std::array::from_fn(|ib| u16_at(&blocks[ib], at));
    let mut scales = [0.0; 8];
    // SAFETY: the halves are the 16 bytes read, and the scales as many as the vector holds.
    unsafe {
        let bits = _mm_loadu_si128(bits.as_ptr().cast());
        _mm256_storeu_ps(scales.as_mut_ptr(), _mm256_cvtph_ps(bits));
    }
    scales
}

/// [`products`] by levels that `decode` gives `RAISE` above the weights, so that none is negative. What the raise adds is
/// taken off a block at a time by its scales, which `unpack` gives.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
unsafe fn lifted_products<
    const VNNI: bool,
    const GROUP: usize,
    const RAISE: i16,
    const B: usize,
>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
    scale: impl Fn(&[u8; B]) -> u16 + Copy,
    unpack: impl Fn(&[u8; B]) -> __m256i + Copy,
    decode: impl Fn(&[u8; B], &__m256i, usize) -> Two + Copy,
) {
    let unpack = |block: &[u8; B]| {
        let scales = unpack(block);
        // SAFETY: the CPU has AVX2.
        [scales, unsafe { Avx2::times(scales, RAISE) }]
    };
    let decode = |block: &[u8; B], [scales, _]: &[__m256i; 2], at: usize| decode(block, scales, at);
    let start = |[_, lifted]: &[__m256i; 2], token: &Q8Token, b: usize| {
        // SAFETY: the CPU has AVX2.
        unsafe { Avx2::off(*lifted, &token.sums.as_chunks::<16>().0[b]) }
    };
    // SAFETY: the CPU has the instruction sets.
    unsafe {
        products_above::<VNNI, GROUP, false, B, _>(row, tokens, out, scale, unpack, decode, start);
    }
}

/// The integer product of each type, for `GROUP` tokens at a time.
macro_rules! products_of_types {
    ($($(#[$doc:meta])* $kind:ident($row:ident, $tokens:ident, $out:ident) $body:block)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// The CPU has AVX-512, with VNNI where `VNNI` is set.
        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,f16c,fma")]
        pub(super) unsafe fn $kind<const VNNI: bool, const GROUP: usize>(
            $row: &[u8],
            $tokens: &[Q8Token],
            $out: &mut [f32],
        ) {
            // SAFETY: the CPU has the instruction sets.
            unsafe { $body }
        }
    )*};
}

/// Products whose sub-blocks are decoded one after the other.
macro_rules! apart {
    ($($kind:ident)*) => {
        products_of_types! {$(
            #[doc = concat!("[`int8::", stringify!($kind), "`], whose sub-blocks are decoded one after the other.")]
            $kind(row, tokens, out) { int8::$kind::<Avx512<VNNI, GROUP>>(row, tokens, out) }
        )*}
    };
}

// TODO: gather the levels of two sub-blocks from the grids at once: for one token, decoding is most of the work.
apart!(iq2_xxs iq2_xs iq1_m iq3_xxs iq1_s iq3_s iq2_s s2_e8p);

products_of_types! {
    /// [`int8::q2_k`]: 128 values' pairs of bits lie in the same 32 bytes, each sub-block's two bits further on.
    q2_k(row, tokens, out) {
        let packed = |block: &[u8; 84]| *part::<16>(block, 0);
        let unpack = |block: &[u8; 84]| Avx2::byte_scales(&packed(block).map(|b| b & 0xF));
        let decode = |block: &[u8; 84], scales: &__m256i, at: usize| {
            let four = _mm512_broadcast_i64x4(load_half(part(block, 16 + 32 * (at / 2))));
            Two {
                levels: Levels::unsigned(bits(four, 4 * (at % 2), 2, 3)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 84]| u16_at(block, 80);
        products::<VNNI, GROUP, false, _, _>(row, tokens, out, scale, unpack, decode);
        let minimums = |block: &[u8; 84]| (u16_at(block, 82), packed(block).map(|b| b >> 4));
        less_minimums::<Avx2, _, _>(row, tokens, out, minimums);
    }

    /// [`int8::q3_k`].
    q3_k(row, tokens, out) {
        let unpack = |block: &[u8; 110]| Avx2::byte_scales(&scales_less_32(alone::<12>(block, 96)));
        let decode = |block: &[u8; 110], scales: &__m256i, at: usize| {
            let tops = _mm512_broadcast_i64x4(load_half(part(block, 0)));
            let four = _mm512_broadcast_i64x4(load_half(part(block, 32 + 32 * (at / 2))));
            let low = bits(four, 4 * (at % 2), 2, 3);
            let top = halves(0x0101 << (2 * at), 0x0101 << (2 * at + 1));
            let set = _mm512_test_epi8_mask(tops, top);
            Two {
                levels: Levels::unsigned(raised(low, set, 4)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 110]| u16_at(block, 108);
        lifted_products::<VNNI, GROUP, 4, _>(row, tokens, out, scale, unpack, decode);
    }

    /// [`int8::q4_k`]: the low nibbles of 32 bytes are a sub-block and the high ones the next.
    q4_k(row, tokens, out) {
        let packed = |block: &[u8; 144]| alone::<12>(block, 4);
        let unpack = |block: &[u8; 144]| Avx2::sub_scales(scales_and_minimums(packed(block))[0]);
        let decode = |block: &[u8; 144], scales: &__m256i, at: usize| {
            let codes = _mm512_broadcast_i64x4(load_half(part(block, 16 + 32 * at)));
            Two {
                levels: Levels::unsigned(bits(codes, 0, 4, 0xF)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 144]| u16_at(block, 0);
        products::<VNNI, GROUP, false, _, _>(row, tokens, out, scale, unpack, decode);
        let minimums =
            |block: &[u8; 144]| (u16_at(block, 2), scales_and_minimums(packed(block))[1]);
        less_minimums::<Avx2, _, _>(row, tokens, out, minimums);
    }

    /// [`int8::q5_k`]: [`q4_k`] with a fifth bit atop each level, a bit further on in 32 bytes for each sub-block.
    q5_k(row, tokens, out) {
        let packed = |block: &[u8; 176]| alone::<12>(block, 4);
        let unpack = |block: &[u8; 176]| Avx2::sub_scales(scales_and_minimums(packed(block))[0]);
        let decode = |block: &[u8; 176], scales: &__m256i, at: usize| {
            let tops = _mm512_broadcast_i64x4(load_half(part(block, 16)));
            let codes = _mm512_broadcast_i64x4(load_half(part(block, 48 + 32 * at)));
            let top = halves(0x0101 << (2 * at), 0x0101 << (2 * at + 1));
            let set = _mm512_test_epi8_mask(tops, top);
            Two {
                levels: Levels::unsigned(raised(bits(codes, 0, 4, 0xF), set, 16)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 176]| u16_at(block, 0);
        products::<VNNI, GROUP, false, _, _>(row, tokens, out, scale, unpack, decode);
        let minimums =
            |block: &[u8; 176]| (u16_at(block, 2), scales_and_minimums(packed(block))[1]);
        less_minimums::<Avx2, _, _>(row, tokens, out, minimums);
    }

    /// [`int8::q6_k`]: the low nibbles of 64 bytes are two sub-blocks and the high ones the next two.
    q6_k(row, tokens, out) {
        let unpack = |block: &[u8; 210]| Avx2::byte_scales(part(block, 192));
        let decode = |block: &[u8; 210], scales: &__m256i, at: usize| {
            let low = bits(load(part(block, 64 * (at / 2))), 4 * (at % 2), 0, 0xF);
            let four = _mm512_broadcast_i64x4(load_half(part(block, 128 + 32 * (at / 2))));
            let high = _mm512_slli_epi16::<4>(bits(four, 4 * (at % 2), 2, 3));
            Two {
                levels: Levels::unsigned(_mm512_or_si512(low, high)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 210]| u16_at(block, 208);
        lifted_products::<VNNI, GROUP, 32, _>(row, tokens, out, scale, unpack, decode);
    }

    /// [`int8::iq4_xs`].
    iq4_xs(row, tokens, out) {
        let unpack = |block: &[u8; 136]| Avx2::sub_scales(iq4_xs_scales(alone(block, 0)));
        let decode = |block: &[u8; 136], scales: &__m256i, at: usize| {
            let codes = load_half(part(block, 8 + 32 * at));
            Two {
                levels: Levels::of(nibble_levels(codes, &KVALUES_IQ4NL)),
                scales: scales_at(*scales, at),
            }
        };
        let scale = |block: &[u8; 136]| u16_at(block, 0);
        products::<VNNI, GROUP, true, _, _>(row, tokens, out, scale, unpack, decode);
    }

    /// [`int8::q8_0`].
    q8_0(row, tokens, out) {
        let scales = |blocks: &[[u8; 34]; 8]| half_scales(blocks, 0);
        let levels = |blocks: &[[u8; 34]; 8]| {
            each_two(|at| {
                let [first, second] = [2 * at, 2 * at + 1].map(|ib| load_half(part(&blocks[ib], 2)));
                Levels::of(both(first, second))
            })
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, None, scales, levels);
    }

    /// [`int8::mxfp4`].
    mxfp4(row, tokens, out) {
        let scales = |blocks: &[[u8; 17]; 8]| {
            blocks.each_ref().map(|block| E8M0_HALVES[usize::from(block[0])])
        };
        let levels =
            |blocks: &[[u8; 17]; 8]| each_two(|at| Levels::unsigned(block_levels(blocks, at, &MXFP4_RAISED)));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::by(MXFP4_RAISE)), scales, levels);
    }

    /// [`int8::nvfp4`].
    nvfp4(row, tokens, out) {
        let levels = |blocks: &[[u8; 76]; 2]| {
            each_two(|at| {
                let codes = load_half(part(&blocks[at / 2], 12 + SUB * (at % 2)));
                Levels::unsigned(nibble_levels(codes, &MXFP4_RAISED))
            })
        };
        blocks_of_halves::<VNNI, GROUP, _, _, _>(row, tokens, out, Some(Lift::by(MXFP4_RAISE)), nvfp4_scales, levels);
    }

    /// [`int8::iq4_nl`].
    iq4_nl(row, tokens, out) {
        let scales = |blocks: &[[u8; 18]; 8]| half_scales(blocks, 0);
        let levels =
            |blocks: &[[u8; 18]; 8]| each_two(|at| Levels::of(block_levels(blocks, at, &KVALUES_IQ4NL)));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, None, scales, levels);
    }

    /// [`int8::q4_0`].
    q4_0(row, tokens, out) {
        let scales = |blocks: &[[u8; 18]; 8]| half_scales(blocks, 0);
        let levels =
            |blocks: &[[u8; 18]; 8]| each_two(|at| Levels::unsigned(block_nibbles(blocks, at)));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::by(8)), scales, levels);
    }

    /// [`int8::q4_1`].
    q4_1(row, tokens, out) {
        let scales = |blocks: &[[u8; 20]; 8]| half_scales(blocks, 0);
        let levels =
            |blocks: &[[u8; 20]; 8]| each_two(|at| Levels::unsigned(block_nibbles(blocks, at)));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::NONE), scales, levels);
        plus_minimums::<Avx2, _>(row, tokens, out, |block: &[u8; 20]| Avx2::first_half(alone(block, 2)));
    }

    /// [`int8::q5_0`].
    q5_0(row, tokens, out) {
        let scales = |blocks: &[[u8; 22]; 8]| half_scales(blocks, 0);
        let levels = |blocks: &[[u8; 22]; 8]| {
            each_two(|at| {
                let low = block_nibbles(blocks, at);
                Levels::unsigned(raised(low, fifth_bits(blocks, at, 2), 16))
            })
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::by(16)), scales, levels);
    }

    /// [`int8::q5_1`].
    q5_1(row, tokens, out) {
        let scales = |blocks: &[[u8; 24]; 8]| half_scales(blocks, 0);
        let levels = |blocks: &[[u8; 24]; 8]| {
            each_two(|at| {
                let low = block_nibbles(blocks, at);
                Levels::unsigned(raised(low, fifth_bits(blocks, at, 4), 16))
            })
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::NONE), scales, levels);
        plus_minimums::<Avx2, _>(row, tokens, out, |block: &[u8; 24]| Avx2::first_half(alone(block, 2)));
    }

    /// [`int8::q2_0`]: a block of 64 values is two sub-blocks.
    q2_0(row, tokens, out) {
        let scales = |blocks: &[[u8; 18]; 4]| {
            let scales = blocks.each_ref().map(|block| Avx2::first_half(alone(block, 0)));
            int8::twice_each(scales)
        };
        let levels = |blocks: &[[u8; 18]; 4]| {
            each_two(|at| Levels::unsigned(bit_pairs(part(&blocks[at], 2))))
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(Lift::by(1)), scales, levels);
    }

    /// [`int8::s8_k`].
    s8_k(row, tokens, out) {
        let scales = |[block]: &[[u8; 262]; 1]| quarter_scales::<Avx2>(block, 1.0 / 255.0);
        let levels =
            |[block]: &[[u8; 262]; 1]| each_two(|at| Levels::of(load(part(block, 6 + TWO * at))));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, None, scales, levels);
    }

    /// [`int8::s6_k`].
    s6_k(row, tokens, out) {
        let scales = |[block]: &[[u8; 198]; 1]| quarter_scales::<Avx2>(block, 0.5 / 255.0);
        let levels = |[block]: &[[u8; 198]; 1]| {
            each_two(|at| {
                let words = _mm512_cvtepu8_epi16(load_half(part(block, 6 + 32 * at)));
                let both = _mm512_or_si512(words, _mm512_slli_epi16::<4>(words));
                let low = _mm512_and_si512(both, _mm512_set1_epi8(0x0F));
                let high = _mm512_slli_epi16::<4>(bit_pairs(part(block, 134 + 16 * at)));
                Levels::unsigned(_mm512_or_si512(low, high))
            })
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(S6_K_LIFT), scales, levels);
    }

    /// [`int8::s3_k`].
    s3_k(row, tokens, out) {
        let scales = |[block]: &[[u8; 102]; 1]| quarter_scales::<Avx2>(block, 0.5 / 255.0);
        let levels = |[block]: &[[u8; 102]; 1]| {
            each_two(|at| {
                let tops = u64::from_le_bytes(eight(block, 70 + 8 * at));
                Levels::unsigned(raised(bit_pairs(part(block, 6 + 16 * at)), tops, 4))
            })
        };
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, Some(S3_K_LIFT), scales, levels);
    }

    /// [`int8::q8_f32`].
    q8_f32(row, tokens, out) {
        let scales = |[block]: &[[u8; 260]; 1]| [f32::from_le_bytes(*part(block, 0)); 8];
        let levels =
            |[block]: &[[u8; 260]; 1]| each_two(|at| Levels::of(load(part(block, 4 + TWO * at))));
        scaled_blocks::<VNNI, GROUP, _, _>(row, tokens, out, None, scales, levels);
    }
}

products_of_types! {
    /// [`int8::t4_k`].
    t4_k(row, tokens, out) {
        trellis_coded::<VNNI, GROUP, false, 176, 32>(row, tokens, out);
    }

    /// [`int8::t5_k`].
    t5_k(row, tokens, out) {
        trellis_coded::<VNNI, GROUP, false, 240, 64>(row, tokens, out);
    }

    /// [`t4_k`] with VBMI.
    t4_k_vbmi(row, tokens, out) {
        trellis_coded::<VNNI, GROUP, true, 176, 32>(row, tokens, out);
    }

    /// [`t5_k`] with VBMI.
    t5_k_vbmi(row, tokens, out) {
        trellis_coded::<VNNI, GROUP, true, 240, 64>(row, tokens, out);
    }
}

/// [`int8::trellis_coded`], a block's 256 values decoded together. Levels are 127 at most.
///
/// # Safety
///
/// The CPU has AVX-512, with VNNI where `VNNI` is set and VBMI where `VBMI` is.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,f16c,fma")]
unsafe fn trellis_coded<
    const VNNI: bool,
    const GROUP: usize,
    const VBMI: bool,
    const B: usize,
    const LEVELS: usize,
>(
    row: &[u8],
    tokens: &[Q8Token],
    out: &mut [f32],
) {
    let scales = |[block]: &[[u8; B]; 1]| trellis::scales::<LEVELS>(block);
    let levels = |[block]: &[[u8; B]; 1]| {
        let table = part(block, 0);
        // SAFETY: the CPU has the instruction sets.
        unsafe {
            let numbers = trellis_numbers::<LEVELS>(block);
            each_two(|at| {
                Levels::unsigned(if VBMI {
                    named_vbmi(table, numbers[at])
                } else {
                    named::<LEVELS>(table, numbers[at])
                })
            })
        }
    };
    // SAFETY: the CPU has the instruction sets.
    unsafe {
        scaled_blocks::<VNNI, GROUP, B, 1>(row, tokens, out, Some(Lift::NONE), scales, levels);
        less_trellis_minimums::<Avx2, B, LEVELS>(row, tokens, out);
    }
}

/// The byte of `table`, `LEVELS` long, that each of `numbers` names.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn named<const LEVELS: usize>(table: &[u8; LEVELS], numbers: __m512i) -> __m512i {
    let sixteen = |at: usize| _mm512_broadcast_i32x4(load_quarter(part(table, 16 * at)));
    let set = |bit: i8| _mm512_test_epi8_mask(numbers, _mm512_set1_epi8(bit));
    // A lookup goes by a number's low four bits.
    let of_32 = |at: usize| {
        let first = _mm512_shuffle_epi8(sixteen(at), numbers);
        _mm512_mask_shuffle_epi8(first, set(0x10), sixteen(at + 1), numbers)
    };
    if LEVELS == 32 {
        of_32(0)
    } else {
        _mm512_mask_blend_epi8(set(0x20), of_32(0), of_32(2))
    }
}

/// [`named`] in one lookup.
#[inline]
#[target_feature(enable = "avx512f,avx512vbmi")]
fn named_vbmi<const LEVELS: usize>(table: &[u8; LEVELS], numbers: __m512i) -> __m512i {
    let table = if LEVELS == 32 {
        _mm512_castsi256_si512(load_half(part(table, 0)))
    } else {
        load(part(table, 0))
    };
    _mm512_permutexvar_epi8(numbers, table)
}

/// The numbers that [`trellis::numbers`] gives of a block's values, a byte each.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn trellis_numbers<const LEVELS: usize>(block: &[u8]) -> [__m512i; 4] {
    const EIGHTS: __mmask8 = 0b1111_1110;
    let words = &block[LEVELS + 16..];
    // Word `from` of each four in the 128 bytes from `at` on.
    let every_fourth = |at: usize, from: i32| {
        let from = _mm512_set1_epi32(from);
        let fourths = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
        let (first, last) = (load(part(words, at)), load(part(words, at + TWO)));
        _mm512_castsi512_si256(_mm512_permutex2var_epi32(
            first,
            _mm512_add_epi32(fourths, from),
            last,
        ))
    };
    // A word for each 32 values: of the path, and of each upper bit.
    let (path, [third, fourth, fifth, sixth]) = if LEVELS == 32 {
        let upper = [every_fourth(0, 1), every_fourth(0, 2), every_fourth(0, 3)];
        let [third, fourth, fifth] = upper;
        let none = _mm256_setzero_si256();
        (every_fourth(0, 0), [third, fourth, fifth, none])
    } else {
        let upper = [
            every_fourth(32, 0),
            every_fourth(32, 1),
            every_fourth(32, 2),
            every_fourth(32, 3),
        ];
        (load_half(part(words, 0)), upper)
    };
    // The path of the 32 values before, zeros before the first.
    let order = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    let before = _mm256_maskz_permutexvar_epi32(EIGHTS, order, path);
    let back = |by: i32| {
        let count = |by: i32| _mm_cvtsi32_si128(by);
        _mm256_or_si256(
            _mm256_sll_epi32(path, count(by)),
            _mm256_srl_epi32(before, count(32 - by)),
        )
    };
    let first = _mm256_xor_si256(back(2), back(4));
    let second = _mm256_xor_si256(path, _mm256_xor_si256(back(5), back(6)));
    // Bit `t` belongs to value `8 * (t % 4) + t / 4`: each of four shifts puts the bits of eight values, in order, in
    // the nibbles of a word. The first vector takes the first two shifts of all words, the second the others.
    let eights = |shifts: i32, bits: [__m256i; 4]| {
        let by = both(_mm256_set1_epi32(shifts), _mm256_set1_epi32(shifts + 1));
        let lowest = |words: __m256i| {
            let shifted = _mm512_srlv_epi32(_mm512_broadcast_i64x4(words), by);
            _mm512_and_si512(shifted, _mm512_set1_epi32(0x1111_1111))
        };
        let [a, b, c, d] = bits.map(lowest);
        let low = _mm512_or_si512(a, _mm512_slli_epi32::<1>(b));
        let high = _mm512_or_si512(c, _mm512_slli_epi32::<1>(d));
        _mm512_or_si512(low, _mm512_slli_epi32::<2>(high))
    };
    // The four words of each of four times 32 values, one 32 after the other.
    let in_order = |[firsts, lasts]: [__m512i; 2], from: i32| {
        let of = _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27);
        _mm512_permutex2var_epi32(firsts, _mm512_add_epi32(of, _mm512_set1_epi32(from)), lasts)
    };
    let none = _mm256_setzero_si256();
    let (low, high) = ([first, second, third, fourth], [fifth, sixth, none, none]);
    let (low, high) = (
        [eights(0, low), eights(2, low)],
        [eights(0, high), eights(2, high)],
    );
    let bytes = |low: __m256i, high: __m256i| {
        let (low, high) = (_mm512_cvtepu8_epi16(low), _mm512_cvtepu8_epi16(high));
        let low = _mm512_or_si512(low, _mm512_slli_epi16::<4>(low));
        let high = _mm512_or_si512(_mm512_slli_epi16::<4>(high), _mm512_slli_epi16::<8>(high));
        _mm512_or_si512(
            _mm512_and_si512(low, _mm512_set1_epi8(0x0F)),
            _mm512_and_si512(high, _mm512_set1_epi8(0x30)),
        )
    };
    let first_half = |words: __m512i| _mm512_castsi512_si256(words);
    let second_half = |words: __m512i| _mm512_extracti64x4_epi64::<1>(words);
    let (low, low_last) = (in_order(low, 0), in_order(low, 4));
    let (high, high_last) = (in_order(high, 0), in_order(high, 4));
    [
        bytes(first_half(low), first_half(high)),
        bytes(second_half(low), second_half(high)),
        bytes(first_half(low_last), first_half(high_last)),
        bytes(second_half(low_last), second_half(high_last)),
    ]
}

/// The fifth bits of the levels of blocks `2 at` and `2 at + 1`, four bytes from byte `from` on in each.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
fn fifth_bits<const B: usize>(blocks: &[[u8; B]; 8], at: usize, from: usize) -> __mmask64 {
    let bits = |ib: usize| u64::from(u32::from_le_bytes(*part(&blocks[ib], from)));
    bits(2 * at) | bits(2 * at + 1) << 32
}
