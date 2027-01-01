//! The operations of the integer products in AVX2 vectors, a sub-block's 32 values in one.

use super::{Lift, Minimums, Product, Q8Token, SUB, Signs, Simd, integers, products_in, quantized};
use crate::quant::{WeightType, trellis};
use std::arch::x86_64::{
    __m128i, __m256, __m256i, _mm_add_epi16, _mm_add_epi32, _mm_add_ps, _mm_add_ss, _mm_and_si128,
    _mm_castpd_si128, _mm_castps_si128, _mm_cvtepi8_epi16, _mm_cvtepu8_epi16, _mm_cvtph_ps,
    _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_insert_ps,
    _mm_load_sd, _mm_load_ss, _mm_loadh_pd, _mm_loadu_si128, _mm_madd_epi16, _mm_movehdup_ps,
    _mm_movehl_ps, _mm_or_si128, _mm_set_epi32, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32,
    _mm_set1_epi64x, _mm_setzero_si128, _mm_shuffle_epi32, _mm_slli_epi16, _mm_slli_epi32,
    _mm_slli_epi64, _mm_srai_epi16, _mm_srli_epi16, _mm_srlv_epi32, _mm_unpackhi_epi8,
    _mm_unpacklo_epi8, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_xor_si128, _mm256_abs_epi8,
    _mm256_add_epi8, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256,
    _mm256_castps256_ps128, _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_cvtepi16_epi32,
    _mm256_cvtepi32_ps, _mm256_cvtepu8_epi16, _mm256_extractf128_ps, _mm256_extracti128_si256,
    _mm256_hadd_epi16, _mm256_hadd_epi32, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_mul_ps, _mm256_mullo_epi16, _mm256_or_si256,
    _mm256_permute2x128_si256, _mm256_sad_epu8, _mm256_set_epi64x, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi64x,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sign_epi8, _mm256_slli_epi16,
    _mm256_slli_epi64, _mm256_srai_epi16, _mm256_srl_epi16, _mm256_srli_epi16, _mm256_sub_epi16,
    _mm256_sub_epi32, _mm256_xor_si256, _mm256_zextsi128_si256,
};
use std::ptr;

/// Each of `scales` times 7, or times 9 where the top bit of its lane of `tops` is set.
#[inline]
#[target_feature(enable = "avx2")]
fn minimums(scales: __m256i, tops: __m256i) -> __m256i {
    let sevens = _mm256_sub_epi16(_mm256_slli_epi16::<3>(scales), scales);
    let twice = _mm256_and_si256(
        _mm256_srai_epi16::<15>(tops),
        _mm256_add_epi16(scales, scales),
    );
    _mm256_add_epi16(sevens, twice)
}

/// [`Simd::scaled`] of `of_halves`, the sums of eight sub-blocks' levels.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn scaled_halves<const H: usize>(
    of_halves: [__m256i; 2],
    lift: Option<Lift>,
    raises: &[[i16; 8]; H],
    d: &[[f32; 8]; H],
) -> f32 {
    const { assert!(H == 1 || H == 2) }
    let scaled = |h: usize| {
        let mut sums = of_halves[h];
        let Lift { steps, raise } = lift.unwrap_or(Lift::NONE);
        if steps == 2 {
            sums = _mm256_add_epi32(sums, sums);
        }
        if raise != 0 {
            // SAFETY: the sums are the 16 bytes read.
            let raises = unsafe { _mm_loadu_si128(raises[h].as_ptr().cast()) };
            let off = _mm256_madd_epi16(
                _mm256_cvtepi16_epi32(raises),
                _mm256_set1_epi32(i32::from(raise)),
            );
            sums = _mm256_add_epi32(sums, off);
        }
        // SAFETY: the scales are the 32 bytes read.
        let d = unsafe { _mm256_loadu_ps(d[h].as_ptr()) };
        _mm256_mul_ps(_mm256_cvtepi32_ps(sums), d)
    };
    let all = if H == 1 {
        scaled(0)
    } else {
        _mm256_add_ps(scaled(0), scaled(1))
    };
    total(all)
}

/// The sum of eight `scaled` sums, in the order of [`scaled_total`](super::scaled_total).
#[inline]
#[target_feature(enable = "avx2")]
fn total(scaled: __m256) -> f32 {
    let pairs = _mm_add_ps(
        _mm256_castps256_ps128(scaled),
        _mm256_extractf128_ps::<1>(scaled),
    );
    let two = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)))
}

/// The bytes of four halves of words in memory, each read straight into its place.
macro_rules! four_at_in {
    (#[$features:meta]) => {
        #[inline]
        #[$features]
        fn four_at([a, b, c, d]: [&u32; 4]) -> __m128i {
            // SAFETY: the pointer is of 4 bytes that may be read.
            let at = |half: &u32| unsafe { _mm_load_ss(ptr::from_ref(half).cast()) };
            let two = _mm_insert_ps::<0x10>(at(a), at(b));
            _mm_castps_si128(_mm_insert_ps::<0x30>(
                _mm_insert_ps::<0x20>(two, at(c)),
                at(d),
            ))
        }
    };
}
pub(super) use four_at_in;

four_at_in!(
    #[target_feature(enable = "avx2")]
);

/// AVX2, a sub-block's bytes in one vector.
pub(super) struct Avx2;

impl Simd for Avx2 {
    type Bytes = __m256i;
    type Scales = __m256i;
    /// The first halves' scales in the low 128 bits, the second halves' in the high, a sub-block's
    /// at its index.
    type BlockScales = __m256i;
    type Total = __m256i;
    type Pairs = __m256i;
    /// A sum of each sub-block in either half, which together are its sum.
    type Fours = __m256i;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn words(words: [u64; 4]) -> __m256i {
        let [a, b, c, d] = words.map(u64::cast_signed);
        _mm256_set_epi64x(d, c, b, a)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn words_at([a, b, c, d]: [&u64; 4]) -> __m256i {
        let two = |low: &u64, high: &u64| {
            // SAFETY: each pointer is of 8 bytes that may be read.
            let low = unsafe { _mm_load_sd(ptr::from_ref(low).cast()) };
            _mm_castpd_si128(unsafe { _mm_loadh_pd(low, ptr::from_ref(high).cast()) })
        };
        _mm256_set_m128i(two(c, d), two(a, b))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn half_words_at(halves: [&u32; 8]) -> __m256i {
        let (fours, _) = halves.as_chunks();
        _mm256_set_m128i(four_at(fours[1]), four_at(fours[0]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(values: &[i8; SUB]) -> __m256i {
        // SAFETY: `values` holds the 32 bytes read.
        unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sign(values: __m256i, signs: __m256i) -> __m256i {
        _mm256_sign_epi8(values, signs)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn signs(record: [u8; 8], signs: &Signs) -> __m256i {
        // SAFETY: the tables hold the 32 bytes read.
        let (bytes, bits) = unsafe {
            (
                _mm256_loadu_si256(signs.bytes.as_ptr().cast()),
                _mm256_loadu_si256(signs.bits.as_ptr().cast()),
            )
        };
        let picked = _mm256_shuffle_epi8(_mm256_set1_epi64x(i64::from_le_bytes(record)), bytes);
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(picked, bits), bits);
        // Each eight weights' count of set signs, odd or even, to the top bit of their last byte.
        let counts = _mm256_sad_epu8(set, _mm256_setzero_si256());
        let odd = _mm256_slli_epi64::<63>(counts);
        _mm256_or_si256(_mm256_or_si256(set, odd), _mm256_set1_epi8(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn abs(bytes: __m256i) -> __m256i {
        _mm256_abs_epi8(bytes)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn plus(levels: __m256i, deltas: __m256i) -> __m256i {
        _mm256_add_epi8(levels, deltas)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn record_scale(record: [u8; 8]) -> __m256i {
        // Each 16-bit lane takes the record's last byte as its high byte, the scale in its top bits.
        let tops = _mm256_shuffle_epi8(
            _mm256_set1_epi64x(i64::from_le_bytes(record)),
            _mm256_set1_epi16(0x0780),
        );
        _mm256_or_si256(_mm256_srli_epi16::<11>(tops), _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn nibble_scales(bytes: [u8; 8]) -> __m256i {
        let bytes = _mm_set1_epi64x(i64::from_le_bytes(bytes));
        let fifteens = _mm_set1_epi8(0x0F);
        let low = _mm_cvtepu8_epi16(_mm_and_si128(bytes, fifteens));
        let high = _mm_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(bytes), fifteens));
        let scales = _mm256_set_m128i(high, low);
        _mm256_add_epi16(_mm256_add_epi16(scales, scales), _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scales_of(block: __m256i, ib: usize) -> __m256i {
        let at = u8::try_from(2 * ib).expect("eight sub-blocks");
        _mm256_shuffle_epi8(block, _mm256_set1_epi16(i16::from_le_bytes([at, at + 1])))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn times(scales: __m256i, by: i16) -> __m256i {
        _mm256_mullo_epi16(scales, _mm256_set1_epi16(by))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn spread(four: u32) -> __m256i {
        // Byte `i` of `four` to bytes `8 i` to `8 i + 7`.
        _mm256_shuffle_epi8(
            _mm256_set1_epi32(four.cast_signed()),
            _mm256_set_epi64x(
                0x0303_0303_0303_0303,
                0x0202_0202_0202_0202,
                0x0101_0101_0101_0101,
                0,
            ),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn indices(low: &[u8; 32], high: &[u8; 16]) -> [u32; 16] {
        let sevens = _mm_set1_epi8(7);
        // SAFETY: `low` and `high` hold the bytes read.
        let (low, high) = unsafe {
            (
                _mm256_loadu_si256(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
            )
        };
        let even = _mm_and_si128(high, sevens);
        let odd = _mm_and_si128(_mm_srli_epi16::<4>(high), sevens);
        let (first, second) = (_mm_unpacklo_epi8(even, odd), _mm_unpackhi_epi8(even, odd));
        let (low_first, low_second) = (
            _mm256_castsi256_si128(low),
            _mm256_extracti128_si256::<1>(low),
        );
        let quarters = [
            _mm_unpacklo_epi8(low_first, first),
            _mm_unpackhi_epi8(low_first, first),
            _mm_unpacklo_epi8(low_second, second),
            _mm_unpackhi_epi8(low_second, second),
        ];
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[__m128i; 4], [u32; 16]>(quarters) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn raised_scales(words: [u8; 8], high: &[u8; 16]) -> (__m256i, [i16; 32]) {
        // Lane `p` of the first halves takes scale `2 p` and of the second scale `2 p + 1`: the
        // word holding it, then the scale moved to bits 9 to 11.
        let (low, top) = (0x0302_0302_0100_0100, 0x0706_0706_0504_0504);
        let words = _mm256_shuffle_epi8(
            _mm256_set1_epi64x(i64::from_le_bytes(words)),
            _mm256_set_epi64x(top, low, top, low),
        );
        let (firsts, seconds) = (0x0008_0200_0008_0200, 0x0001_0040_0001_0040);
        let shifts = _mm256_set_epi64x(seconds, seconds, firsts, firsts);
        let lifted = _mm256_mullo_epi16(words, shifts);
        let scales = _mm256_and_si256(_mm256_srli_epi16::<9>(lifted), _mm256_set1_epi16(7));
        let odd = _mm256_add_epi16(_mm256_add_epi16(scales, scales), _mm256_set1_epi16(1));

        // SAFETY: `high` holds the bytes read.
        let high = unsafe { _mm_loadu_si128(high.as_ptr().cast()) };
        // The byte of each half's two nibbles, twice in the lane of its scale.
        let nibbles = _mm256_shuffle_epi8(
            _mm256_set_m128i(high, high),
            _mm256_set_epi64x(
                0x0F0F_0D0D_0B0B_0909,
                0x0707_0505_0303_0101,
                0x0E0E_0C0C_0A0A_0808,
                0x0606_0404_0202_0000,
            ),
        );
        let minimums = [_mm256_slli_epi16::<4>(nibbles), nibbles].map(|tops| minimums(odd, tops));
        // SAFETY: an array of integers of the same size holds any bits.
        let minimums = unsafe { std::mem::transmute::<[__m256i; 2], [i16; 32]>(minimums) };
        (_mm256_slli_epi16::<3>(odd), minimums)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn zero() -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn less<const N: usize>(minimums: &[i16; N], sums: &[i16; N]) -> __m256i {
        let mut total = _mm256_setzero_si256();
        let (minimums, last_minimums) = minimums.as_chunks::<16>();
        let (sums, last_sums) = sums.as_chunks::<16>();
        for (minimums, sums) in minimums.iter().zip(sums) {
            // SAFETY: both hold the 32 bytes read.
            let products = unsafe {
                _mm256_madd_epi16(
                    _mm256_loadu_si256(minimums.as_ptr().cast()),
                    _mm256_loadu_si256(sums.as_ptr().cast()),
                )
            };
            total = _mm256_sub_epi32(total, products);
        }
        let (minimums, sums) = (
            last_minimums.as_chunks::<8>().0,
            last_sums.as_chunks::<8>().0,
        );
        for (minimums, sums) in minimums.iter().zip(sums) {
            // SAFETY: both hold the 16 bytes read.
            let products = unsafe {
                _mm_madd_epi16(
                    _mm_loadu_si128(minimums.as_ptr().cast()),
                    _mm_loadu_si128(sums.as_ptr().cast()),
                )
            };
            total = _mm256_sub_epi32(total, _mm256_zextsi128_si256(products));
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn off(scales: __m256i, sums: &[i16; 16]) -> __m256i {
        // SAFETY: `sums` holds the 32 bytes read.
        _mm256_madd_epi16(scales, unsafe { _mm256_loadu_si256(sums.as_ptr().cast()) })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn add(
        total: __m256i,
        magnitudes: __m256i,
        values: __m256i,
        scales: __m256i,
    ) -> __m256i {
        let pairs = _mm256_maddubs_epi16(magnitudes, values);
        _mm256_add_epi32(total, _mm256_madd_epi16(pairs, scales))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum(total: __m256i) -> i32 {
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(total),
            _mm256_extracti128_si256::<1>(total),
        );
        let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b0100_1110>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(
            pairs,
            _mm_shuffle_epi32::<0b1011_0001>(pairs),
        ))
    }

    #[inline]
    #[target_feature(enable = "f16c")]
    unsafe fn half(bits: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
    }

    #[inline]
    #[target_feature(enable = "f16c")]
    unsafe fn first_half(bytes: [u8; 4]) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(bytes))))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn split(codes: &[u8; 16]) -> __m256i {
        // SAFETY: `codes` holds the 16 bytes read.
        let codes = unsafe { _mm_loadu_si128(codes.as_ptr().cast()) };
        let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(codes), codes);
        _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0F))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn nibble_levels(codes: &[u8; 16], table: &[i8; 16]) -> __m256i {
        // SAFETY: the CPU has AVX2, and `table` holds the 16 bytes read.
        let (nibbles, table) =
            unsafe { (Self::split(codes), _mm_loadu_si128(table.as_ptr().cast())) };
        _mm256_shuffle_epi8(_mm256_set_m128i(table, table), nibbles)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs(magnitudes: __m256i, values: __m256i) -> __m256i {
        _mm256_maddubs_epi16(magnitudes, values)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fours<const LARGEST: u8>([a, b, c, d]: [__m256i; 4]) -> __m256i {
        let wide = |sums| _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
        if LARGEST <= 31 {
            // Eight products of at most 31 x 128 fit 16 bits.
            let (first, last) = (_mm256_hadd_epi16(a, b), _mm256_hadd_epi16(c, d));
            wide(_mm256_hadd_epi16(first, last))
        } else if LARGEST <= 63 {
            // Four products of at most 63 x 128 fit 16 bits.
            let (first, last) = (_mm256_hadd_epi16(a, b), _mm256_hadd_epi16(c, d));
            _mm256_hadd_epi32(wide(first), wide(last))
        } else {
            let first = _mm256_hadd_epi32(wide(a), wide(b));
            _mm256_hadd_epi32(first, _mm256_hadd_epi32(wide(c), wide(d)))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn no_fours() -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scaled<const H: usize>(
        [first, last]: [__m256i; 2],
        lift: Option<Lift>,
        raises: &[[i16; 8]; H],
        d: &[[f32; 8]; H],
    ) -> f32 {
        let firsts = _mm256_permute2x128_si256::<0x20>(first, last);
        let lasts = _mm256_permute2x128_si256::<0x31>(first, last);
        let of_halves = if H == 1 {
            [_mm256_add_epi32(firsts, lasts); 2]
        } else {
            [firsts, lasts]
        };
        scaled_halves(of_halves, lift, raises, d)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn scaled_sums(sums: &[i16; 8], d: &[f32; 8]) -> f32 {
        // SAFETY: the sums are the 16 bytes read and the scales the 32.
        let (sums, d) = unsafe {
            (
                _mm_loadu_si128(sums.as_ptr().cast()),
                _mm256_loadu_ps(d.as_ptr()),
            )
        };
        total(_mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(sums)),
            d,
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn word_indices(low: &[u8; 32], words: &[u8; 16]) -> [u32; 16] {
        // SAFETY: `low` and `words` hold the bytes read.
        let (low, words) = unsafe {
            (
                _mm256_loadu_si256(low.as_ptr().cast()),
                _mm_loadu_si128(words.as_ptr().cast()),
            )
        };
        let words = _mm256_set_m128i(words, words);
        // The bytes of word `w`, for each of four 16-bit lanes.
        let word = |w: i64| (w << 9 | 1 << 8 | w << 1) * 0x0001_0001_0001_0001;
        // Index `l` of a sub-block's four takes its word times 2 ^ (9 - 3 l): its bits at 9 to 11.
        let lifts = _mm256_set1_epi64x(0x0001_0008_0040_0200);
        let tops = |first: i64| {
            let spread = _mm256_shuffle_epi8(
                words,
                _mm256_set_epi64x(
                    word(first + 3),
                    word(first + 2),
                    word(first + 1),
                    word(first),
                ),
            );
            let lifted = _mm256_mullo_epi16(spread, lifts);
            _mm256_srli_epi16::<1>(_mm256_and_si256(lifted, _mm256_set1_epi16(0x0E00)))
        };
        let halves = [
            _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(low)), tops(0)),
            _mm256_or_si256(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(low)),
                tops(4),
            ),
        ];
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[__m256i; 2], [u32; 16]>(halves) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn raised_word_scales(words: &[u8; 16]) -> (__m256i, [i16; 8]) {
        // SAFETY: `words` holds the bytes read.
        let words = unsafe { _mm_loadu_si128(words.as_ptr().cast()) };
        let scales = _mm_and_si128(_mm_srli_epi16::<12>(words), _mm_set1_epi16(7));
        let odd = _mm_add_epi16(_mm_add_epi16(scales, scales), _mm_set1_epi16(1));
        let (odd, tops) = (_mm256_set_m128i(odd, odd), _mm256_set_m128i(words, words));
        let minimums = _mm256_castsi256_si128(minimums(odd, tops));
        // SAFETY: an array of integers of the same size holds any bits.
        let minimums = unsafe { std::mem::transmute::<__m128i, [i16; 8]>(minimums) };
        (_mm256_slli_epi16::<3>(odd), minimums)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bit_signs(bits: [u8; 4]) -> __m256i {
        // SAFETY: the CPU has AVX2.
        let set = set_bits(unsafe { Self::spread(u32::from_le_bytes(bits)) });
        _mm256_or_si256(set, _mm256_set1_epi8(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn raised(levels: __m256i, bits: [u8; 4], by: i8) -> __m256i {
        // SAFETY: the CPU has AVX2.
        let set = set_bits(unsafe { Self::spread(u32::from_le_bytes(bits)) });
        _mm256_add_epi8(levels, _mm256_and_si256(set, _mm256_set1_epi8(by)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn odd_bit_signs(record: [u8; 8]) -> __m256i {
        let set = set_bits(_mm256_shuffle_epi8(
            _mm256_set1_epi64x(i64::from_le_bytes(record)),
            _mm256_set_epi64x(
                0x0707_0707_0707_0707,
                0x0505_0505_0505_0505,
                0x0303_0303_0303_0303,
                0x0101_0101_0101_0101,
            ),
        ));
        _mm256_or_si256(set, _mm256_set1_epi8(1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bit_pairs(bytes: [u8; 8]) -> __m256i {
        // Each byte in the low halves of two 16-bit lanes.
        let twice = _mm256_shuffle_epi8(
            _mm256_set1_epi64x(i64::from_le_bytes(bytes)),
            _mm256_set_epi64x(
                0x8007_8007_8006_8006_u64.cast_signed(),
                0x8005_8005_8004_8004_u64.cast_signed(),
                0x8003_8003_8002_8002_u64.cast_signed(),
                0x8001_8001_8000_8000_u64.cast_signed(),
            ),
        );
        // The first lane takes pairs 0 and 1 to bits 4 and 12, the second pairs 2 and 3.
        let nibbles = _mm256_and_si256(twice, _mm256_set1_epi32(0x00F0_000F));
        let lifted = _mm256_mullo_epi16(nibbles, _mm256_set1_epi32(0x0041_0410));
        let pairs = _mm256_and_si256(lifted, _mm256_set1_epi8(0x30));
        _mm256_srli_epi16::<4>(pairs)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn nibbles(bytes: &[u8; 16]) -> __m256i {
        // SAFETY: `bytes` holds the 16 bytes read.
        let bytes = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let lanes = _mm256_cvtepu8_epi16(bytes);
        let both = _mm256_or_si256(lanes, _mm256_slli_epi16::<4>(lanes));
        _mm256_and_si256(both, _mm256_set1_epi8(0x0F))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bits(bytes: &[u8; SUB], from: usize, mask: u8) -> __m256i {
        // SAFETY: `bytes` holds the 32 bytes read.
        let bytes = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
        let from = _mm_cvtsi64_si128(i64::try_from(from).expect("under 8 bits"));
        _mm256_and_si256(
            _mm256_srl_epi16(bytes, from),
            _mm256_set1_epi8(mask.cast_signed()),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn topped(low: __m256i, high: __m256i) -> __m256i {
        _mm256_or_si256(low, _mm256_slli_epi16::<4>(high))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn byte_scales(bytes: &[u8; 16]) -> __m256i {
        // SAFETY: `bytes` holds the 16 bytes read.
        let pairs = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let first = _mm_srai_epi16::<5>(_mm_slli_epi16::<8>(pairs));
        let second = _mm_slli_epi16::<3>(_mm_srai_epi16::<8>(pairs));
        _mm256_set_m128i(second, first)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sub_scales(bytes: [u8; 8]) -> __m256i {
        let scales = _mm_cvtepi8_epi16(_mm_set1_epi64x(i64::from_le_bytes(bytes)));
        let scales = _mm_slli_epi16::<3>(scales);
        _mm256_set_m128i(scales, scales)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn nine_bit_indices(low: &[u8; 64], high: [u8; 8]) -> [u16; 64] {
        use std::arch::x86_64::{_mm256_cmpeq_epi16, _mm256_cvtepu8_epi16};
        // Lane `j` of each 16 indices keeps bit `j` of their two bytes of `high`.
        let bit = _mm256_set_epi64x(
            0x8000_4000_2000_1000_u64.cast_signed(),
            0x0800_0400_0200_0100,
            0x0080_0040_0020_0010,
            0x0008_0004_0002_0001,
        );
        let ninth = _mm256_set1_epi16(0x100);
        let mut quarters = [_mm256_setzero_si256(); 4];
        for (q, quarter) in quarters.iter_mut().enumerate() {
            // SAFETY: `low` holds the 16 bytes read.
            let bytes = unsafe { _mm_loadu_si128(low[16 * q..].as_ptr().cast()) };
            let tops = _mm256_set1_epi16(i16::from_le_bytes([high[2 * q], high[2 * q + 1]]));
            let set = _mm256_cmpeq_epi16(_mm256_and_si256(tops, bit), bit);
            *quarter = _mm256_or_si256(_mm256_cvtepu8_epi16(bytes), _mm256_and_si256(set, ninth));
        }
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[__m256i; 4], [u16; 64]>(quarters) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn named<const LEVELS: usize>(block: &[u8], ib: usize) -> __m256i {
        // TODO: shorten the loops this lies in: where the CPU decodes one anew each round, it takes 1.45 times as long.
        // Bit `t` belongs to value `8 * (t % 4) + t / 4`: four shifts each put the bits of eight values, in order, in
        // the nibbles of a word.
        let fourths = _mm_set_epi32(3, 2, 1, 0);
        let lowest = |words: __m128i| {
            _mm_and_si128(_mm_srlv_epi32(words, fourths), _mm_set1_epi32(0x1111_1111))
        };
        let bytes = |nibbles: __m128i| {
            let low = _mm_and_si128(nibbles, _mm_set1_epi8(0x0F));
            let high = _mm_and_si128(_mm_srli_epi16::<4>(nibbles), _mm_set1_epi8(0x0F));
            _mm256_set_m128i(_mm_unpackhi_epi8(low, high), _mm_unpacklo_epi8(low, high))
        };
        let bits = numbers::<LEVELS>(block, ib).map(lowest);
        let pair = |j: usize| _mm_or_si128(bits[j], _mm_slli_epi32::<1>(bits[j + 1]));
        let (lower, upper) = (_mm_or_si128(pair(0), _mm_slli_epi32::<2>(pair(2))), pair(4));
        let numbers = _mm256_or_si256(bytes(lower), _mm256_slli_epi16::<4>(bytes(upper)));
        let mut named = _mm256_setzero_si256();
        let (table, _) = block[..LEVELS].as_chunks::<16>();
        for (k, sixteen) in (0_i8..).step_by(16).zip(table) {
            // SAFETY: the table's part holds the 16 bytes read.
            let sixteen = unsafe { _mm_loadu_si128(sixteen.as_ptr().cast()) };
            // Numbers outside of this part get their top bit set, for which a shuffle gives 0.
            let within = _mm256_xor_si256(numbers, _mm256_set1_epi8(k));
            let within = _mm256_add_epi8(within, _mm256_set1_epi8(0x70));
            let levels = _mm256_shuffle_epi8(_mm256_set_m128i(sixteen, sixteen), within);
            named = _mm256_or_si256(named, levels);
        }
        named
    }
}

/// The numbers of a trellis in vectors of 16 bytes, compiled for `$features`.
macro_rules! numbers_in {
    (#[$features:meta]) => {
        /// The words that [`trellis::numbers`] gives, computed in vectors, each in all four lanes.
        #[inline]
        #[$features]
        fn numbers<const LEVELS: usize>(block: &[u8], sub: usize) -> [__m128i; trellis::BITS] {
            let word = |plane: usize, sub: usize| {
                let at = trellis::place::<LEVELS>(plane, sub);
                _mm_set1_epi32(i32::from_le_bytes(
                    *block[at..].first_chunk().expect("a word"),
                ))
            };
            let path = word(0, sub);
            // The path begins with zeros in each block.
            let before = if sub == 0 {
                _mm_setzero_si128()
            } else {
                word(0, sub - 1)
            };
            let both = _mm_unpacklo_epi32(before, path);
            let both = _mm_unpacklo_epi64(both, both);
            let lowest = _mm_xor_si128(back::<2>(both), back::<4>(both));
            let second = _mm_xor_si128(path, _mm_xor_si128(back::<5>(both), back::<6>(both)));
            let upper = |plane: usize| {
                if plane < trellis::planes(LEVELS) {
                    word(plane, sub)
                } else {
                    _mm_setzero_si128()
                }
            };
            [lowest, second, upper(1), upper(2), upper(3), upper(4)]
        }

        /// The path moved back by `BY` values, in all four lanes, from `both`: the word before it and its own, twice.
        #[inline]
        #[$features]
        fn back<const BY: i32>(both: __m128i) -> __m128i {
            _mm_shuffle_epi32::<0b11_11_01_01>(_mm_slli_epi64::<BY>(both))
        }
    };
}
pub(super) use numbers_in;

numbers_in!(
    #[target_feature(enable = "avx2")]
);

/// All ones in each byte `j` of `spread` whose bit `j % 8` is set, zeros in the others.
#[inline]
#[target_feature(enable = "avx2")]
fn set_bits(spread: __m256i) -> __m256i {
    // Byte `j` keeps bit `j % 8`.
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
    _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit)
}

products_in!(
    #[target_feature(enable = "avx2,f16c")]
    Avx2
);

/// [`Quantize`](super::Quantize), compiled for AVX2.
#[target_feature(enable = "avx2")]
pub(super) fn quantize(x: &[f32], minimums: Minimums) -> Q8Token {
    quantized(x, minimums)
}
