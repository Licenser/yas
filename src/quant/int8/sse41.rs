//! The operations of the integer products in SSE4.1 vectors, a sub-block's 32 values in two.

use super::avx2::{four_at_in, numbers_in};
use super::{Lift, Minimums, Product, Q8Token, SUB, Signs, Simd, integers, products_in, quantized};
use crate::quant::{WeightType, trellis};
use half::f16;
use std::arch::x86_64::{
    __m128, __m128i, _mm_abs_epi8, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_add_ps,
    _mm_add_ss, _mm_and_si128, _mm_castpd_si128, _mm_castps_si128, _mm_cmpeq_epi8, _mm_cmpeq_epi16,
    _mm_cvtepi8_epi16, _mm_cvtepi16_epi32, _mm_cvtepi32_ps, _mm_cvtepu8_epi16, _mm_cvtsi64_si128,
    _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_hadd_epi16, _mm_hadd_epi32, _mm_insert_ps, _mm_load_sd,
    _mm_load_ss, _mm_loadh_pd, _mm_loadl_epi64, _mm_loadu_ps, _mm_loadu_si128, _mm_madd_epi16,
    _mm_maddubs_epi16, _mm_movehl_ps, _mm_mul_ps, _mm_mullo_epi16, _mm_mullo_epi32, _mm_or_si128,
    _mm_sad_epu8, _mm_set_epi16, _mm_set_epi32, _mm_set_epi64x, _mm_set1_epi8, _mm_set1_epi16,
    _mm_set1_epi32, _mm_set1_epi64x, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32,
    _mm_shuffle_ps, _mm_sign_epi8, _mm_slli_epi16, _mm_slli_epi32, _mm_slli_epi64, _mm_srai_epi16,
    _mm_srl_epi16, _mm_srli_epi16, _mm_srli_epi32, _mm_sub_epi16, _mm_sub_epi32, _mm_unpackhi_epi8,
    _mm_unpackhi_epi64, _mm_unpacklo_epi8, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm_xor_si128,
};
use std::ptr;

four_at_in!(
    #[target_feature(enable = "sse4.1")]
);

/// SSE4.1, the bytes of a sub-block's first 16 values in one vector and of its last in another.
pub(super) struct Sse41;

/// `$of` for both halves of a sub-block, `$h` being 0 and 1.
macro_rules! halves {
    (|$h:ident| $of:expr) => {
        [
            {
                let $h = 0;
                $of
            },
            {
                let $h = 1;
                $of
            },
        ]
    };
}

impl Simd for Sse41 {
    type Bytes = [__m128i; 2];
    type Scales = [__m128i; 2];
    /// The first halves' scales and the second halves', a sub-block's at its index.
    type BlockScales = [__m128i; 2];
    type Total = __m128i;
    type Pairs = [__m128i; 2];
    /// The sums of the first halves of four sub-blocks and of the second.
    type Fours = [__m128i; 2];

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn words(words: [u64; 4]) -> [__m128i; 2] {
        let [a, b, c, d] = words.map(u64::cast_signed);
        [_mm_set_epi64x(b, a), _mm_set_epi64x(d, c)]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn words_at([a, b, c, d]: [&u64; 4]) -> [__m128i; 2] {
        let two = |low: &u64, high: &u64| {
            // SAFETY: each pointer is of 8 bytes that may be read.
            let low = unsafe { _mm_load_sd(ptr::from_ref(low).cast()) };
            _mm_castpd_si128(unsafe { _mm_loadh_pd(low, ptr::from_ref(high).cast()) })
        };
        [two(a, b), two(c, d)]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn half_words_at(halves: [&u32; 8]) -> [__m128i; 2] {
        let (fours, _) = halves.as_chunks();
        [four_at(fours[0]), four_at(fours[1])]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn load(values: &[i8; SUB]) -> [__m128i; 2] {
        loaded(values)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn sign(values: [__m128i; 2], signs: [__m128i; 2]) -> [__m128i; 2] {
        halves!(|h| _mm_sign_epi8(values[h], signs[h]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn signs(record: [u8; 8], signs: &Signs) -> [__m128i; 2] {
        let record = _mm_set1_epi64x(i64::from_le_bytes(record));
        let (bytes, bits) = (loaded(&signs.bytes), loaded(&signs.bits));
        halves!(|h| {
            let picked = _mm_shuffle_epi8(record, bytes[h]);
            let set = _mm_cmpeq_epi8(_mm_and_si128(picked, bits[h]), bits[h]);
            // Each eight weights' count of set signs, odd or even, to the top bit of their last byte.
            let odd = _mm_slli_epi64::<63>(_mm_sad_epu8(set, _mm_setzero_si128()));
            _mm_or_si128(_mm_or_si128(set, odd), _mm_set1_epi8(1))
        })
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn abs(bytes: [__m128i; 2]) -> [__m128i; 2] {
        halves!(|h| _mm_abs_epi8(bytes[h]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn plus(levels: [__m128i; 2], deltas: [__m128i; 2]) -> [__m128i; 2] {
        halves!(|h| _mm_add_epi8(levels[h], deltas[h]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn record_scale(record: [u8; 8]) -> [__m128i; 2] {
        // Each 16-bit lane takes the record's last byte as its high byte, the scale in its top bits.
        let record = _mm_set1_epi64x(i64::from_le_bytes(record));
        let tops = _mm_shuffle_epi8(record, _mm_set1_epi16(0x0780));
        [_mm_or_si128(_mm_srli_epi16::<11>(tops), _mm_set1_epi16(1)); 2]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn nibble_scales(bytes: [u8; 8]) -> [__m128i; 2] {
        let bytes = _mm_set1_epi64x(i64::from_le_bytes(bytes));
        let nibbles = nibbles_of(bytes);
        halves!(|h| odd(_mm_cvtepu8_epi16(nibbles[h])))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn scales_of(block: [__m128i; 2], ib: usize) -> [__m128i; 2] {
        let at = u8::try_from(2 * ib).expect("eight sub-blocks");
        let lane = _mm_set1_epi16(i16::from_le_bytes([at, at + 1]));
        halves!(|h| _mm_shuffle_epi8(block[h], lane))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn times(scales: [__m128i; 2], by: i16) -> [__m128i; 2] {
        halves!(|h| _mm_mullo_epi16(scales[h], _mm_set1_epi16(by)))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn spread(four: u32) -> [__m128i; 2] {
        // Byte `i` of `four` to bytes `8 i` to `8 i + 7`.
        let four = _mm_set1_epi32(four.cast_signed());
        [
            _mm_shuffle_epi8(four, _mm_set_epi64x(0x0101_0101_0101_0101, 0)),
            _mm_shuffle_epi8(
                four,
                _mm_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202),
            ),
        ]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn indices(low: &[u8; 32], high: &[u8; 16]) -> [u32; 16] {
        let low = loaded(low);
        let [even, odd] = nibbles_of(sixteen(high));
        let sevens = _mm_set1_epi8(7);
        let (even, odd) = (_mm_and_si128(even, sevens), _mm_and_si128(odd, sevens));
        let tops = [_mm_unpacklo_epi8(even, odd), _mm_unpackhi_epi8(even, odd)];
        let quarters = halves!(|h| [
            _mm_unpacklo_epi8(low[h], tops[h]),
            _mm_unpackhi_epi8(low[h], tops[h]),
        ]);
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[[__m128i; 2]; 2], [u32; 16]>(quarters) }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn raised_scales(words: [u8; 8], high: &[u8; 16]) -> ([__m128i; 2], [i16; 32]) {
        // Lane `p` of the first halves takes scale `2 p` and of the second scale `2 p + 1`: the
        // word holding it, then the scale moved to bits 9 to 11.
        let words = _mm_shuffle_epi8(
            _mm_set1_epi64x(i64::from_le_bytes(words)),
            _mm_set_epi64x(0x0706_0706_0504_0504, 0x0302_0302_0100_0100),
        );
        let shifts = [0x0008_0200_0008_0200, 0x0001_0040_0001_0040];
        let odd = halves!(|h| {
            let lifted = _mm_mullo_epi16(words, _mm_set1_epi64x(shifts[h]));
            odd(_mm_and_si128(
                _mm_srli_epi16::<9>(lifted),
                _mm_set1_epi16(7),
            ))
        });
        // The byte of each half's two nibbles, twice in the lane of its scale.
        let places = [
            _mm_set_epi64x(0x0E0E_0C0C_0A0A_0808, 0x0606_0404_0202_0000),
            _mm_set_epi64x(0x0F0F_0D0D_0B0B_0909, 0x0707_0505_0303_0101),
        ];
        let nibbles = halves!(|h| _mm_shuffle_epi8(sixteen(high), places[h]));
        let minimums = [
            halves!(|h| minimums(odd[h], _mm_slli_epi16::<4>(nibbles[h]))),
            halves!(|h| minimums(odd[h], nibbles[h])),
        ];
        // SAFETY: an array of integers of the same size holds any bits.
        let minimums = unsafe { std::mem::transmute::<[[__m128i; 2]; 2], [i16; 32]>(minimums) };
        (halves!(|h| _mm_slli_epi16::<3>(odd[h])), minimums)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn zero() -> __m128i {
        _mm_setzero_si128()
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn less<const N: usize>(minimums: &[i16; N], sums: &[i16; N]) -> __m128i {
        let mut total = _mm_setzero_si128();
        let (minimums, sums) = (minimums.as_chunks::<8>().0, sums.as_chunks::<8>().0);
        for (minimums, sums) in minimums.iter().zip(sums) {
            // SAFETY: both hold the 16 bytes read.
            let products = unsafe {
                _mm_madd_epi16(
                    _mm_loadu_si128(minimums.as_ptr().cast()),
                    _mm_loadu_si128(sums.as_ptr().cast()),
                )
            };
            total = _mm_sub_epi32(total, products);
        }
        total
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn off(scales: [__m128i; 2], sums: &[i16; 16]) -> __m128i {
        let sums = sums.as_chunks::<8>().0;
        // SAFETY: each of `sums` holds the 16 bytes read.
        let [first, last] = halves!(|h| _mm_madd_epi16(scales[h], unsafe {
            _mm_loadu_si128(sums[h].as_ptr().cast())
        }));
        _mm_add_epi32(first, last)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn add(
        total: __m128i,
        magnitudes: [__m128i; 2],
        values: [__m128i; 2],
        scales: [__m128i; 2],
    ) -> __m128i {
        let [first, last] =
            halves!(|h| _mm_madd_epi16(_mm_maddubs_epi16(magnitudes[h], values[h]), scales[h]));
        _mm_add_epi32(_mm_add_epi32(total, first), last)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn sum(total: __m128i) -> i32 {
        let pairs = _mm_add_epi32(total, _mm_shuffle_epi32::<0b0100_1110>(total));
        _mm_cvtsi128_si32(_mm_add_epi32(
            pairs,
            _mm_shuffle_epi32::<0b1011_0001>(pairs),
        ))
    }

    #[inline]
    unsafe fn half(bits: u16) -> f32 {
        f16::from_bits(bits).to_f32_const()
    }

    #[inline]
    unsafe fn first_half([low, high, ..]: [u8; 4]) -> f32 {
        f16::from_le_bytes([low, high]).to_f32_const()
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn split(codes: &[u8; 16]) -> [__m128i; 2] {
        nibbles_of(sixteen(codes))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn nibble_levels(codes: &[u8; 16], table: &[i8; 16]) -> [__m128i; 2] {
        let codes = nibbles_of(sixteen(codes));
        // SAFETY: `table` holds the 16 bytes read.
        let table = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
        halves!(|h| _mm_shuffle_epi8(table, codes[h]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn pairs(magnitudes: [__m128i; 2], values: [__m128i; 2]) -> [__m128i; 2] {
        halves!(|h| _mm_maddubs_epi16(magnitudes[h], values[h]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn fours<const LARGEST: u8>([a, b, c, d]: [[__m128i; 2]; 4]) -> [__m128i; 2] {
        halves!(|h| fours_of::<LARGEST>([a[h], b[h], c[h], d[h]]))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn no_fours() -> [__m128i; 2] {
        [_mm_setzero_si128(); 2]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn scaled<const H: usize>(
        [first, last]: [[__m128i; 2]; 2],
        lift: Option<Lift>,
        raises: &[[i16; 8]; H],
        d: &[[f32; 8]; H],
    ) -> f32 {
        const { assert!(H == 1 || H == 2) }
        let of_halves = if H == 1 {
            let whole = [
                _mm_add_epi32(first[0], first[1]),
                _mm_add_epi32(last[0], last[1]),
            ];
            [whole; 2]
        } else {
            halves!(|h| [first[h], last[h]])
        };
        let scaled = |h: usize| {
            let mut sums = of_halves[h];
            let Lift { steps, raise } = lift.unwrap_or(Lift::NONE);
            if steps == 2 {
                sums = halves!(|q| _mm_add_epi32(sums[q], sums[q]));
            }
            if raise != 0 {
                // SAFETY: the sums are the 16 bytes read.
                let raises = unsafe { _mm_loadu_si128(raises[h].as_ptr().cast()) };
                let raises = [raises, _mm_unpackhi_epi64(raises, raises)];
                sums = halves!(|q| {
                    let off = _mm_madd_epi16(
                        _mm_cvtepi16_epi32(raises[q]),
                        _mm_set1_epi32(i32::from(raise)),
                    );
                    _mm_add_epi32(sums[q], off)
                });
            }
            let d = d[h].as_chunks::<4>().0;
            halves!(|q| {
                // SAFETY: the scales are the 16 bytes read.
                _mm_mul_ps(_mm_cvtepi32_ps(sums[q]), unsafe {
                    _mm_loadu_ps(d[q].as_ptr())
                })
            })
        };
        let mut all = scaled(0);
        if H == 2 {
            let lasts = scaled(1);
            all = halves!(|q| _mm_add_ps(all[q], lasts[q]));
        }
        total(all)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn scaled_sums(sums: &[i16; 8], d: &[f32; 8]) -> f32 {
        // SAFETY: the sums are the 16 bytes read.
        let sums = unsafe { _mm_loadu_si128(sums.as_ptr().cast()) };
        let sums = [sums, _mm_unpackhi_epi64(sums, sums)];
        let d = d.as_chunks::<4>().0;
        total(halves!(|q| {
            // SAFETY: the scales are the 16 bytes read.
            let d = unsafe { _mm_loadu_ps(d[q].as_ptr()) };
            _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(sums[q])), d)
        }))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn word_indices(low: &[u8; 32], words: &[u8; 16]) -> [u32; 16] {
        let (low, words) = (loaded(low), sixteen(words));
        // The bytes of word `w`, for each of four 16-bit lanes.
        let word = |w: i64| (w << 9 | 1 << 8 | w << 1) * 0x0001_0001_0001_0001;
        // Index `l` of a sub-block's four takes its word times 2 ^ (9 - 3 l): its bits at 9 to 11.
        let lifts = _mm_set1_epi64x(0x0001_0008_0040_0200);
        let tops = |first: i64| {
            let spread = _mm_shuffle_epi8(words, _mm_set_epi64x(word(first + 1), word(first)));
            let lifted = _mm_mullo_epi16(spread, lifts);
            _mm_srli_epi16::<1>(_mm_and_si128(lifted, _mm_set1_epi16(0x0E00)))
        };
        let zero = _mm_setzero_si128();
        let quarters = [
            _mm_or_si128(_mm_unpacklo_epi8(low[0], zero), tops(0)),
            _mm_or_si128(_mm_unpackhi_epi8(low[0], zero), tops(2)),
            _mm_or_si128(_mm_unpacklo_epi8(low[1], zero), tops(4)),
            _mm_or_si128(_mm_unpackhi_epi8(low[1], zero), tops(6)),
        ];
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[__m128i; 4], [u32; 16]>(quarters) }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn raised_word_scales(words: &[u8; 16]) -> ([__m128i; 2], [i16; 8]) {
        let words = sixteen(words);
        let odd = odd(_mm_and_si128(
            _mm_srli_epi16::<12>(words),
            _mm_set1_epi16(7),
        ));
        // SAFETY: an array of integers of the same size holds any bits.
        let minimums = unsafe { std::mem::transmute::<__m128i, [i16; 8]>(minimums(odd, words)) };
        ([_mm_slli_epi16::<3>(odd); 2], minimums)
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn bit_signs(bits: [u8; 4]) -> [__m128i; 2] {
        // SAFETY: the CPU has SSE4.1.
        let spread = unsafe { Self::spread(u32::from_le_bytes(bits)) };
        halves!(|h| _mm_or_si128(set_bits(spread[h]), _mm_set1_epi8(1)))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn raised(levels: [__m128i; 2], bits: [u8; 4], by: i8) -> [__m128i; 2] {
        // SAFETY: the CPU has SSE4.1.
        let spread = unsafe { Self::spread(u32::from_le_bytes(bits)) };
        let by = _mm_set1_epi8(by);
        halves!(|h| _mm_add_epi8(levels[h], _mm_and_si128(set_bits(spread[h]), by)))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn odd_bit_signs(record: [u8; 8]) -> [__m128i; 2] {
        let record = _mm_set1_epi64x(i64::from_le_bytes(record));
        let bytes = [
            _mm_set_epi64x(0x0303_0303_0303_0303, 0x0101_0101_0101_0101),
            _mm_set_epi64x(0x0707_0707_0707_0707, 0x0505_0505_0505_0505),
        ];
        halves!(|h| {
            let set = set_bits(_mm_shuffle_epi8(record, bytes[h]));
            _mm_or_si128(set, _mm_set1_epi8(1))
        })
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn bit_pairs(bytes: [u8; 8]) -> [__m128i; 2] {
        let bytes = _mm_set1_epi64x(i64::from_le_bytes(bytes));
        // Each byte in the low halves of two 16-bit lanes.
        let lanes = [
            _mm_set_epi64x(
                0x8003_8003_8002_8002_u64.cast_signed(),
                0x8001_8001_8000_8000_u64.cast_signed(),
            ),
            _mm_set_epi64x(
                0x8007_8007_8006_8006_u64.cast_signed(),
                0x8005_8005_8004_8004_u64.cast_signed(),
            ),
        ];
        halves!(|h| {
            let twice = _mm_shuffle_epi8(bytes, lanes[h]);
            // The first lane takes pairs 0 and 1 to bits 4 and 12, the second pairs 2 and 3.
            let nibbles = _mm_and_si128(twice, _mm_set1_epi32(0x00F0_000F));
            let lifted = _mm_mullo_epi16(nibbles, _mm_set1_epi32(0x0041_0410));
            _mm_srli_epi16::<4>(_mm_and_si128(lifted, _mm_set1_epi8(0x30)))
        })
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn nibbles(bytes: &[u8; 16]) -> [__m128i; 2] {
        let [low, high] = nibbles_of(sixteen(bytes));
        [_mm_unpacklo_epi8(low, high), _mm_unpackhi_epi8(low, high)]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn bits(bytes: &[u8; SUB], from: usize, mask: u8) -> [__m128i; 2] {
        let bytes = loaded(bytes);
        let from = _mm_cvtsi64_si128(i64::try_from(from).expect("under 8 bits"));
        let mask = _mm_set1_epi8(mask.cast_signed());
        halves!(|h| _mm_and_si128(_mm_srl_epi16(bytes[h], from), mask))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn topped(low: [__m128i; 2], high: [__m128i; 2]) -> [__m128i; 2] {
        halves!(|h| _mm_or_si128(low[h], _mm_slli_epi16::<4>(high[h])))
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn byte_scales(bytes: &[u8; 16]) -> [__m128i; 2] {
        let pairs = sixteen(bytes);
        [
            _mm_srai_epi16::<5>(_mm_slli_epi16::<8>(pairs)),
            _mm_slli_epi16::<3>(_mm_srai_epi16::<8>(pairs)),
        ]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn sub_scales(bytes: [u8; 8]) -> [__m128i; 2] {
        let scales = _mm_cvtepi8_epi16(_mm_set1_epi64x(i64::from_le_bytes(bytes)));
        [_mm_slli_epi16::<3>(scales); 2]
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn nine_bit_indices(low: &[u8; 64], high: [u8; 8]) -> [u16; 64] {
        // Lane `j` of each 8 indices keeps bit `j` of their byte of `high`.
        let bit = _mm_set_epi16(0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1);
        let ninth = _mm_set1_epi16(0x100);
        let mut eighths = [_mm_setzero_si128(); 8];
        let (lows, _) = low.as_chunks::<8>();
        for ((eighth, low), high) in eighths.iter_mut().zip(lows).zip(high) {
            // SAFETY: `low` holds the 8 bytes read.
            let low = unsafe { _mm_loadl_epi64(low.as_ptr().cast()) };
            let set = _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16(i16::from(high)), bit), bit);
            *eighth = _mm_or_si128(_mm_cvtepu8_epi16(low), _mm_and_si128(set, ninth));
        }
        // SAFETY: an array of integers of the same size holds any bits.
        unsafe { std::mem::transmute::<[__m128i; 8], [u16; 64]>(eighths) }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn named<const LEVELS: usize>(block: &[u8], ib: usize) -> [__m128i; 2] {
        // Bit `t` belongs to value `8 * (t % 4) + t / 4`: lane `l` times 2 ^ (3 - l) has the bits of eight values, in
        // order, atop the nibbles of a word.
        let lifts = _mm_set_epi32(1, 2, 4, 8);
        let lowest = |words: __m128i| {
            let tops = _mm_srli_epi32::<3>(_mm_mullo_epi32(words, lifts));
            _mm_and_si128(tops, _mm_set1_epi32(0x1111_1111))
        };
        let bytes = |nibbles: __m128i| {
            let [low, high] = nibbles_of(nibbles);
            [_mm_unpacklo_epi8(low, high), _mm_unpackhi_epi8(low, high)]
        };
        let bits = numbers::<LEVELS>(block, ib).map(lowest);
        let pair = |j: usize| _mm_or_si128(bits[j], _mm_slli_epi32::<1>(bits[j + 1]));
        let lower = bytes(_mm_or_si128(pair(0), _mm_slli_epi32::<2>(pair(2))));
        let upper = bytes(pair(4));
        let numbers = halves!(|h| _mm_or_si128(lower[h], _mm_slli_epi16::<4>(upper[h])));
        let mut named = [_mm_setzero_si128(); 2];
        let (table, _) = block[..LEVELS].as_chunks::<16>();
        for (k, levels) in (0_i8..).step_by(16).zip(table) {
            let levels = sixteen(levels);
            named = halves!(|h| {
                // Numbers outside of this part get their top bit set, for which a shuffle gives 0.
                let within = _mm_xor_si128(numbers[h], _mm_set1_epi8(k));
                let within = _mm_add_epi8(within, _mm_set1_epi8(0x70));
                _mm_or_si128(named[h], _mm_shuffle_epi8(levels, within))
            });
        }
        named
    }
}

/// The bytes of `bytes`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn sixteen(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` holds the 16 bytes read.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// The first 16 of `values`, a byte each, and the last.
#[inline]
#[target_feature(enable = "sse4.1")]
fn loaded<T>(values: &[T; SUB]) -> [__m128i; 2] {
    const { assert!(size_of::<T>() == 1) }
    let at = values.as_ptr().cast::<__m128i>();
    // SAFETY: `values` holds the 32 bytes read.
    unsafe { [_mm_loadu_si128(at), _mm_loadu_si128(at.add(1))] }
}

/// The low nibbles of `bytes` and the high ones, a byte each.
#[inline]
#[target_feature(enable = "sse4.1")]
fn nibbles_of(bytes: __m128i) -> [__m128i; 2] {
    let fifteens = _mm_set1_epi8(0x0F);
    [
        _mm_and_si128(bytes, fifteens),
        _mm_and_si128(_mm_srli_epi16::<4>(bytes), fifteens),
    ]
}

/// `2 s + 1` for each 16-bit `s` of `scales`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn odd(scales: __m128i) -> __m128i {
    _mm_add_epi16(_mm_add_epi16(scales, scales), _mm_set1_epi16(1))
}

/// Each of `scales` times 7, or times 9 where the top bit of its lane of `tops` is set.
#[inline]
#[target_feature(enable = "sse4.1")]
fn minimums(scales: __m128i, tops: __m128i) -> __m128i {
    let sevens = _mm_sub_epi16(_mm_slli_epi16::<3>(scales), scales);
    let twice = _mm_and_si128(_mm_srai_epi16::<15>(tops), _mm_add_epi16(scales, scales));
    _mm_add_epi16(sevens, twice)
}

/// The sums of `a`, `b`, `c` and `d`, the pairs of 16 products of magnitudes of `LARGEST` at most each.
#[inline]
#[target_feature(enable = "sse4.1")]
fn fours_of<const LARGEST: u8>([a, b, c, d]: [__m128i; 4]) -> __m128i {
    let wide = |sums| _mm_madd_epi16(sums, _mm_set1_epi16(1));
    if LARGEST <= 31 {
        // Eight products of at most 31 x 128 fit 16 bits.
        let (first, last) = (_mm_hadd_epi16(a, b), _mm_hadd_epi16(c, d));
        wide(_mm_hadd_epi16(first, last))
    } else if LARGEST <= 63 {
        // Four products of at most 63 x 128 fit 16 bits.
        let (first, last) = (_mm_hadd_epi16(a, b), _mm_hadd_epi16(c, d));
        _mm_hadd_epi32(wide(first), wide(last))
    } else {
        let first = _mm_hadd_epi32(wide(a), wide(b));
        _mm_hadd_epi32(first, _mm_hadd_epi32(wide(c), wide(d)))
    }
}

numbers_in!(
    #[target_feature(enable = "sse4.1")]
);

/// All ones in each byte `j` of `spread` whose bit `j % 8` is set, zeros in the others.
#[inline]
#[target_feature(enable = "sse4.1")]
fn set_bits(spread: __m128i) -> __m128i {
    // Byte `j` keeps bit `j % 8`.
    let bit = _mm_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
    _mm_cmpeq_epi8(_mm_and_si128(spread, bit), bit)
}

products_in!(
    #[target_feature(enable = "sse4.1")]
    Sse41
);

/// [`Quantize`](super::Quantize), compiled for SSE4.1.
#[target_feature(enable = "sse4.1")]
pub(super) fn quantize(x: &[f32], minimums: Minimums) -> Q8Token {
    quantized(x, minimums)
}

/// The sum of eight `scaled` sums, in the order of [`scaled_total`](super::scaled_total).
#[inline]
#[target_feature(enable = "sse4.1")]
fn total([first, last]: [__m128; 2]) -> f32 {
    let pairs = _mm_add_ps(first, last);
    let two = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<0b01>(two, two)))
}
