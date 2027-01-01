//! What the integer products of sets after AVX2 do as AVX2 does it, compiled for the set of their kernels.

/// The operations of [`Simd`](super::Simd) named here, as [`Avx2`](super::avx2::Avx2) has them.
macro_rules! as_avx2 {
    ($($name:ident($($at:ident: $of:ty),*) -> $gives:ty;)*) => {$(
        #[inline]
        #[target_feature(enable = "avx2,f16c")]
        unsafe fn $name($($at: $of),*) -> $gives {
            // SAFETY: the CPU has AVX2 and F16C.
            unsafe { <Avx2 as Simd>::$name($($at),*) }
        }
    )*};
}
pub(super) use as_avx2;

/// Every operation that decodes a sub-block, as [`Avx2`](super::avx2::Avx2) has it.
macro_rules! decoding_as_avx2 {
    () => {
        type Bytes = __m256i;
        type Scales = __m256i;
        type BlockScales = __m256i;

        as_avx2! {
            words(words: [u64; 4]) -> __m256i;
            words_at(words: [&u64; 4]) -> __m256i;
            half_words_at(halves: [&u32; 8]) -> __m256i;
            load(values: &[i8; SUB]) -> __m256i;
            sign(values: __m256i, signs: __m256i) -> __m256i;
            signs(record: [u8; 8], signs: &Signs) -> __m256i;
            abs(bytes: __m256i) -> __m256i;
            plus(levels: __m256i, deltas: __m256i) -> __m256i;
            record_scale(record: [u8; 8]) -> __m256i;
            nibble_scales(bytes: [u8; 8]) -> __m256i;
            scales_of(block: __m256i, ib: usize) -> __m256i;
            times(scales: __m256i, by: i16) -> __m256i;
            spread(four: u32) -> __m256i;
            indices(low: &[u8; 32], high: &[u8; 16]) -> [u32; 16];
            raised_scales(words: [u8; 8], high: &[u8; 16]) -> (__m256i, [i16; 32]);
            half(bits: u16) -> f32;
            first_half(bytes: [u8; 4]) -> f32;
            split(codes: &[u8; 16]) -> __m256i;
            nibble_levels(codes: &[u8; 16], table: &[i8; 16]) -> __m256i;
            word_indices(low: &[u8; 32], words: &[u8; 16]) -> [u32; 16];
            raised_word_scales(words: &[u8; 16]) -> (__m256i, [i16; 8]);
            bit_signs(bits: [u8; 4]) -> __m256i;
            odd_bit_signs(record: [u8; 8]) -> __m256i;
            raised(levels: __m256i, bits: [u8; 4], by: i8) -> __m256i;
            bit_pairs(bytes: [u8; 8]) -> __m256i;
            nibbles(bytes: &[u8; 16]) -> __m256i;
            bits(bytes: &[u8; SUB], from: usize, mask: u8) -> __m256i;
            topped(low: __m256i, high: __m256i) -> __m256i;
            byte_scales(bytes: &[u8; 16]) -> __m256i;
            sub_scales(bytes: [u8; 8]) -> __m256i;
            nine_bit_indices(low: &[u8; 64], high: [u8; 8]) -> [u16; 64];
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn off(scales: __m256i, sums: &[i16; 16]) -> __m256i {
            // SAFETY: the CPU has AVX2.
            unsafe { Avx2::off(scales, sums) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn less<const N: usize>(minimums: &[i16; N], sums: &[i16; N]) -> __m256i {
            // SAFETY: the CPU has AVX2.
            unsafe { Avx2::less(minimums, sums) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn scaled_sums(sums: &[i16; 8], d: &[f32; 8]) -> f32 {
            // SAFETY: the CPU has AVX2.
            unsafe { Avx2::scaled_sums(sums, d) }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn named<const LEVELS: usize>(block: &[u8], ib: usize) -> __m256i {
            // SAFETY: the CPU has AVX2.
            unsafe { Avx2::named::<LEVELS>(block, ib) }
        }
    };
}
pub(super) use decoding_as_avx2;
