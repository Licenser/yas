//! Writes the blocks of packed runs in AVX-512's vectors, by the steps of [`avx2`](super::avx2) with twice the weights
//! in each.

use super::{BLOCK, PLANE, RUN, Run, SHARED};
use std::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_storeu_si128, _mm256_alignr_epi32, _mm256_loadu_si256,
    _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_srli_epi32,
    _mm256_ternarylogic_epi32, _mm256_xor_si256, _mm512_and_si512, _mm512_andnot_si512,
    _mm512_broadcast_i64x4, _mm512_extracti32x4_epi32, _mm512_or_si512, _mm512_permutex2var_epi64,
    _mm512_set1_epi8, _mm512_set1_epi32, _mm512_setr_epi32, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_slli_epi16, _mm512_slli_epi32, _mm512_srli_epi16,
    _mm512_srlv_epi32, _mm512_unpackhi_epi8, _mm512_unpacklo_epi8,
};
use std::array::from_fn;

/// The 32 bytes of `plane`.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
fn load(plane: &[u8; PLANE]) -> __m256i {
    // SAFETY: the bytes are as many as a vector's.
    unsafe { _mm256_loadu_si256(plane.as_ptr().cast()) }
}

/// The bits that are set in one of the three or in all.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
fn xor3(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    _mm256_ternarylogic_epi32::<0x96>(a, b, c)
}

/// The codes of `run`: half byte `j` of word `w` of the four `g` is that of weight `32 w + 8 g + j`, the first two `g`
/// one after another in the first vector and the others in the second.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
fn codes(run: Run) -> [__m512i; 2] {
    let first = load(&run.planes[0]);
    let (zeroth, second) = if run.long {
        (first, load(&run.planes[1]))
    } else {
        // The path's word before each, zeros before the first.
        let before = _mm256_alignr_epi32::<7>(first, _mm256_setzero_si256());
        let two = [
            _mm256_slli_epi32::<2>(first),
            _mm256_srli_epi32::<30>(before),
        ];
        let four = [
            _mm256_slli_epi32::<4>(first),
            _mm256_srli_epi32::<28>(before),
        ];
        let five = [
            _mm256_slli_epi32::<5>(first),
            _mm256_srli_epi32::<27>(before),
        ];
        let six = [
            _mm256_slli_epi32::<6>(first),
            _mm256_srli_epi32::<26>(before),
        ];
        (
            _mm256_xor_si256(xor3(two[0], two[1], four[0]), four[1]),
            xor3(xor3(first, five[0], five[1]), six[0], six[1]),
        )
    };
    let top = run.planes.len() - 1;
    let below = _mm256_xor_si256(load(&run.planes[top]), _mm256_set1_epi32(-1));
    let third = load(&run.planes[top - 1]);
    let [zeroth, second, third] = [zeroth, second, third].map(|bits| _mm256_xor_si256(bits, below));
    let [zeroth, second, third, below] =
        [zeroth, second, third, below].map(|bits| _mm512_broadcast_i64x4(bits));
    [
        _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
        _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
    ]
    .map(|g| {
        // Bit `g` of each half byte, as its lowest.
        let of =
            |bits| _mm512_and_si512(_mm512_srlv_epi32(bits, g), _mm512_set1_epi32(0x1111_1111));
        let lower = _mm512_or_si512(of(zeroth), _mm512_slli_epi32::<1>(of(second)));
        let upper = _mm512_or_si512(of(third), _mm512_slli_epi32::<1>(of(below)));
        _mm512_or_si512(lower, _mm512_slli_epi32::<2>(upper))
    })
}

/// The half bytes of `low` and of `high`, two `g` of [`codes`] each, as the halves of bytes: per word `w` the 16 of both
/// `g` in a lane, those of the lower four words and then of the others.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn join(low: __m512i, high: __m512i) -> [__m512i; 2] {
    let lower = _mm512_set1_epi8(15);
    let even = _mm512_or_si512(
        _mm512_and_si512(low, lower),
        _mm512_slli_epi16::<4>(_mm512_and_si512(high, lower)),
    );
    let odd = _mm512_or_si512(
        _mm512_and_si512(_mm512_srli_epi16::<4>(low), lower),
        _mm512_andnot_si512(lower, high),
    );
    // Eight bytes of each word: of words 0, 1, 4 and 5 for the first `g` and the second, then of 2, 3, 6 and 7.
    let first = _mm512_unpacklo_epi8(even, odd);
    let rest = _mm512_unpackhi_epi8(even, odd);
    [
        _mm512_setr_epi64(0, 4, 1, 5, 8, 12, 9, 13),
        _mm512_setr_epi64(2, 6, 3, 7, 10, 14, 11, 15),
    ]
    .map(|places| _mm512_permutex2var_epi64(first, places, rest))
}

/// The four lanes of `x`.
#[target_feature(enable = "avx512f")]
#[inline]
fn lanes(x: __m512i) -> [__m128i; 4] {
    [
        _mm512_extracti32x4_epi32::<0>(x),
        _mm512_extracti32x4_epi32::<1>(x),
        _mm512_extracti32x4_epi32::<2>(x),
        _mm512_extracti32x4_epi32::<3>(x),
    ]
}

/// Writes a block of `scale` and of 16 bytes of codes.
#[target_feature(enable = "avx512f")]
#[inline]
fn write(block: &mut [u8; BLOCK], scale: u8, codes: __m128i) {
    block[0] = scale;
    // SAFETY: 16 bytes follow the scale.
    unsafe { _mm_storeu_si128(block[1..].as_mut_ptr().cast(), codes) };
}

/// [`Kernels::row`](super::Kernels::row).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn write_row(run: Run, scales: [u8; 8], out: &mut [[u8; BLOCK]; 8]) {
    let [low, high] = codes(run);
    let blocks = join(low, high).into_iter().flat_map(|four| lanes(four));
    for ((block, scale), codes) in out.iter_mut().zip(scales).zip(blocks) {
        write(block, scale, codes);
    }
}

/// [`Kernels::columns`](super::Kernels::columns).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) fn write_columns(
    runs: &[Run; SHARED],
    scales: &[u8; RUN],
    out: &mut [u8],
    width: usize,
) {
    // Of 16 rows a lane, their bytes of each two columns 16 apart: a lane's rows are 32 after those of the lane before.
    let mut groups = [[_mm512_setzero_si512(); SHARED / 2]; 4];
    for at in 0..SHARED / 2 {
        let (low, high) = (codes(runs[at]), codes(runs[at + SHARED / 2]));
        let bytes = [join(low[0], high[0]), join(low[1], high[1])];
        for (group, bytes) in groups.iter_mut().zip(bytes.into_iter().flatten()) {
            group[at] = bytes;
        }
    }
    for (first, group) in [0, RUN / 2, 16, RUN / 2 + 16].into_iter().zip(groups) {
        for (row, codes) in (first..).zip(turned(group)) {
            for (row, codes) in (row..).step_by(32).zip(lanes(codes)) {
                let block = out[row * width..].first_chunk_mut().expect("a block");
                write(block, scales[row], codes);
            }
        }
    }
}

/// Byte `i` of each of `rows` as row `i`, in each lane.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn turned(mut rows: [__m512i; 16]) -> [__m512i; 16] {
    // Four times, each row's bytes go between those of the row eight on.
    for _ in 0..4 {
        rows = from_fn(|at| {
            let (one, other) = (rows[at / 2], rows[at / 2 + 8]);
            if at % 2 == 0 {
                _mm512_unpacklo_epi8(one, other)
            } else {
                _mm512_unpackhi_epi8(one, other)
            }
        });
    }
    rows
}
