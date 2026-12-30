//! Writes the blocks of packed runs in SSE4.1's vectors, half a run at a time. How bits come together to codes and codes
//! to blocks follows Aether's `packed_expert_avx2.cpp`, Basalt's file, under the two projects' MIT licences in
//! `third_party/`.

use super::{BLOCK, PLANE, RUN, Run, SHARED};
use std::arch::x86_64::{
    __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_or_si128,
    _mm_set1_epi8, _mm_set1_epi32, _mm_setzero_si128, _mm_slli_epi16, _mm_slli_epi32,
    _mm_slli_si128, _mm_srl_epi32, _mm_srli_epi16, _mm_srli_epi32, _mm_storeu_si128,
    _mm_unpackhi_epi8, _mm_unpackhi_epi64, _mm_unpacklo_epi8, _mm_unpacklo_epi64, _mm_xor_si128,
};
use std::array::from_fn;

/// The 16 bytes of `plane` from byte `from` on.
#[target_feature(enable = "sse4.1")]
#[inline]
fn load(plane: &[u8; PLANE], from: usize) -> __m128i {
    let bytes: &[u8; 16] = plane[from..].first_chunk().expect("16 bytes of a plane");
    // SAFETY: the bytes are as many as a vector's.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// The codes of a `half` of `run`: half byte `j` of word `w` of the four `g` is that of its weight `32 w + 8 g + j`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn codes(run: Run, half: usize) -> [__m128i; 4] {
    let of_half = |plane: usize| load(&run.planes[plane], PLANE / 2 * half);
    let first = of_half(0);
    let (zeroth, second) = if run.long {
        (first, of_half(1))
    } else {
        // The path's word before each, zeros before the run's first.
        let before = if half == 0 {
            _mm_slli_si128::<4>(first)
        } else {
            load(&run.planes[0], PLANE / 2 - 4)
        };
        let two = _mm_or_si128(_mm_slli_epi32::<2>(first), _mm_srli_epi32::<30>(before));
        let four = _mm_or_si128(_mm_slli_epi32::<4>(first), _mm_srli_epi32::<28>(before));
        let five = _mm_or_si128(_mm_slli_epi32::<5>(first), _mm_srli_epi32::<27>(before));
        let six = _mm_or_si128(_mm_slli_epi32::<6>(first), _mm_srli_epi32::<26>(before));
        let second = _mm_xor_si128(first, _mm_xor_si128(five, six));
        (_mm_xor_si128(two, four), second)
    };
    let top = run.planes.len() - 1;
    let below = _mm_xor_si128(of_half(top), _mm_set1_epi32(-1));
    let third = of_half(top - 1);
    let [zeroth, second, third] = [zeroth, second, third].map(|bits| _mm_xor_si128(bits, below));
    // Bit `g` of each half byte, as its lowest.
    let of = |bits: __m128i, g: i32| {
        let shifted = _mm_srl_epi32(bits, _mm_cvtsi32_si128(g));
        _mm_and_si128(shifted, _mm_set1_epi32(0x1111_1111))
    };
    [0, 1, 2, 3].map(|g| {
        let lower = _mm_or_si128(of(zeroth, g), _mm_slli_epi32::<1>(of(second, g)));
        let upper = _mm_or_si128(of(third, g), _mm_slli_epi32::<1>(of(below, g)));
        _mm_or_si128(lower, _mm_slli_epi32::<2>(upper))
    })
}

/// The half bytes of `low` and of `high` as the halves of bytes: those of the lower two words, then of the upper two.
#[target_feature(enable = "sse4.1")]
#[inline]
fn join(low: __m128i, high: __m128i) -> [__m128i; 2] {
    let lower = _mm_set1_epi8(15);
    let even = _mm_or_si128(
        _mm_and_si128(low, lower),
        _mm_slli_epi16::<4>(_mm_and_si128(high, lower)),
    );
    let odd = _mm_or_si128(
        _mm_and_si128(_mm_srli_epi16::<4>(low), lower),
        _mm_andnot_si128(lower, high),
    );
    [_mm_unpacklo_epi8(even, odd), _mm_unpackhi_epi8(even, odd)]
}

/// Per word, the 16 bytes of its block, from those of their halves.
#[target_feature(enable = "sse4.1")]
#[inline]
fn blocks(first: [__m128i; 2], second: [__m128i; 2]) -> [__m128i; 4] {
    [
        _mm_unpacklo_epi64(first[0], second[0]),
        _mm_unpackhi_epi64(first[0], second[0]),
        _mm_unpacklo_epi64(first[1], second[1]),
        _mm_unpackhi_epi64(first[1], second[1]),
    ]
}

/// Writes a block of `scale` and of 16 bytes of codes.
#[target_feature(enable = "sse4.1")]
#[inline]
fn write(block: &mut [u8; BLOCK], scale: u8, codes: __m128i) {
    block[0] = scale;
    // SAFETY: 16 bytes follow the scale.
    unsafe { _mm_storeu_si128(block[1..].as_mut_ptr().cast(), codes) };
}

/// [`Kernels::row`](super::Kernels::row).
#[target_feature(enable = "sse4.1")]
pub(super) fn write_row(run: Run, scales: [u8; 8], out: &mut [[u8; BLOCK]; 8]) {
    let halves = out.as_chunks_mut::<4>().0.iter_mut();
    for (half, (out, scales)) in halves.zip(scales.as_chunks::<4>().0).enumerate() {
        let [a, b, c, d] = codes(run, half);
        let words = blocks(join(a, c), join(b, d));
        for ((block, &scale), codes) in out.iter_mut().zip(scales).zip(words) {
            write(block, scale, codes);
        }
    }
}

/// [`Kernels::columns`](super::Kernels::columns).
#[target_feature(enable = "sse4.1")]
pub(super) fn write_columns(
    runs: &[Run; SHARED],
    scales: &[u8; RUN],
    out: &mut [u8],
    width: usize,
) {
    for half in 0..2 {
        // Of 16 rows, their bytes of each two columns 16 apart: from rows `32 w` of the half on by `w` below 4, then 16
        // further.
        let mut groups = [[_mm_setzero_si128(); SHARED / 2]; 8];
        for at in 0..SHARED / 2 {
            let (low, high) = (codes(runs[at], half), codes(runs[at + SHARED / 2], half));
            let first = blocks(join(low[0], high[0]), join(low[1], high[1]));
            let second = blocks(join(low[2], high[2]), join(low[3], high[3]));
            for (group, bytes) in groups.iter_mut().zip(first.into_iter().chain(second)) {
                group[at] = bytes;
            }
        }
        for (number, group) in groups.into_iter().enumerate() {
            let from = RUN / 2 * half + 32 * (number % 4) + 16 * (number / 4);
            for (row, codes) in (from..).zip(turned(group)) {
                let block = out[row * width..].first_chunk_mut().expect("a block");
                write(block, scales[row], codes);
            }
        }
    }
}

/// Byte `i` of each of `rows` as row `i`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn turned(mut rows: [__m128i; 16]) -> [__m128i; 16] {
    // Four times, each row's bytes go between those of the row eight on.
    for _ in 0..4 {
        rows = from_fn(|at| {
            let (one, other) = (rows[at / 2], rows[at / 2 + 8]);
            if at % 2 == 0 {
                _mm_unpacklo_epi8(one, other)
            } else {
                _mm_unpackhi_epi8(one, other)
            }
        });
    }
    rows
}
