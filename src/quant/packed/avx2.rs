//! Writes the blocks of packed runs in AVX2's vectors. How bits come together to codes and codes to blocks follows
//! Aether's `packed_expert_avx2.cpp`, Basalt's file, under the two projects' MIT licences in `third_party/`.

use super::{BLOCK, PLANE, RUN, Run, SHARED};
use std::arch::x86_64::{
    __m128i, __m256i, _mm_cvtsi32_si128, _mm_storeu_si128, _mm256_and_si256, _mm256_andnot_si256,
    _mm256_blend_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi8, _mm256_set1_epi32,
    _mm256_setr_epi32, _mm256_setzero_si256, _mm256_slli_epi16, _mm256_slli_epi32,
    _mm256_srl_epi32, _mm256_srli_epi16, _mm256_srli_epi32, _mm256_unpackhi_epi8,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi8, _mm256_unpacklo_epi64, _mm256_xor_si256,
};
use std::array::from_fn;

/// The 32 bytes of `plane`.
#[target_feature(enable = "avx2")]
#[inline]
fn load(plane: &[u8; PLANE]) -> __m256i {
    // SAFETY: the bytes are as many as a vector's.
    unsafe { _mm256_loadu_si256(plane.as_ptr().cast()) }
}

/// The codes of `run`: half byte `j` of word `w` of the four `g` is that of weight `32 w + 8 g + j`.
#[target_feature(enable = "avx2")]
#[inline]
fn codes(run: Run) -> [__m256i; 4] {
    let first = load(&run.planes[0]);
    let (zeroth, second) = if run.long {
        (first, load(&run.planes[1]))
    } else {
        // The path's word before each, zeros before the first.
        let turned = _mm256_permutevar8x32_epi32(first, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        let before = _mm256_blend_epi32::<1>(turned, _mm256_setzero_si256());
        let two = _mm256_or_si256(
            _mm256_slli_epi32::<2>(first),
            _mm256_srli_epi32::<30>(before),
        );
        let four = _mm256_or_si256(
            _mm256_slli_epi32::<4>(first),
            _mm256_srli_epi32::<28>(before),
        );
        let five = _mm256_or_si256(
            _mm256_slli_epi32::<5>(first),
            _mm256_srli_epi32::<27>(before),
        );
        let six = _mm256_or_si256(
            _mm256_slli_epi32::<6>(first),
            _mm256_srli_epi32::<26>(before),
        );
        let second = _mm256_xor_si256(first, _mm256_xor_si256(five, six));
        (_mm256_xor_si256(two, four), second)
    };
    let top = run.planes.len() - 1;
    let below = _mm256_xor_si256(load(&run.planes[top]), _mm256_set1_epi32(-1));
    let third = load(&run.planes[top - 1]);
    let [zeroth, second, third] = [zeroth, second, third].map(|bits| _mm256_xor_si256(bits, below));
    // Bit `g` of each half byte, as its lowest.
    let of = |bits: __m256i, g: i32| {
        _mm256_and_si256(
            _mm256_srl_epi32(bits, _mm_cvtsi32_si128(g)),
            _mm256_set1_epi32(0x1111_1111),
        )
    };
    [0, 1, 2, 3].map(|g| {
        let lower = _mm256_or_si256(of(zeroth, g), _mm256_slli_epi32::<1>(of(second, g)));
        let upper = _mm256_or_si256(of(third, g), _mm256_slli_epi32::<1>(of(below, g)));
        _mm256_or_si256(lower, _mm256_slli_epi32::<2>(upper))
    })
}

/// The half bytes of `low` and of `high` as the halves of bytes: those of the lower two words of each lane, then of the
/// upper two.
#[target_feature(enable = "avx2")]
#[inline]
fn join(low: __m256i, high: __m256i) -> [__m256i; 2] {
    let lower = _mm256_set1_epi8(15);
    let even = _mm256_or_si256(
        _mm256_and_si256(low, lower),
        _mm256_slli_epi16::<4>(_mm256_and_si256(high, lower)),
    );
    let odd = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16::<4>(low), lower),
        _mm256_andnot_si256(lower, high),
    );
    [
        _mm256_unpacklo_epi8(even, odd),
        _mm256_unpackhi_epi8(even, odd),
    ]
}

/// Per word `w` below 4, the 16 bytes of the blocks of words `w` and `w + 4` a lane, from those of their halves.
#[target_feature(enable = "avx2")]
#[inline]
fn blocks(first: [__m256i; 2], second: [__m256i; 2]) -> [__m256i; 4] {
    [
        _mm256_unpacklo_epi64(first[0], second[0]),
        _mm256_unpackhi_epi64(first[0], second[0]),
        _mm256_unpacklo_epi64(first[1], second[1]),
        _mm256_unpackhi_epi64(first[1], second[1]),
    ]
}

/// Writes a block of `scale` and of 16 bytes of codes.
#[target_feature(enable = "avx2")]
#[inline]
fn write(block: &mut [u8; BLOCK], scale: u8, codes: __m128i) {
    block[0] = scale;
    // SAFETY: 16 bytes follow the scale.
    unsafe { _mm_storeu_si128(block[1..].as_mut_ptr().cast(), codes) };
}

/// [`Kernels::row`](super::Kernels::row).
#[target_feature(enable = "avx2")]
pub(super) fn write_row(run: Run, scales: [u8; 8], out: &mut [[u8; BLOCK]; 8]) {
    let [a, b, c, d] = codes(run);
    let words = blocks(join(a, c), join(b, d));
    let (lower, upper) = out.split_at_mut(4);
    for (w, (one, other)) in lower.iter_mut().zip(upper).enumerate() {
        write(one, scales[w], _mm256_castsi256_si128(words[w]));
        write(
            other,
            scales[w + 4],
            _mm256_extracti128_si256::<1>(words[w]),
        );
    }
}

/// [`Kernels::columns`](super::Kernels::columns).
#[target_feature(enable = "avx2")]
pub(super) fn write_columns(
    runs: &[Run; SHARED],
    scales: &[u8; RUN],
    out: &mut [u8],
    width: usize,
) {
    // Of 16 rows a lane, their bytes of each two columns 16 apart: from rows `32 w` on by `w` below 4, then 16 further.
    let mut groups = [[_mm256_setzero_si256(); SHARED / 2]; 8];
    for at in 0..SHARED / 2 {
        let (low, high) = (codes(runs[at]), codes(runs[at + SHARED / 2]));
        let first = blocks(join(low[0], high[0]), join(low[1], high[1]));
        let second = blocks(join(low[2], high[2]), join(low[3], high[3]));
        for (group, bytes) in groups.iter_mut().zip(first.into_iter().chain(second)) {
            group[at] = bytes;
        }
    }
    for (number, group) in groups.into_iter().enumerate() {
        let from = 32 * (number % 4) + 16 * (number / 4);
        for (row, codes) in (from..).zip(turned(group)) {
            let lanes = [
                _mm256_castsi256_si128(codes),
                _mm256_extracti128_si256::<1>(codes),
            ];
            for (row, codes) in [row, row + RUN / 2].into_iter().zip(lanes) {
                let block = out[row * width..].first_chunk_mut().expect("a block");
                write(block, scales[row], codes);
            }
        }
    }
}

/// Byte `i` of each of `rows` as row `i`, in each lane.
#[target_feature(enable = "avx2")]
#[inline]
fn turned(mut rows: [__m256i; 16]) -> [__m256i; 16] {
    // Four times, each row's bytes go between those of the row eight on.
    for _ in 0..4 {
        rows = from_fn(|at| {
            let (one, other) = (rows[at / 2], rows[at / 2 + 8]);
            if at % 2 == 0 {
                _mm256_unpacklo_epi8(one, other)
            } else {
                _mm256_unpackhi_epi8(one, other)
            }
        });
    }
    rows
}
