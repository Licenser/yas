//! The dot products of a vector with several others at once, each with the bits that [`dot`] gives it alone: a lane's
//! next sum waits for its last, so the sums of others go in that time.

#[cfg(test)]
mod tests;

use super::dot;
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::hint::black_box;
use std::sync::OnceLock;

/// Fills the last with the dot products of the first with each vector as long of the second.
type Kernel = fn(&[f32], &[f32], &mut [f32]);

/// Counts of vectors less than twice apart are timed as one, and all from the last on.
const COUNTS: usize = 4;

/// Fills `out` with the dot products of `x` with each of `others`, as long as `x` and one after another.
///
/// # Panics
///
/// When `others` are not as many as `out` holds.
pub(crate) fn dots(x: &[f32], others: &[f32], out: &mut [f32]) {
    static QUICKEST: [OnceLock<Kernel>; COUNTS] = [const { OnceLock::new() }; COUNTS];
    assert_eq!(
        others.len(),
        x.len() * out.len(),
        "a vector to each product"
    );
    let power = out.len().checked_ilog2().unwrap_or(0) as usize;
    let power = power.min(COUNTS - 1);
    QUICKEST[power].get_or_init(|| quickest(1 << power))(x, others, out);
}

/// Times the kernels for the counts of vectors that did not come yet.
pub(crate) fn time_dots() {
    for power in 0..COUNTS {
        dots(&[1.0], &vec![1.0; 1 << power], &mut vec![0.0; 1 << power]);
    }
}

/// The quickest kernel on this CPU for `count` vectors at once.
fn quickest(count: usize) -> Kernel {
    const VALUES: usize = 1024;
    let vectors = vec![1.0; VALUES * (1 + count)];
    let (x, others) = vectors.split_at(VALUES);
    let mut out = vec![0.0; count];
    let kernel = HostKernel::DotProducts { vectors: count };
    quickest::raced(kernel, &Runnable::forms(kernel_in), |kernel| {
        kernel(black_box(x), black_box(others), black_box(&mut out));
    })
}

/// The kernel compiled for a set of this CPU, unless that of an earlier set serves it too.
fn kernel_in(on: Runnable) -> Option<Kernel> {
    Some(match on.set() {
        InstructionSet::Portable => |x, others, out| {
            for (at, out) in out.iter_mut().enumerate() {
                *out = dot(x, &others[at * x.len()..][..x.len()]);
            }
        },
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => |x, others, out| {
                // SAFETY: the CPU has SSE4.1, and SSE2 with it.
                unsafe { sse2::dots(x, others, out) }
            },
            X86::Avx => |x, others, out| {
                // SAFETY: the CPU has AVX.
                unsafe { avx::dots(x, others, out) }
            },
            X86::Avx2 => |x, others, out| {
                // SAFETY: the CPU has AVX2.
                unsafe { avx2::dots(x, others, out) }
            },
            X86::Avx512 => |x, others, out| {
                // SAFETY: the CPU has AVX-512.
                unsafe { avx512::dots(x, others, out) }
            },
            X86::AvxF16c | X86::AvxFma | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi => {
                return None;
            }
        },
    })
}

/// The kernel in vectors that `$load` reads, `$most` others at once.
#[cfg(target_arch = "x86_64")]
macro_rules! dots {
    (
        #[$features:meta]
        $vector:ty: $zero:ident $load:ident $store:ident $add:ident $mul:ident,
        $most:literal at once, then $($rest:literal)*
    ) => {
        use crate::ops::{LANES, ended};
        use std::arch::x86_64::{$add, $load, $mul, $store, $vector, $zero};

        /// Vectors to the [`LANES`].
        const VECTORS: usize = LANES * size_of::<f32>() / size_of::<$vector>();

        #[$features]
        pub(super) fn dots(x: &[f32], others: &[f32], out: &mut [f32]) {
            let (groups, rest) = out.as_chunks_mut::<$most>();
            let (whole, others) = others.split_at(groups.len() * $most * x.len());
            for (at, out) in groups.iter_mut().enumerate() {
                *out = together::<$most>(x, &whole[at * $most * x.len()..]);
            }
            match rest.len() {
                $($rest => rest.copy_from_slice(&together::<$rest>(x, others)),)*
                _ => {}
            }
        }

        /// The products of `x` with the first `N` vectors as long of `others`.
        #[$features]
        fn together<const N: usize>(x: &[f32], others: &[f32]) -> [f32; N] {
            const VALUES: usize = LANES / VECTORS;
            let others: [&[f32]; N] = std::array::from_fn(|at| &others[at * x.len()..][..x.len()]);
            let (blocks, end) = x.as_chunks::<LANES>();
            let mut sums = [[$zero(); VECTORS]; N];
            for (at, block) in blocks.iter().enumerate() {
                for vector in 0..VECTORS {
                    // SAFETY: the vector lies within the block's lanes.
                    let x = unsafe { $load(block.as_ptr().add(vector * VALUES)) };
                    for (sums, other) in sums.iter_mut().zip(others) {
                        // SAFETY: each vector is as long as `x`, which holds this block.
                        let y = unsafe { $load(other.as_ptr().add(at * LANES + vector * VALUES)) };
                        sums[vector] = $add(sums[vector], $mul(x, y));
                    }
                }
            }
            std::array::from_fn(|at| {
                let mut lanes = [0.0; LANES];
                for (sum, lanes) in sums[at].iter().zip(lanes.as_chunks_mut::<VALUES>().0) {
                    // SAFETY: the lanes are as many as the vector holds.
                    unsafe { $store(lanes.as_mut_ptr(), *sum) };
                }
                ended(lanes, end, &others[at][blocks.len() * LANES..])
            })
        }
    };
}

/// Three at once, whose sums take 12 of the 16 registers.
#[cfg(target_arch = "x86_64")]
mod sse2 {
    dots!(
        #[target_feature(enable = "sse2")]
        __m128: _mm_setzero_ps _mm_loadu_ps _mm_storeu_ps _mm_add_ps _mm_mul_ps,
        3 at once, then 1 2
    );
}

/// Four at once, whose sums take eight of the 16 registers.
#[cfg(target_arch = "x86_64")]
mod avx {
    dots!(
        #[target_feature(enable = "avx")]
        __m256: _mm256_setzero_ps _mm256_loadu_ps _mm256_storeu_ps _mm256_add_ps _mm256_mul_ps,
        4 at once, then 1 2 3
    );
}

/// As [`avx`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    dots!(
        #[target_feature(enable = "avx2")]
        __m256: _mm256_setzero_ps _mm256_loadu_ps _mm256_storeu_ps _mm256_add_ps _mm256_mul_ps,
        4 at once, then 1 2 3
    );
}

/// Eight at once, which are more than the sums that a CPU has under way.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    dots!(
        #[target_feature(enable = "avx512f")]
        __m512: _mm512_setzero_ps _mm512_loadu_ps _mm512_storeu_ps _mm512_add_ps _mm512_mul_ps,
        8 at once, then 1 2 3 4 5 6 7
    );
}
