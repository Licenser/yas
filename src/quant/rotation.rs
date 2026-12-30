//! The rotation of tokens that some types of weights are stored for: each run of [`TURNED`] values times the
//! normalised Walsh-Hadamard matrix, which spreads an outlier over its run.

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod sse41;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod wide;

#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::hint::black_box;
use std::sync::OnceLock;

/// Values that are rotated together.
pub const TURNED: usize = 128;

/// What the sums of a run are scaled by, one over the root of [`TURNED`], so that a second rotation undoes
/// the first.
const SCALE: f32 = std::f32::consts::FRAC_1_SQRT_2 / 8.0;

/// How tokens are rounded to int8 for the weights of a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// As they are.
    Plain = 0,
    /// Rotated first.
    Rotated = 1,
}

/// Rotates `values`, whole runs of [`TURNED`].
///
/// # Panics
///
/// When `values` are not whole runs.
pub fn rotate(values: &mut [f32]) {
    let (runs, rest) = values.as_chunks_mut::<TURNED>();
    assert!(rest.is_empty(), "whole runs of {TURNED} values");
    kernel()(runs);
}

/// Rotates each run.
type Kernel = fn(&mut [[f32; TURNED]]);

/// The quickest kernel on this CPU.
fn kernel() -> Kernel {
    static QUICKEST: OnceLock<Kernel> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        let mut runs = [[1.0; TURNED]; 32];
        let forms = Runnable::forms(kernel_in);
        quickest::raced(HostKernel::RotateTokens, &forms, |kernel| {
            kernel(black_box(&mut runs));
            runs.as_flattened_mut().fill(1.0);
        })
    })
}

/// The kernel compiled for a set of this CPU, unless that of an earlier set serves it too.
fn kernel_in(on: Runnable) -> Option<Kernel> {
    Some(match on.set() {
        InstructionSet::Portable => portable,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => |runs| {
                // SAFETY: the CPU has SSE4.1.
                unsafe { sse41::rotate(runs) }
            },
            X86::Avx => |runs| {
                // SAFETY: the CPU has AVX.
                unsafe { wide::avx::rotate(runs) }
            },
            X86::Avx2 => |runs| {
                // SAFETY: the CPU has AVX2.
                unsafe { wide::avx2::rotate(runs) }
            },
            X86::Avx512 => |runs| {
                // SAFETY: the CPU has AVX-512.
                unsafe { avx512::rotate(runs) }
            },
            X86::AvxF16c | X86::AvxFma | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi => {
                return None;
            }
        },
    })
}

/// The kernel for any CPU.
fn portable(runs: &mut [[f32; TURNED]]) {
    for run in runs {
        let mut half = 1;
        while half < TURNED {
            for pair in run.chunks_exact_mut(2 * half) {
                let (first, second) = pair.split_at_mut(half);
                for (a, b) in first.iter_mut().zip(second) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            half *= 2;
        }
        for value in run {
            *value *= SCALE;
        }
    }
}
