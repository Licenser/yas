//! Decodes f16 and BF16, whose rows are multiplied decoded.

#[cfg(test)]
mod tests;

use super::{Decode, WeightType, each};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use half::{bf16, f16};
use std::hint::black_box;
use std::sync::OnceLock;

/// A format of floats in 16 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    F16 = 0,
    BF16 = 1,
}

/// The quickest decoder on this CPU.
pub(super) fn decoder(of: Half) -> Decode {
    static QUICKEST: [OnceLock<Decode>; 2] = [const { OnceLock::new() }; 2];
    *QUICKEST[of as usize].get_or_init(|| {
        const VALUES: usize = 1024;
        let bytes = [0x35; 2 * VALUES];
        let mut values = [0.0; VALUES];
        let forms = Runnable::forms(|on| decoder_in(on, of));
        let weights = match of {
            Half::F16 => WeightType::F16,
            Half::BF16 => WeightType::BF16,
        };
        let kernel = HostKernel::DecodeRows { weights };
        quickest::raced(kernel, &forms, |decode| {
            decode(black_box(&bytes), black_box(&mut values));
        })
    })
}

/// The decoder compiled for a set of this CPU, unless that of an earlier set serves it too.
fn decoder_in(on: Runnable, of: Half) -> Option<Decode> {
    Some(match on.set() {
        InstructionSet::Portable => match of {
            Half::F16 => f16s,
            Half::BF16 => bf16s,
        },
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match (set, of) {
            (X86::Avx2, Half::F16) => |bytes, out| {
                // SAFETY: the CPU has AVX2 and F16C.
                unsafe { vectors::f16_avx2(bytes, out) }
            },
            (X86::Avx2, Half::BF16) => |bytes, out| {
                // SAFETY: the CPU has AVX2.
                unsafe { vectors::bf16_avx2(bytes, out) }
            },
            (X86::Avx512, Half::F16) => |bytes, out| {
                // SAFETY: the CPU has AVX-512.
                unsafe { vectors::f16_avx512(bytes, out) }
            },
            (X86::Avx512, Half::BF16) => |bytes, out| {
                // SAFETY: the CPU has AVX-512.
                unsafe { vectors::bf16_avx512(bytes, out) }
            },
            (X86::Sse41 | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi, _) => return None,
        },
    })
}

fn f16s(bytes: &[u8], out: &mut [f32]) {
    each(bytes, out, |bytes: &[u8; 2], value: &mut [f32; 1]| {
        value[0] = f16::from_le_bytes(*bytes).to_f32();
    });
}

#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn bf16s(bytes: &[u8], out: &mut [f32]) {
    for (bytes, value) in bytes.as_chunks().0.iter().zip(out) {
        *value = bf16::from_le_bytes(*bytes).to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
mod vectors {
    use super::{bf16s, f16s};
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_cvtph_ps, _mm256_loadu_si256, _mm256_storeu_ps, _mm512_cvtph_ps,
        _mm512_storeu_ps,
    };

    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn f16_avx2(bytes: &[u8], out: &mut [f32]) {
        let (vectors, bytes) = bytes.as_chunks::<16>();
        let (values, out) = out.as_chunks_mut::<8>();
        for (bytes, values) in vectors.iter().zip(values) {
            // SAFETY: the bytes and the values are as many as a vector of each holds.
            unsafe {
                let halves = _mm_loadu_si128(bytes.as_ptr().cast());
                _mm256_storeu_ps(values.as_mut_ptr(), _mm256_cvtph_ps(halves));
            }
        }
        f16s(bytes, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn f16_avx512(bytes: &[u8], out: &mut [f32]) {
        let (vectors, bytes) = bytes.as_chunks::<32>();
        let (values, out) = out.as_chunks_mut::<16>();
        for (bytes, values) in vectors.iter().zip(values) {
            // SAFETY: the bytes and the values are as many as a vector of each holds.
            unsafe {
                let halves = _mm256_loadu_si256(bytes.as_ptr().cast());
                _mm512_storeu_ps(values.as_mut_ptr(), _mm512_cvtph_ps(halves));
            }
        }
        f16s(bytes, out);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn bf16_avx2(bytes: &[u8], out: &mut [f32]) {
        bf16s(bytes, out);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn bf16_avx512(bytes: &[u8], out: &mut [f32]) {
        bf16s(bytes, out);
    }
}
