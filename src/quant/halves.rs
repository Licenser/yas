//! Decodes f16 and BF16, whose rows are multiplied decoded.

#[cfg(test)]
mod tests;

use super::{Decode, WeightType};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use half::bf16;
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
            (X86::AvxF16c | X86::Avx2, Half::F16) => |bytes, out| {
                // SAFETY: the CPU has AVX and F16C.
                unsafe { vectors::f16_f16c(bytes, out) }
            },
            (X86::Avx, Half::BF16) => |bytes, out| {
                // SAFETY: the CPU has AVX.
                unsafe { vectors::bf16_avx(bytes, out) }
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
            (X86::Avx, Half::F16)
            | (X86::AvxF16c, Half::BF16)
            | (X86::Sse41 | X86::AvxFma | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi, _) => {
                return None;
            }
        },
    })
}

/// In steps without a branch, which a compiler makes vectors of.
fn f16s(bytes: &[u8], out: &mut [f32]) {
    for (bytes, value) in bytes.as_chunks().0.iter().zip(out) {
        *value = f16_value(u16::from_le_bytes(*bytes));
    }
}

/// The value of an f16 of these bits, a NaN as a quiet one.
#[inline]
fn f16_value(bits: u16) -> f32 {
    /// What an f32's exponent is above an f16's, in its place.
    const ABOVE: i32 = (127 - 15) << 23;
    /// The bits of an infinite f16, and those of the least that is not subnormal.
    const INFINITE: i32 = 0x7C00;
    const NORMAL: i32 = 0x0400;
    let size = i32::from(bits & 0x7FFF);
    let beyond = if size >= INFINITE { ABOVE } else { 0 };
    let quiet = if size > INFINITE { 1 << 22 } else { 0 };
    let normal = ((size << 13) + ABOVE + beyond) | quiet;
    #[expect(clippy::cast_precision_loss, reason = "a size has 15 bits")]
    let subnormal = (size as f32 * 2.0_f32.powi(-24)).to_bits().cast_signed();
    let size = if size < NORMAL { subnormal } else { normal };
    f32::from_bits(size.cast_unsigned() | u32::from(bits & 0x8000) << 16)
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

    #[target_feature(enable = "avx,f16c")]
    pub(super) fn f16_f16c(bytes: &[u8], out: &mut [f32]) {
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

    #[target_feature(enable = "avx")]
    pub(super) fn bf16_avx(bytes: &[u8], out: &mut [f32]) {
        bf16s(bytes, out);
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
