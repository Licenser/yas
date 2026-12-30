//! Decodes MXFP8: E4M3 codes, each 32 under a power of two.
//!
//! Its vectors take a code as the bits of an f16, as Aether's `ggml_cpu_dots.c` does, Basalt's file, under the two
//! projects' MIT licences in `third_party/`.

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod f16c;
#[cfg(test)]
mod tests;

use super::{Decode, WeightType, e8m0_half};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::hint::black_box;
use std::sync::OnceLock;

/// Bytes and values of a block, and the values that share a scale.
const BYTES: usize = 4 + VALUES;
const VALUES: usize = 128;
const SHARED: usize = 32;

/// The quickest decoder on this CPU.
pub(super) fn decoder() -> Decode {
    static QUICKEST: OnceLock<Decode> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        const BLOCKS: usize = 32;
        let bytes = [0x7F; BLOCKS * BYTES];
        let mut values = [0.0; BLOCKS * VALUES];
        quickest::raced(
            HostKernel::DecodeRows {
                weights: WeightType::MXFP8,
            },
            &Runnable::forms(decoder_in),
            |decode| {
                decode(black_box(&bytes), black_box(&mut values));
            },
        )
    })
}

/// The decoder compiled for a set of this CPU, unless that of an earlier set serves it too.
fn decoder_in(on: Runnable) -> Option<Decode> {
    Some(match on.set() {
        InstructionSet::Portable => plain,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Avx => |bytes, out| {
                // SAFETY: the CPU has AVX.
                unsafe { plain_avx(bytes, out) }
            },
            X86::AvxF16c => |bytes, out| {
                // SAFETY: the CPU has AVX and F16C.
                unsafe { f16c::avx::decode(bytes, out) }
            },
            X86::Avx2 => |bytes, out| {
                // SAFETY: the CPU has AVX2 and F16C.
                unsafe { f16c::avx2::decode(bytes, out) }
            },
            X86::Avx512 => |bytes, out| {
                // SAFETY: the CPU has AVX-512.
                unsafe { avx512::decode(bytes, out) }
            },
            X86::Sse41 | X86::AvxFma | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi => {
                return None;
            }
        },
    })
}

/// Decodes in steps without a branch, which a compiler makes vectors of.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn plain(bytes: &[u8], out: &mut [f32]) {
    each_scale(bytes, out, |scale, codes, values| {
        for (value, &code) in values.iter_mut().zip(codes) {
            *value = value_of(code) * scale;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn plain_avx(bytes: &[u8], out: &mut [f32]) {
    plain(bytes, out);
}

/// The value of an E4M3 code.
#[inline(always)]
fn value_of(code: u8) -> f32 {
    /// The bits of the code that is no number, and those of the least that is not subnormal.
    const NONE: i32 = 0x7F;
    const NORMAL: i32 = 0x08;
    let size = i32::from(code & 0x7F);
    // f32's exponent is 127 above its own.
    let normal = (size << 20) + ((127 - 7) << 23);
    let nan = f32::NAN.to_bits().cast_signed();
    let normal = if size == NONE { nan } else { normal };
    #[expect(clippy::cast_precision_loss, reason = "a size has seven bits")]
    let subnormal = (size as f32 / 512.0).to_bits().cast_signed();
    let size = if size < NORMAL { subnormal } else { normal };
    f32::from_bits(size.cast_unsigned() | u32::from(code & 0x80) << 24)
}

/// Calls `decode` with each scale, its codes and the room for their values; a block is `e: [u8; 4], qs: [u8; 128]`,
/// a scale two to the power of its `e` less 127.
#[expect(
    clippy::inline_always,
    reason = "a decoder's vectors stay in its loop only inlined"
)]
#[inline(always)]
fn each_scale(
    bytes: &[u8],
    out: &mut [f32],
    decode: impl Fn(f32, &[u8; SHARED], &mut [f32; SHARED]),
) {
    let blocks = bytes.as_chunks::<BYTES>().0.iter();
    for (block, values) in blocks.zip(out.as_chunks_mut::<VALUES>().0) {
        let (scales, codes) = block.split_first_chunk::<4>().expect("scales and codes");
        let runs = codes.as_chunks::<SHARED>().0.iter();
        for ((&e, codes), values) in scales
            .iter()
            .zip(runs)
            .zip(values.as_chunks_mut::<SHARED>().0)
        {
            decode(2.0 * e8m0_half(e), codes, values);
        }
    }
}
