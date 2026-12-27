//! Decodes MXFP8: E4M3 codes, each 32 under a power of two.
//!
//! Its vectors take a code as the bits of an f16, as Aether's `ggml_cpu_dots.c` does, Basalt's file, under the two
//! projects' MIT licences in `third_party/`.

#[cfg(target_arch = "x86_64")]
mod f16c;
#[cfg(test)]
mod tests;

use super::{Decode, e8m0_half, f8_e4m3};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};

/// Bytes and values of a block, and the values that share a scale.
const BYTES: usize = 4 + VALUES;
const VALUES: usize = 128;
const SHARED: usize = 32;

/// The decoder in this CPU's widest vectors.
pub(super) fn decoder() -> Decode {
    decoder_in(Runnable::latest())
}

/// The decoder compiled for a set of this CPU.
// TODO: decode 16 codes at once in AVX-512, timed on a CPU that has it.
fn decoder_in(on: Runnable) -> Decode {
    match on.set() {
        InstructionSet::Portable => plain,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => |bytes, out| {
            // SAFETY: the CPU has AVX2 and F16C.
            unsafe { f16c::decode(bytes, out) }
        },
    }
}

/// Decodes a value at a time.
fn plain(bytes: &[u8], out: &mut [f32]) {
    each_scale(bytes, out, |scale, codes, values| {
        for (value, &code) in values.iter_mut().zip(codes) {
            *value = f8_e4m3(code) * scale;
        }
    });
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
