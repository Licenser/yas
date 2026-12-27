//! Levels coded by a trellis, in blocks of 256 values: a value's number names its level, its upper bits are stored and
//! its lower two follow from a path of a bit a value.
//!
//! The code is that of Aether's packed dense matrices (`packed_dense.hpp`, Basalt's file), under the two projects'
//! MIT licences in `third_party/`. A block starts `levels: [u8; LEVELS], middle: f32, unit: f32, scales: [u8; 8]`,
//! 32 levels for 4 bits a value and 64 for 5; a word of the path and of each upper bit follow for each 32 values.

pub(super) mod interleaved;
#[cfg(test)]
pub(super) mod tests;

/// Values that share a scale.
const SHARED: usize = 32;

/// The most bits of a number.
pub(super) const BITS: usize = 6;

/// Decodes a block of `LEVELS` levels.
// TODO: decode by the vectors of the integer products.
pub(super) fn decode<const LEVELS: usize>(block: &[u8], out: &mut [f32; 256]) {
    let middle = f32_at(block, LEVELS);
    let steps = scales::<LEVELS>(block);
    for (sub, (values, step)) in out
        .as_chunks_mut::<SHARED>()
        .0
        .iter_mut()
        .zip(steps)
        .enumerate()
    {
        let numbers = numbers::<LEVELS>(block, sub);
        for t in 0..SHARED {
            let bit = |j: usize| usize::from(numbers[j] >> t & 1 == 1) << j;
            let number: usize = (0..BITS).map(bit).sum();
            values[8 * (t % 4) + t / 4] = (f32::from(block[number]) - middle) * step;
        }
    }
}

/// What a level counts in each 32 values.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
pub(super) fn scales<const LEVELS: usize>(block: &[u8]) -> [f32; 8] {
    let unit = f32_at(block, LEVELS + 4);
    // A byte is the top of an f32: three bits of its mantissa under an exponent from 2^-25 on.
    let scale = |b: u8| f32::from_bits((u32::from(b) << 20) + 0x3300_0000);
    std::array::from_fn(|sub| unit * scale(block[LEVELS + 8 + sub]))
}

/// What the levels of each 32 values lie above, whose `scales` are given.
pub(super) fn minimums<const LEVELS: usize>(block: &[u8], scales: &[f32; 8]) -> [f32; 8] {
    let middle = f32_at(block, LEVELS);
    scales.map(|scale| middle * scale)
}

/// The numbers of the 32 values `sub`, a word for each bit: value `8 * (t % 4) + t / 4` has bit `t` of each.
#[expect(
    clippy::inline_always,
    reason = "takes on the vector units of its caller"
)]
#[inline(always)]
pub(super) fn numbers<const LEVELS: usize>(block: &[u8], sub: usize) -> [u32; BITS] {
    let word = |plane: usize, sub: usize| {
        let at = place::<LEVELS>(plane, sub);
        u32::from_le_bytes(*block[at..].first_chunk().expect("a word"))
    };
    let path = word(0, sub);
    // The path begins with zeros in each block.
    let before = if sub == 0 { 0 } else { word(0, sub - 1) };
    let [lowest, second] = lower(path, before);
    let upper = |plane: usize| {
        if plane < planes(LEVELS) {
            word(plane, sub)
        } else {
            0
        }
    };
    [lowest, second, upper(1), upper(2), upper(3), upper(4)]
}

/// The two lower bits of the numbers of 32 values, from the word of their `path` and the one `before` it.
#[inline]
pub(super) fn lower(path: u32, before: u32) -> [u32; 2] {
    let back = |by: u32| path << by | before >> (32 - by);
    [back(2) ^ back(4), path ^ back(5) ^ back(6)]
}

/// The words of 32 values: their path's and one for each upper bit of their numbers.
pub(super) const fn planes(levels: usize) -> usize {
    levels.ilog2() as usize - 1
}

/// Where the word `plane` of the 32 values `sub` lies: the path's first, then the upper bits', lowest first.
pub(super) const fn place<const LEVELS: usize>(plane: usize, sub: usize) -> usize {
    let words = LEVELS + 16;
    if planes(LEVELS) == 4 {
        words + 16 * sub + 4 * plane
    } else if plane == 0 {
        words + 4 * sub
    } else {
        words + 32 + 16 * sub + 4 * (plane - 1)
    }
}

/// The f32 of `block` from `at` on.
fn f32_at(block: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(*block[at..].first_chunk().expect("4 bytes"))
}
