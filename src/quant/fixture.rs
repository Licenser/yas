//! Matrices of every type for the tests, encoded from values or drawn at random.

use super::stq::Code;
#[cfg(test)]
use super::{WeightType, decoder, trellis};
use crate::model_files::NumberFormat;
use half::{bf16, f16};
use rand::RngExt;
use rand::rngs::StdRng;

/// `values` as the bytes of a matrix of `kind`.
fn encoded(kind: NumberFormat, values: &[f32]) -> Vec<u8> {
    let layout = kind.layout();
    let mut bytes = vec![0; values.len() * layout.bytes];
    let each = bytes.chunks_exact_mut(layout.bytes).zip(values);
    match kind {
        NumberFormat::F32 => each.for_each(|(to, v)| to.copy_from_slice(&v.to_le_bytes())),
        NumberFormat::F16 => {
            each.for_each(|(to, &v)| to.copy_from_slice(&f16::from_f32(v).to_le_bytes()));
        }
        NumberFormat::BF16 => {
            each.for_each(|(to, &v)| to.copy_from_slice(&bf16::from_f32(v).to_le_bytes()));
        }
        other => panic!("no encoder for {other:?}"),
    }
    bytes
}

/// Byte offsets of the f16 scales in a block of `kind`, which must stay finite.
fn scales(kind: NumberFormat) -> &'static [usize] {
    match kind {
        NumberFormat::Q8_0
        | NumberFormat::IQ2_XXS
        | NumberFormat::IQ2_XS
        | NumberFormat::IQ3_XXS
        | NumberFormat::IQ1_S
        | NumberFormat::IQ3_S
        | NumberFormat::IQ2_S
        | NumberFormat::IQ4_NL
        | NumberFormat::IQ4_XS
        | NumberFormat::Q4_0
        | NumberFormat::Q5_0
        | NumberFormat::Q2_0
        | NumberFormat::S8_K
        | NumberFormat::S6_K
        | NumberFormat::S3_K
        | NumberFormat::S2_E8P => &[0],
        NumberFormat::HC8 => &[0, 2],
        NumberFormat::Q2_K => &[80, 82],
        NumberFormat::Q3_K => &[108],
        NumberFormat::Q4_K | NumberFormat::Q5_K | NumberFormat::Q4_1 | NumberFormat::Q5_1 => {
            &[0, 2]
        }
        NumberFormat::Q6_K => &[208],
        NumberFormat::IQ1_M
        | NumberFormat::MXFP4
        | NumberFormat::MXFP8
        | NumberFormat::NVFP4
        | NumberFormat::Q8_F32
        | NumberFormat::T4_K
        | NumberFormat::T5_K
        | NumberFormat::STQ(_)
        | NumberFormat::EXL3(_) => &[],
        other => panic!("no scales known for {other:?}"),
    }
}

/// `rows` rows of `cols` values of `kind` drawn from `rng`: floats spread over magnitudes, or
/// random blocks whose scales lie within ±1, `MXFP4`'s from 2^-8 to 1 and `MXFP8`'s from 2^-15 to 2^-7.
pub fn drawn(kind: NumberFormat, rows: usize, cols: usize, rng: &mut StdRng) -> Vec<u8> {
    drawn_within(1.0, kind, rows, cols, rng)
}

/// [`drawn`] with its floats and scales times `bound`, a power of two below it for `MXFP4` and `MXFP8`.
pub fn drawn_within(
    bound: f32,
    kind: NumberFormat,
    rows: usize,
    cols: usize,
    rng: &mut StdRng,
) -> Vec<u8> {
    let layout = kind.layout();
    if layout.block == 1 {
        // Sixteen random bits a value's place in -1..1, the others its power of two.
        let mut bits = vec![0_u32; rows * cols];
        rng.fill(&mut bits[..]);
        let powers: [f32; 9] = std::array::from_fn(|i| 2.0_f32.powi(i32::try_from(i).unwrap() - 4));
        let value = |bits: u32| {
            let [low, high, power, _] = bits.to_le_bytes();
            let place = f32::from(i16::from_le_bytes([low, high])) / 32_768.0;
            bound * place * powers[usize::from(power % 9)]
        };
        let values: Vec<f32> = bits.into_iter().map(value).collect();
        return encoded(kind, &values);
    }
    #[allow(clippy::cast_possible_truncation)]
    let exponent = bound.log2().floor() as i8;
    let mut bytes = vec![0; rows * cols / layout.block * layout.bytes];
    rng.fill(&mut bytes[..]);
    for block in bytes.chunks_exact_mut(layout.bytes) {
        for &at in scales(kind) {
            let scale = f16::from_f32(rng.random_range(-bound..bound));
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
        if kind == NumberFormat::IQ1_M {
            // The scale's four nibbles top the block's last four 16-bit words.
            let scale = f16::from_f32(rng.random_range(-bound..bound)).to_bits();
            for i in 0..4 {
                let at = 48 + 2 * i;
                let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0FFF;
                let word = word | (scale >> (4 * i) & 0xF) << 12;
                block[at..at + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        if let NumberFormat::Q8_F32 | NumberFormat::NVFP4 = kind {
            let scale: f32 = rng.random_range(-bound..bound);
            block[..4].copy_from_slice(&scale.to_le_bytes());
        }
        if kind == NumberFormat::NVFP4 {
            for scale in &mut block[4..12] {
                // The byte 64 stands for 2, whose half scales the doubled levels.
                *scale %= 65;
            }
        }
        if kind == NumberFormat::MXFP4 {
            // The block's scale is two to the power of its first byte less 128.
            block[0] = (120 + block[0] % 9).saturating_add_signed(exponent);
        }
        if kind == NumberFormat::MXFP8 {
            let (scales, codes) = block.split_at_mut(4);
            for scale in scales {
                *scale = (112 + *scale % 9).saturating_add_signed(exponent);
            }
            // The codes that stand for no number become the largest ones.
            for code in codes.iter_mut().filter(|code| **code & 0x7F == 0x7F) {
                *code -= 1;
            }
        }
    }
    if let NumberFormat::T4_K | NumberFormat::T5_K = kind {
        let (middle, unit) = (
            rng.random_range(50.0..80.0),
            rng.random_range(-bound..bound),
        );
        let mut table = None;
        for block in bytes.chunks_exact_mut(layout.bytes) {
            let levels = head_of_trellis(kind, block, middle, unit);
            // A matrix's blocks all hold its one table.
            levels.copy_from_slice(table.get_or_insert_with(|| levels.to_vec()));
        }
    }
    bytes
}

/// Gives `block`, random bytes of `T4_K` or `T5_K`, levels up to 127, their `middle` and `unit`, and scales up to 1;
/// returns the levels.
pub fn head_of_trellis(kind: NumberFormat, block: &mut [u8], middle: f32, unit: f32) -> &mut [u8] {
    let (levels, rest) = block.split_at_mut(if kind == NumberFormat::T4_K { 32 } else { 64 });
    for level in &mut *levels {
        *level &= 0x7F;
    }
    rest[..4].copy_from_slice(&middle.to_le_bytes());
    rest[4..8].copy_from_slice(&unit.to_le_bytes());
    for scale in &mut rest[8..16] {
        // The byte 200 stands for 1, eight less for half of it.
        *scale = 136 + *scale % 65;
    }
    levels
}

#[cfg(test)]
/// A matrix of `rows` rows of `runs` runs of `T4_K` or `T5_K` drawn from `rng`: its blocks, and the same runs with their
/// words interleaved as Aether's files hold them.
pub fn drawn_interleaved(
    kind: NumberFormat,
    [rows, runs]: [usize; 2],
    rng: &mut StdRng,
) -> [Vec<u8>; 2] {
    let mut blocks = drawn(kind, rows, runs * 256, rng);
    let levels = if kind == NumberFormat::T4_K { 32 } else { 64 };
    for block in blocks.chunks_exact_mut(kind.layout().bytes) {
        // The files' unit is above 0.
        block[levels + 7] &= 0x7F;
    }
    let place = |plane, sub| match kind {
        NumberFormat::T4_K => trellis::place::<32>(plane, sub),
        _ => trellis::place::<64>(plane, sub),
    };
    let words = (0..trellis::planes(levels)).flat_map(|plane| (0..8).map(move |sub| (plane, sub)));
    let words = words.map(|(plane, sub)| (place(plane, sub), 4));
    let scales = (0..8).map(|sub| (levels + 8 + sub, 1));
    let each: Vec<&[u8]> = blocks.chunks_exact(kind.layout().bytes).collect();
    let by_row: Vec<_> = each.chunks_exact(runs).collect();
    let mut held = Vec::new();
    for (at, len) in words.chain(scales) {
        for group in by_row.chunks(256 / runs) {
            for run in 0..runs {
                held.extend(group.iter().flat_map(|row| &row[run][at..at + len]));
            }
        }
    }
    [blocks, held]
}

/// The tiles in `code` of a matrix of `rows` rows of `cols` weights, drawn from `rng`, and the scales
/// of its columns and then of its rows, whose products lie within `bound` but for a few powers of two.
pub fn drawn_stq(
    bound: f32,
    code: impl Into<Code>,
    [cols, rows]: [usize; 2],
    rng: &mut StdRng,
) -> [Vec<u8>; 2] {
    let tiles = drawn(NumberFormat::from(code.into()), rows, cols, rng);
    let scales = drawn_within(bound.sqrt(), NumberFormat::F16, 1, cols + rows, rng);
    [tiles, scales]
}

#[cfg(test)]
/// A packed expert drawn from `rng`, of `hidden` activations for tokens of `dim` values, whose scales lie about 1.
pub fn drawn_packed([hidden, dim]: [usize; 2], rng: &mut StdRng) -> Vec<u8> {
    let runs = dim / 256;
    let mut expert: Vec<u8> = (0..hidden / 4).map(|_| rng.random()).collect();
    let long: usize = expert.iter().map(|byte| byte.count_ones() as usize).sum();
    expert.extend((0..hidden * runs).map(|_| rng.random_range(110_u8..125)));
    expert.extend((0..2 * hidden * runs).map(|_| rng.random::<u8>()));
    for _ in 0..hidden / 256 {
        expert.extend((0..dim).map(|_| rng.random_range(110_u8..125)));
        expert.extend((0..2 * dim).map(|_| rng.random::<u8>()));
    }
    let units = (2 * hidden - long) * runs * 96 + long * runs * 128;
    expert.extend((0..units).map(|_| rng.random::<u8>()));
    expert
}

#[cfg(test)]
/// An expert in `NVFP4` as files hold it, drawn from `rng`, of `hidden` activations for tokens of `dim` values, whose
/// scales lie within ±2 but for those that stand for zero.
pub fn drawn_nvfp4([hidden, dim]: [usize; 2], rng: &mut StdRng) -> Vec<u8> {
    let mut expert = vec![0; 3 * hidden * dim / 64 * 36];
    rng.fill(&mut expert[..]);
    for held in expert.as_chunks_mut::<36>().0 {
        for scale in &mut held[..4] {
            // The top bit counts for nothing.
            *scale = match *scale {
                0xF8.. => *scale | 0x7F,
                scale => scale & 0x80 | (scale % 65),
            };
        }
    }
    let mut scale = || rng.random_range(-1.0_f32..1.0);
    let scales = [scale(), scale(), scale(), 0.0];
    expert.extend(scales.into_iter().flat_map(f32::to_le_bytes));
    expert
}

#[cfg(test)]
/// An expert in `Q2_0` in Basalt's form, drawn from `rng`, of `hidden` activations for tokens of `dim` values.
pub fn drawn_joint_q2([hidden, dim]: [usize; 2], rng: &mut StdRng) -> Vec<u8> {
    let blocks = 3 * hidden * dim / 64;
    let mut expert = vec![0; blocks * 16];
    rng.fill(&mut expert[..]);
    expert
        .extend((0..blocks).flat_map(|_| f16::from_f32(rng.random_range(-1.0..1.0)).to_le_bytes()));
    expert
}

#[cfg(test)]
/// `rows` rows of `cols` values of `kind` drawn from `rng`, of a size that gives products with
/// values near 1 values near 1.
pub fn drawn_to_size(kind: NumberFormat, rows: usize, cols: usize, rng: &mut StdRng) -> Vec<u8> {
    // The size that scales within 1 give, over a few rows.
    let probe = drawn(kind, 8, cols, rng);
    let mut values = vec![0.0; 8 * cols];
    decoder(WeightType::of(kind).unwrap())(&probe, &mut values);
    let squares = values.iter().map(|v| v * v).sum::<f32>() / 8.0;
    drawn_within(1.0 / squares.sqrt(), kind, rows, cols, rng)
}
