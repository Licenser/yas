//! Decodes ggml's quantized blocks to f32: the plain reference that fast kernels are checked against.

pub mod basalt;
pub mod exl3;
pub(crate) mod grids;
mod halves;
pub mod int8;
mod mxfp8;
pub mod packed;
mod rotation;
pub mod rounding;
pub mod stq;
mod trellis;

use crate::model_files::NumberFormat;
pub(crate) use grids::E8P_GRID;
use grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use half::f16;
use halves::Half;
pub use rotation::{Rounding, TURNED, rotate};
use serde::{Deserialize, Serialize};
use std::fmt;
pub(crate) use trellis::interleaved::Interleaved;

/// Why values could not be decoded.
#[derive(Debug, thiserror::Error)]
pub enum QuantError {
    #[error("decoding {0} is unsupported")]
    Unsupported(NumberFormat),
    #[error("{bytes} bytes of {kind} do not decode to {values} values")]
    Length {
        kind: NumberFormat,
        bytes: usize,
        values: usize,
    },
}

/// Decodes `bytes`, whole blocks of one type, into `out`, which holds exactly their values.
pub type Decode = fn(&[u8], &mut [f32]);

/// Declares the types of weights, named as their makers name them.
macro_rules! weight_types {
    ($($kind:ident)+) => {
        /// A type that the CPU and every GPU multiply matrices of.
        #[expect(non_camel_case_types, reason = "named as their makers name them")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        pub enum WeightType {
            $($kind,)+
        }

        impl WeightType {
            /// Every type, each at its place among them.
            pub const ALL: &[Self] = &[$(Self::$kind,)+];

            /// The type as files hold it.
            #[must_use]
            pub const fn format(self) -> NumberFormat {
                match self {
                    $(Self::$kind => NumberFormat::$kind,)+
                }
            }
        }
    };
}

weight_types! {
    F32 F16 BF16
    IQ2_XXS IQ2_XS IQ1_M Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0 MXFP4 IQ3_XXS IQ1_S IQ3_S IQ2_S IQ4_NL IQ4_XS
    Q4_0 Q4_1 Q5_0 Q5_1 Q2_0 S8_K S6_K S3_K S2_E8P Q8_F32 MXFP8
    T4_K T5_K NVFP4 HC8
}

impl WeightType {
    /// The type of weights that a file holds as `kind`, if they are of one.
    #[must_use]
    pub fn of(kind: NumberFormat) -> Option<Self> {
        (Self::ALL.iter().copied()).find(|weights| weights.format() == kind)
    }

    /// How tokens are rounded to int8 for its weights.
    #[must_use]
    pub const fn rounding(self) -> Rounding {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ1_M
            | Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_0
            | Self::MXFP4
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_NL
            | Self::IQ4_XS
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q2_0
            | Self::Q8_F32
            | Self::MXFP8
            | Self::HC8
            | Self::T4_K
            | Self::T5_K
            | Self::NVFP4 => Rounding::Plain,
            Self::S8_K | Self::S6_K | Self::S3_K | Self::S2_E8P => Rounding::Rotated,
        }
    }

    /// The minimums its weights are stored above.
    const fn minimums(self) -> Minimums {
        match self {
            Self::IQ1_M => Minimums::Of8,
            Self::Q2_K => Minimums::Of16,
            Self::Q3_K | Self::Q6_K | Self::NVFP4 => Minimums::RaisedHalves,
            Self::MXFP4
            | Self::Q4_0
            | Self::Q5_0
            | Self::Q2_0
            | Self::S6_K
            | Self::S3_K
            | Self::S2_E8P => Minimums::Raised,
            Self::IQ1_S
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q4_1
            | Self::Q5_1
            | Self::T4_K
            | Self::T5_K => Minimums::Of32,
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::Q8_0
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_NL
            | Self::IQ4_XS
            | Self::S8_K
            | Self::Q8_F32
            | Self::MXFP8
            | Self::HC8 => Minimums::None,
        }
    }
}

/// How many values of a type lie above each of its minimums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Minimums {
    None,
    /// Their sums lie in the order of [`int8::eights`].
    Of8,
    Of16,
    Of32,
    /// None, but products raise the levels: what that adds by 1, to take off, for each 32.
    Raised,
    /// As [`Self::Raised`] for each 16, in the order of [`int8::halves_off`].
    RaisedHalves,
}

impl fmt::Display for WeightType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.format().fmt(f)
    }
}

/// The decoder for `kind`.
// TODO: decode levels in vectors too, which the rows of embeddings and weights that are rounded anew take.
#[must_use]
pub fn decoder(kind: WeightType) -> Decode {
    match kind {
        WeightType::F32 => |bytes, out| {
            each(bytes, out, |b: &[u8; 4], o: &mut [f32; 1]| {
                o[0] = f32::from_le_bytes(*b);
            });
        },
        WeightType::F16 => halves::decoder(Half::F16),
        WeightType::BF16 => halves::decoder(Half::BF16),
        WeightType::Q8_0 => |bytes, out| each(bytes, out, q8_0),
        WeightType::Q2_K => |bytes, out| each(bytes, out, q2_k),
        WeightType::Q3_K => |bytes, out| each(bytes, out, q3_k),
        WeightType::Q4_K => |bytes, out| each(bytes, out, q4_k),
        WeightType::Q5_K => |bytes, out| each(bytes, out, q5_k),
        WeightType::Q6_K => |bytes, out| each(bytes, out, q6_k),
        WeightType::IQ2_XXS => |bytes, out| each(bytes, out, iq2_xxs),
        WeightType::IQ2_XS => |bytes, out| each(bytes, out, iq2_xs),
        WeightType::IQ1_M => |bytes, out| each(bytes, out, iq1_m),
        WeightType::MXFP4 => |bytes, out| each(bytes, out, mxfp4),
        WeightType::IQ3_XXS => |bytes, out| each(bytes, out, iq3_xxs),
        WeightType::IQ1_S => |bytes, out| each(bytes, out, iq1_s),
        WeightType::IQ3_S => |bytes, out| each(bytes, out, iq3_s),
        WeightType::IQ2_S => |bytes, out| each(bytes, out, iq2_s),
        WeightType::IQ4_NL => |bytes, out| each(bytes, out, iq4_nl),
        WeightType::IQ4_XS => |bytes, out| each(bytes, out, iq4_xs),
        WeightType::Q4_0 => |bytes, out| each(bytes, out, q4_0),
        WeightType::Q4_1 => |bytes, out| each(bytes, out, q4_1),
        WeightType::Q5_0 => |bytes, out| each(bytes, out, q5_0),
        WeightType::Q5_1 => |bytes, out| each(bytes, out, q5_1),
        WeightType::Q2_0 => |bytes, out| each(bytes, out, q2_0),
        WeightType::Q8_F32 => |bytes, out| each(bytes, out, q8_f32),
        WeightType::MXFP8 => mxfp8::decoder(),
        WeightType::HC8 => |bytes, out| each(bytes, out, hc8),
        WeightType::T4_K => {
            |bytes, out| each(bytes, out, |b: &[u8; 176], o| trellis::decode::<32>(b, o))
        }
        WeightType::T5_K => {
            |bytes, out| each(bytes, out, |b: &[u8; 240], o| trellis::decode::<64>(b, o))
        }
        WeightType::NVFP4 => |bytes, out| each(bytes, out, nvfp4),
        WeightType::S8_K => |bytes, out| rotated(bytes, out, s8_k),
        WeightType::S6_K => |bytes, out| rotated(bytes, out, s6_k),
        WeightType::S3_K => |bytes, out| rotated(bytes, out, s3_k),
        WeightType::S2_E8P => |bytes, out| rotated(bytes, out, s2_e8p),
    }
}

/// The decoder for what a file holds as `kind`, if there is one: weights, or values that only tables hold.
#[must_use]
pub fn decoder_of(kind: NumberFormat) -> Option<Decode> {
    match kind {
        NumberFormat::F8_E4M3 => Some(|bytes, out| {
            each(bytes, out, |b: &[u8; 1], o: &mut [f32; 1]| {
                o[0] = f8_e4m3(b[0]);
            });
        }),
        NumberFormat::PAIR1(_) => Some(stq::decode_rows),
        NumberFormat::EXL3R(ring) => Some(ring.decoder()),
        NumberFormat::E8M0_E4M3 => Some(mxfp8::decoder_of_runs()),
        _ => WeightType::of(kind).map(decoder),
    }
}

/// Decodes `bytes`, whole blocks of `kind`, into `out`.
///
/// # Errors
///
/// [`QuantError::Unsupported`] for types without a decoder, [`QuantError::Length`] when `bytes`
/// is not whole blocks or `out` does not hold exactly their values.
pub fn dequantize(kind: NumberFormat, bytes: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let decode = decoder_of(kind).ok_or(QuantError::Unsupported(kind))?;
    let layout = kind.layout();
    if !bytes.len().is_multiple_of(layout.bytes)
        || bytes.len() / layout.bytes * layout.block != out.len()
    {
        return Err(QuantError::Length {
            kind,
            bytes: bytes.len(),
            values: out.len(),
        });
    }
    decode(bytes, out);
    Ok(())
}

/// Applies `decode` to each block of `B` bytes and its `N` values.
fn each<const B: usize, const N: usize>(
    bytes: &[u8],
    out: &mut [f32],
    decode: impl Fn(&[u8; B], &mut [f32; N]),
) {
    let (blocks, _) = bytes.as_chunks::<B>();
    let (values, _) = out.as_chunks_mut::<N>();
    for (block, values) in blocks.iter().zip(values) {
        decode(block, values);
    }
}

/// [`each`] for blocks of rotated values, which it rotates back.
fn rotated<const B: usize>(
    bytes: &[u8],
    out: &mut [f32],
    decode: impl Fn(&[u8; B], &mut [f32; 256]),
) {
    each(bytes, out, decode);
    rotate(out);
}

/// The scale of the 64 values `quarter` of a block that starts `d: f16, scales: [u8; 4]`, each scale in
/// 255ths of `d`.
fn quarter_scale(block: &[u8], quarter: usize) -> f32 {
    f16_at(block, 0) * f32::from(block[2 + quarter]) / 255.0
}

/// `d: f16, scales: [u8; 4], qs: [i8; 256]`, rotated.
fn s8_k(block: &[u8; 262], out: &mut [f32; 256]) {
    for (i, (value, &q)) in out.iter_mut().zip(&block[6..]).enumerate() {
        *value = quarter_scale(block, i / 64) * f32::from(q.cast_signed());
    }
}

/// `d: f16, scales: [u8; 4], ql: [u8; 128], qh: [u8; 64]`, rotated: a 6-bit level to each value, 31.5 above
/// its weight's, four bits in `ql` and two in `qh`, the lowest bits of a byte for its first value.
fn s6_k(block: &[u8; 198], out: &mut [f32; 256]) {
    let (low, high) = block[6..].split_at(128);
    for (i, value) in out.iter_mut().enumerate() {
        let low = low[i / 2] >> (4 * (i % 2)) & 0xF;
        let high = high[i / 4] >> (2 * (i % 4)) & 3;
        *value = quarter_scale(block, i / 64) * (f32::from(low | high << 4) - 31.5);
    }
}

/// `d: f16, scales: [u8; 4], ql: [u8; 64], qh: [u8; 32]`, rotated: a 3-bit level to each value, 3.5 above its
/// weight's, two bits in `ql` and one in `qh`, the lowest bits of a byte for its first value.
fn s3_k(block: &[u8; 102], out: &mut [f32; 256]) {
    let (low, high) = block[6..].split_at(64);
    for (i, value) in out.iter_mut().enumerate() {
        let low = low[i / 4] >> (2 * (i % 4)) & 3;
        let high = high[i / 8] >> (i % 8) & 1;
        *value = quarter_scale(block, i / 64) * (f32::from(low | high << 2) - 3.5);
    }
}

/// `d: f16, scales: [u8; 4], qs: [[u8; 2]; 32]`, rotated: for each eight values, their magnitudes' place in
/// [`E8P_GRID`], then a bit to each that is set where it is negative.
fn s2_e8p(block: &[u8; 70], out: &mut [f32; 256]) {
    let (codes, _) = block[6..].as_chunks::<2>();
    for (e, (values, [index, signs])) in
        out.as_chunks_mut::<8>().0.iter_mut().zip(codes).enumerate()
    {
        let scale = quarter_scale(block, e / 8);
        let magnitudes = E8P_GRID[usize::from(*index)].to_le_bytes();
        for (i, (value, magnitude)) in values.iter_mut().zip(magnitudes).enumerate() {
            let sign = if signs >> i & 1 == 0 { 1.0 } else { -1.0 };
            *value = scale * sign * f32::from(magnitude);
        }
    }
}

fn f16_at(block: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
}

fn u16_at(block: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([block[at], block[at + 1]])
}

/// `d: f16, qs: [i8; 32]`.
fn q8_0(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = f16_at(block, 0);
    for (value, &q) in out.iter_mut().zip(&block[2..]) {
        *value = f32::from(q.cast_signed()) * d;
    }
}

/// `scales: [f16; 2], levels: [i8; 64]`, a scale for each 32 levels.
fn hc8(block: &[u8; 68], out: &mut [f32; 64]) {
    let scales = [0, 2].map(|at| f16_at(block, at));
    for (at, (value, &level)) in out.iter_mut().zip(&block[4..]).enumerate() {
        *value = f32::from(level.cast_signed()) * scales[at / 32];
    }
}

/// `d: f32, qs: [i8; 256]`.
fn q8_f32(block: &[u8; 260], out: &mut [f32; 256]) {
    let (d, qs) = block.split_first_chunk::<4>().expect("a scale and levels");
    let d = f32::from_le_bytes(*d);
    for (value, &q) in out.iter_mut().zip(qs) {
        *value = f32::from(q.cast_signed()) * d;
    }
}

/// `scales: [u8; 16], qs: [u8; 64], d: f16, dmin: f16`: each 128 values share 32 bytes of `qs`, each
/// 32 of them two bits of every byte, and each 16 a 4-bit scale and a 4-bit minimum.
fn q2_k(block: &[u8; 84], out: &mut [f32; 256]) {
    let d = f16_at(block, 80);
    let min = f16_at(block, 82);
    for (j, values) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (scale, min) = (
            d * f32::from(block[j] & 0xF),
            min * f32::from(block[j] >> 4),
        );
        let qs = &block[16 + 32 * (j / 8) + 16 * (j % 2)..];
        for (value, &q) in values.iter_mut().zip(qs) {
            *value = scale * f32::from(q >> (2 * (j / 2 % 4)) & 3) - min;
        }
    }
}

/// `hmask: [u8; 32], qs: [u8; 64], scales: [u8; 12], d: f16`: two bits a value as in [`q2_k`], a third
/// in `hmask`, a byte holding one for each of eight values 32 apart, and a 6-bit scale to each 16.
fn q3_k(block: &[u8; 110], out: &mut [f32; 256]) {
    let d = f16_at(block, 108);
    let scales = &block[96..108];
    for (j, values) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let low = scales[j % 8] >> (4 * (j / 8)) & 0xF;
        let high = scales[8 + j % 4] >> (2 * (j / 4)) & 3;
        let scale = d * f32::from((low | high << 4).cast_signed() - 32);
        let tops = &block[16 * (j % 2)..];
        let qs = &block[32 + 32 * (j / 8) + 16 * (j % 2)..];
        for ((value, &q), &top) in values.iter_mut().zip(qs).zip(tops) {
            let level = q >> (2 * (j / 2 % 4)) & 3 | (top >> (j / 2) & 1) << 2;
            *value = scale * f32::from(level.cast_signed() - 4);
        }
    }
}

/// The 6-bit scale and min of sub-block `j` of a K-quant super-block.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// `d: f16, dmin: f16, scales: [u8; 12], qs: [u8; 128]`: `Q5_K` without the fifth bits.
fn q4_k(block: &[u8; 144], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    let min = f16_at(block, 2);
    let scales = &block[4..16];
    for (j, values) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let (sc1, m1) = scale_min_k4(2 * j, scales);
        let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        let qs = &block[16 + 32 * j..48 + 32 * j];
        let (low, high) = values.split_at_mut(32);
        for ((low, high), &q) in low.iter_mut().zip(high).zip(qs) {
            *low = d1 * f32::from(q & 0xF) - m1;
            *high = d2 * f32::from(q >> 4) - m2;
        }
    }
}

/// `d: f16, dmin: f16, scales: [u8; 12], qh: [u8; 32], qs: [u8; 128]`.
fn q5_k(block: &[u8; 176], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    let min = f16_at(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];
    for (j, values) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let (sc1, m1) = scale_min_k4(2 * j, scales);
        let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        let ql = &block[48 + 32 * j..80 + 32 * j];
        let (low, high) = values.split_at_mut(32);
        for l in 0..32 {
            let h1 = if qh[l] & (1 << (2 * j)) != 0 { 16 } else { 0 };
            let h2 = if qh[l] & (2 << (2 * j)) != 0 { 16 } else { 0 };
            low[l] = d1 * f32::from((ql[l] & 0xF) + h1) - m1;
            high[l] = d2 * f32::from((ql[l] >> 4) + h2) - m2;
        }
    }
}

/// `ql: [u8; 128], qh: [u8; 64], scales: [i8; 16], d: f16`.
fn q6_k(block: &[u8; 210], out: &mut [f32; 256]) {
    let d = f16_at(block, 208);
    for (n, values) in out.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let ql = &block[64 * n..64 * n + 64];
        let qh = &block[128 + 32 * n..160 + 32 * n];
        let sc = |i: usize| f32::from(block[192 + 8 * n + i].cast_signed());
        for l in 0..32 {
            let is = l / 16;
            let level = |low: u8, shift: u8| {
                f32::from((low | (((qh[l] >> shift) & 3) << 4)).cast_signed() - 32)
            };
            values[l] = d * sc(is) * level(ql[l] & 0xF, 0);
            values[l + 32] = d * sc(is + 2) * level(ql[l + 32] & 0xF, 2);
            values[l + 64] = d * sc(is + 4) * level(ql[l] >> 4, 4);
            values[l + 96] = d * sc(is + 6) * level(ql[l + 32] >> 4, 6);
        }
    }
}

/// Eight grid magnitudes, signed by the bits of `signs`.
fn signed_grid(out: &mut [f32], scale: f32, grid: u64, signs: u8) {
    for (j, (value, magnitude)) in out.iter_mut().zip(grid.to_le_bytes()).enumerate() {
        let sign = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
        *value = scale * f32::from(magnitude) * sign;
    }
}

/// `d: f16, qs: [u16; 32]`: per 32 values, four grid indices and one word of signs and scale.
fn iq2_xxs(block: &[u8; 66], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let q = &block[2 + 8 * ib..10 + 8 * ib];
        let signs = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        let db = d * (0.5 + f32::from(q[7] >> 4)) * 0.25;
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let sign = KSIGNS_IQ2XS[((signs >> (7 * l)) & 127) as usize];
            signed_grid(eight, db, IQ2XXS_GRID[usize::from(q[l])], sign);
        }
    }
}

/// `d: f16, qs: [u16; 32], scales: [u8; 8]`: each `qs` holds a 9-bit grid index and 7 sign bits.
fn iq2_xs(block: &[u8; 74], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scales = block[66 + ib];
        let db = [
            d * (0.5 + f32::from(scales & 0xF)) * 0.25,
            d * (0.5 + f32::from(scales >> 4)) * 0.25,
        ];
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let q = u16_at(block, 2 + 2 * (4 * ib + l));
            let sign = KSIGNS_IQ2XS[usize::from(q >> 9)];
            signed_grid(eight, db[l / 2], IQ2XS_GRID[usize::from(q & 511)], sign);
        }
    }
}

/// The shift IQ1 adds to every grid level.
const IQ1_DELTA: f32 = 0.125;

/// An `IQ1_M` block's four scale words, and its f16 super-block scale spread over their top nibbles.
fn iq1_m_scales(block: &[u8; 56]) -> ([u16; 4], f32) {
    let sc = [0, 1, 2, 3].map(|i| u16_at(block, 48 + 2 * i));
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    (sc, f16::from_bits(bits).to_f32())
}

/// `qs: [u8; 32], qh: [u8; 16], scales: [u16; 4]`, the f16 scale spread over the top nibbles.
fn iq1_m(block: &[u8; 56], out: &mut [f32; 256]) {
    let (sc, d) = iq1_m_scales(block);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let s = sc[ib / 2] >> (6 * (ib % 2));
        let dl = [
            d * f32::from(2 * (s & 7) + 1),
            d * f32::from(2 * ((s >> 3) & 7) + 1),
        ];
        let qs = &block[4 * ib..4 * ib + 4];
        let qh = [u16::from(block[32 + 2 * ib]), u16::from(block[33 + 2 * ib])];
        let index = [
            u16::from(qs[0]) | ((qh[0] << 8) & 0x700),
            u16::from(qs[1]) | ((qh[0] << 4) & 0x700),
            u16::from(qs[2]) | ((qh[1] << 8) & 0x700),
            u16::from(qs[3]) | ((qh[1] << 4) & 0x700),
        ];
        let delta = [qh[0] & 0x08, qh[0] & 0x80, qh[1] & 0x08, qh[1] & 0x80]
            .map(|bit| if bit != 0 { -IQ1_DELTA } else { IQ1_DELTA });
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let grid = IQ1S_GRID[usize::from(index[l])].to_le_bytes();
            for (value, level) in eight.iter_mut().zip(grid) {
                *value = dl[l / 2] * (f32::from(level.cast_signed()) + delta[l]);
            }
        }
    }
}

/// MXFP4's levels by 4-bit code: twice the E2M1 values, the sign in bit 3.
const MXFP4_LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The scale of MXFP4's doubled levels, `2^(e - 128)`, from the E8M0 exponent `e`; subnormal below 2.
const fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 {
        0x0020_0000 << e
    } else {
        (e as u32 - 1) << 23
    })
}

/// `e: u8, qs: [u8; 16]`: byte `j` of `qs` holds the codes of values `j` and `j + 16` in its low and
/// high nibbles.
fn mxfp4(block: &[u8; 17], out: &mut [f32; 32]) {
    let d = e8m0_half(block[0]);
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &q) in low.iter_mut().zip(high).zip(&block[1..]) {
        *low = f32::from(MXFP4_LEVELS[usize::from(q & 0xF)]) * d;
        *high = f32::from(MXFP4_LEVELS[usize::from(q >> 4)]) * d;
    }
}

/// The bytes of a block of `NVFP4`: an f32, a scale for each of 8 runs of 16 values, and their codes.
const NVFP4_BLOCK: usize = 4 + 8 + 64;

/// The scale of NVFP4's doubled levels, half of the UE4M3 number `x`, which is under 0x7F.
fn ue4m3_half(x: u8) -> f32 {
    if x < 8 {
        f32::from(x) / 1024.0
    } else {
        f32::from_bits((u32::from(x) << 20) + (119 << 23))
    }
}

/// `d: f32, scales: [u8; 8], qs: [u8; 64]`: per 16 values a UE4M3 scale in units of `d`, and per 32 the codes of an
/// [`mxfp4`] block.
fn nvfp4(block: &[u8; NVFP4_BLOCK], out: &mut [f32; 128]) {
    let (d, rest) = block.split_first_chunk::<4>().expect("a scale");
    let d = f32::from_le_bytes(*d);
    let (scales, codes) = rest.split_at(8);
    let each = scales
        .as_chunks::<2>()
        .0
        .iter()
        .zip(codes.as_chunks::<16>().0);
    for (values, (scales, codes)) in out.as_chunks_mut::<32>().0.iter_mut().zip(each) {
        let [first, last] = scales.map(|scale| ue4m3_half(scale) * d);
        let (low, high) = values.split_at_mut(16);
        for ((low, high), &q) in low.iter_mut().zip(high).zip(codes) {
            *low = f32::from(MXFP4_LEVELS[usize::from(q & 0xF)]) * first;
            *high = f32::from(MXFP4_LEVELS[usize::from(q >> 4)]) * last;
        }
    }
}

/// Writes the `MXFP4` blocks of a tensor in [`Order::Planar`], whose bytes are `planes`, into `out`.
///
/// # Panics
///
/// When `planes` are not those of whole blocks or `out` is not as long.
pub(crate) fn weave(planes: &[u8], out: &mut [u8]) {
    assert_eq!(planes.len(), out.len(), "as many bytes woven");
    let (codes, exponents) = planes.split_at(planes.len() / 17 * 16);
    let (blocks, rest) = out.as_chunks_mut::<17>();
    assert!(rest.is_empty(), "whole blocks");
    let codes = codes.as_chunks::<16>().0;
    for ((block, codes), &exponent) in blocks.iter_mut().zip(codes).zip(exponents) {
        // An exponent of all ones stands for a block of zeros.
        if exponent == u8::MAX {
            *block = [0; 17];
            continue;
        }
        block[0] = exponent;
        let (low, high) = codes.split_at(8);
        for ((two, low), high) in block[1..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(low)
            .zip(high)
        {
            *two = [low & 0xF | high << 4, low >> 4 | high & 0xF0];
        }
    }
}

/// `d: f16, qs: [u8; 64], signs: [u32; 8]`: per 32 values, eight grid indices and one word of signs
/// and scale.
fn iq3_xxs(block: &[u8; 98], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let q = &block[2 + 8 * ib..10 + 8 * ib];
        let word = &block[66 + 4 * ib..70 + 4 * ib];
        let signs = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let db = d * (0.5 + f32::from(word[3] >> 4)) * 0.5;
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let sign = KSIGNS_IQ2XS[((signs >> (7 * l)) & 127) as usize];
            let half = |k: usize| u64::from(grids::IQ3XXS_GRID[usize::from(q[2 * l + k])]);
            signed_grid(eight, db, half(0) | half(1) << 32, sign);
        }
    }
}

/// `d: f16, qs: [u8; 32], qh: [u16; 8]`: per 32 values a word of four indices' top 3 bits, a 3-bit
/// scale and the shift's sign.
fn iq1_s(block: &[u8; 50], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let qh = u16_at(block, 34 + 2 * ib);
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1_DELTA
        } else {
            IQ1_DELTA
        };
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let index = u16::from(block[2 + 4 * ib + l]) | ((qh >> (3 * l)) & 7) << 8;
            let grid = IQ1S_GRID[usize::from(index)].to_le_bytes();
            for (value, level) in eight.iter_mut().zip(grid) {
                *value = dl * (f32::from(level.cast_signed()) + delta);
            }
        }
    }
}

/// `d: f16, qs: [u8; 64], qh: [u8; 8], signs: [u8; 32], scales: [u8; 4]`: per 4 values a grid
/// index topped by a bit of `qh`, per value a sign bit, per 32 a 4-bit scale.
fn iq3_s(block: &[u8; 110], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let s = (block[106 + ib / 2] >> (4 * (ib % 2))) & 0xF;
        let db = d * f32::from(2 * s + 1);
        let high = block[66 + ib];
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let index = |k: usize| {
                usize::from(block[2 + 8 * ib + 2 * l + k])
                    | usize::from((high >> (2 * l + k)) & 1) << 8
            };
            let grid = |k: usize| u64::from(grids::IQ3S_GRID[index(k)]);
            let grid = grid(0) | grid(1) << 32;
            signed_grid(eight, db, grid, block[74 + 4 * ib + l]);
        }
    }
}

/// `d: f16, qs: [u8; 32], signs: [u8; 32], qh: [u8; 8], scales: [u8; 8]`: per 8 values a 10-bit
/// grid index, its low byte in `qs` and two bits in `qh`, and a byte of signs.
fn iq2_s(block: &[u8; 82], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    for (ib, values) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (qh, scales) = (u16::from(block[66 + ib]), block[74 + ib]);
        let db = [
            d * (0.5 + f32::from(scales & 0xF)) * 0.25,
            d * (0.5 + f32::from(scales >> 4)) * 0.25,
        ];
        for (l, eight) in values.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let index = u16::from(block[2 + 4 * ib + l]) | (((qh >> (2 * l)) & 3) << 8);
            let grid = grids::IQ2S_GRID[usize::from(index)];
            signed_grid(eight, db[l / 2], grid, block[34 + 4 * ib + l]);
        }
    }
}

/// `d: f16, qs: [u8; 16]`: value `j` from the low nibble of byte `j`, value `j + 16` from its high
/// nibble, each an index into the non-linear levels.
fn iq4_nl(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16_at(block, 0);
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &q) in low.iter_mut().zip(high).zip(&block[2..]) {
        *low = d * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
        *high = d * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
    }
}

/// `d: f16, scales_h: u16, scales_l: [u8; 4], qs: [u8; 128]`: per 32 values, 16 bytes of codes as
/// [`iq4_nl`]'s and a 6-bit scale, 32 above its own, of a nibble of `scales_l` under two bits of
/// `scales_h`.
fn iq4_xs(block: &[u8; 136], out: &mut [f32; 256]) {
    let d = f16_at(block, 0);
    let tops = u16_at(block, 2);
    let parts = out.as_chunks_mut::<32>().0.iter_mut();
    let codes = block[8..].as_chunks::<16>().0;
    for (ib, (values, codes)) in parts.zip(codes).enumerate() {
        let nibble = block[4 + ib / 2] >> (4 * (ib % 2)) & 0xF;
        let [top, _] = (tops >> (2 * ib) & 3).to_le_bytes();
        let scale = d * f32::from((nibble | top << 4).cast_signed() - 32);
        let (low, high) = values.split_at_mut(16);
        for ((low, high), &q) in low.iter_mut().zip(high).zip(codes) {
            *low = scale * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
            *high = scale * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
        }
    }
}

/// Writes what `value` makes of each 4-bit code of `codes`, values `j` and `j + 16` from byte `j`'s low
/// and high nibbles.
fn nibbles(codes: &[u8], out: &mut [f32; 32], value: impl Fn(u8) -> f32) {
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &q) in low.iter_mut().zip(high).zip(codes) {
        *low = value(q & 0xF);
        *high = value(q >> 4);
    }
}

/// `d: f16, qs: [u8; 16]`: 4-bit levels, 8 above their own.
fn q4_0(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16_at(block, 0);
    nibbles(&block[2..], out, |q| d * f32::from(q.cast_signed() - 8));
}

/// `d: f16, m: f16, qs: [u8; 16]`: 4-bit levels above a minimum `m`.
fn q4_1(block: &[u8; 20], out: &mut [f32; 32]) {
    let (d, m) = (f16_at(block, 0), f16_at(block, 2));
    nibbles(&block[4..], out, |q| d * f32::from(q) + m);
}

/// Writes what `value` makes of each code to `out`: [`nibbles`]' of `codes` under bit `j` of `fifths`.
fn topped_nibbles(fifths: [u8; 4], codes: &[u8], out: &mut [f32; 32], value: impl Fn(u8) -> f32) {
    let fifths = u32::from_le_bytes(fifths);
    // Tested in place, the bits of all values compile to vector operations.
    let fifth = |j: usize| if fifths & 1 << j == 0 { 0 } else { 16 };
    let (low, high) = out.split_at_mut(16);
    for (j, ((low, high), &q)) in low.iter_mut().zip(high).zip(codes).enumerate() {
        *low = value(q & 0xF | fifth(j));
        *high = value(q >> 4 | fifth(16 + j));
    }
}

/// `d: f16, qh: [u8; 4], qs: [u8; 16]`: 5-bit levels, 16 above their own, the fifth bits in `qh`.
fn q5_0(block: &[u8; 22], out: &mut [f32; 32]) {
    let d = f16_at(block, 0);
    let fifths = [block[2], block[3], block[4], block[5]];
    topped_nibbles(fifths, &block[6..], out, |q| {
        d * f32::from(q.cast_signed() - 16)
    });
}

/// `d: f16, m: f16, qh: [u8; 4], qs: [u8; 16]`: 5-bit levels as [`q5_0`]'s above a minimum `m`.
fn q5_1(block: &[u8; 24], out: &mut [f32; 32]) {
    let (d, m) = (f16_at(block, 0), f16_at(block, 2));
    let fifths = [block[4], block[5], block[6], block[7]];
    topped_nibbles(fifths, &block[8..], out, |q| d * f32::from(q) + m);
}

/// `d: f16, qs: [u8; 16]`: 2-bit levels, 1 above their own, four in order to a byte.
fn q2_0(block: &[u8; 18], out: &mut [f32; 64]) {
    let d = f16_at(block, 0);
    for (four, &q) in out.as_chunks_mut::<4>().0.iter_mut().zip(&block[2..]) {
        *four = std::array::from_fn(|j| d * f32::from((q >> (2 * j) & 3).cast_signed() - 1));
    }
}

/// A sign, a 4-bit exponent 7 above its own and a 3-bit mantissa: eighths of 2^-6 under exponent 0, no
/// number where all seven bits under the sign are set.
fn f8_e4m3(bits: u8) -> f32 {
    let magnitude = match bits & 0x7F {
        0x7F => f32::NAN,
        eighths @ 0..8 => f32::from(eighths) / 512.0,
        // f32's exponent is 127 above its own.
        normal => f32::from_bits((u32::from(normal) << 20) + ((127 - 7) << 23)),
    };
    magnitude.copysign(if bits < 0x80 { 1.0 } else { -1.0 })
}

#[cfg(any(test, feature = "warps"))]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;
