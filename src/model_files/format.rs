//! The number formats that files hold tensors in.

use crate::quant::basalt;
use crate::quant::exl3::{Bits, Ring};
use crate::quant::packed::{Packed, Side, Torn};
use crate::quant::stq::{Code, Rate};
use crate::quant::weave;
use serde::{Serialize, Serializer};
use std::fmt;

/// How a format packs its elements: `block` elements in `bytes` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub block: usize,
    pub bytes: usize,
}

/// How a tensor's blocks lie in its bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// One after another.
    #[default]
    Blocks,
    /// The codes of all `MXFP4` blocks, two neighbouring values a byte, then the exponents of all.
    Planar,
    /// Packed with the other matrix of an expert, whose bytes are those of both.
    Packed(Packed),
    /// In Basalt's form of an expert, in bytes that are those of all its matrices.
    Basalt(basalt::Part),
}

impl Order {
    /// How many bytes the blocks take that `bytes` bytes hold in this order.
    pub(crate) fn placed(self, bytes: usize) -> usize {
        match self {
            Self::Blocks | Self::Planar => bytes,
            Self::Packed(packed) => packed.unpacked(),
            Self::Basalt(part) => part.size(),
        }
    }

    /// The type, rows and columns of a matrix of an expert whose bytes hold the expert's other matrices too.
    pub(crate) fn of_expert(self) -> Option<(NumberFormat, [usize; 2])> {
        match self {
            Self::Blocks | Self::Planar => None,
            Self::Packed(packed) => Some((NumberFormat::MXFP4, packed.shape())),
            Self::Basalt(part) => Some((part.kind(), part.shape())),
        }
    }

    /// Whether `bytes` bytes may hold blocks in this order.
    pub(crate) fn may_take(self, bytes: usize) -> bool {
        match self {
            Self::Blocks | Self::Planar => true,
            Self::Packed(packed) => packed.may_take(bytes),
            Self::Basalt(part) => bytes == part.whole(),
        }
    }

    /// Whether the bytes that hold the blocks count with this matrix: an expert's count with one of its matrices.
    pub(super) fn counts(self) -> bool {
        match self {
            Self::Blocks | Self::Planar => true,
            Self::Packed(packed) => packed.side() == Side::Up,
            Self::Basalt(part) => part.is_first(),
        }
    }

    /// Writes the blocks that `bytes` hold in this order into `out`, one after another.
    ///
    /// # Errors
    ///
    /// As [`Packed::unpack`].
    ///
    /// # Panics
    ///
    /// When `out` is not as long as the blocks.
    pub(crate) fn lay(self, bytes: &[u8], out: &mut [u8]) -> Result<(), Torn> {
        match self {
            Self::Blocks => out.copy_from_slice(bytes),
            Self::Planar => weave(bytes, out),
            Self::Packed(packed) => packed.unpack(bytes, out)?,
            Self::Basalt(part) => part.lay(bytes, out),
        }
        Ok(())
    }
}

/// Declares the formats, each with its elements per block and bytes per block.
macro_rules! number_formats {
    ($($name:ident $block:literal $bytes:literal,)+) => {
        /// The format of a tensor's numbers.
        #[expect(non_camel_case_types, reason = "named as their makers name them")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum NumberFormat {
            $($name,)+
            /// The tiles of a matrix in STQ, 16 rows of 16 columns each, whose scales lie apart.
            STQ(Rate),
            /// The same in EXL3.
            EXL3(Bits),
            /// A table's rows of 256 values: the weights of a tile in STQ, in its windows' order, then their scale.
            PAIR1(Rate),
            /// A table's rows in EXL3, each of a block, to which each head of the n-grams adds biases of its own.
            EXL3R(Ring),
        }

        impl NumberFormat {
            /// How it packs its elements.
            #[must_use]
            pub const fn layout(self) -> Layout {
                match self {
                    $(Self::$name => Layout { block: $block, bytes: $bytes },)+
                    Self::STQ(rate) => Layout { block: 256, bytes: rate.tile_bytes() },
                    Self::EXL3(bits) => Layout { block: 256, bytes: bits.tile_bytes() },
                    Self::PAIR1(rate) => Layout { block: 256, bytes: rate.row_bytes() },
                    Self::EXL3R(ring) => Layout { block: ring.width(), bytes: ring.row_bytes() },
                }
            }

            /// Its name, which every rate of STQ shares, and every count of bits of EXL3.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$name => stringify!($name),)+
                    Self::STQ(_) => "STQ",
                    Self::EXL3(_) => "EXL3",
                    Self::PAIR1(_) => "PAIR1",
                    Self::EXL3R(_) => "EXL3R",
                }
            }
        }
    };
}

number_formats! {
    F32 1 4,
    F16 1 2,
    Q4_0 32 18,
    Q4_1 32 20,
    Q5_0 32 22,
    Q5_1 32 24,
    Q8_0 32 34,
    Q8_1 32 36,
    Q2_K 256 84,
    Q3_K 256 110,
    Q4_K 256 144,
    Q5_K 256 176,
    Q6_K 256 210,
    Q8_K 256 292,
    Q8_F32 256 260,
    IQ2_XXS 256 66,
    IQ2_XS 256 74,
    IQ3_XXS 256 98,
    IQ1_S 256 50,
    IQ4_NL 32 18,
    IQ3_S 256 110,
    IQ2_S 256 82,
    IQ4_XS 256 136,
    I8 1 1,
    I16 1 2,
    I32 1 4,
    I64 1 8,
    F64 1 8,
    IQ1_M 256 56,
    BF16 1 2,
    MXFP4 32 17,
    MXFP8 128 132,
    NVFP4 128 76,
    HC8 64 68,
    Q2_0 64 18,
    F8_E4M3 1 1,
    E8M0_E4M3 32 33,
    S8_K 256 262,
    S6_K 256 198,
    S3_K 256 102,
    S2_E8P 256 70,
    T4_K 256 176,
    T5_K 256 240,
}

impl NumberFormat {
    /// The code of its tiles, where a matrix in it is of tiles.
    pub(crate) const fn code(self) -> Option<Code> {
        match self {
            Self::STQ(rate) => Some(Code::Stq(rate)),
            Self::EXL3(bits) => Some(Code::Exl3(bits)),
            _ => None,
        }
    }
}

/// The name of the scales of the matrix `name`, where they lie apart from its tiles.
pub(crate) fn scales_of(name: &str) -> String {
    format!("{}.scales", name.strip_suffix(".weight").unwrap_or(name))
}

impl From<Code> for NumberFormat {
    fn from(code: Code) -> Self {
        match code {
            Code::Stq(rate) => Self::STQ(rate),
            Code::Exl3(bits) => Self::EXL3(bits),
        }
    }
}

/// By its name.
impl Serialize for NumberFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl fmt::Display for NumberFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())?;
        match self {
            Self::STQ(rate) | Self::PAIR1(rate) => write!(f, "_{}", rate.tile_bytes() / 2),
            Self::EXL3R(ring) => write!(f, "_{}", ring.bits()),
            // The bits of a weight, a half after an underscore.
            Self::EXL3(bits) => match u8::from(*bits) {
                two if two % 2 == 0 => write!(f, "_{}", two / 2),
                two => write!(f, "_{}_5", two / 2),
            },
            _ => Ok(()),
        }
    }
}
