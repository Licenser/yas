//! Compute capability 8 on: asynchronous copies, and int8 tiles of 16 × 8 × 32 on the tensor cores.

use super::{
    AttendWide, Backend, Common, DeepSeek, Delta, DeltaMany, Few, Grouped, IQ1_M_TABLES,
    IQ2_XS_TABLES, IQ2_XXS_TABLES, Index, IndexWide, Many, Product, Qwen4, Rows, floats, levels,
    row_and_tiles, rows_spread,
};
use crate::kernels::ampere::{deepseek, delta, index, matrix};
use crate::quant::WeightType;

/// Tokens from which decoding a matrix to f16 once outruns the int8 tiles.
const DECODED_FROM: usize = 1024;

/// [`Many::Decoded`] of `$kind`.
macro_rules! decoded {
    ($kind:ident) => {
        pastey::paste! {
            Many::Decoded {
                decode: matrix::[<DECODE_HALF_ $kind>],
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
            }
        }
    };
}

/// [`Grouped::Halves`] of `$kind`.
macro_rules! halves {
    ($kind:ident) => {
        pastey::paste! {
            Grouped::Halves {
                narrow: matrix::[<HALF_GROUPED_ $kind>],
                wide: matrix::[<HALF_GROUPED_ $kind _128>],
            }
        }
    };
}

/// The product of `$kind`, whose rows spread one to a warp for a few tokens.
macro_rules! by_row {
    ($kind:ident) => {
        pastey::paste! {
            levels!(
                matrix,
                $kind,
                decoded!($kind),
                Grouped::Tiles,
                Few::Row(matrix::[<INT8_SPREAD_ $kind>])
            )
        }
    };
}

pub(crate) struct Ampere;

impl Backend for Ampere {
    fn product(&self, kind: WeightType) -> Product {
        match kind {
            WeightType::F32 => floats!(matrix, F32),
            WeightType::F16 => floats!(matrix, F16),
            WeightType::BF16 => floats!(matrix, BF16),
            WeightType::IQ2_XXS => levels!(
                matrix,
                IQ2_XXS,
                Many::Tiles,
                Grouped::Whole(matrix::INT8_WHOLE_IQ2_XXS),
                rows_spread!(matrix, IQ2_XXS, IQ2_XXS_TABLES)
            ),
            WeightType::IQ2_XS => levels!(
                matrix,
                IQ2_XS,
                Many::Tiles,
                Grouped::Whole(matrix::INT8_WHOLE_IQ2_XS),
                rows_spread!(matrix, IQ2_XS, IQ2_XS_TABLES)
            ),
            WeightType::IQ1_M => levels!(
                matrix,
                IQ1_M,
                Many::Tiles,
                Grouped::Whole(matrix::INT8_WHOLE_IQ1_M),
                rows_spread!(matrix, IQ1_M, IQ1_M_TABLES)
            ),
            WeightType::Q2_K => by_row!(Q2_K),
            WeightType::Q3_K => by_row!(Q3_K),
            WeightType::Q4_K => by_row!(Q4_K),
            WeightType::Q5_K => by_row!(Q5_K),
            WeightType::Q6_K => by_row!(Q6_K),
            WeightType::Q8_0 => by_row!(Q8_0),
            WeightType::MXFP4 => levels!(
                matrix,
                MXFP4,
                Many::Tiles,
                Grouped::Tiles,
                row_and_tiles!(matrix, MXFP4)
            ),
            WeightType::IQ3_XXS => {
                levels!(matrix, IQ3_XXS, Many::Tiles, halves!(IQ3_XXS), Few::Apart)
            }
            WeightType::IQ1_S => levels!(matrix, IQ1_S, Many::Tiles, halves!(IQ1_S), Few::Apart),
            WeightType::IQ3_S => levels!(matrix, IQ3_S, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ2_S => levels!(matrix, IQ2_S, Many::Tiles, halves!(IQ2_S), Few::Apart),
            WeightType::IQ4_NL => levels!(
                matrix,
                IQ4_NL,
                Many::Tiles,
                Grouped::Tiles,
                row_and_tiles!(matrix, IQ4_NL)
            ),
            WeightType::IQ4_XS => by_row!(IQ4_XS),
            WeightType::Q4_0 => by_row!(Q4_0),
            WeightType::Q4_1 => levels!(matrix, Q4_1, decoded!(Q4_1), Grouped::Tiles, Few::Apart),
            WeightType::Q5_0 => by_row!(Q5_0),
            WeightType::Q5_1 => levels!(matrix, Q5_1, decoded!(Q5_1), Grouped::Tiles, Few::Apart),
            WeightType::Q2_0 => by_row!(Q2_0),
        }
    }

    fn common(&self) -> Common {
        Common::AMPERE
    }

    fn kept_tokens(&self) -> usize {
        2
    }

    fn rows(&self) -> Rows {
        Rows::AMPERE
    }

    fn index(&self) -> Index {
        Index::AMPERE
    }

    fn delta(&self) -> Delta {
        Delta::AMPERE
    }

    fn delta_many(&self) -> DeltaMany {
        DeltaMany::Chunks {
            prep: delta::DELTA_PREP_128,
            walk: delta::DELTA_CHUNKS_128,
            // The two forms measure alike near 20 tokens.
            from: 24,
        }
    }

    fn deepseek(&self) -> DeepSeek {
        DeepSeek::AMPERE
    }

    fn attend_wide(&self) -> AttendWide {
        AttendWide::Tiles {
            all: deepseek::ATTEND_TILES,
            few: deepseek::ATTEND_TILES_FEW,
        }
    }

    fn index_wide(&self) -> IndexWide {
        IndexWide::Tiles {
            all: index::INDEX_TILES,
            few: index::INDEX_TILES_FEW,
        }
    }

    fn qwen4(&self) -> Qwen4 {
        Qwen4::AMPERE
    }
}
