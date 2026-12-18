//! Compute capability 7.5: int8 tiles of 16 × 16 × 16 on the tensor cores.

use super::{
    AttendWide, Backend, Common, DeepSeek, Delta, DeltaMany, Few, Grouped, IQ1_M_TABLES,
    IQ2_XS_TABLES, IQ2_XXS_TABLES, Index, IndexWide, Many, Product, Qwen4, Rows, floats, levels,
    rows_spread,
};
use crate::kernels::turing::matrix;
use crate::quant::WeightType;

pub(crate) struct Turing;

impl Backend for Turing {
    fn product(&self, kind: WeightType) -> Product {
        match kind {
            WeightType::F32 => floats!(matrix, F32),
            WeightType::F16 => floats!(matrix, F16),
            WeightType::BF16 => floats!(matrix, BF16),
            WeightType::IQ2_XXS => levels!(
                matrix,
                IQ2_XXS,
                Many::Tiles,
                Grouped::Tiles,
                rows_spread!(matrix, IQ2_XXS, IQ2_XXS_TABLES)
            ),
            WeightType::IQ2_XS => levels!(
                matrix,
                IQ2_XS,
                Many::Tiles,
                Grouped::Tiles,
                rows_spread!(matrix, IQ2_XS, IQ2_XS_TABLES)
            ),
            WeightType::IQ1_M => levels!(
                matrix,
                IQ1_M,
                Many::Tiles,
                Grouped::Tiles,
                rows_spread!(matrix, IQ1_M, IQ1_M_TABLES)
            ),
            WeightType::Q2_K => levels!(
                matrix,
                Q2_K,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q2_K)
            ),
            WeightType::Q3_K => levels!(
                matrix,
                Q3_K,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q3_K)
            ),
            WeightType::Q4_K => levels!(
                matrix,
                Q4_K,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q4_K)
            ),
            WeightType::Q5_K => levels!(
                matrix,
                Q5_K,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q5_K)
            ),
            WeightType::Q6_K => levels!(
                matrix,
                Q6_K,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q6_K)
            ),
            WeightType::Q8_0 => levels!(
                matrix,
                Q8_0,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q8_0)
            ),
            WeightType::MXFP4 => levels!(matrix, MXFP4, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ3_XXS => {
                levels!(matrix, IQ3_XXS, Many::Tiles, Grouped::Tiles, Few::Apart)
            }
            WeightType::IQ1_S => levels!(matrix, IQ1_S, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ3_S => levels!(matrix, IQ3_S, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ2_S => levels!(matrix, IQ2_S, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ4_NL => levels!(matrix, IQ4_NL, Many::Tiles, Grouped::Tiles, Few::Apart),
            WeightType::IQ4_XS => levels!(
                matrix,
                IQ4_XS,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_IQ4_XS)
            ),
            WeightType::Q4_0 => levels!(
                matrix,
                Q4_0,
                Many::Tiles,
                Grouped::Tiles,
                Few::Row(matrix::INT8_SPREAD_Q4_0)
            ),
            WeightType::Q4_1 => levels!(matrix, Q4_1, Many::Tiles, Grouped::Tiles, Few::Apart),
        }
    }

    fn common(&self) -> Common {
        Common::TURING
    }

    fn kept_tokens(&self) -> usize {
        1
    }

    fn rows(&self) -> Rows {
        Rows::TURING
    }

    fn index(&self) -> Index {
        Index::TURING
    }

    fn delta(&self) -> Delta {
        Delta::TURING
    }

    fn delta_many(&self) -> DeltaMany {
        DeltaMany::Steps
    }

    fn deepseek(&self) -> DeepSeek {
        DeepSeek::TURING
    }

    fn attend_wide(&self) -> AttendWide {
        AttendWide::Parts
    }

    fn index_wide(&self) -> IndexWide {
        IndexWide::Scores
    }

    fn qwen4(&self) -> Qwen4 {
        Qwen4::TURING
    }
}
