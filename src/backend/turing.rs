//! Compute capability 7.5: int8 tiles of 16 × 16 × 16 on the tensor cores.

use super::{
    AttendWide, Backend, Common, DeepSeek, Delta, DeltaMany, Few, Floats, Grouped, Index,
    IndexWide, Levels, Many, Products, Qwen4, Rows, floats, int8,
};
use crate::kernels::turing::matrix;

pub(crate) struct Turing;

impl Products for Turing {
    type Levels = Levels;

    fn iq2_xxs(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ2_XXS),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Rows {
                two: matrix::INT8_SPREAD_IQ2_XXS_2,
                eight: matrix::INT8_SPREAD_IQ2_XXS_8,
                whole: matrix::INT8_SPREAD_WHOLE_IQ2_XXS,
            },
        }
    }

    fn iq2_xs(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ2_XS),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Rows {
                two: matrix::INT8_SPREAD_IQ2_XS_2,
                eight: matrix::INT8_SPREAD_IQ2_XS_8,
                whole: matrix::INT8_SPREAD_WHOLE_IQ2_XS,
            },
        }
    }

    fn iq1_m(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ1_M),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Rows {
                two: matrix::INT8_SPREAD_IQ1_M_2,
                eight: matrix::INT8_SPREAD_IQ1_M_8,
                whole: matrix::INT8_SPREAD_WHOLE_IQ1_M,
            },
        }
    }

    fn q4_k(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q4_K),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q4_K),
        }
    }

    fn q5_k(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q5_K),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q5_K),
        }
    }

    fn q6_k(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q6_K),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q6_K),
        }
    }

    fn q8_0(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q8_0),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q8_0),
        }
    }

    fn mxfp4(&self) -> Levels {
        Levels {
            int8: int8!(matrix, MXFP4),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Apart,
        }
    }

    fn iq3_xxs(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ3_XXS),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Apart,
        }
    }

    fn iq1_s(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ1_S),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Apart,
        }
    }

    fn iq3_s(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ3_S),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Apart,
        }
    }

    fn iq2_s(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ2_S),
            many: Many::Tiles,
            grouped: Grouped::Tiles,
            few: Few::Apart,
        }
    }
}

impl Backend for Turing {
    fn f32(&self) -> Floats {
        floats!(matrix, F32)
    }

    fn bf16(&self) -> Floats {
        floats!(matrix, BF16)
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
