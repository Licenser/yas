//! Compute capability 8 on: asynchronous copies, and int8 tiles of 16 × 8 × 32 on the tensor cores.

use super::{
    AttendWide, Backend, Common, DeepSeek, Delta, DeltaMany, Few, Floats, Grouped, Index,
    IndexWide, Levels, Many, Products, Qwen4, Rows, floats, int8,
};
use crate::kernels::ampere::{deepseek, delta, matrix};

/// Tokens from which decoding a matrix to f16 once outruns the int8 tiles.
const DECODED_FROM: usize = 1024;

pub(crate) struct Ampere;

impl Products for Ampere {
    type Levels = Levels;

    fn iq2_xxs(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ2_XXS),
            many: Many::Tiles,
            grouped: Grouped::Whole(matrix::INT8_WHOLE_IQ2_XXS),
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
            grouped: Grouped::Whole(matrix::INT8_WHOLE_IQ2_XS),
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
            grouped: Grouped::Whole(matrix::INT8_WHOLE_IQ1_M),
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
            many: Many::Decoded {
                decode: matrix::DECODE_HALF_Q4_K,
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
            },
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q4_K),
        }
    }

    fn q5_k(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q5_K),
            many: Many::Decoded {
                decode: matrix::DECODE_HALF_Q5_K,
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
            },
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q5_K),
        }
    }

    fn q6_k(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q6_K),
            many: Many::Decoded {
                decode: matrix::DECODE_HALF_Q6_K,
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
            },
            grouped: Grouped::Tiles,
            few: Few::Row(matrix::INT8_SPREAD_Q6_K),
        }
    }

    fn q8_0(&self) -> Levels {
        Levels {
            int8: int8!(matrix, Q8_0),
            many: Many::Decoded {
                decode: matrix::DECODE_HALF_Q8_0,
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
            },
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
            grouped: Grouped::Halves {
                narrow: matrix::HALF_GROUPED_IQ3_XXS,
                wide: matrix::HALF_GROUPED_IQ3_XXS_128,
            },
            few: Few::Apart,
        }
    }

    fn iq1_s(&self) -> Levels {
        Levels {
            int8: int8!(matrix, IQ1_S),
            many: Many::Tiles,
            grouped: Grouped::Halves {
                narrow: matrix::HALF_GROUPED_IQ1_S,
                wide: matrix::HALF_GROUPED_IQ1_S_128,
            },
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
            grouped: Grouped::Halves {
                narrow: matrix::HALF_GROUPED_IQ2_S,
                wide: matrix::HALF_GROUPED_IQ2_S_128,
            },
            few: Few::Apart,
        }
    }
}

impl Backend for Ampere {
    fn f32(&self) -> Floats {
        floats!(matrix, F32)
    }

    fn bf16(&self) -> Floats {
        floats!(matrix, BF16)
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
            all: deepseek::INDEX_TILES,
            few: deepseek::INDEX_TILES_FEW,
        }
    }

    fn qwen4(&self) -> Qwen4 {
        Qwen4::AMPERE
    }
}
