//! Compute capability 8 on: asynchronous copies, and int8 tiles of 16 × 8 × 32 on the tensor cores.

use super::{AttendWide, Backend, DeepSeek, Delta, DeltaMany, Index, IndexWide, Qwen4, Rows};
use crate::kernels::ampere::{deepseek, delta};

pub(crate) struct Ampere;

impl Backend for Ampere {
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
