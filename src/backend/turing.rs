//! Compute capability 7.5: int8 tiles of 16 × 16 × 16 on the tensor cores.

use super::{AttendWide, Backend, DeepSeek, Delta, DeltaMany, Index, IndexWide, Qwen4, Rows};

pub(crate) struct Turing;

impl Backend for Turing {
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
