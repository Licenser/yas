//! Compute capability 12: Ampere's kernels in machine code for 12.0, with the token counts measured
//! on Ampere.

use super::{
    Ampere, AttendWide, Backend, Common, DeepSeek, Delta, DeltaMany, Floats, Index, IndexWide,
    Levels, Products, Qwen4, Rows,
};

pub(crate) struct Blackwell;

impl Products for Blackwell {
    type Levels = Levels;

    fn iq2_xxs(&self) -> Levels {
        Ampere.iq2_xxs()
    }

    fn iq2_xs(&self) -> Levels {
        Ampere.iq2_xs()
    }

    fn iq1_m(&self) -> Levels {
        Ampere.iq1_m()
    }

    fn q4_k(&self) -> Levels {
        Ampere.q4_k()
    }

    fn q5_k(&self) -> Levels {
        Ampere.q5_k()
    }

    fn q6_k(&self) -> Levels {
        Ampere.q6_k()
    }

    fn q8_0(&self) -> Levels {
        Ampere.q8_0()
    }

    fn mxfp4(&self) -> Levels {
        Ampere.mxfp4()
    }

    fn iq3_xxs(&self) -> Levels {
        Ampere.iq3_xxs()
    }

    fn iq1_s(&self) -> Levels {
        Ampere.iq1_s()
    }

    fn iq3_s(&self) -> Levels {
        Ampere.iq3_s()
    }

    fn iq2_s(&self) -> Levels {
        Ampere.iq2_s()
    }

    fn iq4_nl(&self) -> Levels {
        Ampere.iq4_nl()
    }
}

impl Backend for Blackwell {
    fn f32(&self) -> Floats {
        Ampere.f32()
    }

    fn f16(&self) -> Floats {
        Ampere.f16()
    }

    fn bf16(&self) -> Floats {
        Ampere.bf16()
    }

    fn common(&self) -> Common {
        Ampere.common()
    }

    fn kept_tokens(&self) -> usize {
        Ampere.kept_tokens()
    }

    fn rows(&self) -> Rows {
        Ampere.rows()
    }

    fn index(&self) -> Index {
        Ampere.index()
    }

    fn delta(&self) -> Delta {
        Ampere.delta()
    }

    fn delta_many(&self) -> DeltaMany {
        Ampere.delta_many()
    }

    fn deepseek(&self) -> DeepSeek {
        Ampere.deepseek()
    }

    fn attend_wide(&self) -> AttendWide {
        Ampere.attend_wide()
    }

    fn index_wide(&self) -> IndexWide {
        Ampere.index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        Ampere.qwen4()
    }
}
