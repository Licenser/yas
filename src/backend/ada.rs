//! Compute capability 8.9: the kernels of its own module, and Ampere's machine code for all else or where these are
//! turned off, with the token counts measured on Ampere.

#[cfg(test)]
mod tests;

use super::ampere::{ATTEND_SHARED, DECODED_SHARED};
use super::{
    Ampere, AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows,
    Clustered, Common, DeepSeek, Delta, DeltaMany, DeltaNet, ExpertsFew, Fp8, Heads, Index,
    IndexWide, ManyReads, ManyRoutes, OneTokenRows, PickedTokens, Product, Qwen4, ReadShape, Reads,
    RowShare, Rows, Scaled, ScoreBlock, Stq, TileSums, Vision, Warps, WriteReads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::kernels::ada::{deepseek, exl3, matrix, stq};
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// The backend of an Ada card.
pub(crate) struct Ada {
    /// Whether it runs the kernels of its own module, where it has them.
    pub(crate) own: bool,
}

impl Backend for Ada {
    fn product(&self, kind: WeightType) -> Product {
        Ampere.product(kind)
    }

    fn common(&self) -> Common {
        Ampere.common()
    }

    fn kept_tokens(&self) -> usize {
        Ampere.kept_tokens()
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        Ampere.spread_warps(kind, cols)
    }

    fn read_once_from(&self) -> Bytes {
        Ampere.read_once_from()
    }

    fn streams_apart(&self) -> Range<Bytes> {
        Ampere.streams_apart()
    }

    fn row_share(&self) -> RowShare {
        Ampere.row_share()
    }

    fn one_token_rows(&self) -> OneTokenRows {
        Ampere.one_token_rows()
    }

    fn joined_in_parts(&self) -> Bytes {
        Ampere.joined_in_parts()
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        Ampere.picked_tokens(kind)
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        Ampere.experts_few(kind)
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        Ampere.experts_few_halves(kind)
    }

    fn rows(&self) -> Rows {
        Ampere.rows()
    }

    fn heads(&self) -> Heads {
        Ampere.heads()
    }

    fn index(&self) -> Index {
        Ampere.index()
    }

    fn score_block(&self) -> ScoreBlock {
        Ampere.score_block()
    }

    fn attention(&self) -> Attention {
        Ampere.attention()
    }

    fn attention_shared(&self) -> AttentionShared {
        Ampere.attention_shared()
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        Ampere.attend_eight()
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        // TODO: time `attend_groups_held` against `attend_groups` on an Ada card.
        Ampere.attend_held()
    }

    fn delta(&self) -> Delta {
        Ampere.delta()
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        // TODO: time the walk with split value heads on an Ada card.
        Ampere.delta_many(net)
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        // TODO: time refused drafts taken back in the scan on an Ada card.
        Ampere.delta_scans_back(net)
    }

    fn deepseek(&self) -> DeepSeek {
        if self.own {
            DeepSeek::ADA
        } else {
            Ampere.deepseek()
        }
    }

    fn attend_wide(&self) -> AttendWide {
        // TODO: time the tiles of both modules on an Ada card.
        if self.own {
            AttendWide::Tiles {
                all: deepseek::ATTEND_TILES,
                few: deepseek::ATTEND_TILES_FEW,
                shared: ATTEND_SHARED,
                scores: deepseek::ATTEND_SCORES,
                sums: deepseek::ATTEND_SUMS,
            }
        } else {
            Ampere.attend_wide()
        }
    }

    fn attend_latent(&self) -> AttendLatent {
        Ampere.attend_latent()
    }

    fn index_wide(&self) -> IndexWide {
        Ampere.index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        Ampere.qwen4()
    }

    fn vision(&self) -> Vision {
        Ampere.vision()
    }

    fn fp8(&self) -> Option<Fp8> {
        // TODO: offer FP8 in place of the int8 tiles of the types that have no products in f16, for yas to time.
        // TODO: multiply Qwen4's projections of long passes in FP8 too, which `kernels/qwen4.cuh` sums from f16.
        self.own.then_some(Fp8 {
            scaled: Scaled::ByRow,
            from_half: matrix::HALF_TO_FP8,
            from_mxfp8: matrix::MXFP8_TO_FP8,
            multiply: matrix::FP8_GEMM,
            shared: DECODED_SHARED,
            // TODO: multiply MXFP8 and MXFP4 experts together in FP8, their rows rounded to a power of two each, and
            // matrices in STQ and EXL3 decoded so.
            experts: None,
        })
    }

    fn stq(&self) -> Stq {
        Ampere.stq()
    }

    fn tile_sums(&self, code: Code) -> TileSums {
        let in_fp8 = match code {
            Code::Stq(_) => stq::STQ_MANY_IN_FP8,
            Code::Exl3(_) => exl3::EXL3_MANY_IN_FP8,
        };
        TileSums {
            many_in_fp8: self.own.then_some(in_fp8),
            ..Ampere.tile_sums(code)
        }
    }

    fn clustered(&self) -> Option<Clustered> {
        None
    }

    fn in_bulk(&self, _kind: WeightType) -> Option<BulkRows> {
        None
    }

    fn starts_dependents(&self) -> bool {
        Ampere.starts_dependents()
    }

    fn forks_all_aside(&self) -> bool {
        Ampere.forks_all_aside()
    }

    fn many_routes(&self) -> ManyRoutes {
        Ampere.many_routes()
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        Ampere.many_reads()
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        Ampere.write_reads()
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        Ampere.reads()
    }

    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn> {
        Ampere.timed_on(setting, kind, case)
    }
}
