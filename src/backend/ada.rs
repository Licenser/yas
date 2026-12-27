//! Compute capability 8.9: Ampere's machine code, with the token counts measured on Ampere, and where asked for the
//! kernels of its own module.

#[cfg(test)]
mod tests;

use super::ampere::{ATTEND_SHARED, DECODED_SHARED};
use super::{
    Ampere, AttendHeld, AttendWide, Attention, AttentionShared, Backend, Common, DeepSeek, Delta,
    DeltaMany, DeltaNet, ExpertsFew, Fp8, Index, IndexWide, ManyReads, ManyRoutes, PickedTokens,
    Product, Qwen4, ReadShape, Reads, RowShare, Rows, ScoreBlock, Stq, Warps, WriteReads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::kernels::ada::{deepseek, matrix, stq};
use crate::quant::WeightType;
use crate::tokens::TokenCount;
use std::ops::Range;

/// The backend of an Ada card.
pub(crate) struct Ada {
    /// Whether it runs the kernels of its own module, where it has them.
    // TODO: run them without being asked once their tests have passed on an Ada card.
    pub(crate) own: bool,
}

impl Backend for Ada {
    fn product(&self, kind: WeightType) -> Product {
        // TODO: time the float rows' forms on an Ada card: their work is Ampere's, timed on an A40.
        // TODO: time f16 in place of the float tiles on an Ada card: its count is Ampere's, timed on an A40.
        Ampere.product(kind)
    }

    fn common(&self) -> Common {
        Ampere.common()
    }

    fn kept_tokens(&self) -> usize {
        // TODO: time a matrix alone and several in a launch on an Ada card.
        Ampere.kept_tokens()
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        // TODO: time the warps of a block on an Ada card.
        Ampere.spread_warps(kind, cols)
    }

    fn read_once_from(&self) -> Bytes {
        Ampere.read_once_from()
    }

    fn streams_apart(&self) -> Range<Bytes> {
        // TODO: time Ampere's sizes on an Ada card.
        Ampere.streams_apart()
    }

    fn row_share(&self) -> RowShare {
        // TODO: Ampere's, timed on an A40; time it on an Ada card.
        Ampere.row_share()
    }

    fn joined_in_parts(&self) -> Bytes {
        // TODO: time Ampere's size on an Ada card.
        Ampere.joined_in_parts()
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        // TODO: time them on a card of this architecture.
        Ampere.picked_tokens(kind)
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        // TODO: time them on a card of this architecture.
        Ampere.experts_few(kind)
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        // TODO: time them on a card of this architecture.
        Ampere.experts_few_halves(kind)
    }

    fn rows(&self) -> Rows {
        Ampere.rows()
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

    fn index_wide(&self) -> IndexWide {
        Ampere.index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        Ampere.qwen4()
    }

    fn fp8(&self) -> Option<Fp8> {
        // TODO: time FP8 against f16 on an Ada card by type and tokens, and against the int8 tiles of the types that
        // have no products in f16.
        // TODO: multiply Qwen4's projections of long passes in FP8 too, which `kernels/qwen4.cuh` sums from f16.
        self.own.then_some(Fp8 {
            from_half: matrix::HALF_TO_FP8,
            from_mxfp8: matrix::MXFP8_TO_FP8,
            multiply: matrix::FP8_GEMM,
            shared: DECODED_SHARED,
            stq_many: stq::STQ_MANY_IN_FP8,
        })
    }

    fn stq(&self) -> Stq {
        Ampere.stq()
    }

    fn stq_many_in_half(&self) -> Option<Entry> {
        Ampere.stq_many_in_half()
    }

    fn starts_dependents(&self) -> bool {
        Ampere.starts_dependents()
    }

    fn many_routes(&self) -> ManyRoutes {
        Ampere.many_routes()
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        Ampere.many_reads()
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        // TODO: time them on this architecture, and the rounds of 2 and of 4 tokens that these and the reads by
        // themselves take in kernels/qwen4.cuh; the counts are an A40's.
        Ampere.write_reads()
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        // TODO: time Ampere's reads on an Ada card.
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
