//! Compute capability 12: Ampere's forms and token counts over its kernels in machine code for
//! 12.0, or over those of `kernels/blackwell/` with the feature `blackwell`.

#[cfg(not(feature = "blackwell"))]
use super::Ampere as Forms;
#[cfg(feature = "blackwell")]
use super::ampere::OnBlackwell as Forms;
use super::{
    AttendHeld, AttendWide, Attention, AttentionShared, Backend, Common, DeepSeek, Delta,
    DeltaMany, DeltaNet, ExpertsFew, Fp8, Index, IndexWide, ManyReads, ManyRoutes, PickedTokens,
    Product, Qwen4, ReadShape, Reads, RowShare, Rows, ScoreBlock, Stq, Warps, WriteReads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::quant::WeightType;
use crate::tokens::TokenCount;
use std::ops::Range;

pub(crate) struct Blackwell;

impl Backend for Blackwell {
    fn product(&self, kind: WeightType) -> Product {
        // TODO: time Ampere's forms and its token count for decoded matrices on a Blackwell card.
        // TODO: time the float rows' forms on a Blackwell card: their work is Ampere's, timed on an A40.
        // TODO: time f16 in place of the float tiles on a Blackwell card: its count is Ampere's, timed on an A40.
        Forms.product(kind)
    }

    fn common(&self) -> Common {
        Forms.common()
    }

    fn kept_tokens(&self) -> usize {
        // TODO: time a matrix alone and several in a launch on a Blackwell card.
        // TODO: time Ampere's kept tokens on a Blackwell card.
        Forms.kept_tokens()
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        // TODO: time the warps of a block on a Blackwell card.
        Forms.spread_warps(kind, cols)
    }

    fn read_once_from(&self) -> Bytes {
        // TODO: time Ampere's bytes for reading an expert once on a Blackwell card.
        Forms.read_once_from()
    }

    fn streams_apart(&self) -> Range<Bytes> {
        // TODO: time Ampere's sizes on a Blackwell card.
        Forms.streams_apart()
    }

    fn row_share(&self) -> RowShare {
        // TODO: Ampere's, timed on an A40; time it on a Blackwell card.
        Forms.row_share()
    }

    fn joined_in_parts(&self) -> Bytes {
        // TODO: time Ampere's size on a Blackwell card.
        Forms.joined_in_parts()
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        // TODO: time them on a card of this architecture.
        Forms.picked_tokens(kind)
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        // TODO: time them on a card of this architecture.
        Forms.experts_few(kind)
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        // TODO: time them on a card of this architecture.
        Forms.experts_few_halves(kind)
    }

    fn rows(&self) -> Rows {
        // TODO: find the likeliest token in a cluster of blocks, as Aether's `sampler.cu` does.
        Forms.rows()
    }

    fn index(&self) -> Index {
        // TODO: split a key's rows over a cluster of blocks, as Aether's `attn_index.cu` does.
        Forms.index()
    }

    fn score_block(&self) -> ScoreBlock {
        Forms.score_block()
    }

    fn attention(&self) -> Attention {
        // TODO: merge a head's slices of keys in a cluster of blocks, as Aether's `attn.cu` does.
        Forms.attention()
    }

    fn attention_shared(&self) -> AttentionShared {
        Forms.attention_shared()
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        // TODO: time Ampere's kernels for eight heads on a Blackwell card.
        Forms.attend_eight()
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        // TODO: time `attend_groups_held` against `attend_groups` on a Blackwell card.
        Forms.attend_held()
    }

    fn delta(&self) -> Delta {
        // TODO: update a head's state in a cluster of blocks, as Aether's `gdn_window.cu` does.
        Forms.delta()
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        // TODO: time the walk with split value heads on a Blackwell card.
        // TODO: time Ampere's token counts for the chunked delta net on a Blackwell card.
        Forms.delta_many(net)
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        // TODO: time refused drafts taken back in the scan on a Blackwell card.
        Forms.delta_scans_back(net)
    }

    fn deepseek(&self) -> DeepSeek {
        Forms.deepseek()
    }

    fn attend_wide(&self) -> AttendWide {
        // TODO: time Ampere's tiles for heads 512 wide on a Blackwell card.
        Forms.attend_wide()
    }

    fn index_wide(&self) -> IndexWide {
        // TODO: time Ampere's tiles for index keys 128 wide on a Blackwell card.
        Forms.index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        Forms.qwen4()
    }

    fn fp8(&self) -> Option<Fp8> {
        // TODO: multiply in FP8 with a scale for each 32 columns, which the tensor cores of 12.x take.
        None
    }

    fn stq(&self) -> Stq {
        Forms.stq()
    }

    fn stq_many_in_half(&self) -> Option<Entry> {
        Forms.stq_many_in_half()
    }

    fn starts_dependents(&self) -> bool {
        Forms.starts_dependents()
    }

    fn many_routes(&self) -> ManyRoutes {
        // TODO: time Ampere's routes of many tokens on a Blackwell card.
        Forms.many_routes()
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        // TODO: time Ampere's reads of many tokens' streams on a Blackwell card.
        Forms.many_reads()
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        // TODO: time them on this architecture, and the rounds of 2 and of 4 tokens that these and the reads by
        // themselves take in kernels/qwen4.cuh; the counts are an A40's.
        Forms.write_reads()
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        // TODO: time Ampere's reads on a Blackwell card.
        // TODO: read a stream a block in a cluster of blocks, as Aether's `hc8_gr.cu` does.
        Forms.reads()
    }

    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn> {
        Forms.timed_on(setting, kind, case)
    }
}
