//! Compute capability 12: Ampere's forms and token counts over the kernels of `kernels/blackwell/`, or where these are
//! turned off over Ampere's own in machine code for 12.0.

use super::ampere::{DECODED_SHARED, OnBlackwell};
use super::{
    Ampere, AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows,
    ClusterReads, Clustered, Common, DeepSeek, Delta, DeltaMany, DeltaNet, ExpertsFew, Fp8,
    Fp8Experts, Fp8Tiles, Heads, Index, IndexWide, ManyReads, ManyRoutes, OneTokenRows,
    PickedTokens, Product, Qwen4, ReadShape, Reads, RowShare, Rows, Scaled, ScoreBlock, Stq,
    TileSums, Vision, Warps, WriteReads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::kernels::blackwell::{attention, deepseek, delta, fp8, index, matrix, qwen4, rows};
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// The row of [`Clustered::stream_reads`] of 4 streams of `dim` values through a bottleneck of `rank`, by a down
/// projection of `down` and an up projection of `up`, after outputs of `picks` picked experts a token.
const fn stream_reads(
    (down, down_by): (WeightType, Entry),
    (up, mix): (WeightType, Entry),
    (dim, rank): (usize, usize),
    picks: usize,
) -> (ReadShape, WeightType, ClusterReads) {
    let shape = ReadShape {
        down,
        copies: 4,
        dim,
        rank,
        apart: false,
    };
    let kernels = ClusterReads {
        down: down_by,
        mix,
        picks,
        shared: 0,
    };
    (shape, up, kernels)
}

/// The row of [`stream_reads`] whose mix also takes the injections by a matrix of their own.
const fn apart(
    (shape, up, kernels): (ReadShape, WeightType, ClusterReads),
) -> (ReadShape, WeightType, ClusterReads) {
    (
        ReadShape {
            apart: true,
            ..shape
        },
        up,
        kernels,
    )
}

/// The row of [`stream_reads`] whose projections multiply in floats, with the shared memory of the kernels'
/// `FLOATS_IN_CLUSTER`.
const fn in_floats(
    (shape, up, kernels): (ReadShape, WeightType, ClusterReads),
) -> (ReadShape, WeightType, ClusterReads) {
    let kernels = ClusterReads {
        shared: 65_664,
        ..kernels
    };
    (shape, up, kernels)
}

const STREAM_READS: &[(ReadShape, WeightType, ClusterReads)] = {
    use WeightType::{BF16, HC8, Q4_K, Q5_K, Q6_K, Q8_0};
    const Q8_DOWN: (WeightType, Entry) = (Q8_0, qwen4::HYPER_DOWN_IN_CLUSTER_Q8_0_4_2048);
    const Q6_DOWN: (WeightType, Entry) = (Q6_K, qwen4::HYPER_DOWN_IN_CLUSTER_Q6_K_4_2048);
    const Q5_DOWN: (WeightType, Entry) = (Q5_K, qwen4::HYPER_DOWN_IN_CLUSTER_Q5_K_4_2048);
    const Q4_DOWN: (WeightType, Entry) = (Q4_K, qwen4::HYPER_DOWN_IN_CLUSTER_Q4_K_4_2048);
    const FLASH_NEXT_DOWN: (WeightType, Entry) = (Q8_0, qwen4::HYPER_DOWN_IN_CLUSTER_Q8_0_4_2560);
    const Q8_UP: (WeightType, Entry) = (Q8_0, qwen4::HYPER_MIX_FEW_Q8_0_4_2048_256);
    const Q6_UP: (WeightType, Entry) = (Q6_K, qwen4::HYPER_MIX_FEW_Q6_K_4_2048_256);
    const Q5_UP: (WeightType, Entry) = (Q5_K, qwen4::HYPER_MIX_FEW_Q5_K_4_2048_256);
    const Q4_UP: (WeightType, Entry) = (Q4_K, qwen4::HYPER_MIX_FEW_Q4_K_4_2048_256);
    &[
        stream_reads(Q8_DOWN, Q8_UP, (2048, 256), 8),
        stream_reads(Q8_DOWN, Q6_UP, (2048, 256), 8),
        stream_reads(Q8_DOWN, Q5_UP, (2048, 256), 8),
        stream_reads(Q8_DOWN, Q4_UP, (2048, 256), 8),
        stream_reads(Q6_DOWN, Q6_UP, (2048, 256), 8),
        stream_reads(Q6_DOWN, Q5_UP, (2048, 256), 8),
        stream_reads(Q6_DOWN, Q4_UP, (2048, 256), 8),
        stream_reads(Q5_DOWN, Q8_UP, (2048, 256), 8),
        stream_reads(Q5_DOWN, Q6_UP, (2048, 256), 8),
        stream_reads(Q5_DOWN, Q5_UP, (2048, 256), 8),
        stream_reads(Q5_DOWN, Q4_UP, (2048, 256), 8),
        stream_reads(Q4_DOWN, Q5_UP, (2048, 256), 8),
        stream_reads(Q4_DOWN, Q4_UP, (2048, 256), 8),
        stream_reads(
            FLASH_NEXT_DOWN,
            (Q8_0, qwen4::HYPER_MIX_FEW_Q8_0_4_2560_320),
            (2560, 320),
            10,
        ),
        apart(stream_reads(
            FLASH_NEXT_DOWN,
            (Q8_0, qwen4::HYPER_MIX_FEW_Q8_0_4_2560_320_APART),
            (2560, 320),
            10,
        )),
        in_floats(stream_reads(
            (BF16, qwen4::HYPER_DOWN_IN_CLUSTER_BF16_4_2048),
            (BF16, qwen4::HYPER_MIX_FEW_BF16_4_2048_256),
            (2048, 256),
            8,
        )),
        in_floats(stream_reads(
            (BF16, qwen4::HYPER_DOWN_IN_CLUSTER_BF16_4_2560),
            (BF16, qwen4::HYPER_MIX_FEW_BF16_4_2560_320),
            (2560, 320),
            10,
        )),
        in_floats(stream_reads(
            (HC8, qwen4::HYPER_DOWN_IN_CLUSTER_HC8_4_2048),
            (HC8, qwen4::HYPER_MIX_FEW_HC8_4_2048_256),
            (2048, 256),
            8,
        )),
        in_floats(stream_reads(
            (HC8, qwen4::HYPER_DOWN_IN_CLUSTER_HC8_4_2560),
            (HC8, qwen4::HYPER_MIX_FEW_HC8_4_2560_320),
            (2560, 320),
            10,
        )),
    ]
};

/// The [`BulkRows`] of `$of`, a type among `$kind`, where it is one of these.
macro_rules! bulk_rows {
    ($of:expr, $($kind:ident)+) => {
        pastey::paste! {
            match $of {
                $(WeightType::$kind => Some(BulkRows {
                    one_row: matrix::[<INT8_BULK_ONE_ROW_ $kind>],
                    picked: matrix::[<INT8_BULK_PICKED_ $kind>],
                }),)+
                WeightType::F32
                | WeightType::F16
                | WeightType::BF16
                | WeightType::MXFP8
                | WeightType::HC8 => None,
            }
        }
    };
}

/// The backend of a Blackwell card.
pub(crate) struct Blackwell {
    /// Whether it runs the kernels of its own module.
    pub(crate) own: bool,
}

impl Blackwell {
    /// The forms over the kernels it runs.
    fn forms(&self) -> &'static dyn Backend {
        if self.own { &OnBlackwell } else { &Ampere }
    }
}

impl Backend for Blackwell {
    fn product(&self, kind: WeightType) -> Product {
        // TODO: time Ampere's token count for decoded matrices on a Blackwell card: another count changes bits.
        self.forms().product(kind)
    }

    fn common(&self) -> Common {
        self.forms().common()
    }

    fn kept_tokens(&self) -> usize {
        self.forms().kept_tokens()
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        self.forms().spread_warps(kind, cols)
    }

    fn read_once_from(&self) -> Bytes {
        self.forms().read_once_from()
    }

    fn streams_apart(&self) -> Range<Bytes> {
        self.forms().streams_apart()
    }

    fn row_share(&self) -> RowShare {
        self.forms().row_share()
    }

    fn one_token_rows(&self) -> OneTokenRows {
        self.forms().one_token_rows()
    }

    fn joined_in_parts(&self) -> Bytes {
        self.forms().joined_in_parts()
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        self.forms().picked_tokens(kind)
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        self.forms().experts_few(kind)
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        self.forms().experts_few_halves(kind)
    }

    fn rows(&self) -> Rows {
        self.forms().rows()
    }

    fn heads(&self) -> Heads {
        self.forms().heads()
    }

    fn index(&self) -> Index {
        self.forms().index()
    }

    fn score_block(&self) -> ScoreBlock {
        self.forms().score_block()
    }

    fn attention(&self) -> Attention {
        self.forms().attention()
    }

    fn attention_shared(&self) -> AttentionShared {
        self.forms().attention_shared()
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        // TODO: time Ampere's kernels for eight heads on a Blackwell card.
        self.forms().attend_eight()
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        // TODO: time `attend_groups_held` against `attend_groups` on a Blackwell card.
        self.forms().attend_held()
    }

    fn delta(&self) -> Delta {
        self.forms().delta()
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        // TODO: time the walk with split value heads on a Blackwell card.
        // TODO: time Ampere's token counts for the chunked delta net on a Blackwell card.
        self.forms().delta_many(net)
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        // TODO: time refused drafts taken back in the scan on a Blackwell card.
        self.forms().delta_scans_back(net)
    }

    fn deepseek(&self) -> DeepSeek {
        self.forms().deepseek()
    }

    fn attend_wide(&self) -> AttendWide {
        // TODO: time Ampere's tiles for heads 512 wide on a Blackwell card.
        self.forms().attend_wide()
    }

    fn attend_latent(&self) -> AttendLatent {
        self.forms().attend_latent()
    }

    fn index_wide(&self) -> IndexWide {
        // TODO: time Ampere's tiles for index keys 128 wide on a Blackwell card.
        self.forms().index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        self.forms().qwen4()
    }

    fn vision(&self) -> Vision {
        // TODO: time Ampere's tiles of patches on a Blackwell card.
        self.forms().vision()
    }

    fn fp8(&self) -> Option<Fp8> {
        self.own.then_some(Fp8 {
            scaled: Scaled::ByColumns,
            from_half: fp8::HALF_TO_FP8,
            from_mxfp8: fp8::MXFP8_TO_FP8,
            multiply: fp8::FP8_GEMM,
            shared: DECODED_SHARED,
            experts: Some(Fp8Experts {
                mxfp8: Fp8Tiles {
                    kernel: fp8::FP8_GROUPED_MXFP8,
                    tokens: 128,
                    shared: 2 * 128 * (128 + 144),
                    narrow: Some((fp8::FP8_GROUPED_MXFP8_NARROW, 2 * 128 * (32 + 144))),
                },
                mxfp4: Fp8Tiles {
                    kernel: fp8::FP8_GROUPED_MXFP4,
                    tokens: 96,
                    shared: 2 * 128 * (96 + 80),
                    narrow: Some((fp8::FP8_GROUPED_MXFP4_NARROW, 2 * 128 * (32 + 80))),
                },
            }),
        })
    }

    fn stq(&self) -> Stq {
        self.forms().stq()
    }

    fn tile_sums(&self, code: Code) -> TileSums {
        let [in_fp8, to_mxfp8] = match code {
            Code::Stq(_) => [fp8::STQ_MANY_IN_FP8, fp8::STQ_TO_MXFP8],
            Code::Exl3(_) => [fp8::EXL3_MANY_IN_FP8, fp8::EXL3_TO_MXFP8],
        };
        TileSums {
            many_in_fp8: self.own.then_some(in_fp8),
            to_mxfp8: self.own.then_some(to_mxfp8),
            ..self.forms().tile_sums(code)
        }
    }

    fn clustered(&self) -> Option<Clustered> {
        self.own.then_some(Clustered {
            likeliest: rows::LIKELIEST_IN_CLUSTER,
            likeliest_candidate: rows::LIKELIEST_CANDIDATE_IN_CLUSTER,
            write_and_read_streams: rows::WRITE_AND_READ_IN_CLUSTER,
            index_pick: [
                index::INDEX_PICK_IN_CLUSTER_8,
                index::INDEX_PICK_IN_CLUSTER_16,
            ],
            index_pick_near: index::INDEX_PICK_NEAR_IN_CLUSTER,
            candidate_pick: [
                deepseek::CANDIDATE_PICK_IN_CLUSTER_8,
                deepseek::CANDIDATE_PICK_IN_CLUSTER_16,
            ],
            candidate_blocks: [
                deepseek::CANDIDATE_BLOCKS_IN_CLUSTER_8,
                deepseek::CANDIDATE_BLOCKS_IN_CLUSTER_16,
            ],
            attend_lists: [
                attention::ATTEND_LISTS_IN_CLUSTER,
                attention::ATTEND_LISTS_IN_CLUSTER_BYTES,
            ],
            index_keys: deepseek::INDEX_KEYS_IN_CLUSTER,
            delta_scan_128: delta::DELTA_SCAN_IN_CLUSTER_128,
            delta_scan_128_64_3: delta::DELTA_SCAN_IN_CLUSTER_128_64_3,
            stream_reads: STREAM_READS,
        })
    }

    fn in_bulk(&self, kind: WeightType) -> Option<BulkRows> {
        let rows = bulk_rows!(
            kind,
            IQ2_XXS IQ2_XS IQ1_M Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0 MXFP4 IQ3_XXS IQ1_S IQ3_S IQ2_S IQ4_NL IQ4_XS
            Q4_0 Q4_1 Q5_0 Q5_1 Q2_0 S8_K S6_K S3_K S2_E8P Q8_F32 T4_K T5_K NVFP4
        );
        rows.filter(|_| self.own)
    }

    fn starts_dependents(&self) -> bool {
        self.forms().starts_dependents()
    }

    fn forks_all_aside(&self) -> bool {
        self.forms().forks_all_aside()
    }

    fn many_routes(&self) -> ManyRoutes {
        self.forms().many_routes()
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        self.forms().many_reads()
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        self.forms().write_reads()
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        self.forms().reads()
    }

    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn> {
        self.forms().timed_on(setting, kind, case)
    }
}
