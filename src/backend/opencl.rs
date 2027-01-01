//! The OpenCL C kernels, with warps of 32: Intel's subgroups of 32, or NVIDIA's warps through PTX.
//! `OpenCl` takes the portable forms; `Xe2` the same sources built for Xe2, whose tiles of int8
//! products run on its matrix engine.

use super::{
    AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows, Clustered,
    Common, DeepSeek, Delta, DeltaMany, DeltaNet, ExpertsFew, Few, Fp8, Grouped, Heads, Index,
    IndexWide, LatentForm, Many, ManyReads, ManyRoutes, OneTokenRows, PickedTokens, Product, Qwen4,
    ReadShape, Reads, RowShare, Rows, ScoreBlock, Stq, TileSums, Vision, Warps, WriteReads, floats,
    kib, levels, reads, rotated, tile_sums, write_reads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// The backend of the OpenCL sources of the variant `$variant`, its groups `$GROUPS`.
macro_rules! opencl_backend {
    ($(#[$about:meta])* $name:ident, $variant:ident, $groups:ident) => {
        $(#[$about])*
        pub(crate) struct $name;

        impl Backend for $name {
            fn product(&self, kind: WeightType) -> Product {
                use crate::kernels::$variant::matrix;
                // TODO: give the types of small blocks the f32 tiles of `Levels::in_order`, timed on Intel's GPUs.
                // TODO: kernels that spread a few tokens' rows on OpenCL, timed on an Arc card.
                let apart = |product: Product| product;
                // TODO: time tiles of 256 tokens, Turing's `Many::Wider`, on an Arc card.
                match kind {
                    // TODO: multiply several rows of floats a warp, as CUDA's `rows_a_warp` does.
                    // TODO: multiply many tokens with floats in f16, as CUDA's `half_gemm` does, from fewer tokens where allowed.
                    // TODO: issue the float tiles' loads a step ahead, as CUDA's `tiled_products` does.
                    WeightType::F32 => floats!(matrix, F32, Many::Tiles),
                    WeightType::F16 => floats!(matrix, F16, Many::Tiles),
                    WeightType::BF16 => floats!(matrix, BF16, Many::Tiles),
                    WeightType::MXFP8 => floats!(matrix, MXFP8, Many::Tiles, grouped),
                    WeightType::HC8 => floats!(matrix, HC8, Many::Tiles, grouped),
                    WeightType::IQ2_XXS => {
                        apart(levels!(matrix, IQ2_XXS, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ2_XS => {
                        apart(levels!(matrix, IQ2_XS, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ1_M => {
                        apart(levels!(matrix, IQ1_M, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q2_K => {
                        apart(levels!(matrix, Q2_K, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q3_K => {
                        apart(levels!(matrix, Q3_K, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q4_K => {
                        apart(levels!(matrix, Q4_K, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q5_K => {
                        apart(levels!(matrix, Q5_K, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q6_K => {
                        apart(levels!(matrix, Q6_K, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q8_0 => {
                        apart(levels!(matrix, Q8_0, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q8_F32 => {
                        apart(levels!(matrix, Q8_F32, None, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::T4_K => {
                        apart(levels!(matrix, T4_K, None, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::T5_K => {
                        apart(levels!(matrix, T5_K, None, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::MXFP4 => {
                        apart(levels!(matrix, MXFP4, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::NVFP4 => {
                        apart(levels!(matrix, NVFP4, None, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ3_XXS => {
                        apart(levels!(matrix, IQ3_XXS, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ1_S => {
                        apart(levels!(matrix, IQ1_S, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ3_S => {
                        apart(levels!(matrix, IQ3_S, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ2_S => {
                        apart(levels!(matrix, IQ2_S, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ4_NL => {
                        apart(levels!(matrix, IQ4_NL, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::IQ4_XS => {
                        apart(levels!(matrix, IQ4_XS, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q4_0 => {
                        apart(levels!(matrix, Q4_0, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q4_1 => {
                        apart(levels!(matrix, Q4_1, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q5_0 => {
                        apart(levels!(matrix, Q5_0, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q5_1 => {
                        apart(levels!(matrix, Q5_1, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::Q2_0 => {
                        apart(levels!(matrix, Q2_0, Many::Tiles, Grouped::Tiles, Few::Apart))
                    }
                    WeightType::S8_K => apart(rotated!(matrix, S8_K, Few::Apart)),
                    WeightType::S6_K => apart(rotated!(matrix, S6_K, Few::Apart)),
                    WeightType::S3_K => apart(rotated!(matrix, S3_K, Few::Apart)),
                    WeightType::S2_E8P => apart(rotated!(matrix, S2_E8P, Few::Apart)),
                }
            }

            fn common(&self) -> Common {
                Common::$groups
            }

            fn kept_tokens(&self) -> usize {
                1
            }

            fn spread_warps(&self, _kind: WeightType, _cols: usize) -> Warps {
                Warps(24)
            }

            fn read_once_from(&self) -> Bytes {
                // Ampere's, timed on an A40.
                Bytes::mib(17)
            }

            fn streams_apart(&self) -> Range<Bytes> {
                kib(4352)..kib(6656)
            }

            fn row_share(&self) -> RowShare {
                RowShare {
                    alone: 2,
                    tokens: 4,
                }
            }

            // TODO: time the forms of one token's float rows in a pass on an Arc card.
            fn one_token_rows(&self) -> OneTokenRows {
                OneTokenRows {
                    half_blocks: false,
                    ahead: false,
                }
            }

            fn joined_in_parts(&self) -> Bytes {
                Bytes::mib(6)
            }

            fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
                PickedTokens::on_a40(kind)
            }

            // TODO: kernels for a prompt's experts of few tokens, timed on an Arc card.
            fn experts_few(&self, _kind: WeightType) -> Option<ExpertsFew> {
                None
            }

            // TODO: the same in f16, for the types that a card multiplies so.
            fn experts_few_halves(&self, _kind: WeightType) -> Option<ExpertsFew> {
                None
            }

            fn rows(&self) -> Rows {
                Rows::$groups
            }

            fn heads(&self) -> Heads {
                Heads::$groups
            }

            fn index(&self) -> Index {
                Index::$groups
            }

            fn score_block(&self) -> ScoreBlock {
                // TODO: time CUDA's block on an Arc card; by calculation it takes 288 of Xe2's registers.
                ScoreBlock {
                    keys: 64,
                    tokens: 64,
                    shared: 0,
                }
            }

            fn attention(&self) -> Attention {
                // TODO: time `attend_lists` on an Arc card, for a token alone against `attend_groups` too.
                // TODO: time the merge's eight outputs at once on an Arc card.
                // TODO: time the blocks of `prepare_heads` on an Arc card.
                Attention::$groups
            }

            fn attention_shared(&self) -> AttentionShared {
                // Its kernels declare what they take.
                AttentionShared {
                    groups: 0,
                    lists: 0,
                    shared: 0,
                }
            }

            fn attend_eight(&self) -> Option<[Entry; 2]> {
                None
            }

            fn attend_held(&self) -> Option<AttendHeld> {
                // TODO: port CUDA's queries in registers and time them on an Arc card.
                None
            }

            fn delta(&self) -> Delta {
                Delta::$groups
            }

            fn delta_many(&self, _: DeltaNet) -> DeltaMany {
                // TODO: run many tokens in chunks, as CUDA's architectures do.
                DeltaMany::Steps
            }

            fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
                // TODO: time these on an Arc card; they are an A40's.
                match net {
                    DeltaNet::Small | DeltaNet::Once => TokenCount(7),
                    DeltaNet::Thrice => TokenCount(1),
                }
            }

            fn deepseek(&self) -> DeepSeek {
                DeepSeek::$groups
            }

            fn attend_wide(&self) -> AttendWide {
                // TODO: port `attend_tiles` and `attend_tiles_few`.
                AttendWide::Parts
            }

            fn attend_latent(&self) -> AttendLatent {
                use crate::kernels::$variant::latent;
                let form = LatentForm {
                    kernel: latent::ATTEND_LATENT,
                    heads: 8,
                    threads: 256,
                    shared: 0,
                };
                AttendLatent {
                    many: form,
                    few: form,
                    merge: latent::MERGE_LATENT,
                    gate: latent::GATE_HEADS,
                }
            }

            fn index_wide(&self) -> IndexWide {
                // TODO: port `index_tiles`, `index_tiles_few`, `index_tiles_near` and `index_pick_near`.
                IndexWide::Scores
            }

            fn qwen4(&self) -> Qwen4 {
                Qwen4::$groups
            }

            fn vision(&self) -> Vision {
                Vision::$groups
            }

            fn fp8(&self) -> Option<Fp8> {
                None
            }

            fn stq(&self) -> Stq {
                Stq::$groups
            }

            fn tile_sums(&self, code: Code) -> TileSums {
                // TODO: sum STQ and EXL3 in f16, for yas to time where it is allowed, once the kernels multiply in f16.
                tile_sums!($variant code)
            }

            fn clustered(&self) -> Option<Clustered> {
                None
            }

            fn in_bulk(&self, _kind: WeightType) -> Option<BulkRows> {
                None
            }

            fn starts_dependents(&self) -> bool {
                false
            }

            fn forks_all_aside(&self) -> bool {
                false
            }

            fn many_routes(&self) -> ManyRoutes {
                // TODO: route many tokens from f16 logits, as CUDA's `route_near` does.
                ManyRoutes::Full
            }

            fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
                use crate::kernels::$variant::qwen4;
                const {
                    &[
                        // Parts come without gates, which only a launch beside the experts makes ahead.
                        write_reads!(qwen4, Q8_0 Q4_K, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q8_0 Q6_K, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q4_K Q4_K, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q6_K Q4_K, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q6_K Q6_K, 4 2048 256, 8, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320, 10, Some(TokenCount(2)), None),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, 10, Some(TokenCount(2)), None),
                    ]
                }
            }

            // TODO: port the reads of many tokens' streams in f16; they need `decode_half_*`, `half_gemm` and with
            // them `Many::Decoded` here first, as every type multiplies in `Many::Tiles`.
            fn many_reads(&self) -> &'static [ManyReads] {
                &[]
            }

            fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
                use crate::kernels::$variant::qwen4;
                const {
                    &[
                        // TODO: port the reads by columns of `kernels/columns.cuh`, which multiply on Xe2's matrix engine.
                        // TODO: kernels for two tokens alone, as CUDA's: a read of 2 in 11.14 us for 11.44 on an A40 (Qwen4-35B).
                        reads!(qwen4, Q8_0 Q4_K, 4 2048 256, one few routed),
                        reads!(qwen4, Q8_0 Q6_K, 4 2048 256, one few routed),
                        reads!(qwen4, Q8_0 Q8_0, 4 2048 256, one few routed),
                        reads!(qwen4, Q4_K Q4_K, 4 2048 256, one few routed),
                        reads!(qwen4, Q6_K Q4_K, 4 2048 256, one few routed),
                        reads!(qwen4, Q6_K Q6_K, 4 2048 256, one few routed),
                        // TODO: take Q5_K projections, ups finer than their downs, and K-quants of 2560 columns too.
                        reads!(qwen4, Q8_0 Q8_0, 4 2560 320, one few),
                        reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, one few),
                        reads!(qwen4, BF16 BF16, 4 2048 256, one few, None),
                        reads!(qwen4, BF16 BF16, 4 2560 320, one few, None),
                        reads!(qwen4, HC8 HC8, 4 2048 256, one few, None),
                        reads!(qwen4, HC8 HC8, 4 2560 320, one few, None),
                    ]
                }
            }

            fn timed_on(
                &self,
                setting: Setting,
                kind: Option<WeightType>,
                case: Option<Case>,
            ) -> Option<TimedOn> {
                match (setting, case) {
                    (
                        Setting::IndexScoresABlock | Setting::WriteOneTokensPartsAsStreamsAreRead,
                        _,
                    ) => None,
                    (_, Some(Case::Streams { shape, .. }))
                        if matches!(shape.down, WeightType::Q4_K | WeightType::Q6_K) =>
                    {
                        None
                    }
                    (
                        Setting::WriteASummedOutputAsStreamsAreRead,
                        Some(Case::Streams { shape, .. }),
                    ) if shape.dim == 2048 => Some(TimedOn::Rtx2080Ti),
                    _ => (!setting.is_taken_over(kind)).then_some(TimedOn::A40),
                }
            }
        }
    };
}

opencl_backend! {
    /// OpenCL C 1.2 and later with warps of 32.
    OpenCl, opencl, OPENCL
}

opencl_backend! {
    /// Intel's Xe2, as its OpenCL reports its matrix engine on subgroups of 16.
    Xe2, xe2, XE2
}
