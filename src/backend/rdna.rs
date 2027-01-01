//! RDNA 3 and RDNA 4: int8 and f16 tiles of 16 × 16 × 16 by `WMMA`, and blocks of up to 64 KB of shared memory. No card
//! has timed them: the token counts are those of NVIDIA's cards, which yas replaces by its own timings of the card as it
//! works.

use super::{
    AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows, Clustered,
    Common, DeepSeek, Delta, DeltaChunks, DeltaMany, DeltaNet, DeltaWalk, ExpertsFew, Few,
    FewBlocks, Fp8, Fp8Experts, Fp8Tiles, Grouped, Heads, IQ3_S_TABLES, Index, IndexWide,
    LatentForm, Many, ManyReads, ManyRoutes, NearFrom, NormsHalf, OneTokenRows, OtherColumns,
    PickedTokens, Product, Qwen4, ReadShape, Reads, RoutedFew, RowShare, Rows, Scaled, ScoreBlock,
    Stq, TileForm, TileSums, Vision, Warps, WriteReads, by_16_bytes, by_ldmatrix, few_bit,
    float_reads_shared, floats, head_rows, in_order, kib, levels, reads, rotated, row_and_tiles,
    spread_by_8_bytes, spread_row, squared, tile_sums, wider, write_reads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::kernels::rdna3::{attention, deepseek, delta, index, latent, matrix, qwen4, rows};
use crate::kernels::rdna4;
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// Tokens of an expert from which one launch multiplies and activates sooner than two.
const SQUARED_FROM: TokenCount = TokenCount(33);

/// Tokens from which decoding a matrix to f16 once outruns the tiles.
const DECODED_FROM: usize = 512;

/// Bytes of shared memory a block of `half_gemm` takes: a ring of two steps' tiles of 128 tokens
/// and 128 rows, 32 f16 columns a step.
const DECODED_SHARED: u32 = 2 * 2 * 128 * 32 * 2;

/// Products of a row with a token from which each of `ROW_FORMS` outruns the one before.
const WARP_ROWS_FROM: [usize; 3] = [2_304, 6_144, 16_384];
/// Tokens from which a launch of that work takes each of `ROW_FORMS`.
const WARP_ROWS_TOKENS: [usize; 3] = [3, 8, 8];

/// Tokens from which f16 outruns a float launch's tiles, the tokens' conversion counted.
const DECODED_TILED_FROM: usize = 96;

/// [`Many::Decoded`] of `$kind`, from `$tiled` tokens on for launches of floats that would take tiles too.
macro_rules! decoded {
    ($kind:ident) => {
        decoded!($kind, None)
    };
    ($kind:ident, $tiled:expr) => {
        pastey::paste! {
            Many::Decoded {
                decode: matrix::[<DECODE_HALF_ $kind>],
                multiply: matrix::HALF_GEMM,
                from: DECODED_FROM,
                tiled_from: $tiled,
                shared: DECODED_SHARED,
            }
        }
    };
}

/// Bytes of shared memory a block of the [`Grouped::Whole`] kernels takes, the kernels'
/// `WHOLE_SHARED`.
const WHOLE_SHARED: u32 = 32 << 10;

/// [`Grouped::Whole`] of `$kind`.
macro_rules! whole {
    ($kind:ident) => {
        pastey::paste! {
            Grouped::Whole {
                kernel: matrix::[<INT8_WHOLE_ $kind>],
                shared: WHOLE_SHARED,
            }
        }
    };
}

/// Bytes of shared memory that a block's tables of f16 levels and signs take, by type.
const IQ3_XXS_HALVES: usize = 256 * 8 + 128 * 16;
const IQ1_S_HALVES: usize = 2048 * 8;
const IQ2_S_HALVES: usize = 1024 * 16;

/// [`Grouped::Halves`] of `$kind`, the tables that spread it of `$tables` bytes.
macro_rules! halves {
    ($kind:ident, $tables:expr) => {
        pastey::paste! {
            Grouped::Halves {
                narrow: matrix::[<HALF_GROUPED_ $kind>],
                wide: matrix::[<HALF_GROUPED_ $kind _128>],
                few: matrix::[<HALF_SPREAD_ $kind>],
                tables: $tables,
            }
        }
    };
}

/// Bytes of shared memory a block of the [`AttendWide::Tiles`] kernels takes, the kernels'
/// `TileAttention::BYTES`.
const ATTEND_SHARED: u32 = 35_456;

/// Bytes of shared memory a block of latent attention takes: a tile of 32 keys and its softmax.
const LATENT_SHARED: u32 = 39_552;

/// The product of `$kind`, whose rows spread one to a warp for a few tokens; with `$floats` in place of the
/// type's kernel of tokens in floats.
macro_rules! by_row {
    ($kind:ident $(, $floats:expr)?) => {
        pastey::paste! {
            levels!(
                matrix,
                $kind,
                $($floats,)?
                decoded!($kind),
                Grouped::Tiles,
                Few::Row(spread_row!(matrix, $kind))
            )
        }
    };
}

/// The read of a few tokens that routes them through `Q8_0` projections.
const ROUTED_FEW: Option<RoutedFew> = Some(RoutedFew {
    kernel: qwen4::HYPER_READ_ROUTED_Q8_0_Q8_0_4_2048_256_256_8_BF16_FEW,
    from: TokenCount(3),
    to: TokenCount(4),
});

/// The backend of an RDNA 3 card.
pub(crate) struct Rdna3;

impl Backend for Rdna3 {
    fn product(&self, kind: WeightType) -> Product {
        let product = match kind {
            WeightType::F32 => floats!(matrix, F32, decoded!(F32)),
            WeightType::F16 => {
                floats!(matrix, F16, decoded!(F16, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS)
            }
            WeightType::BF16 => {
                floats!(matrix, BF16, decoded!(BF16, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS)
            }
            WeightType::MXFP8 => {
                floats!(matrix, MXFP8, decoded!(MXFP8, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS, grouped)
            }
            WeightType::HC8 => {
                floats!(matrix, HC8, decoded!(HC8, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS, grouped)
            }
            WeightType::IQ2_XXS => few_bit!(matrix, IQ2_XXS, whole!(IQ2_XXS), WHOLE),
            WeightType::IQ2_XS => few_bit!(matrix, IQ2_XS, whole!(IQ2_XS), WHOLE),
            WeightType::IQ1_M => few_bit!(matrix, IQ1_M, whole!(IQ1_M), WHOLE),
            WeightType::Q2_K => by_row!(Q2_K),
            WeightType::Q3_K => by_row!(Q3_K),
            WeightType::Q4_K => by_row!(Q4_K),
            WeightType::Q5_K => by_row!(Q5_K),
            WeightType::Q6_K => by_row!(Q6_K),
            WeightType::Q8_0 => by_row!(Q8_0).in_order(in_order!(matrix, Q8_0)),
            WeightType::Q8_F32 => by_row!(Q8_F32, None),
            WeightType::T4_K => by_row!(T4_K, None),
            WeightType::T5_K => by_row!(T5_K, None),
            WeightType::MXFP4 => levels!(
                matrix,
                MXFP4,
                Many::Tiles,
                Grouped::Tiles,
                row_and_tiles!(matrix, MXFP4)
            )
            .in_order(in_order!(matrix, MXFP4)),
            WeightType::NVFP4 => levels!(
                matrix,
                NVFP4,
                None,
                decoded!(NVFP4),
                Grouped::Tiles,
                row_and_tiles!(matrix, NVFP4)
            ),
            // TODO: offer int8 whole blocks of IQ3_XXS, IQ1_S and IQ2_S where products may differ, as on Ampere.
            WeightType::IQ3_XXS => {
                few_bit!(matrix, IQ3_XXS, halves!(IQ3_XXS, IQ3_XXS_HALVES), TILES)
            }
            WeightType::IQ1_S => few_bit!(matrix, IQ1_S, halves!(IQ1_S, IQ1_S_HALVES), TILES),
            WeightType::IQ3_S => few_bit!(matrix, IQ3_S, Grouped::Tiles, TILES),
            WeightType::IQ2_S => few_bit!(matrix, IQ2_S, halves!(IQ2_S, IQ2_S_HALVES), TILES),
            WeightType::IQ4_NL => levels!(
                matrix,
                IQ4_NL,
                Many::Tiles,
                Grouped::Tiles,
                row_and_tiles!(matrix, IQ4_NL)
            )
            .in_order(in_order!(matrix, IQ4_NL)),
            WeightType::IQ4_XS => by_row!(IQ4_XS),
            WeightType::Q4_0 => by_row!(Q4_0).in_order(in_order!(matrix, Q4_0)),
            WeightType::Q4_1 => by_row!(Q4_1).in_order(in_order!(matrix, Q4_1)),
            WeightType::Q5_0 => by_row!(Q5_0).in_order(in_order!(matrix, Q5_0)),
            WeightType::Q5_1 => by_row!(Q5_1).in_order(in_order!(matrix, Q5_1)),
            WeightType::Q2_0 => by_row!(Q2_0).in_order(in_order!(matrix, Q2_0)),
            WeightType::S8_K => rotated!(matrix, S8_K, row_and_tiles!(matrix, S8_K)),
            WeightType::S6_K => rotated!(matrix, S6_K, row_and_tiles!(matrix, S6_K)),
            WeightType::S3_K => rotated!(matrix, S3_K, row_and_tiles!(matrix, S3_K)),
            WeightType::S2_E8P => rotated!(matrix, S2_E8P, row_and_tiles!(matrix, S2_E8P)),
        };
        product
            .by_ldmatrix(by_ldmatrix!(matrix, kind), [TileForm::Words; 2])
            .squared(squared!(matrix, kind), SQUARED_FROM)
            .wider(wider!(matrix, kind), None)
            .picked_by_16_bytes(by_16_bytes!(matrix, kind), false)
            .spread_by_8_bytes(spread_by_8_bytes!(matrix, kind))
    }

    fn common(&self) -> Common {
        Common::RDNA3
    }

    fn kept_tokens(&self) -> usize {
        1
    }

    fn spread_warps(&self, _kind: WeightType, _cols: usize) -> Warps {
        Warps(24)
    }

    fn read_once_from(&self) -> Bytes {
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

    // TODO: time the forms of one token's float rows in a pass on a Radeon card.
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

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        /// The blocks of [`ExpertsFew`] whose warps decode 128 columns of 16 rows at a time.
        const FEW_128: FewBlocks = FewBlocks {
            kernel: matrix::INT8_EXPERTS_FEW_128,
            most: TokenCount(32),
            warps: Warps(8),
            columns: 128,
            tables: Bytes(0),
            shared: Bytes(usize::MAX),
            other: Some(OtherColumns {
                kernel: matrix::INT8_EXPERTS_FEW_256,
                most: TokenCount(16),
                columns: 256,
            }),
        };
        /// [`FEW_128`] with 256 columns at a time, for types that decode fast.
        const FEW_256: FewBlocks = FewBlocks {
            kernel: matrix::INT8_EXPERTS_FEW_256,
            most: TokenCount(16),
            columns: 256,
            other: Some(OtherColumns {
                kernel: matrix::INT8_EXPERTS_FEW_128,
                most: TokenCount(32),
                columns: 128,
            }),
            ..FEW_128
        };

        let blocks = |narrow, wide| ExpertsFew {
            narrow,
            wide,
            wide_from: 1024,
            outruns_spread: true,
        };
        match kind {
            WeightType::Q2_K
            | WeightType::Q3_K
            | WeightType::Q5_K
            | WeightType::Q6_K
            // TODO: time its blocks once a model has experts of it: these are Q6_K's, which has as many scales.
            | WeightType::NVFP4
            | WeightType::S8_K => Some(blocks(FEW_128, FEW_128)),
            WeightType::Q8_0 | WeightType::Q8_F32 => {
                let four = FewBlocks {
                    warps: Warps(4),
                    ..FEW_128
                };
                Some(blocks(four, four))
            }
            WeightType::IQ3_S => {
                let with_tables = FewBlocks {
                    tables: Bytes(IQ3_S_TABLES),
                    ..FEW_128
                };
                Some(blocks(with_tables, with_tables))
            }
            WeightType::Q4_K
            | WeightType::MXFP4
            | WeightType::IQ4_NL
            | WeightType::IQ4_XS
            | WeightType::Q4_0
            | WeightType::Q4_1
            | WeightType::Q5_0
            | WeightType::Q5_1
            | WeightType::Q2_0
            | WeightType::S6_K
            | WeightType::S3_K
            | WeightType::S2_E8P => Some(blocks(FEW_128, FEW_256)),
            WeightType::F32
            | WeightType::F16
            | WeightType::BF16
            | WeightType::MXFP8
            | WeightType::HC8
            // TODO: decode these two types here too, once a file holds experts of them.
            | WeightType::T4_K
            | WeightType::T5_K
            | WeightType::IQ2_XXS
            | WeightType::IQ2_XS
            | WeightType::IQ1_M
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ2_S => None,
        }
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        let (kernel, tables) = match kind {
            WeightType::IQ3_XXS => (matrix::HALF_EXPERTS_FEW_IQ3_XXS, IQ3_XXS_HALVES),
            WeightType::IQ1_S => (matrix::HALF_EXPERTS_FEW_IQ1_S, IQ1_S_HALVES),
            WeightType::IQ2_S => (matrix::HALF_EXPERTS_FEW_IQ2_S, IQ2_S_HALVES),
            _ => return None,
        };
        let blocks = FewBlocks {
            kernel,
            most: TokenCount(16),
            warps: Warps(16),
            columns: 0,
            tables: Bytes(tables),
            shared: Bytes(usize::MAX),
            other: None,
        };
        Some(ExpertsFew {
            narrow: FewBlocks {
                warps: Warps(8),
                ..blocks
            },
            wide: blocks,
            wide_from: 1024,
            outruns_spread: true,
        })
    }

    fn rows(&self) -> Rows {
        Rows::RDNA3
    }

    fn heads(&self) -> Heads {
        Heads::RDNA3
    }

    fn index(&self) -> Index {
        Index::RDNA3
    }

    fn score_block(&self) -> ScoreBlock {
        ScoreBlock::CUDA
    }

    fn attention(&self) -> Attention {
        Attention::RDNA3
    }

    fn attention_shared(&self) -> AttentionShared {
        AttentionShared {
            // The queries, a tile of keys and one of values.
            groups: head_rows(64 + 2 * 32),
            // A tile of keys and one of values.
            lists: head_rows(2 * 32),
            // The queries, a tile of keys and one of values.
            shared: head_rows(64 + 2 * 16),
        }
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        Some([attention::ATTEND_GROUPS_8, attention::ATTEND_GROUPS_BYTES_8])
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        Some(AttendHeld {
            kernels: [
                attention::ATTEND_GROUPS_HELD,
                attention::ATTEND_GROUPS_HELD_BYTES,
            ],
            // A tile of keys and one of values.
            shared: head_rows(2 * 32),
            past: [[4, 1], [5, 2]],
        })
    }

    fn delta(&self) -> Delta {
        Delta::RDNA3
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        match net {
            DeltaNet::Small => DeltaMany::Steps,
            DeltaNet::Once => DeltaMany::Chunks(DeltaChunks {
                prep: delta::DELTA_PREP_128,
                whole: DeltaWalk {
                    kernel: delta::DELTA_CHUNKS_128,
                    columns: 128,
                    threads: 256,
                    shared: 51_728,
                },
                split: DeltaWalk {
                    kernel: delta::DELTA_WALK_128,
                    columns: 64,
                    threads: 256,
                    shared: 44_688,
                },
                from: 24,
            }),
            DeltaNet::Thrice => DeltaMany::Chunks(DeltaChunks {
                prep: delta::DELTA_PREP_128_64_3,
                whole: DeltaWalk {
                    kernel: delta::DELTA_CHUNKS_128_64_3,
                    columns: 64,
                    threads: 128,
                    shared: 56_336,
                },
                split: DeltaWalk {
                    kernel: delta::DELTA_WALK_128_64_3,
                    columns: 32,
                    threads: 256,
                    shared: 54_096,
                },
                from: 24,
            }),
        }
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        match net {
            DeltaNet::Small | DeltaNet::Once => TokenCount(7),
            DeltaNet::Thrice => TokenCount(1),
        }
    }

    fn deepseek(&self) -> DeepSeek {
        DeepSeek::RDNA3
    }

    fn attend_wide(&self) -> AttendWide {
        AttendWide::Tiles {
            all: deepseek::ATTEND_TILES,
            few: deepseek::ATTEND_TILES_FEW,
            shared: ATTEND_SHARED,
            scores: deepseek::ATTEND_SCORES,
            sums: deepseek::ATTEND_SUMS,
        }
    }

    fn attend_latent(&self) -> AttendLatent {
        AttendLatent {
            many: LatentForm {
                kernel: latent::ATTEND_LATENT,
                heads: 32,
                threads: 256,
                shared: LATENT_SHARED,
            },
            few: LatentForm {
                kernel: latent::ATTEND_LATENT_FEW,
                heads: 16,
                threads: 128,
                shared: LATENT_SHARED,
            },
            merge: latent::MERGE_LATENT,
            gate: latent::GATE_HEADS,
        }
    }

    fn index_wide(&self) -> IndexWide {
        IndexWide::Tiles {
            all: index::INDEX_TILES,
            few: index::INDEX_TILES_FEW,
            near: [index::INDEX_TILES_NEAR, index::INDEX_PICK_NEAR],
            near_from: NearFrom {
                tokens: 3,
                scores_of_few: 64 << 10,
                keys_of_many: 1100,
            },
        }
    }

    fn qwen4(&self) -> Qwen4 {
        Qwen4::RDNA3
    }

    fn vision(&self) -> Vision {
        Vision::RDNA3
    }

    fn fp8(&self) -> Option<Fp8> {
        None
    }

    fn stq(&self) -> Stq {
        Stq::RDNA3
    }

    fn tile_sums(&self, code: Code) -> TileSums {
        tile_sums!(rdna3 code)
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
        // HIP runs the streams on 4 hardware queues, which the copies and a stretch beside the work leave few of.
        false
    }

    fn many_routes(&self) -> ManyRoutes {
        ManyRoutes::Near {
            norms: rows::ROW_NORMS,
            bf16: rows::ROUTE_NEAR_BF16,
        }
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        const {
            &[
                write_reads!(qwen4, Q8_0 Q4_K, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 3),
                write_reads!(qwen4, Q8_0 Q6_K, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 3),
                write_reads!(qwen4, Q8_0 Q8_0, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 2),
                write_reads!(qwen4, Q4_K Q4_K, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 3),
                write_reads!(qwen4, Q6_K Q4_K, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 4),
                write_reads!(qwen4, Q6_K Q6_K, 4 2048 256, 8, Some(TokenCount(2)), Some(TokenCount(2)), two; columns from 4),
                write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320, 10, Some(TokenCount(2)), Some(TokenCount(1)), two; columns from 1),
                write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, 10, Some(TokenCount(2)), Some(TokenCount(1)), two; columns from 2),
            ]
        }
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        &[ManyReads {
            copies: 4,
            norm: NormsHalf {
                weights_first: qwen4::HYPER_NORM_HALF_AHEAD,
                weights_after: qwen4::HYPER_NORM_HALF,
            },
            write_norm: NormsHalf {
                weights_first: qwen4::HYPER_WRITE_NORM_HALF_AHEAD,
                weights_after: qwen4::HYPER_WRITE_NORM_HALF,
            },
            low: qwen4::HYPER_LOW_HALF,
            up_mix_half: qwen4::HYPER_UP_MIX_HALF_4,
            up_mix: qwen4::HYPER_UP_MIX_4,
            up_mix_rounded: qwen4::HYPER_UP_MIX_ROUNDED_4,
            rounds_with_rows: true,
            shared: DECODED_SHARED,
        }]
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        const {
            &[
                reads!(qwen4, Q8_0 Q4_K, 4 2048 256, one two few routed; columns from 4),
                reads!(qwen4, Q8_0 Q6_K, 4 2048 256, one two few routed; columns from 4),
                reads!(qwen4, Q8_0 Q8_0, 4 2048 256, one two few routed; columns from 4; few routed by ROUTED_FEW),
                reads!(qwen4, Q4_K Q4_K, 4 2048 256, one two few routed; columns from 3),
                reads!(qwen4, Q6_K Q4_K, 4 2048 256, one two few routed; columns from 4),
                reads!(qwen4, Q6_K Q6_K, 4 2048 256, one two few routed; columns from 5),
                // TODO: take Q5_K projections, ups finer than their downs, and K-quants of 2560 columns too.
                reads!(qwen4, Q8_0 Q8_0, 4 2560 320, one two few; columns from 1),
                reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, one two few; columns from 2),
                // TODO: route in the read through BF16 and HC8, as through int8 projections.
                reads!(qwen4, BF16 BF16, 4 2048 256, few, Some(float_reads_shared)),
                reads!(qwen4, BF16 BF16, 4 2560 320, few, Some(float_reads_shared)),
                reads!(qwen4, HC8 HC8, 4 2048 256, few, Some(float_reads_shared)),
                reads!(qwen4, HC8 HC8, 4 2560 320, few, Some(float_reads_shared)),
            ]
        }
    }

    fn timed_on(
        &self,
        _setting: Setting,
        _kind: Option<WeightType>,
        _case: Option<Case>,
    ) -> Option<TimedOn> {
        None
    }
}

/// Bytes of shared memory a block of [`Fp8Experts`] takes, in tiles of `tokens` tokens and 128 rows: of each the 128
/// codes of a step, 16 bytes that set it apart from the next, and the codes' 4 scales.
const fn fp8_experts_shared(tokens: u32) -> u32 {
    (tokens + 128) * (128 + 16 + 4 * 4)
}

/// The backend of an RDNA 4 card: the kernels of its own modules, and RDNA 3's in code for it for all else or where these
/// are turned off.
pub(crate) struct Rdna4 {
    /// Whether it runs the kernels of its own module, where it has them.
    pub(crate) own: bool,
}

impl Backend for Rdna4 {
    fn product(&self, kind: WeightType) -> Product {
        Rdna3.product(kind)
    }

    fn common(&self) -> Common {
        Rdna3.common()
    }

    fn kept_tokens(&self) -> usize {
        Rdna3.kept_tokens()
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        Rdna3.spread_warps(kind, cols)
    }

    fn read_once_from(&self) -> Bytes {
        Rdna3.read_once_from()
    }

    fn streams_apart(&self) -> Range<Bytes> {
        Rdna3.streams_apart()
    }

    fn row_share(&self) -> RowShare {
        Rdna3.row_share()
    }

    fn one_token_rows(&self) -> OneTokenRows {
        Rdna3.one_token_rows()
    }

    fn joined_in_parts(&self) -> Bytes {
        Rdna3.joined_in_parts()
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        Rdna3.picked_tokens(kind)
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        Rdna3.experts_few(kind)
    }

    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew> {
        Rdna3.experts_few_halves(kind)
    }

    fn rows(&self) -> Rows {
        Rdna3.rows()
    }

    fn heads(&self) -> Heads {
        Rdna3.heads()
    }

    fn index(&self) -> Index {
        Rdna3.index()
    }

    fn score_block(&self) -> ScoreBlock {
        Rdna3.score_block()
    }

    fn attention(&self) -> Attention {
        Rdna3.attention()
    }

    fn attention_shared(&self) -> AttentionShared {
        Rdna3.attention_shared()
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        Rdna3.attend_eight()
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        Rdna3.attend_held()
    }

    fn delta(&self) -> Delta {
        Rdna3.delta()
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        Rdna3.delta_many(net)
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        Rdna3.delta_scans_back(net)
    }

    fn deepseek(&self) -> DeepSeek {
        if self.own {
            DeepSeek::RDNA4
        } else {
            Rdna3.deepseek()
        }
    }

    fn attend_wide(&self) -> AttendWide {
        use rdna4::deepseek;
        if self.own {
            AttendWide::Tiles {
                all: deepseek::ATTEND_TILES,
                few: deepseek::ATTEND_TILES_FEW,
                shared: ATTEND_SHARED,
                scores: deepseek::ATTEND_SCORES,
                sums: deepseek::ATTEND_SUMS,
            }
        } else {
            Rdna3.attend_wide()
        }
    }

    fn attend_latent(&self) -> AttendLatent {
        Rdna3.attend_latent()
    }

    fn index_wide(&self) -> IndexWide {
        Rdna3.index_wide()
    }

    fn qwen4(&self) -> Qwen4 {
        Rdna3.qwen4()
    }

    fn vision(&self) -> Vision {
        Rdna3.vision()
    }

    fn fp8(&self) -> Option<Fp8> {
        use rdna4::fp8;
        // TODO: have yas time products scaled by whole rows too, as Ada's: less to compute, but further off.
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
                    shared: fp8_experts_shared(128),
                    narrow: Some((fp8::FP8_GROUPED_MXFP8_NARROW, fp8_experts_shared(32))),
                },
                mxfp4: Fp8Tiles {
                    kernel: fp8::FP8_GROUPED_MXFP4,
                    tokens: 96,
                    shared: fp8_experts_shared(96),
                    narrow: Some((fp8::FP8_GROUPED_MXFP4_NARROW, fp8_experts_shared(32))),
                },
            }),
        })
    }

    fn stq(&self) -> Stq {
        Rdna3.stq()
    }

    fn tile_sums(&self, code: Code) -> TileSums {
        use rdna4::fp8;
        let [in_fp8, to_mxfp8] = match code {
            Code::Stq(_) => [fp8::STQ_MANY_IN_FP8, fp8::STQ_TO_MXFP8],
            Code::Exl3(_) => [fp8::EXL3_MANY_IN_FP8, fp8::EXL3_TO_MXFP8],
        };
        TileSums {
            many_in_fp8: self.own.then_some(in_fp8),
            to_mxfp8: self.own.then_some(to_mxfp8),
            ..Rdna3.tile_sums(code)
        }
    }

    fn clustered(&self) -> Option<Clustered> {
        None
    }

    fn in_bulk(&self, _kind: WeightType) -> Option<BulkRows> {
        None
    }

    fn starts_dependents(&self) -> bool {
        Rdna3.starts_dependents()
    }

    fn forks_all_aside(&self) -> bool {
        Rdna3.forks_all_aside()
    }

    fn many_routes(&self) -> ManyRoutes {
        Rdna3.many_routes()
    }

    fn many_reads(&self) -> &'static [ManyReads] {
        Rdna3.many_reads()
    }

    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
        Rdna3.write_reads()
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        Rdna3.reads()
    }

    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn> {
        Rdna3.timed_on(setting, kind, case)
    }
}
