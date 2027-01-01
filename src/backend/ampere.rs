//! Compute capability 8 on: asynchronous copies, and int8 tiles of 16 × 8 × 32 on the tensor cores.

use super::{
    AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows, Clustered,
    Common, DeepSeek, Delta, DeltaChunks, DeltaMany, DeltaNet, DeltaWalk, ExpertsFew, Few,
    FewBlocks, Fp8, Grouped, Heads, IQ3_S_TABLES, Index, IndexWide, LatentForm, Many, ManyReads,
    ManyRoutes, NearFrom, NormsHalf, OneTokenRows, OtherColumns, PickedTokens, Product, Qwen4,
    ReadShape, Reads, RoutedFew, RowShare, Rows, ScoreBlock, Stq, TileForm, TileSums, Vision,
    Warps, WriteReads, by_16_bytes, by_ldmatrix, few_bit, float_reads_shared, floats, head_rows,
    in_order, kib, levels, reads, rotated, row_and_tiles, spread_by_8_bytes, spread_row, squared,
    tile_sums, wider, write_reads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// Tokens of an expert from which one launch multiplies and activates sooner than two, as timed on an A40 over every
/// type: all that take tiles of 128.
const SQUARED_FROM: TokenCount = TokenCount(33);

/// Tokens from which decoding a matrix to f16 once outruns the tiles.
const DECODED_FROM: usize = 1024;

/// Bytes of shared memory a block of `half_gemm` takes: a ring of three steps' tiles of 128 tokens
/// and 128 rows, 32 f16 columns a step.
pub(super) const DECODED_SHARED: u32 = 3 * 2 * 128 * 32 * 2;

/// Products of a row with a token from which each of `ROW_FORMS` outruns the one before, timed on an A40 with BF16.
const WARP_ROWS_FROM: [usize; 3] = [2_304, 6_144, 16_384];
/// Tokens from which a launch of that work takes each of `ROW_FORMS`, timed on an A40 with BF16 and f16.
const WARP_ROWS_TOKENS: [usize; 3] = [3, 8, 8];

/// Tokens from which f16 outruns a float launch's tiles, the tokens' conversion counted: timed on an A40 with BF16.
// TODO: offer f16 in place of the tiles for f32 matrices too, for yas to time.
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
const WHOLE_SHARED: u32 = 48 << 10;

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
pub(super) const ATTEND_SHARED: u32 = 100_992;

/// Bytes of shared memory a block of latent attention takes: two tiles of 32 keys and their softmax.
const LATENT_SHARED: u32 = 76_416;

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
                // TODO: time `SPREAD_TILES` kernels for these types' grouped products of a few tokens.
                Few::Row(spread_row!(matrix, $kind))
            )
        }
    };
}

/// The forms that the tiles of 128 tokens of `kind` begin with, of one matrix and of many, as timed on
/// an A40.
const fn first_forms(kind: WeightType) -> [TileForm; 2] {
    let one = match kind {
        WeightType::Q8_0
        | WeightType::Q8_F32
        | WeightType::MXFP4
        | WeightType::IQ4_XS
        | WeightType::Q5_0
        | WeightType::Q2_0
        | WeightType::S6_K
        | WeightType::S3_K => TileForm::Words,
        _ => TileForm::Ldmatrix,
    };
    [one, TileForm::Ldmatrix]
}

/// Implements [`Backend`] for `$architecture` with these forms over `crate::kernels::$kernels`,
/// each group's `$group` of them; `$dependents` says whether they start early as dependents.
macro_rules! forms {
    ($architecture:ident, $kernels:ident, $group:ident, $dependents:literal) => {
        impl Backend for $architecture {
            fn product(&self, kind: WeightType) -> Product {
                use crate::kernels::$kernels::matrix;
                let product = match kind {
                    WeightType::F32 => floats!(matrix, F32, decoded!(F32)),
                    WeightType::F16 => floats!(matrix, F16, decoded!(F16, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS),
                    WeightType::BF16 => floats!(matrix, BF16, decoded!(BF16, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS),
                    WeightType::MXFP8 => floats!(matrix, MXFP8, decoded!(MXFP8, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS, grouped),
                    WeightType::HC8 => floats!(matrix, HC8, decoded!(HC8, Some(DECODED_TILED_FROM)), from WARP_ROWS_FROM, tokens WARP_ROWS_TOKENS, grouped),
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
                    WeightType::IQ3_XXS => {
                        few_bit!(matrix, IQ3_XXS, halves!(IQ3_XXS, IQ3_XXS_HALVES), TILES)
                    }
                    WeightType::IQ1_S => few_bit!(matrix, IQ1_S, halves!(IQ1_S, IQ1_S_HALVES), TILES),
                    WeightType::IQ3_S => few_bit!(matrix, IQ3_S, Grouped::Tiles, TILES),
                    // TODO: offer int8 whole blocks where products may differ: Flash-Next's gates and ups, 128 tokens in 332 us a layer for 780 (A40).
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
                    .by_ldmatrix(by_ldmatrix!(matrix, kind), first_forms(kind))
                    .squared(squared!(matrix, kind), SQUARED_FROM)
                    .wider(wider!(matrix, kind), None)
                    .picked_by_16_bytes(by_16_bytes!(matrix, kind), false)
                    .spread_by_8_bytes(spread_by_8_bytes!(matrix, kind))
            }

            fn common(&self) -> Common {
                Common::$group
            }

            fn kept_tokens(&self) -> usize {
                // Timed on an A40, a matrix alone and several in a launch.
                1
            }

            fn spread_warps(&self, _kind: WeightType, _cols: usize) -> Warps {
                // Timed on an A40 in seven types against blocks of 12, 8 and 4 warps.
                Warps(24)
            }

            fn read_once_from(&self) -> Bytes {
                // Timed on an A40 with a third of four tokens' picks repeated.
                Bytes::mib(17)
            }

            fn streams_apart(&self) -> Range<Bytes> {
                // Timed on an A40 with 3 streams of 3,072 and of 5,632 floats at 1 to 2,048 tokens.
                kib(4352)..kib(6656)
            }

            fn row_share(&self) -> RowShare {
                // Timed on an A40 with `matrix_bf16_few` of 128 to 3,072 rows.
                RowShare {
                    alone: 2,
                    tokens: 4,
                }
            }

            fn one_token_rows(&self) -> OneTokenRows {
                // Timed on an A40 in whole passes: a launch's own time leaves out the branch that its blocks hold up.
                OneTokenRows {
                    half_blocks: true,
                    ahead: true,
                }
            }

            fn joined_in_parts(&self) -> Bytes {
                // Timed on an A40 with 3 streams of 5,632 floats at 20 to 40 tokens.
                Bytes::mib(6)
            }

            fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
                PickedTokens::on_a40(kind)
            }

            fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
                use crate::kernels::$kernels::matrix;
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

                // Timed on an A40 over the experts of reads of 16 to 1,000 tokens, of 512 to 768 columns and 2,048 to 5,120.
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
                    | WeightType::S2_E8P => {
                        // Timed on an A40: at 640 and 768 columns blocks of 48 KiB outrun those of 42 and 46.
                        let two_at_once = FewBlocks {
                            shared: kib(48),
                            ..FEW_128
                        };
                        Some(blocks(two_at_once, FEW_256))
                    }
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
                use crate::kernels::$kernels::matrix;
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
                Rows::$group
            }

            fn heads(&self) -> Heads {
                Heads::$group
            }

            fn index(&self) -> Index {
                Index::$group
            }

            fn score_block(&self) -> ScoreBlock {
                ScoreBlock::CUDA
            }

            fn attention(&self) -> Attention {
                Attention::$group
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
                use crate::kernels::$kernels::attention;
                Some([attention::ATTEND_GROUPS_8, attention::ATTEND_GROUPS_BYTES_8])
            }

            fn attend_held(&self) -> Option<AttendHeld> {
                use crate::kernels::$kernels::attention;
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
                Delta::$group
            }

            fn delta_many(&self, net: DeltaNet) -> DeltaMany {
                use crate::kernels::$kernels::delta;
                match net {
                    DeltaNet::Small => DeltaMany::Steps,
                    DeltaNet::Once => DeltaMany::Chunks(DeltaChunks {
                        prep: delta::DELTA_PREP_128,
                        whole: DeltaWalk {
                            kernel: delta::DELTA_CHUNKS_128,
                            columns: 128,
                            threads: 256,
                            shared: 86_048,
                        },
                        split: DeltaWalk {
                            kernel: delta::DELTA_WALK_128,
                            columns: 64,
                            threads: 256,
                            shared: 79_008,
                        },
                        // The two forms measure alike near 20 tokens.
                        from: 24,
                    }),
                    DeltaNet::Thrice => DeltaMany::Chunks(DeltaChunks {
                        prep: delta::DELTA_PREP_128_64_3,
                        whole: DeltaWalk {
                            kernel: delta::DELTA_CHUNKS_128_64_3,
                            columns: 64,
                            threads: 128,
                            shared: 100_128,
                        },
                        split: DeltaWalk {
                            kernel: delta::DELTA_WALK_128_64_3,
                            columns: 32,
                            threads: 256,
                            shared: 97_888,
                        },
                        // The two forms measure alike near 20 tokens of 24 heads, and near 28 of 40.
                        // TODO: time these again, as both forms have become faster; another count changes bits.
                        from: 24,
                    }),
                }
            }

            fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
                match net {
                    DeltaNet::Small | DeltaNet::Once => TokenCount(7),
                    // Timed at 1 to 4 and 7 kept tokens: from 2 on the launch ahead takes less.
                    DeltaNet::Thrice => TokenCount(1),
                }
            }

            fn deepseek(&self) -> DeepSeek {
                DeepSeek::$group
            }

            fn attend_wide(&self) -> AttendWide {
                use crate::kernels::$kernels::deepseek;
                AttendWide::Tiles {
                    all: deepseek::ATTEND_TILES,
                    few: deepseek::ATTEND_TILES_FEW,
                    shared: ATTEND_SHARED,
                    scores: deepseek::ATTEND_SCORES,
                    sums: deepseek::ATTEND_SUMS,
                }
            }

            fn attend_latent(&self) -> AttendLatent {
                use crate::kernels::$kernels::latent;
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
                use crate::kernels::$kernels::index;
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
                Qwen4::$group
            }

            fn vision(&self) -> Vision {
                Vision::$group
            }

            fn fp8(&self) -> Option<Fp8> {
                None
            }

            fn stq(&self) -> Stq {
                Stq::$group
            }

            fn tile_sums(&self, code: Code) -> TileSums {
                tile_sums!($kernels code, in_half)
            }

            fn clustered(&self) -> Option<Clustered> {
                None
            }

            fn in_bulk(&self, _kind: WeightType) -> Option<BulkRows> {
                None
            }

            fn starts_dependents(&self) -> bool {
                $dependents
            }

            fn forks_all_aside(&self) -> bool {
                true
            }

            fn many_routes(&self) -> ManyRoutes {
                use crate::kernels::$kernels::rows;
                ManyRoutes::Near {
                    norms: rows::ROW_NORMS,
                    bf16: rows::ROUTE_NEAR_BF16,
                }
            }

            fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)] {
                use crate::kernels::$kernels::qwen4;
                const {
                    &[
                        // Qwen4-35B-A3B's write and read take no longer in two launches, by an A40's timings.
                        write_reads!(qwen4, Q8_0 Q4_K, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q8_0 Q6_K, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q4_K Q4_K, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q6_K Q4_K, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q6_K Q6_K, 4 2048 256, 8, None, None, two),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320, 10, Some(TokenCount(2)), Some(TokenCount(1)), two; columns from 1),
                        write_reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, 10, Some(TokenCount(2)), Some(TokenCount(1)), two; columns from 2),
                    ]
                }
            }

            fn many_reads(&self) -> &'static [ManyReads] {
                use crate::kernels::$kernels::qwen4;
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
                    // Timed on an A40.
                    rounds_with_rows: true,
                    shared: DECODED_SHARED,
                }]
            }

            fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
                use crate::kernels::$kernels::qwen4;
                const {
                    &[
                        reads!(qwen4, Q8_0 Q4_K, 4 2048 256, one two few routed; columns from 4),
                        reads!(qwen4, Q8_0 Q6_K, 4 2048 256, one two few routed; columns from 4),
                        // TODO: route a few tokens in the reads through the other types too.
                        reads!(qwen4, Q8_0 Q8_0, 4 2048 256, one two few routed; columns from 4; few routed by $architecture::ROUTED_FEW),
                        reads!(qwen4, Q4_K Q4_K, 4 2048 256, one two few routed; columns from 3),
                        reads!(qwen4, Q6_K Q4_K, 4 2048 256, one two few routed; columns from 4),
                        reads!(qwen4, Q6_K Q6_K, 4 2048 256, one two few routed; columns from 5),
                        // TODO: take Q5_K projections, ups finer than their downs, and K-quants of 2560 columns too.
                        reads!(qwen4, Q8_0 Q8_0, 4 2560 320, one two few; columns from 1),
                        reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, one two few; columns from 2),
                        // TODO: route in the read through BF16 and HC8, as through int8 projections.
                        reads!(qwen4, BF16 BF16, 4 2048 256, one few, Some(float_reads_shared)),
                        reads!(qwen4, BF16 BF16, 4 2560 320, one few, Some(float_reads_shared)),
                        reads!(qwen4, HC8 HC8, 4 2048 256, one few, Some(float_reads_shared)),
                        reads!(qwen4, HC8 HC8, 4 2560 320, one few, Some(float_reads_shared)),
                    ]
                }
            }

            fn timed_on(
                &self,
                setting: Setting,
                kind: Option<WeightType>,
                _case: Option<Case>,
            ) -> Option<TimedOn> {
                let timed = match setting {
                    Setting::DecodeAMatrixToF16Once => matches!(
                        kind,
                        Some(WeightType::Q5_K | WeightType::Q6_K | WeightType::Q8_0)
                    ),
                    _ => !setting.is_taken_over(kind),
                };
                timed.then_some(TimedOn::A40)
            }
        }
    };
}

pub(crate) struct Ampere;

impl Ampere {
    /// Timed in passes of Qwen4-35B-A3B on an A40.
    const ROUTED_FEW: Option<RoutedFew> = Some(RoutedFew {
        kernel:
            crate::kernels::ampere::qwen4::HYPER_READ_ROUTED_Q8_0_Q8_0_4_2048_256_256_8_BF16_FEW,
        from: TokenCount(3),
        to: TokenCount(4),
    });
}

forms!(Ampere, ampere, AMPERE, false);

/// These forms over the kernels of `kernels/blackwell/`.
pub(super) struct OnBlackwell;

impl OnBlackwell {
    // TODO: route a few tokens in the read here and on Arc too, once their passes are timed.
    const ROUTED_FEW: Option<RoutedFew> = None;
}

forms!(OnBlackwell, blackwell, BLACKWELL, true);
