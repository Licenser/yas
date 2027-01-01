//! Compute capability 7.5: int8 tiles of 16 × 16 × 16 on the tensor cores.

use super::{
    AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows, Clustered,
    Common, DeepSeek, Delta, DeltaChunks, DeltaMany, DeltaNet, DeltaWalk, ExpertsFew, Few,
    FewBlocks, Fp8, Grouped, Heads, Index, IndexWide, LatentForm, Many, ManyReads, ManyRoutes,
    NearFrom, NormsHalf, OneTokenRows, OtherColumns, PickedTokens, Product, Qwen4, ReadShape,
    Reads, RowShare, Rows, ScoreBlock, Stq, TileForm, TileSums, Vision, Warps, WriteReads,
    by_16_bytes, by_ldmatrix, few_bit, float_reads_shared, floats, head_rows, in_order, kib,
    levels, reads, rotated, row_and_tiles, spread_by_8_bytes, spread_row, squared, tile_sums,
    wider, write_reads,
};
use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::kernels::turing::{attention, deepseek, delta, index, latent, matrix, qwen4, rows};
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// Tokens of an expert from which one launch multiplies and activates sooner than two, as timed on an RTX 2080 Ti over
/// every type.
const SQUARED_FROM: TokenCount = TokenCount(56);

// TODO: time rows at 512 tokens for under 204 rows: index keys took 33 us in rows at 256 tokens, 128 in f16 at 512.
/// Tokens from which decoding a matrix to f16 once outruns the tiles in every type and shape.
const DECODED_FROM: usize = 512;

/// Bytes of shared memory a block of `half_gemm` takes: a ring of two steps' tiles of 128 tokens
/// and 128 rows, 32 f16 columns a step.
const DECODED_SHARED: u32 = 2 * 2 * 128 * 32 * 2;

/// The most columns of a row in `Q4_K` that blocks of 24 warps spread sooner than blocks of 12.
const Q4_K_NARROW: usize = 2304;

/// The most columns of a row in `Q5_K` that blocks of 24 warps spread sooner than blocks of 12.
const Q5_K_NARROW: usize = 3072;

/// Products of a row with a token from which each of `ROW_FORMS` outruns the one before, timed on a 2080 Ti with BF16.
const WARP_ROWS_FROM: [usize; 3] = [2_304, 6_144, 16_384];
/// Tokens from which a launch of that work takes each of `ROW_FORMS`, timed on a 2080 Ti with BF16 and f16.
const WARP_ROWS_TOKENS: [usize; 3] = [6, 8, 6];

/// Tokens from which f16 outruns a float launch's tiles, the tokens' conversion counted: timed on a 2080 Ti with BF16.
// TODO: offer f16 in place of the tiles for f32 matrices too, for yas to time.
const DECODED_TILED_FROM: usize = 96;

/// [`Many::Decoded`] of `$kind`, from `$tiled` tokens on for launches of floats that would take tiles too.
// TODO: for the int8 types, tiles of 256 tokens below `DECODED_FROM`, of 192 where 256 take over a block's 64 KB.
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

/// Times the blocks of the tiles of 128 tokens fill the multiprocessors from which the tiles of
/// 256 tokens run sooner: timed on a 2080 Ti with `S8_K`, `S6_K` and `S3_K`.
const WIDER_ROUNDS: u32 = 3;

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

/// Bytes of shared memory a block of the [`AttendWide::Tiles`] kernels takes, the kernels'
/// `TileAttention::BYTES`.
const ATTEND_SHARED: u32 = 35_456;

/// Bytes of shared memory a block of latent attention takes: a tile of 32 keys and its softmax.
const LATENT_SHARED: u32 = 39_552;

/// The blocks of [`ExpertsFew`] whose warps decode 128 columns of 16 rows at a time.
const FEW_128: FewBlocks = FewBlocks {
    kernel: matrix::INT8_EXPERTS_FEW_128,
    most: TokenCount(8),
    warps: Warps(8),
    columns: 128,
    tables: Bytes(0),
    shared: Bytes(usize::MAX),
    other: Some(OtherColumns {
        kernel: matrix::INT8_EXPERTS_FEW_256,
        most: TokenCount(8),
        columns: 256,
    }),
};

/// [`FEW_128`] with 256 columns at a time, for types that decode fast.
const FEW_256: FewBlocks = FewBlocks {
    kernel: matrix::INT8_EXPERTS_FEW_256,
    columns: 256,
    other: Some(OtherColumns {
        kernel: matrix::INT8_EXPERTS_FEW_128,
        most: TokenCount(8),
        columns: 128,
    }),
    ..FEW_128
};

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
/// a 2080 Ti.
const fn first_forms(kind: WeightType) -> [TileForm; 2] {
    let many = match kind {
        WeightType::IQ3_S | WeightType::IQ4_NL => TileForm::Ldmatrix,
        _ => TileForm::Words,
    };
    [TileForm::Words, many]
}

pub(crate) struct Turing;

impl Backend for Turing {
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
            WeightType::IQ2_XXS => {
                few_bit!(matrix, IQ2_XXS, whole!(IQ2_XXS), WHOLE)
            }
            WeightType::IQ2_XS => {
                few_bit!(matrix, IQ2_XS, whole!(IQ2_XS), WHOLE)
            }
            WeightType::IQ1_M => {
                few_bit!(matrix, IQ1_M, whole!(IQ1_M), WHOLE)
            }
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
                few_bit!(matrix, IQ3_XXS, whole!(IQ3_XXS), TILES)
            }
            WeightType::IQ1_S => {
                few_bit!(matrix, IQ1_S, whole!(IQ1_S), TILES)
            }
            WeightType::IQ3_S => few_bit!(matrix, IQ3_S, Grouped::Tiles, TILES),
            WeightType::IQ2_S => {
                few_bit!(matrix, IQ2_S, whole!(IQ2_S), TILES)
            }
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
            WeightType::S8_K => {
                rotated!(matrix, S8_K, row_and_tiles!(matrix, S8_K))
            }
            WeightType::S6_K => {
                rotated!(matrix, S6_K, row_and_tiles!(matrix, S6_K))
            }
            WeightType::S3_K => {
                rotated!(matrix, S3_K, row_and_tiles!(matrix, S3_K))
            }
            WeightType::S2_E8P => {
                rotated!(matrix, S2_E8P, row_and_tiles!(matrix, S2_E8P))
            }
        };
        product
            .by_ldmatrix(by_ldmatrix!(matrix, kind), first_forms(kind))
            .squared(squared!(matrix, kind), SQUARED_FROM)
            .wider(wider!(matrix, kind), Some(WIDER_ROUNDS))
            // Timed on a 2080 Ti with 1 to 8 tokens.
            .picked_by_16_bytes(by_16_bytes!(matrix, kind), true)
            .spread_by_8_bytes(spread_by_8_bytes!(matrix, kind))
    }

    fn common(&self) -> Common {
        Common::TURING
    }

    fn kept_tokens(&self) -> usize {
        // Timed on a 2080 Ti, a matrix alone and several in a launch.
        1
    }

    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps {
        // Timed on a 2080 Ti in seven types in blocks of 24, 12, 8 and 4 warps.
        match kind {
            WeightType::Q4_K if cols <= Q4_K_NARROW => Warps(24),
            WeightType::Q5_K if cols <= Q5_K_NARROW => Warps(24),
            _ => Warps(12),
        }
    }

    fn read_once_from(&self) -> Bytes {
        // Timed on a 2080 Ti at 512 and 2048 columns, with a third of four tokens' picks repeated.
        Bytes::mib(13)
    }

    fn streams_apart(&self) -> Range<Bytes> {
        // Timed on a 2080 Ti with 3 streams of 3,072 and of 5,632 floats at 1 to 2,048 tokens.
        kib(3840)..kib(6656)
    }

    fn row_share(&self) -> RowShare {
        // Timed on a 2080 Ti with `matrix_bf16_few` of 128 to 3,072 rows.
        RowShare {
            alone: 2,
            tokens: 4,
        }
    }

    fn one_token_rows(&self) -> OneTokenRows {
        // Timed on a 2080 Ti in whole passes.
        OneTokenRows {
            half_blocks: false,
            ahead: true,
        }
    }

    fn joined_in_parts(&self) -> Bytes {
        // Timed on a 2080 Ti with 3 streams of 5,632 floats at 20 to 40 tokens.
        Bytes::mib(5)
    }

    fn picked_tokens(&self, kind: WeightType) -> PickedTokens {
        // Timed on a 2080 Ti in the shapes and for the tokens of [`PickedTokens::on_a40`].
        match kind {
            WeightType::IQ2_XXS => PickedTokens::of([8, 8], [2, 2, 0, 8, 0]),
            WeightType::IQ3_XXS => PickedTokens::of([4, 4], [8, 8, 0, 8, 0]),
            WeightType::IQ2_S => PickedTokens::of([4, 4], [2, 8, 0, 8, 0]),
            WeightType::IQ1_M => PickedTokens::of([4, 4], [1, 1, 0, 4, 0]),
            WeightType::IQ3_S => PickedTokens::of([4, 2], [4, 8, 0, 8, 0]),
            WeightType::IQ1_S => PickedTokens::of([4, 2], [1, 2, 0, 4, 0]),
            WeightType::Q2_0 => PickedTokens::of([4, 0], [0, 2, 0, 0, 0]),
            WeightType::IQ2_XS => PickedTokens::of([2, 2], [2, 4, 0, 8, 0]),
            WeightType::S6_K | WeightType::Q8_0 | WeightType::Q8_F32 => {
                PickedTokens::of([1, 1], [8, 8, 8, 8, 8])
            }
            WeightType::Q5_0 | WeightType::Q5_1 => PickedTokens::of([1, 1], [8, 8, 8, 8, 4]),
            WeightType::S8_K => PickedTokens::of([1, 1], [8, 8, 8, 4, 8]),
            WeightType::Q5_K | WeightType::T4_K | WeightType::T5_K => {
                PickedTokens::of([1, 1], [8, 8, 8, 2, 8])
            }
            WeightType::Q4_0 | WeightType::Q4_1 => PickedTokens::of([1, 1], [8, 8, 4, 8, 2]),
            WeightType::IQ4_NL => PickedTokens::of([1, 1], [8, 8, 4, 2, 8]),
            WeightType::MXFP4 | WeightType::NVFP4 => PickedTokens::of([1, 1], [4, 8, 4, 4, 4]),
            WeightType::Q4_K => PickedTokens::of([1, 1], [2, 8, 4, 2, 8]),
            WeightType::IQ4_XS => PickedTokens::of([1, 1], [1, 8, 2, 2, 4]),
            WeightType::Q3_K => PickedTokens::of([1, 0], [8, 8, 0, 8, 0]),
            WeightType::S3_K => PickedTokens::of([1, 0], [2, 8, 0, 8, 1]),
            WeightType::Q2_K => PickedTokens::of([1, 0], [1, 4, 0, 8, 0]),
            WeightType::S2_E8P => PickedTokens::of([1, 0], [0, 2, 0, 8, 0]),
            WeightType::Q6_K => PickedTokens::of([0, 0], [2, 8, 4, 1, 4]),
            WeightType::F32
            | WeightType::F16
            | WeightType::BF16
            | WeightType::MXFP8
            | WeightType::HC8 => PickedTokens::of([0; 2], [0; 5]),
        }
    }

    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew> {
        // Timed on a 2080 Ti over the experts of reads of 16 to 1,000 tokens, of 512 to 768 columns and 2,048 to 5,120.
        let blocks = |narrow, wide| ExpertsFew {
            narrow,
            wide,
            wide_from: 1024,
            outruns_spread: true,
        };
        let four = FewBlocks {
            warps: Warps(4),
            ..FEW_128
        };
        match kind {
            WeightType::Q2_K | WeightType::Q5_K | WeightType::Q2_0 => {
                Some(blocks(FEW_128, FEW_128))
            }
            // TODO: time NVFP4's blocks once a model has experts of it: these are Q6_K's, which has as many scales.
            WeightType::Q6_K | WeightType::NVFP4 | WeightType::S8_K | WeightType::Q8_F32 => Some(blocks(four, four)),
            WeightType::Q8_0 => {
                let four = FewBlocks {
                    warps: Warps(4),
                    ..FEW_256
                };
                Some(blocks(four, four))
            }
            WeightType::Q4_K
            | WeightType::IQ4_XS
            | WeightType::Q4_0
            | WeightType::Q4_1
            | WeightType::Q5_0
            | WeightType::Q5_1 => Some(blocks(FEW_128, FEW_256)),
            WeightType::MXFP4
            | WeightType::IQ4_NL
            | WeightType::S6_K
            | WeightType::S3_K
            | WeightType::S2_E8P => Some(ExpertsFew {
                outruns_spread: false,
                ..blocks(FEW_128, FEW_128)
            }),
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
            | WeightType::Q3_K
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ3_S
            | WeightType::IQ2_S => None,
        }
    }

    fn experts_few_halves(&self, _kind: WeightType) -> Option<ExpertsFew> {
        None
    }

    fn rows(&self) -> Rows {
        Rows::TURING
    }

    fn heads(&self) -> Heads {
        Heads::TURING
    }

    fn index(&self) -> Index {
        Index::TURING
    }

    fn score_block(&self) -> ScoreBlock {
        ScoreBlock::CUDA
    }

    fn attention(&self) -> Attention {
        Attention::TURING
    }

    fn attention_shared(&self) -> AttentionShared {
        AttentionShared {
            // The queries, a tile of keys and one of values.
            groups: head_rows(64 + 2 * 32),
            // A tile that keys and values take turns in, and 16 bytes of scores a thread.
            lists: head_rows(32) + 128 * 16,
            // A tile of keys and one of values.
            shared: head_rows(2 * 16),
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
            past: [[2, 1], [3, 2]],
        })
    }

    fn delta(&self) -> Delta {
        Delta::TURING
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
                // The two forms measure alike at 24 tokens.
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
                // The two forms measure alike near 24 tokens of 24 heads, and at 48 of 40.
                // TODO: time these again, as both forms have become faster; another count changes bits.
                from: 48,
            }),
        }
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        match net {
            DeltaNet::Small | DeltaNet::Once => TokenCount(7),
            // Timed at 1 to 4 and 7 kept tokens: from 3 on the launch ahead takes less.
            DeltaNet::Thrice => TokenCount(2),
        }
    }

    fn deepseek(&self) -> DeepSeek {
        DeepSeek::TURING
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
                tokens: 2,
                scores_of_few: 32 << 10,
                keys_of_many: 1,
            },
        }
    }

    fn qwen4(&self) -> Qwen4 {
        Qwen4::TURING
    }

    fn vision(&self) -> Vision {
        Vision::TURING
    }

    fn fp8(&self) -> Option<Fp8> {
        None
    }

    fn stq(&self) -> Stq {
        Stq::TURING
    }

    fn tile_sums(&self, code: Code) -> TileSums {
        tile_sums!(turing code, in_half)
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
            rounds_with_rows: false,
            shared: DECODED_SHARED,
        }]
    }

    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)] {
        const {
            &[
                reads!(qwen4, Q8_0 Q4_K, 4 2048 256, one two few; from 2; columns from 3),
                reads!(qwen4, Q8_0 Q6_K, 4 2048 256, one two few; from 2; columns from 2),
                reads!(qwen4, Q8_0 Q8_0, 4 2048 256, one two few; from 2; columns from 2),
                reads!(qwen4, Q4_K Q4_K, 4 2048 256, one two few; from 2; columns from 3),
                reads!(qwen4, Q6_K Q4_K, 4 2048 256, one two few; from 2; columns from 4),
                reads!(qwen4, Q6_K Q6_K, 4 2048 256, one two few; from 2; columns from 4),
                // TODO: take Q5_K projections, ups finer than their downs, and K-quants of 2560 columns too.
                reads!(qwen4, Q8_0 Q8_0, 4 2560 320, few),
                reads!(qwen4, Q8_0 Q8_0, 4 2560 320 apart, few),
                reads!(qwen4, BF16 BF16, 4 2048 256, few, Some(float_reads_shared)),
                reads!(qwen4, BF16 BF16, 4 2560 320, few, Some(float_reads_shared)),
                reads!(qwen4, HC8 HC8, 4 2048 256, few, Some(float_reads_shared)),
                reads!(qwen4, HC8 HC8, 4 2560 320, few, Some(float_reads_shared)),
            ]
        }
    }

    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn> {
        let timed = match (setting, case) {
            (Setting::DecodeAMatrixToF16Once, _) => matches!(
                kind,
                Some(
                    WeightType::Q2_K
                        | WeightType::Q3_K
                        | WeightType::Q4_K
                        | WeightType::Q5_K
                        | WeightType::Q6_K
                        | WeightType::Q8_0
                )
            ),
            (Setting::ReadStreamsInOneLaunch, Some(Case::Streams { up, .. })) => {
                !matches!(up, WeightType::BF16 | WeightType::HC8)
            }
            _ => !setting.is_taken_over(kind),
        };
        timed.then_some(TimedOn::Rtx2080Ti)
    }
}
