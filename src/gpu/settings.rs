//! What yas's code fixes of how work runs on a GPU: the counts from which one kernel takes over from another, the
//! blocks of launches and the picks between kernels, each with the cards that it was timed on. Those that yas times
//! itself hold until it has.

mod held;
#[cfg(test)]
mod tests;

use super::picked::{AS_SEVERAL, FOUR_LANES, FOUR_LANES_MIXED, NARROW, WIDE};
use super::{
    Bytes, Gpu, IN_ORDER_FROM, IN_TURN_PARTS, IN_TURN_ROUNDS, INT8_TOKEN_GROUP, SPLIT_STEPS,
};
use crate::backend::{
    AttendWide, Backend, DeltaMany, DeltaNet, ExpertsFew, Few, FewBlocks, IndexWide, Levels, Many,
    ManyRoutes, Product, ROW_FORMS, ReadShape, RowForm, TWICE_COLS, WriteReads,
};
use crate::index::{FEW_TOKENS, INDEX_MOST_TOKENS_OF_FEW_KEYS};
use crate::quant::WeightType;
use crate::tokens::TokenCount;
pub use held::{At, Held, HeldError, Trials};
use serde::{Deserialize, Serialize};

/// The most columns of a row that [`Backend::spread_warps`] is asked for, and the columns that rows are multiples of.
const MOST_COLUMNS: usize = 1 << 15;
const COLUMNS: usize = 64;

/// A setting that yas's code fixes, for some types of weights and one case.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Fixed {
    pub setting: Setting,
    /// The types it is for, where it depends on them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub types: Vec<WeightType>,
    #[serde(flatten)]
    pub case: Option<Case>,
    #[serde(flatten)]
    pub value: Value,
    /// The cards that the value was timed on for these types; none where it was taken over from another type or
    /// calculated.
    pub timed_on: Vec<TimedOn>,
    /// Whether it holds only until yas has timed the ways on the card itself.
    pub until_timed: bool,
}

/// A card that settings were timed on, as its driver names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TimedOn {
    #[serde(rename = "NVIDIA A40")]
    A40,
    #[serde(rename = "NVIDIA GeForce RTX 2080 Ti")]
    Rtx2080Ti,
}

/// What a setting decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Setting {
    /// A matrix is decoded to f16 once for all tokens, in place of tiles that each read it.
    DecodeAMatrixToF16Once,
    /// The same in place of the tiles of f32 products, where products may differ slightly.
    MultiplyFloatTilesInF16WhereAllowed,
    /// Matrices and tokens are rounded to FP8 where they would multiply in f16, and in place of the tiles of f32
    /// products, where products may differ so.
    MultiplyInFp8WhereAllowed,
    MultiplyFloatTilesInFp8WhereAllowed,
    /// Float matrices are multiplied in tiles, in place of a warp to each row.
    MultiplyFloatsInTiles,
    /// Tiles of floats that each multiprocessor may take, before tiles of more tokens go in their place.
    TilesOfFloatsAMultiprocessor,
    /// A matrix in STQ or EXL3 is decoded once for all its tokens, in place of as it multiplies.
    DecodeStqMatricesOnce,
    /// Levels of a width that int8 kernels do not take are multiplied in tiles, in place of a warp to each row.
    MultiplyLevelsInF32Tiles,
    /// A warp takes several rows of floats.
    SeveralFloatRowsAWarp,
    /// Blocks of float rows take one token each, before they take more.
    FloatRowsWithATokenABlock,
    /// Tokens that a block of float rows takes before another one shares them.
    FloatRowsTokensABlock,
    /// One token's float rows go in blocks of half as many.
    OneTokensFloatRowsInHalfBlocks,
    /// A lane loads several steps of one token's float rows before their products.
    OneTokensFloatRowsLoadedAhead,
    /// The columns of a matrix of few rows are split into parts.
    SplitAMatrixByColumns,
    /// Those parts take launches in turn, in place of one launch and a sum.
    PartsOfASplitMatrixInTurn,
    /// Tiles of tokens that pass over a matrix together.
    TokenTilesAGroup,
    /// Warps of a block that rows are spread over the GPU in.
    MostWarpsOfSpreadRows,
    LeastWarpsOfSpreadRows,
    /// A picked expert is read once for the tokens that pick it, in place of once for each.
    ReadARepeatedPickOnce,
    /// Picked rows take a warp each, in place of packed ones: rows that fill their warps, and rows that do not.
    PickedRowsAWarpEach,
    PickedRowsAWarpEachWithIdleLanes,
    /// Packed picked rows take twice their threads.
    PackedPickedRowsOfTwiceTheThreads,
    /// Packed picked rows are loaded 16 bytes at a time, in place of four.
    LoadPackedPickedRowsFourWordsAtATime,
    /// One token's packed picked rows take the kernel for several tokens.
    PackedPickedRowsOfOneTokenAsOfSeveral,
    /// Picked rows of levels of few bits are spread over the GPU, with four lanes to a row or with eight.
    SpreadPickedRows,
    SpreadPickedRowsOfFourLanes,
    /// Picked rows of several types take four lanes in their one launch.
    MixedPickedRowsOfFourLanes,
    /// Blocks of picks beside work that takes longer.
    BlocksOfPicksBesideLongerWork,
    /// A prompt's experts of few tokens have kernels of their own, in int8 and in f16.
    ExpertsOfFewTokensInInt8,
    ExpertsOfFewTokensInF16,
    /// Those kernels go before the ones that spread rows over the GPU.
    ExpertsOfFewTokensBeforeSpreadRows,
    /// Streams are written in a launch of their own before their one read.
    WriteStreamsBeforeTheirOneRead,
    /// A token's streams are shared out among several blocks as they are written and read.
    ShareATokensStreamsAmongBlocks,
    /// A few tokens' streams are read in one launch, in place of a norm, products and a mix.
    ReadStreamsInOneLaunch,
    /// The down projection of that launch is shared out by columns, in place of rows, until yas has timed both.
    ReadStreamsByColumns,
    /// By rows, that launch takes four tokens at a time, in place of two.
    ReadFourTokensStreamsAtATime,
    /// One token is routed as its streams are read.
    RouteAsStreamsAreRead,
    /// A block's summed output is written as the streams are read.
    WriteASummedOutputAsStreamsAreRead,
    /// One token's output in parts is written as its streams are read.
    WriteOneTokensPartsAsStreamsAreRead,
    /// Many tokens' streams are rounded to int8 as they are read.
    RoundManyTokensStreamsAsTheyAreRead,
    /// Many tokens' streams are written and read all at once, in place of so many tokens after another.
    ReadAllTokensStreamsAtOnce,
    /// All work that drafting layers, and layers within a fork, fork runs aside, in place of one stretch at a time.
    RunAllForkedWorkAside,
    /// Many tokens are routed from logits in f16, those near the limit worked out again in f32.
    RouteManyTokensFromF16Logits,
    /// Keys and tokens of a block that scores an index.
    IndexScoresABlock,
    /// Tokens score wide index keys one after another, each over the whole GPU.
    IndexScoresATokenAtATime,
    /// Tokens pick index keys from scores in f16, those near the last picked worked out again in f32.
    PickIndexKeysFromF16Scores,
    /// Neighbouring tokens attend together over the rows that any of them picks.
    AttendOverSharedRows,
    /// Eight query heads to a key head have a kernel of their own.
    AttendWithEightHeadsAKey,
    /// Attention keeps its queries in registers.
    AttendWithQueriesInRegisters,
    /// A delta net runs in chunks of tokens, in place of a token at a time.
    DeltaNetInChunks,
    /// The next scan takes a delta net back past refused drafts, in place of a launch ahead of it.
    TakeADeltaNetBackInTheNextScan,
    /// Heads 512 wide attend in tiles on the tensor cores, in place of parts as heads of any other width.
    AttendInWideTiles,
    /// Index keys 128 wide that f16 holds are scored in tiles on the tensor cores, in place of as any other keys.
    ScoreWideIndexKeysInTiles,
    /// Kernels that wait themselves for those queued before them start while these run.
    StartKernelsBesideThoseBefore,
    /// Work captured anew updates its last graph, in place of making one.
    UpdateGraphsOfCapturedWork,
}

/// What a value is for, beside the types.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Case {
    /// Rows of so many columns, of as many or more, or of fewer.
    Columns(usize),
    ColumnsFrom(usize),
    ColumnsBelow(usize),
    /// A warp of so many rows that takes so many tokens at once.
    Warp {
        rows: u32,
        tokens: u32,
    },
    /// Streams of which a token has so many.
    StreamsAToken(usize),
    /// Streams read through a down projection as the shape says and an up projection of the type `up`.
    Streams {
        #[serde(flatten)]
        shape: ReadShape,
        up: WeightType,
    },
    /// Keys of one head or of several, a value in so many bits.
    Keys {
        one_head: bool,
        bits: u32,
    },
    /// A delta net whose keys and values are so wide, with so many updates a token.
    DeltaNet {
        keys: u32,
        values: u32,
        updates: u32,
    },
}

/// A setting's value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Value {
    /// Whether it is so for any size.
    Used(bool),
    /// For so many tokens or more, or for up to so many.
    FromTokens(TokenCount),
    UpToTokens(TokenCount),
    Tokens(TokenCount),
    FromColumns(usize),
    /// For as many columns as the first or more, and fewer than the second.
    BetweenColumns([usize; 2]),
    /// For so many products of a row with a token on each multiprocessor or more.
    FromProductsAMultiprocessor(usize),
    /// For so many products of a row with a token in all, and so many tokens, or more.
    From {
        products: usize,
        tokens: TokenCount,
    },
    /// For so many tokens or more: up to `few_tokens` with so many scores in all, past `many_tokens` with so many keys each.
    FromScores {
        tokens: TokenCount,
        few_tokens: TokenCount,
        scores_of_few: usize,
        many_tokens: TokenCount,
        keys_of_many: usize,
    },
    FromBytes(Bytes),
    UpToBytes(Bytes),
    /// For as many bytes as the first or more, and fewer than the second.
    BetweenBytes([Bytes; 2]),
    /// Where its blocks take one in so many of the GPU's multiprocessors or more.
    FromOneMultiprocessorIn(usize),
    Tiles(u32),
    Warps(u32),
    UpToBlocksAMultiprocessor(u32),
    PastBlocksAMultiprocessor(usize),
    Block {
        keys: usize,
        tokens: usize,
    },
    /// Into parts of so many columns or more, as many as give so many blocks.
    Parts {
        blocks: u32,
        columns: u32,
    },
    /// Up to so many parts, for at most one more round of blocks in each so many.
    InTurn {
        parts: u32,
        rounds: u32,
    },
    /// Up to so many tokens in blocks of so many warps, each decoding so many columns at a time where it decodes ahead.
    Blocks {
        up_to_tokens: TokenCount,
        warps: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        columns_a_warp: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        most_shared_bytes: Option<Bytes>,
    },
}

/// A value as one type has it.
type Of = (Option<WeightType>, Option<Case>, Value);

impl Gpu {
    /// What yas's code fixes of how work runs on it.
    #[must_use]
    pub fn fixed_settings(&self) -> Vec<Fixed> {
        of(self.backend())
    }
}

/// The fixed settings of `backend`, the types with the same value and cards together.
fn of(backend: &dyn Backend) -> Vec<Fixed> {
    let groups: [fn(&dyn Backend) -> Vec<Values>; 7] =
        [matrices, spread, picks, experts, streams, routes, attention];
    let mut all: Vec<Fixed> = Vec::new();
    for (setting, values) in groups.into_iter().flat_map(|group| group(backend)) {
        for (kind, case, value) in values {
            let timed_on = setting.timed_on(backend, kind, case);
            let alike = |of: &&mut Fixed| {
                (of.setting, of.case, of.value) == (setting, case, value) && of.timed_on == timed_on
            };
            if let Some(of) = all.iter_mut().find(alike) {
                of.types.extend(kind);
            } else {
                all.push(Fixed {
                    setting,
                    types: kind.into_iter().collect(),
                    case,
                    value,
                    timed_on,
                    until_timed: setting.is_timed_by_yas(),
                });
            }
        }
    }
    all
}

impl Setting {
    /// Whether `kind` takes its value over from another type, untimed.
    pub(crate) fn is_taken_over(self, kind: Option<WeightType>) -> bool {
        use WeightType::{
            BF16, NVFP4, Q4_1, Q4_K, Q5_1, Q5_K, Q6_K, Q8_0, Q8_F32, S8_K, T4_K, T5_K,
        };
        let Some(kind) = kind else {
            return false;
        };
        match self {
            Self::MultiplyFloatTilesInF16WhereAllowed | Self::SeveralFloatRowsAWarp => kind != BF16,
            Self::MultiplyLevelsInF32Tiles => kind != Q8_0,
            Self::MostWarpsOfSpreadRows => {
                !matches!(kind, Q4_K | Q5_K | Q6_K | Q8_0 | S8_K | Q4_1 | Q5_1)
            }
            Self::PickedRowsAWarpEach
            | Self::PickedRowsAWarpEachWithIdleLanes
            | Self::PackedPickedRowsOfTwiceTheThreads => {
                matches!(kind, Q4_1 | Q5_1 | Q8_F32 | T4_K | T5_K | NVFP4)
            }
            _ => false,
        }
    }

    /// Whether yas times its ways on each card.
    const fn is_timed_by_yas(self) -> bool {
        self.trials().is_none()
    }

    /// The cards that its value for `kind` in `case` was timed on.
    fn timed_on(
        self,
        backend: &dyn Backend,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Vec<TimedOn> {
        use TimedOn::{A40, Rtx2080Ti};
        match self {
            // The same on every architecture.
            Self::MultiplyFloatsInTiles
            | Self::SplitAMatrixByColumns
            | Self::PartsOfASplitMatrixInTurn
            | Self::BlocksOfPicksBesideLongerWork
            | Self::AttendOverSharedRows => vec![A40],
            Self::MultiplyLevelsInF32Tiles if self.is_taken_over(kind) => Vec::new(),
            Self::MultiplyInFp8WhereAllowed
            | Self::MultiplyFloatTilesInFp8WhereAllowed
            | Self::ReadFourTokensStreamsAtATime
            | Self::ReadAllTokensStreamsAtOnce
            | Self::IndexScoresATokenAtATime
            | Self::StartKernelsBesideThoseBefore
            | Self::DecodeStqMatricesOnce
            | Self::UpdateGraphsOfCapturedWork => Vec::new(),
            Self::MultiplyLevelsInF32Tiles
            | Self::PackedPickedRowsOfOneTokenAsOfSeveral
            | Self::TokenTilesAGroup
            | Self::LeastWarpsOfSpreadRows
            | Self::TilesOfFloatsAMultiprocessor
            | Self::SpreadPickedRows
            | Self::SpreadPickedRowsOfFourLanes
            | Self::MixedPickedRowsOfFourLanes => vec![A40, Rtx2080Ti],
            _ => backend.timed_on(self, kind, case).into_iter().collect(),
        }
    }
}

/// A setting with its values, none where a backend has no kernels to choose between.
type Values = (Setting, Vec<Of>);

/// How a matrix is multiplied.
fn matrices(backend: &dyn Backend) -> Vec<Values> {
    let decoded = by_type(|kind| match backend.product(kind).many() {
        Many::Decoded { from, .. } => vec![(None, Value::FromTokens(tokens(*from)))],
        _ => Vec::new(),
    });
    let in_place_of_tiles = by_type(|kind| match backend.product(kind).many() {
        Many::Decoded {
            tiled_from: Some(from),
            ..
        } => vec![(None, Value::FromTokens(tokens(*from)))],
        _ => Vec::new(),
    });
    let in_fp8 = |of: &Vec<Of>| {
        if backend.fp8().is_some() {
            of.clone()
        } else {
            Vec::new()
        }
    };
    let [all_in_fp8, tiles_in_fp8] = [&decoded, &in_place_of_tiles].map(in_fp8);
    let in_order = by_levels(backend, |_, levels| {
        let value = Value::FromProductsAMultiprocessor(IN_ORDER_FROM);
        levels.in_order.iter().map(|_| (None, value)).collect()
    });
    let warp_rows = by_type(|kind| {
        let Product::Floats(floats) = backend.product(kind) else {
            return Vec::new();
        };
        let forms = (floats.warp_rows.iter())
            .flat_map(|warps| (ROW_FORMS.iter().zip(warps.from)).zip(warps.tokens));
        let value = |((form, products), from): ((&RowForm, usize), usize)| {
            let case = Case::Warp {
                rows: form.rows,
                tokens: form.tokens,
            };
            let tokens = tokens(from);
            (Some(case), Value::From { products, tokens })
        };
        forms.map(value).collect()
    });
    let (share, one_token) = (backend.row_share(), backend.one_token_rows());
    let counts = backend.counts();
    let tiles = u32::try_from(counts.float_tiles).expect("tiles fit in u32");
    let decodes_stq = backend.fp8().is_some_and(|fp8| fp8.experts.is_some());
    let stq = Value::FromTokens(tokens(counts.stq_decoded_from));
    let parts = Value::Parts {
        blocks: counts.split_blocks,
        columns: SPLIT_STEPS * 128,
    };
    let in_turn = Value::InTurn {
        parts: IN_TURN_PARTS,
        rounds: IN_TURN_ROUNDS,
    };
    vec![
        (Setting::DecodeAMatrixToF16Once, decoded),
        (
            Setting::MultiplyFloatTilesInF16WhereAllowed,
            in_place_of_tiles,
        ),
        (Setting::MultiplyInFp8WhereAllowed, all_in_fp8),
        (Setting::MultiplyFloatTilesInFp8WhereAllowed, tiles_in_fp8),
        (
            Setting::MultiplyFloatsInTiles,
            any(Value::FromProductsAMultiprocessor(counts.tiled_from)),
        ),
        (
            Setting::TilesOfFloatsAMultiprocessor,
            any(Value::UpToBlocksAMultiprocessor(tiles)),
        ),
        (
            Setting::DecodeStqMatricesOnce,
            if decodes_stq { any(stq) } else { Vec::new() },
        ),
        (Setting::MultiplyLevelsInF32Tiles, in_order),
        (Setting::SeveralFloatRowsAWarp, warp_rows),
        (
            Setting::FloatRowsWithATokenABlock,
            any(Value::UpToBlocksAMultiprocessor(share.alone)),
        ),
        (
            Setting::FloatRowsTokensABlock,
            any(Value::Tokens(TokenCount(share.tokens))),
        ),
        (
            Setting::OneTokensFloatRowsInHalfBlocks,
            any(Value::Used(one_token.half_blocks)),
        ),
        (
            Setting::OneTokensFloatRowsLoadedAhead,
            any(Value::Used(one_token.ahead)),
        ),
        (Setting::SplitAMatrixByColumns, any(parts)),
        (Setting::PartsOfASplitMatrixInTurn, any(in_turn)),
        (
            Setting::TokenTilesAGroup,
            any(Value::Tiles(INT8_TOKEN_GROUP.get())),
        ),
    ]
}

/// How rows are spread over the GPU, a warp to each.
fn spread(backend: &dyn Backend) -> Vec<Values> {
    let most = by_levels(backend, |kind, levels| {
        if matches!(levels.few, Few::Row(_) | Few::RowAndTiles { .. }) {
            most_warps(backend, kind)
        } else {
            Vec::new()
        }
    });
    let least = if most.is_empty() {
        Vec::new()
    } else {
        any(Value::Warps(backend.counts().least_warps.0))
    };
    vec![
        (Setting::MostWarpsOfSpreadRows, most),
        (Setting::LeastWarpsOfSpreadRows, least),
    ]
}

/// How the matrices that tokens pick are multiplied.
fn picks(backend: &dyn Backend) -> Vec<Values> {
    let up_to = |most: usize| Value::UpToTokens(tokens(most));
    let wide = Some(Case::ColumnsFrom(WIDE));
    let twice = by_levels(backend, |kind, _| {
        let twice = TWICE_COLS.iter().zip(backend.picked_tokens(kind).twice);
        let value = |(&columns, most)| (Some(Case::Columns(columns)), up_to(most));
        twice.map(value).collect()
    });
    let spread = |case, value| {
        by_levels(backend, move |_, levels| {
            let spreads = matches!(levels.few, Few::Rows { .. });
            spreads.then_some((case, value)).into_iter().collect()
        })
    };
    let (mixed, most) = FOUR_LANES_MIXED;
    vec![
        (
            Setting::ReadARepeatedPickOnce,
            any(Value::FromBytes(backend.read_once_from())),
        ),
        (
            Setting::PickedRowsAWarpEach,
            by_levels(backend, |kind, _| {
                vec![(wide, up_to(backend.picked_tokens(kind).whole_warps))]
            }),
        ),
        (
            Setting::PickedRowsAWarpEachWithIdleLanes,
            by_levels(backend, |kind, _| {
                vec![(wide, up_to(backend.picked_tokens(kind).idle_warps))]
            }),
        ),
        (Setting::PackedPickedRowsOfTwiceTheThreads, twice),
        (
            Setting::LoadPackedPickedRowsFourWordsAtATime,
            by_levels(backend, |_, levels| {
                let by = levels.int8.picked_by_16_bytes.iter();
                by.map(|by| (None, Value::Used(by.begins))).collect()
            }),
        ),
        (
            Setting::PackedPickedRowsOfOneTokenAsOfSeveral,
            any(Value::BetweenColumns([AS_SEVERAL.start, AS_SEVERAL.end])),
        ),
        (
            Setting::SpreadPickedRows,
            spread(None, Value::FromColumns(NARROW)),
        ),
        (
            Setting::SpreadPickedRowsOfFourLanes,
            spread(Some(Case::ColumnsBelow(FOUR_LANES)), Value::Used(true)),
        ),
        (
            Setting::MixedPickedRowsOfFourLanes,
            vec![(None, Some(Case::Columns(mixed)), up_to(most))],
        ),
        (
            Setting::BlocksOfPicksBesideLongerWork,
            any(Value::UpToBlocksAMultiprocessor(
                backend.counts().blocks_beside,
            )),
        ),
    ]
}

/// How a prompt's experts of few tokens are multiplied.
fn experts(backend: &dyn Backend) -> Vec<Values> {
    let before = by_type(|kind| {
        let few = (backend.experts_few(kind)).or(backend.experts_few_halves(kind));
        let value = few.map(|few| (None, Value::Used(few.outruns_spread)));
        value.into_iter().collect()
    });
    vec![
        (
            Setting::ExpertsOfFewTokensInInt8,
            by_type(|kind| few_blocks(backend.experts_few(kind))),
        ),
        (
            Setting::ExpertsOfFewTokensInF16,
            by_type(|kind| few_blocks(backend.experts_few_halves(kind))),
        ),
        (Setting::ExpertsOfFewTokensBeforeSpreadRows, before),
    ]
}

/// How residual streams are written and read.
fn streams(backend: &dyn Backend) -> Vec<Values> {
    let apart = backend.streams_apart();
    let at_once = (backend.reads().iter()).map(|&(shape, up, reads)| {
        let value = Value::FromTokens(reads.begins);
        (None, Some(Case::Streams { shape, up }), value)
    });
    let mut shapes = backend.reads().iter().map(|(shape, ..)| shape.down);
    let rounds = if shapes.any(|down| down != WeightType::BF16) {
        any(Value::FromTokens(TokenCount(3)))
    } else {
        Vec::new()
    };
    let columns = backend.reads().iter().filter_map(|&(shape, up, reads)| {
        let from = Value::FromTokens(reads.columns?.from);
        Some((None, Some(Case::Streams { shape, up }), from))
    });
    let routed = (backend.reads().iter())
        .filter(|(_, _, reads)| reads.routed.is_some())
        .map(|&(shape, up, _)| (None, Some(Case::Streams { shape, up }), Value::Used(true)));
    let summed = by_write(backend, |reads| {
        Some(reads.summed.map_or(Value::Used(false), Value::FromTokens))
    });
    // Where the backend takes it in the read, yas times both ways, as it does for more tokens.
    let parts = by_write(backend, |reads| {
        let timed = reads.parts.is_some_and(|from| from <= TokenCount(1));
        (!timed).then_some(Value::Used(false))
    });
    let rounded = backend.many_reads().iter().map(|many| {
        let case = Case::StreamsAToken(many.copies);
        (None, Some(case), Value::Used(many.rounds_with_rows))
    });
    let all = (backend.many_reads().iter()).map(|many| {
        (
            None,
            Some(Case::StreamsAToken(many.copies)),
            Value::Used(true),
        )
    });
    vec![
        (
            Setting::WriteStreamsBeforeTheirOneRead,
            any(Value::BetweenBytes([apart.start, apart.end])),
        ),
        (
            Setting::ShareATokensStreamsAmongBlocks,
            any(Value::UpToBytes(backend.joined_in_parts())),
        ),
        (Setting::ReadStreamsInOneLaunch, at_once.collect()),
        (Setting::ReadStreamsByColumns, columns.collect()),
        (Setting::ReadFourTokensStreamsAtATime, rounds),
        (Setting::RouteAsStreamsAreRead, routed.collect()),
        (Setting::WriteASummedOutputAsStreamsAreRead, summed),
        (Setting::WriteOneTokensPartsAsStreamsAreRead, parts),
        (
            Setting::RoundManyTokensStreamsAsTheyAreRead,
            rounded.collect(),
        ),
        (Setting::ReadAllTokensStreamsAtOnce, all.collect()),
    ]
}

/// How tokens pick experts, and rows by their index.
fn routes(backend: &dyn Backend) -> Vec<Values> {
    let near = matches!(backend.many_routes(), ManyRoutes::Near { .. });
    let block = backend.score_block();
    let (keys, tokens) = (block.keys, block.tokens);
    let (few, near_scores) = match backend.index_wide() {
        IndexWide::Tiles { near_from, .. } => (
            any(Value::UpToTokens(TokenCount::of(
                backend.counts().index_few_tokens,
            ))),
            any(Value::FromScores {
                tokens: TokenCount::of(near_from.tokens),
                few_tokens: TokenCount::of(FEW_TOKENS),
                scores_of_few: near_from.scores_of_few,
                many_tokens: TokenCount::of(INDEX_MOST_TOKENS_OF_FEW_KEYS),
                keys_of_many: near_from.keys_of_many,
            }),
        ),
        IndexWide::Scores => (Vec::new(), Vec::new()),
    };
    let wide = matches!(backend.index_wide(), IndexWide::Tiles { .. });
    vec![
        (
            Setting::RunAllForkedWorkAside,
            used(backend.forks_all_aside()),
        ),
        (Setting::RouteManyTokensFromF16Logits, used(near)),
        (Setting::ScoreWideIndexKeysInTiles, used(wide)),
        (
            Setting::IndexScoresABlock,
            any(Value::Block { keys, tokens }),
        ),
        (Setting::IndexScoresATokenAtATime, few),
        (Setting::PickIndexKeysFromF16Scores, near_scores),
    ]
}

/// How tokens attend, and how delta nets run.
fn attention(backend: &dyn Backend) -> Vec<Values> {
    let past = |(bits, past): (u32, [usize; 2])| {
        [true, false]
            .into_iter()
            .zip(past)
            .map(move |(one_head, past)| {
                let value = Value::PastBlocksAMultiprocessor(past);
                (None, Some(Case::Keys { one_head, bits }), value)
            })
    };
    let held = backend.attend_held().into_iter();
    let held = held.flat_map(|held| [16, 8].into_iter().zip(held.past));
    let chunks = by_net(|net| match backend.delta_many(net) {
        DeltaMany::Chunks(chunks) => Some(Value::FromTokens(tokens(chunks.from))),
        DeltaMany::Steps => None,
    });
    let back = by_net(|net| Some(Value::UpToTokens(backend.delta_scans_back(net))));
    vec![
        (
            Setting::AttendOverSharedRows,
            any(Value::FromOneMultiprocessorIn(backend.counts().splits)),
        ),
        (
            Setting::AttendWithEightHeadsAKey,
            used(backend.attend_eight().is_some()),
        ),
        (
            Setting::AttendWithQueriesInRegisters,
            held.flat_map(past).collect(),
        ),
        (Setting::DeltaNetInChunks, chunks),
        (Setting::TakeADeltaNetBackInTheNextScan, back),
        (
            Setting::AttendInWideTiles,
            used(matches!(backend.attend_wide(), AttendWide::Tiles { .. })),
        ),
        (
            Setting::StartKernelsBesideThoseBefore,
            used(backend.starts_dependents()),
        ),
        (
            Setting::UpdateGraphsOfCapturedWork,
            used(backend.updates_graphs()),
        ),
    ]
}

/// `value`, whatever the type and the case.
fn any(value: Value) -> Vec<Of> {
    vec![(None, None, value)]
}

/// That a kernel is `used`, where it is.
fn used(used: bool) -> Vec<Of> {
    if used {
        any(Value::Used(true))
    } else {
        Vec::new()
    }
}

fn tokens(count: usize) -> TokenCount {
    TokenCount::of(count)
}

/// What `values` gives for each type.
fn by_type(values: impl Fn(WeightType) -> Vec<(Option<Case>, Value)>) -> Vec<Of> {
    let of = |&kind: &WeightType| {
        let values = values(kind).into_iter();
        values.map(move |(case, value)| (Some(kind), case, value))
    };
    WeightType::ALL.iter().flat_map(of).collect()
}

/// What `values` gives for each type of int8 levels, by what multiplies it on `backend`.
fn by_levels(
    backend: &dyn Backend,
    values: impl Fn(WeightType, &Levels) -> Vec<(Option<Case>, Value)>,
) -> Vec<Of> {
    by_type(|kind| match backend.product(kind) {
        Product::Levels(levels) => values(kind, &levels),
        Product::Floats(_) => Vec::new(),
    })
}

/// What `value` gives for each shape of streams that `backend` writes and reads in one launch.
fn by_write(backend: &dyn Backend, value: impl Fn(&WriteReads) -> Option<Value>) -> Vec<Of> {
    let of = |(shape, up, reads): &(ReadShape, WeightType, WriteReads)| {
        let (shape, up) = (*shape, *up);
        Some((None, Some(Case::Streams { shape, up }), value(reads)?))
    };
    backend.write_reads().iter().filter_map(of).collect()
}

/// What `value` gives for each delta net.
fn by_net(value: impl Fn(DeltaNet) -> Option<Value>) -> Vec<Of> {
    let nets = [
        (DeltaNet::Small, [16, 16, 1]),
        (DeltaNet::Once, [128, 128, 1]),
        (DeltaNet::Thrice, [128, 64, 3]),
    ];
    let of = |(net, [keys, values, updates]): (DeltaNet, [u32; 3])| {
        let case = Case::DeltaNet {
            keys,
            values,
            updates,
        };
        Some((None, Some(case), value(net)?))
    };
    nets.into_iter().filter_map(of).collect()
}

/// The most warps of `backend`'s blocks for rows of `kind`, by the columns from which on each count holds.
fn most_warps(backend: &dyn Backend, kind: WeightType) -> Vec<(Option<Case>, Value)> {
    let columns = (COLUMNS..=MOST_COLUMNS).step_by(COLUMNS);
    let mut steps: Vec<(usize, u32)> = columns
        .map(|columns| (columns, backend.spread_warps(kind, columns).0))
        .collect();
    steps.dedup_by_key(|(_, warps)| *warps);
    let one = steps.len() == 1;
    let value = |(from, warps)| {
        let case = (!one).then_some(Case::ColumnsFrom(from));
        (case, Value::Warps(warps))
    };
    steps.into_iter().map(value).collect()
}

/// The blocks of `few`, one entry where rows of any width take the same.
fn few_blocks(few: Option<ExpertsFew>) -> Vec<(Option<Case>, Value)> {
    let Some(few) = few else {
        return Vec::new();
    };
    let value = |blocks: &FewBlocks| Value::Blocks {
        up_to_tokens: blocks.most,
        warps: blocks.warps.0,
        columns_a_warp: Some(blocks.columns).filter(|columns| *columns > 0),
        most_shared_bytes: Some(blocks.shared).filter(|most| *most != Bytes(usize::MAX)),
    };
    let (narrow, wide) = (value(&few.narrow), value(&few.wide));
    if narrow == wide {
        return vec![(None, narrow)];
    }
    vec![
        (Some(Case::ColumnsBelow(few.wide_from)), narrow),
        (Some(Case::ColumnsFrom(few.wide_from)), wide),
    ]
}
