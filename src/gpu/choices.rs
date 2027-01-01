//! Which way each kind of launch takes, where the GPU has kernels for several that give the same bits. The ways are
//! timed inside passes of the model, between answers, and launches take the soonest from then on.

#[cfg(test)]
mod tests;

use super::launches::Launched;
use super::{Event, Gpu, GpuError, GpuMatrix, Kind, TIMED};
use crate::backend::{ReadShape, Warps};
use crate::quant::WeightType;
use crate::quickest::turns::Turns;
use crate::quickest::{Compared, WayTimes};
use crate::tokens::TokenCount;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::{Arc, MutexGuard, PoisonError};
use std::time::Duration;

/// Launches that take one of several ways together, for each count of tokens apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "choice", rename_all = "snake_case")]
pub enum Choice {
    /// Products of matrices of `rows` rows in all with the same few tokens in int8.
    FewTokens {
        launched: Launched,
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Launches that spread `rows` rows like those of a matrix over blocks, for as many tokens as a block has.
    SpreadBlocks {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Launches that spread the rows of matrices reading one run of tokens, a warp to a row, `rows` of them all.
    // TODO: one choice for launches beside each other: Flash-Next's gate or read by another kernel alone costs 4 to 5 us a layer.
    FirstChunk {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Launches that spread the rows of matrices whose levels stand in tables, each of `rows` rows with tokens of its own,
    /// for each power of two of their tokens; `grouped` where the products are the floats of the grouped kernels.
    SpreadLoads {
        #[serde(rename = "type")]
        kind: WeightType,
        rows: u32,
        columns: u32,
        grouped: bool,
    },
    /// The read of a few tokens' streams, after the output that waits for it where one does, and up to their experts.
    StreamRead {
        #[serde(flatten)]
        shape: ReadShape,
        /// The type of the up projection.
        up: WeightType,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        write: Option<Written>,
        /// The type of the router, where the GPU routes the tokens after their read.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        router: Option<WeightType>,
    },
    /// When a few tokens' shared expert, whose last matrix this is, starts beside the routing of `picks` of `experts`.
    SharedExpert {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        experts: u32,
        picks: u32,
    },
    /// The blocks of all launches that spread rows for a few tokens in a layer whose `picks` of `experts` run beside its
    /// mixer and its shared expert, whose last matrix this is.
    BlocksBeside {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        experts: u32,
        picks: u32,
    },
    /// Products of the matrices of a type that a few tokens pick from a table on the GPU, `picks` a token in each of
    /// `runs` runs, whose own products wait for these where `awaited`.
    PickedRows {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        picks: u32,
        runs: u32,
        awaited: bool,
    },
    /// The same of several types in one launch.
    MixedPicks {
        rows: u32,
        columns: u32,
        picks: u32,
        runs: u32,
    },
    /// Products of tokens in f32 with a matrix too small for tiles of its own order, or whose rows no int8 kernel takes.
    FloatRows {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Products of whole tiles of tokens in f32 or f16 with a matrix, in the formats that options allow; or of
    /// matrices of `rows` rows in all, which leave the tiles together.
    LongProducts {
        launched: Launched,
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Products in STQ or EXL3, each matrix with tokens of its own, for each power of two of tokens' rows: of one
    /// matrix, or of several of which the highest rate is `kind`.
    StqProducts {
        launched: Launched,
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// How many tiles of tokens the int8 products of a matrix take over its rows together.
    TileGroups {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// How the `parts` add up that the columns of a matrix are split into.
    PartsOrder {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        parts: u32,
    },
    /// Products of a prompt's experts, of which the largest type is `kind`, for each power of two of tokens' rows.
    PromptExperts {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        halves: bool,
    },
    /// The same products in FP8.
    PromptExpertsInFp8 {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// The blocks of those that take blocks of a few tokens, for each way `experts` are taken: none for the backend's.
    PromptBlocks {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
        halves: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        experts: Option<Way>,
    },
    /// The write into `streams` streams a token of `columns` floats before `reads` reads of them, of the sum of a row
    /// and `rows_beside` more for each token.
    StreamWrite {
        streams: u32,
        columns: u32,
        reads: u32,
        rows_beside: u32,
    },
    /// The int8 rows of many tokens' read of `streams` streams a token of `columns` floats.
    ReadOfMany { streams: u32, columns: u32 },
    /// How many tokens at once that whole read takes, after the write before it: what a launch writes is still in the
    /// GPU's caches when the next one reads it, where it fits.
    TokensOfARead { streams: u32, columns: u32 },
    /// A read of `streams` streams a token of `columns` floats summed by their weights, its rows as floats alone or not.
    SummedStreams {
        streams: u32,
        columns: u32,
        floats_alone: bool,
    },
    /// The mix of `streams` gated streams a token of `columns` floats, in a launch of its own.
    StreamMix { streams: u32, columns: u32 },
    /// The norms in f16 of `streams` streams a token of `columns` floats, after a write into them or not.
    HalfNorms {
        streams: u32,
        columns: u32,
        written: bool,
    },
    /// A few tokens' attention with `heads` query heads and `key_heads` key heads over up to `rows` rows, a power of two,
    /// which blocks share out in parts.
    MergedSlices {
        heads: u32,
        key_heads: u32,
        rows: u32,
    },
    /// The likeliest token of rows of `logits` logits, a token each, and its chance or not.
    LikeliestToken { logits: u32, chance: bool },
    /// The likeliest token among the candidates that a rough head's `logits` logits name, and its chance.
    LikeliestCandidate { logits: u32 },
    /// Tokens' best index keys among up to `keys`, a power of two, a launch a pass, or among those of the blocks that an
    /// earlier indexer kept.
    PickedKeys { keys: u32, of_blocks: bool },
    /// The first of these from scores in f16.
    NearKeys { keys: u32 },
    /// The blocks of index keys that tokens' later indexers may pick from, among up to `blocks`, a power of two.
    KeptBlocks { blocks: u32 },
    /// The index keys of compressed groups, a token each, by a matrix.
    IndexKeys { rows: u32, columns: u32 },
    /// The steps of a few tokens through a delta net's `heads` matrices.
    DeltaSteps { rows: u32, columns: u32, heads: u32 },
    /// How much of what a few tokens' layer with this router forks outside a capture runs aside.
    ForkedWork {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
    /// Many tokens' routes by a router.
    ManyRoutes {
        #[serde(rename = "type")]
        kind: Kind,
        rows: u32,
        columns: u32,
    },
}

/// The output of a block that a read of streams waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Written {
    Summed,
    /// In parts, with so many picked experts a token.
    Parts(usize),
}

/// A way that launches take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// A warp to each row.
    WarpARow,
    /// Spread over the GPU.
    Spread,
    /// The tokens staged before the rows decode, or each warp's first chunk decoded before that.
    TokensFirst,
    ChunkFirst,
    /// The latter by plain loads, of a type whose others load whole lines of the L2.
    PlainChunkFirst,
    /// A row's words loaded one at a time, or 8 bytes at a time.
    ByWords,
    #[serde(rename = "by_8_bytes")]
    By8Bytes,
    /// By a cluster of blocks, which see each other's shared memory.
    InCluster,
    /// By blocks that copy rows into shared memory a tile at a time, ahead of their products.
    InBulk,
    /// Blocks of up to so many warps.
    #[serde(rename = "up_to_24_warps")]
    UpTo24Warps,
    #[serde(rename = "up_to_12_warps")]
    UpTo12Warps,
    #[serde(rename = "up_to_8_warps")]
    UpTo8Warps,
    /// The output in launches before the read's.
    Apart,
    /// All in one launch, the down projection shared out by rows, for up to four tokens at a time or two, or by columns.
    ByRows,
    ByRowsInTwos,
    ByColumns,
    /// The read and the route in one launch, after the output in launches before it.
    Routed,
    /// With the router, or with the route, which is queued first.
    WithRouter,
    WithRoute,
    /// Several rows a warp, in the threads that fit their columns or twice as many, by the kernel for as many tokens or
    /// one token's by that for several.
    Packed,
    PackedTwice,
    PackedAsSeveral,
    PackedTwiceAsSeveral,
    /// The same by the kernel that loads 16 bytes of levels at a time.
    #[serde(rename = "packed_by_16_bytes")]
    PackedBy16Bytes,
    #[serde(rename = "packed_twice_by_16_bytes")]
    PackedTwiceBy16Bytes,
    /// All matrices of a table in their order, with a thread of a row for every 64 columns.
    WholeTable,
    /// A warp to each row by the kernel for a few tokens, its blocks taking as many tokens as the backend says, or one
    /// or four.
    FewTokensAWarp,
    ATokenABlock,
    FourTokensABlock,
    /// A warp to each row and token, loading several steps before their sums, in whole blocks (`StepsAhead`) or in half.
    StepsAheadInHalfBlocks,
    /// The kernel of a warp a row or more that suits the count of rows and tokens, in half blocks.
    HalfBlocks,
    /// So many rows and tokens a warp.
    TwoRowsTwoTokens,
    TwoRowsFourTokens,
    FourRowsEightTokens,
    /// Tiles that add up in the order of rows.
    TilesInOrder,
    /// Tiles, or the matrix decoded once to f16 or FP8.
    Tiles,
    DecodedToF16,
    DecodedToFp8,
    /// So many tiles of tokens a group.
    GroupsOf8,
    GroupsOf2,
    GroupsOf32,
    PartsApart,
    PartsInTurn,
    /// By the kernels that spread rows over the GPU where there are some.
    SpreadFirst,
    /// Experts of up to so many tokens in blocks of their own first.
    UpTo8Tokens,
    UpTo16Tokens,
    UpTo32Tokens,
    /// All experts in pieces of up to so many tokens, as many as go in such blocks first.
    PiecesOf16Tokens,
    PiecesOf32Tokens,
    /// Blocks of so many warps, each taking so many columns at a time.
    #[serde(rename = "4_warps_of_128_columns")]
    Warps4Of128Columns,
    #[serde(rename = "4_warps_of_256_columns")]
    Warps4Of256Columns,
    #[serde(rename = "8_warps_of_128_columns")]
    Warps8Of128Columns,
    #[serde(rename = "8_warps_of_256_columns")]
    Warps8Of256Columns,
    #[serde(rename = "16_warps_of_128_columns")]
    Warps16Of128Columns,
    #[serde(rename = "16_warps_of_256_columns")]
    Warps16Of256Columns,
    /// One launch, whose blocks take a token each or a part of one.
    Together,
    TogetherInParts,
    /// With the rows, or in a launch after them.
    RoundedWithRows,
    RoundedAfter,
    /// All tokens at once, or so many.
    AllTokens,
    #[serde(rename = "512_tokens")]
    Tokens512,
    #[serde(rename = "1024_tokens")]
    Tokens1024,
    #[serde(rename = "2048_tokens")]
    Tokens2048,
    #[serde(rename = "4096_tokens")]
    Tokens4096,
    /// Several steps through a row loaded before their sums, more of them in half the blocks, or each before its own.
    StepsAhead,
    LongStepsAhead,
    StepByStep,
    /// The streams of a value loaded four at once, or each as the sum gets to it.
    StreamsAhead,
    StreamsInTurn,
    /// The weights loaded before a stream's squares are summed, or after.
    WeightsFirst,
    WeightsAfter,
    /// One stretch of forked work aside at a time, or each.
    OneAside,
    AllAside,
    /// From logits in f16, those near the limit worked out again, or from f32.
    FromF16,
    FromF32,
}

impl Way {
    /// Whether only the kernels that yas has for Ada or Blackwell cards alone go this way.
    pub(crate) const fn is_of_newer_cards(self) -> bool {
        matches!(self, Self::InBulk | Self::InCluster | Self::DecodedToFp8)
    }

    /// The ways of [`Choice::FirstChunk`].
    pub(super) const FIRST_CHUNK: [Self; 3] =
        [Self::TokensFirst, Self::ChunkFirst, Self::PlainChunkFirst];

    /// Those of blocks of up to so many warps, the most first.
    // TODO: 16 warps too: Mistral 5 Nano's passes of 2 and 3 tokens 247 and 191 us less on an RTX 2080 Ti, more on an A40.
    pub(super) const MOST_WARPS: [Self; 3] =
        [Self::UpTo24Warps, Self::UpTo12Warps, Self::UpTo8Warps];

    /// The most warps of its blocks, where it is one of those.
    pub(super) const fn most_warps(self) -> Option<Warps> {
        match self {
            Self::UpTo24Warps => Some(Warps(24)),
            Self::UpTo12Warps => Some(Warps(12)),
            Self::UpTo8Warps => Some(Warps(8)),
            _ => None,
        }
    }

    /// Those of blocks of so many warps and columns.
    pub(super) const BLOCKS: [Self; 6] = [
        Self::Warps4Of128Columns,
        Self::Warps4Of256Columns,
        Self::Warps8Of128Columns,
        Self::Warps8Of256Columns,
        Self::Warps16Of128Columns,
        Self::Warps16Of256Columns,
    ];

    /// The warps of its blocks and the columns that each takes at a time, where it is one of those.
    pub(super) const fn block(self) -> Option<(Warps, usize)> {
        match self {
            Self::Warps4Of128Columns => Some((Warps(4), 128)),
            Self::Warps4Of256Columns => Some((Warps(4), 256)),
            Self::Warps8Of128Columns => Some((Warps(8), 128)),
            Self::Warps8Of256Columns => Some((Warps(8), 256)),
            Self::Warps16Of128Columns => Some((Warps(16), 128)),
            Self::Warps16Of256Columns => Some((Warps(16), 256)),
            _ => None,
        }
    }

    /// The way of blocks of `warps` warps that take `columns` columns at a time.
    pub(super) fn of_block(warps: Warps, columns: usize) -> Self {
        let is = |way: &Self| way.block() == Some((warps, columns));
        (Self::BLOCKS.into_iter().find(is)).expect("a way for the blocks of a backend")
    }

    /// How many tokens it takes at once, where that is not all of them.
    pub(crate) const fn at_once(self) -> Option<TokenCount> {
        match self {
            Self::Tokens512 => Some(TokenCount(512)),
            Self::Tokens1024 => Some(TokenCount(1024)),
            Self::Tokens2048 => Some(TokenCount(2048)),
            Self::Tokens4096 => Some(TokenCount(4096)),
            _ => None,
        }
    }

    /// The way of blocks of up to `most` warps.
    pub(super) fn of_most_warps(most: Warps) -> Self {
        let is = |way: &Self| way.most_warps() == Some(most);
        (Self::MOST_WARPS.into_iter().find(is)).expect("a way for the most warps of a backend")
    }
}

impl Choice {
    /// Of a shared expert whose last matrix is `down`, beside `picks` of `experts`.
    pub(crate) fn shared_expert(down: &GpuMatrix, experts: usize, picks: usize) -> Self {
        let [experts, picks] =
            [experts, picks].map(|count| u32::try_from(count).expect("experts fit in u32"));
        Self::SharedExpert {
            kind: down.kind,
            rows: down.rows.unsigned_abs(),
            columns: down.cols.unsigned_abs(),
            experts,
            picks,
        }
    }

    /// Of the blocks in a layer whose shared expert's last matrix is `down`, beside `picks` of `experts`.
    pub(super) fn blocks_beside(down: &GpuMatrix, experts: usize, picks: usize) -> Self {
        let [experts, picks] =
            [experts, picks].map(|count| u32::try_from(count).expect("experts fit in u32"));
        Self::BlocksBeside {
            kind: down.kind,
            rows: down.rows.unsigned_abs(),
            columns: down.cols.unsigned_abs(),
            experts,
            picks,
        }
    }

    /// Of the work that a few tokens' layer with `router` forks.
    pub(crate) fn forked_work(router: &GpuMatrix) -> Self {
        Self::ForkedWork {
            kind: router.kind,
            rows: router.rows.unsigned_abs(),
            columns: router.cols.unsigned_abs(),
        }
    }

    /// Of many tokens' routes by `router`.
    pub(crate) fn many_routes(router: &GpuMatrix) -> Self {
        Self::ManyRoutes {
            kind: router.kind,
            rows: router.rows.unsigned_abs(),
            columns: router.cols.unsigned_abs(),
        }
    }

    /// The choice whose launches this one's are part of, and its way that has them, where that is another than before any
    /// was timed.
    const fn part_of(&self) -> Option<(Self, Way)> {
        match *self {
            Self::PromptBlocks {
                kind,
                rows,
                columns,
                halves,
                experts: Some(way),
            } => {
                let experts = Self::PromptExperts {
                    kind,
                    rows,
                    columns,
                    halves,
                };
                Some((experts, way))
            }
            _ => None,
        }
    }

    /// The ways that some GPU has kernels for.
    pub(super) const fn ways(&self) -> &'static [Way] {
        match self {
            Self::FewTokens { .. } => &[Way::WarpARow, Way::Spread, Way::InBulk],
            Self::SpreadBlocks { .. } | Self::BlocksBeside { .. } => &Way::MOST_WARPS,
            Self::FirstChunk { .. } => &Way::FIRST_CHUNK,
            Self::SpreadLoads { .. } => &[Way::ByWords, Way::By8Bytes],
            Self::StreamRead { .. } => &[
                Way::ByRows,
                Way::ByRowsInTwos,
                Way::ByColumns,
                Way::InCluster,
                Way::Routed,
                Way::Apart,
            ],
            Self::SharedExpert { .. } => &[Way::WithRouter, Way::WithRoute],
            Self::PickedRows { .. } => &[
                Way::Spread,
                Way::WarpARow,
                Way::Packed,
                Way::PackedTwice,
                Way::PackedAsSeveral,
                Way::PackedTwiceAsSeveral,
                Way::PackedBy16Bytes,
                Way::PackedTwiceBy16Bytes,
                Way::InBulk,
                Way::WholeTable,
            ],
            Self::MixedPicks { .. } => &[Way::Packed, Way::PackedTwice],
            Self::FloatRows { .. } => &[
                Way::WarpARow,
                Way::FewTokensAWarp,
                Way::ATokenABlock,
                Way::FourTokensABlock,
                Way::HalfBlocks,
                Way::StepsAheadInHalfBlocks,
                Way::TwoRowsTwoTokens,
                Way::TwoRowsFourTokens,
                Way::FourRowsEightTokens,
                Way::TilesInOrder,
                Way::StepsAhead,
                Way::LongStepsAhead,
            ],
            Self::LongProducts { .. } => &[Way::Tiles, Way::DecodedToF16, Way::DecodedToFp8],
            Self::StqProducts { .. } => &[Way::Tiles, Way::DecodedToFp8],
            Self::TileGroups { .. } => &[Way::GroupsOf8, Way::GroupsOf2, Way::GroupsOf32],
            Self::PartsOrder { .. } => &[Way::PartsApart, Way::PartsInTurn],
            Self::PromptExperts { .. } => &[
                Way::SpreadFirst,
                Way::UpTo8Tokens,
                Way::UpTo16Tokens,
                Way::UpTo32Tokens,
                Way::PiecesOf16Tokens,
                Way::PiecesOf32Tokens,
            ],
            Self::PromptExpertsInFp8 { .. } => {
                &[Way::Tiles, Way::PiecesOf16Tokens, Way::PiecesOf32Tokens]
            }
            Self::PromptBlocks { .. } => &Way::BLOCKS,
            Self::StreamWrite { .. } => &[
                Way::Apart,
                Way::Together,
                Way::TogetherInParts,
                Way::InCluster,
            ],
            Self::ReadOfMany { .. } => &[Way::RoundedWithRows, Way::RoundedAfter],
            Self::TokensOfARead { .. } => &[
                Way::AllTokens,
                Way::Tokens512,
                Way::Tokens1024,
                Way::Tokens2048,
                Way::Tokens4096,
            ],
            Self::SummedStreams { .. } => &[Way::StepsAhead, Way::StepByStep],
            Self::StreamMix { .. } => &[Way::StreamsAhead, Way::StreamsInTurn],
            Self::HalfNorms { .. } => &[Way::WeightsFirst, Way::WeightsAfter],
            Self::MergedSlices { .. } => &[Way::Apart, Way::InCluster],
            Self::LikeliestToken { .. }
            | Self::LikeliestCandidate { .. }
            | Self::PickedKeys { .. }
            | Self::NearKeys { .. }
            | Self::KeptBlocks { .. }
            | Self::IndexKeys { .. }
            | Self::DeltaSteps { .. } => &[Way::Spread, Way::InCluster],
            Self::ForkedWork { .. } => &[Way::OneAside, Way::AllAside],
            Self::ManyRoutes { .. } => &[Way::FromF16, Way::FromF32],
        }
    }
}

/// A choice for `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct ChoiceFor {
    #[serde(flatten)]
    pub choice: Choice,
    pub tokens: TokenCount,
}

/// What the ways of a choice took, the one before any was timed first, and the one that its launches take since.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TimedChoice {
    #[serde(flatten)]
    pub compared: Compared<ChoiceFor, Way>,
    pub takes: Way,
}

/// What was timed of a choice for a count of tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ranked {
    pub tokens: TokenCount,
    /// The ways from the soonest on.
    pub ways: Vec<Way>,
    /// The way that launches took before, by a rule that also tells it for the counts of tokens after this one.
    pub begun: Way,
}

impl Ranked {
    /// The soonest way of those that `runs` tells of, none where the rule names it.
    fn soonest(&self, runs: impl Fn(Way) -> bool) -> Option<Way> {
        let mut ways = self.ways.iter().copied();
        ways.find(|&way| way == self.begun || runs(way))
            .filter(|&way| way != self.begun)
    }
}

/// What is known of a choice for a count of tokens.
#[derive(Clone, Debug)]
struct Known {
    /// None where no pass could time it.
    ranked: Option<Ranked>,
    tokens: TokenCount,
}

/// What a GPU knows of its choices.
#[derive(Default)]
pub(super) struct Choices {
    /// By the count of tokens, the fewest first.
    known: BTreeMap<Choice, Vec<Known>>,
    /// The choices whose launches take the ways that they took before any was timed.
    held_back: BTreeSet<ChoiceFor>,
    /// The most warps of the blocks of launches that spread rows, in work that chooses them for all of these.
    most_warps: Option<Warps>,
    trial: Option<Trial>,
    compared: Vec<Compared<ChoiceFor, Way>>,
}

/// Passes in which the ways of choices take turns.
#[derive(Default)]
struct Trial {
    /// Whether a pass of it is under way.
    runs: bool,
    races: Vec<Race>,
    /// The place of each among the races.
    places: BTreeMap<ChoiceFor, usize>,
    /// The launches timed in the pass under way: their race, and the events around them.
    timed: Vec<(usize, [Arc<Event>; 2])>,
    /// Races whose launches are under way, the innermost last.
    open: Vec<usize>,
    /// Events for the passes, and how many the one under way has used.
    events: Vec<Arc<Event>>,
    used: usize,
}

/// The ways of a choice as they are timed.
#[derive(Clone, Debug)]
struct Race {
    of: ChoiceFor,
    /// The way that launches take without a time first.
    ways: Vec<Way>,
    turns: Turns,
    /// Its launches in the latest pass that timed them.
    launches: u32,
    /// Whether launches of a choice still under way ran within its own in this pass.
    disturbed: bool,
}

impl Race {
    /// The way of the pass under way, none once all are timed.
    fn way(&self) -> Option<Way> {
        self.turns.next().map(|place| self.ways[place])
    }

    /// The way that launches take in the pass under way: the soonest once all are timed.
    fn taken(&self) -> Way {
        self.way()
            .unwrap_or_else(|| self.ways[self.turns.ranked()[0]])
    }
}

/// What was found in a trial of passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The choices timed.
    pub timed: usize,
    /// Those of them whose launches take another way from now on, as far as passes can tell what that saves.
    pub changed: Vec<Changed>,
}

/// A choice whose launches take another way since they were timed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Changed {
    pub of: ChoiceFor,
    /// What that saves in a pass, by their own times.
    pub saves: Duration,
}

/// A launch whose way is chosen, or several in a row.
#[must_use = "its end is timed in a trial"]
#[derive(Debug)]
pub(crate) struct Begun {
    pub(crate) way: Way,
    /// Its race, and the event at its start.
    timed: Option<(usize, Arc<Event>)>,
}

impl Choices {
    /// The way of launches of `of` that take `begun` by a rule, as far as known, of those that `runs` tells of.
    fn way(&self, of: ChoiceFor, begun: Way, runs: impl Fn(Way) -> bool) -> Way {
        if self.held_back.contains(&of) {
            return begun;
        }
        (self.ranked(of))
            .and_then(|ranked| ranked.soonest(runs))
            .unwrap_or(begun)
    }

    /// The ways of `of` as timed for its tokens, or else for the next fewer ones that a pass was to time.
    fn ranked(&self, of: ChoiceFor) -> Option<&Ranked> {
        let all = self.known.get(&of.choice)?;
        let after = all.partition_point(|known| known.tokens <= of.tokens);
        all[..after].last()?.ranked.as_ref()
    }

    /// Whether passes can tell what `of` saves: its launches run in the way taken of the choice that they are part of,
    /// or in the one before.
    fn shows(&self, of: ChoiceFor) -> bool {
        let tokens = of.tokens;
        of.choice.part_of().is_none_or(|(choice, way)| {
            let around = self.ranked(ChoiceFor { choice, tokens });
            around.is_some_and(|around| around.ways.first() == Some(&way))
        })
    }

    /// Whether the ways of `of` were timed for its tokens or more than half as many, or may be in the pass under way.
    fn times(&self, of: ChoiceFor) -> bool {
        let mut known = self.known.get(&of.choice).into_iter().flatten();
        self.trial.as_ref().is_some_and(|trial| trial.runs)
            || known.any(|known| {
                let near = known.tokens <= of.tokens && of.tokens.0 / 2 < known.tokens.0;
                near && known.ranked.is_some()
            })
    }

    /// The race of `of` in the trial under way, unless all its ways were timed.
    fn race(&mut self, of: ChoiceFor, begun: Way, runs: impl Fn(Way) -> bool) -> Option<usize> {
        let trial = self.trial.as_mut().filter(|trial| trial.runs)?;
        if let Some(&at) = trial.places.get(&of) {
            return Some(at);
        }
        let known = (self.known.get(&of.choice).into_iter().flatten())
            .find(|known| known.tokens == of.tokens);
        if known.is_some_and(|known| {
            (known.ranked.as_ref()).is_none_or(|ranked| !lacks(&of.choice, ranked, begun, &runs))
        }) {
            return None;
        }
        let others = of.choice.ways().iter().copied();
        let others = others.filter(|&way| way != begun && runs(way));
        let ways: Vec<Way> = [begun].into_iter().chain(others).collect();
        let at = trial.races.len();
        let turns = Turns::new(ways.len(), at as u64);
        trial.places.insert(of, at);
        trial.races.push(Race {
            of,
            ways,
            turns,
            launches: 0,
            disturbed: false,
        });
        Some(at)
    }

    /// The way that launches of `of` take now, and their race while its ways are still to be timed.
    fn now(
        &mut self,
        of: ChoiceFor,
        begun: Way,
        runs: impl Fn(Way) -> bool,
    ) -> (Way, Option<usize>) {
        let raced = self.race(of, begun, &runs);
        let race = raced.and_then(|at| Some((at, self.trial.as_ref()?.races.get(at)?)));
        match race {
            Some((at, race)) => (race.taken(), race.way().map(|_| at)),
            None => (self.way(of, begun, runs), None),
        }
    }

    /// Takes what was timed before of `choice`.
    fn know(&mut self, choice: Choice, ranked: impl IntoIterator<Item = Ranked>) {
        for ranked in ranked {
            let tokens = ranked.tokens;
            self.learn(ChoiceFor { choice, tokens }, Some(ranked));
        }
    }

    /// Keeps `ranked` of `of` in place of what was known.
    fn learn(&mut self, of: ChoiceFor, ranked: Option<Ranked>) {
        let ChoiceFor { choice, tokens } = of;
        let all = self.known.entry(choice).or_default();
        let at = all.partition_point(|known| known.tokens < tokens);
        if all.get(at).is_some_and(|known| known.tokens == tokens) {
            all.remove(at);
        }
        all.insert(at, Known { ranked, tokens });
    }

    /// Has the race at `at` learn that its `launches` of the pass took `time` each.
    fn time(&mut self, at: usize, launches: u32, time: Duration) {
        if let Some(race) = (self.trial.as_mut()).and_then(|trial| trial.races.get_mut(at)) {
            race.launches = launches;
            race.turns.learn(time);
        }
    }

    /// Ends the trial: what its races found is known from now on, and a race cut short leaves its choice as it was.
    fn end_trial(&mut self) -> Found {
        let mut found = Found::default();
        let trial = self.trial.take();
        for race in trial.into_iter().flat_map(|trial| trial.races) {
            let Race {
                of,
                ways,
                turns,
                launches,
                ..
            } = race;
            if turns.next().is_some() {
                self.learn(of, None);
                continue;
            }
            let places = turns.ranked();
            let ranked = Ranked {
                tokens: of.tokens,
                ways: places.iter().map(|&place| ways[place]).collect(),
                begun: ways[0],
            };
            found.timed += 1;
            if places[0] != 0 {
                let [before, now] = [0, places[0]].map(|place| turns.typical(place).0);
                let saves = Duration::from_secs_f64((before - now).max(0.0) / 1e3) * launches;
                found.changed.push(Changed { of, saves });
            }
            self.learn(of, Some(ranked));
            let told = ways.iter().enumerate().map(|(place, &way)| WayTimes {
                way,
                milliseconds: turns.times(place).collect(),
            });
            let compared = Compared {
                of,
                ways: told.collect(),
            };
            tracing::debug!("timed {compared:?}");
            self.compared.push(compared);
        }
        found.changed.retain(|changed| self.shows(changed.of));
        found
    }

    /// Drops the trial, whose times teach nothing: launches go as they did before it.
    fn drop_trial(&mut self) {
        self.trial = None;
        self.held_back.clear();
    }

    /// Has the launches of `of` take the way that they began with, for the next start to time.
    fn leave_untimed(&mut self, of: ChoiceFor) {
        self.learn(of, None);
    }

    /// Has the launches of `of` take the way that they began with, as passes were slower with the soonest.
    fn take_back(&mut self, of: ChoiceFor) {
        let known = (self.known.get_mut(&of.choice).into_iter().flatten())
            .find(|known| known.tokens == of.tokens);
        if let Some(ranked) = known.and_then(|known| known.ranked.as_mut()) {
            let begun = ranked.begun;
            ranked.ways.retain(|&way| way != begun);
            ranked.ways.insert(0, begun);
        }
    }

    /// All that was timed, here or before.
    fn all(&self) -> BTreeMap<Choice, Vec<Ranked>> {
        let ranked = |known: &Vec<Known>| -> Vec<Ranked> {
            known
                .iter()
                .filter_map(|known| known.ranked.clone())
                .collect()
        };
        let all = self
            .known
            .iter()
            .map(|(choice, known)| (*choice, ranked(known)));
        all.filter(|(_, ranked)| !ranked.is_empty()).collect()
    }
}

/// Whether a way of `choice` that `runs` tells of, or `begun`, is missing among those `ranked`.
fn lacks(choice: &Choice, ranked: &Ranked, begun: Way, runs: impl Fn(Way) -> bool) -> bool {
    let mut ways = choice.ways().iter();
    ways.any(|&way| (way == begun || runs(way)) && !ranked.ways.contains(&way))
}

impl Trial {
    /// The next event of the pass under way.
    fn event(
        &mut self,
        make: impl FnOnce() -> Result<Event, GpuError>,
    ) -> Result<Arc<Event>, GpuError> {
        if self.used == self.events.len() {
            self.events.push(Arc::new(make()?));
        }
        self.used += 1;
        Ok(Arc::clone(&self.events[self.used - 1]))
    }

    /// Begins launches of the race at `at`; those that they are part of are timed once this race is done.
    fn open(&mut self, at: usize) {
        for &outer in &self.open {
            self.races[outer].disturbed = true;
        }
        self.open.push(at);
    }

    /// Ends launches of the race at `at`.
    fn close(&mut self, at: usize) {
        if let Some(place) = self.open.iter().rposition(|&open| open == at) {
            self.open.remove(place);
        }
    }
}

impl Gpu {
    /// Runs `work` by the way that launches of `choice` with `tokens` tokens take: the soonest as timed, of those that
    /// `runs` tells of, and until then `begun`. All of them give the same bits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it in a trial, and `work`'s own errors.
    pub(crate) fn choose<T>(
        &self,
        choice: Choice,
        tokens: usize,
        begun: Way,
        runs: impl Fn(Way) -> bool,
        work: impl FnOnce(Way) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let begun = self.begin(choice, tokens, begun, runs)?;
        let done = work(begun.way)?;
        self.end(begun)?;
        Ok(done)
    }

    /// The way that launches take now as [`Gpu::choose`] says.
    pub(crate) fn way(
        &self,
        choice: Choice,
        tokens: usize,
        begun: Way,
        runs: impl Fn(Way) -> bool,
    ) -> Way {
        let mut others = choice.ways().iter();
        if !others.any(|&way| way != begun && runs(way)) {
            return begun;
        }
        let of = ChoiceFor {
            choice,
            tokens: TokenCount::of(tokens),
        };
        self.choices().now(of, begun, runs).0
    }

    /// Whether the ways of `choice` were timed for `tokens` tokens or more than half as many, or may be in the pass under
    /// way.
    pub(super) fn times(&self, choice: Choice, tokens: usize) -> bool {
        let tokens = TokenCount::of(tokens);
        self.choices().times(ChoiceFor { choice, tokens })
    }

    /// Begins launches as [`Gpu::choose`] does, up to [`Gpu::end`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time them in a trial.
    pub(crate) fn begin(
        &self,
        choice: Choice,
        tokens: usize,
        begun: Way,
        runs: impl Fn(Way) -> bool,
    ) -> Result<Begun, GpuError> {
        let mut others = choice.ways().iter();
        if !others.any(|&way| way != begun && runs(way)) {
            return Ok(Begun {
                way: begun,
                timed: None,
            });
        }
        let of = ChoiceFor {
            choice,
            tokens: TokenCount::of(tokens),
        };
        let mut choices = self.choices();
        // Events take time of the launches around them, so only launches whose ways are yet to be timed queue any.
        let (way, race) = choices.now(of, begun, runs);
        let Some(at) = race else {
            return Ok(Begun { way, timed: None });
        };
        let trial = choices.trial.as_mut().expect("a race in a trial");
        trial.open(at);
        let start = trial.event(|| self.stream.event(TIMED))?;
        drop(choices);
        self.note(&start)?;
        Ok(Begun {
            way,
            timed: Some((at, start)),
        })
    }

    /// Ends the launches that `begun` began.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time them in a trial.
    pub(crate) fn end(&self, begun: Begun) -> Result<(), GpuError> {
        let Some((at, start)) = begun.timed else {
            return Ok(());
        };
        let mut choices = self.choices();
        let Some(trial) = choices.trial.as_mut().filter(|trial| trial.runs) else {
            return Ok(());
        };
        trial.close(at);
        let end = trial.event(|| self.stream.event(TIMED))?;
        trial.timed.push((at, [start, Arc::clone(&end)]));
        drop(choices);
        self.note(&end)
    }

    /// The most warps of the blocks of launches that spread rows, in work that chooses them for all of these.
    pub(super) fn chosen_warps(&self) -> Option<Warps> {
        self.choices().most_warps
    }

    /// Sets what [`Gpu::chosen_warps`] gives, and gives what it gave.
    pub(super) fn choose_warps(&self, most: Option<Warps>) -> Option<Warps> {
        mem::replace(&mut self.choices().most_warps, most)
    }

    /// Has the GPU note the time when it gets to `event`, in the work queued or captured now.
    fn note(&self, event: &Event) -> Result<(), GpuError> {
        if self.is_capturing() {
            self.stream.record_captured(event)
        } else {
            event.record(&self.stream)
        }
    }

    /// Begins the next pass of a trial, whose launches time their ways up to [`Gpu::end_pass`].
    pub(crate) fn begin_pass(&self) {
        let mut choices = self.choices();
        let trial = choices.trial.get_or_insert_default();
        // A pass that failed left its launches here.
        (trial.runs, trial.used) = (true, 0);
        trial.timed.clear();
        trial.open.clear();
    }

    /// Ends a pass of a trial, learns its launches' times where they are to be `learned`, and gives how many choices
    /// are still to be timed.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU could not do the pass.
    pub(crate) fn end_pass(&self, learned: bool) -> Result<usize, GpuError> {
        self.synchronize()?;
        let mut choices = self.choices();
        let Some(trial) = &mut choices.trial else {
            return Ok(0);
        };
        let mut sums = vec![(0.0, 0_u32); trial.races.len()];
        for (at, [start, end]) in trial.timed.drain(..) {
            let (sum, launches) = &mut sums[at];
            *sum += f64::from(start.elapsed_ms(&end)?);
            *launches += 1;
        }
        trial.runs = false;
        for (at, (sum, launches)) in sums.into_iter().enumerate() {
            let disturbed = (choices.trial.as_mut())
                .is_some_and(|trial| mem::take(&mut trial.races[at].disturbed));
            if learned && launches > 0 && !disturbed {
                let time = Duration::from_secs_f64(sum / f64::from(launches) / 1e3);
                choices.time(at, launches, time);
            }
        }
        let races = choices.trial.iter().flat_map(|trial| &trial.races);
        Ok(races.filter(|race| race.way().is_some()).count())
    }

    /// Ends the trial, by whose times launches go from now on.
    pub(crate) fn end_trial(&self) -> Found {
        self.choices().end_trial()
    }

    /// Drops a trial that cannot go on, also within a pass that failed: its launches go as they did before it.
    pub(crate) fn drop_trial(&self) {
        // Work of a failed pass may still be to reach the trial's events.
        if let Err(err) = self.synchronize() {
            tracing::debug!("GPU {} failed in a trial: {err}", self.ordinal());
        }
        self.choices().drop_trial();
    }

    /// Has the launches of `of` take the way that they began with, for the next start to time.
    pub(crate) fn leave_untimed(&self, of: ChoiceFor) {
        self.choices().leave_untimed(of);
    }

    /// Has the launches of `held_back` take the ways that they took before any was timed, and all others those timed.
    pub(crate) fn hold_back(&self, held_back: BTreeSet<ChoiceFor>) {
        self.choices().held_back = held_back;
    }

    /// Has the launches of `of` take the way that they began with again.
    pub(crate) fn take_back(&self, of: ChoiceFor) {
        self.choices().take_back(of);
    }

    /// Takes what was timed on a GPU like this one before.
    pub fn know_choices(&self, known: impl IntoIterator<Item = (Choice, Vec<Ranked>)>) {
        let mut choices = self.choices();
        for (choice, ranked) in known {
            choices.know(choice, ranked);
        }
    }

    /// What was timed of every choice, here or before.
    #[must_use]
    pub fn known_choices(&self) -> BTreeMap<Choice, Vec<Ranked>> {
        self.choices().all()
    }

    /// What each way took that was timed since the GPU was opened.
    #[must_use]
    pub fn compared_choices(&self) -> Vec<TimedChoice> {
        let choices = self.choices();
        let timed = choices.compared.iter().map(|compared| TimedChoice {
            takes: choices.way(compared.of, compared.ways[0].way, |_| true),
            compared: compared.clone(),
        });
        timed.collect()
    }

    fn choices(&self) -> MutexGuard<'_, Choices> {
        self.choices.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
