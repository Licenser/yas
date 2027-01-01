//! An architecture whose launches go by some settings at other values than its own, as a run holds them.

#[cfg(feature = "resized-kernels")]
use super::Sizes;
use super::{
    AttendHeld, AttendLatent, AttendWide, Attention, AttentionShared, Backend, BulkRows, Clustered,
    Common, Counts, DeepSeek, Delta, DeltaMany, DeltaNet, ExpertsFew, Fp8, Heads, Index, IndexWide,
    Many, ManyReads, ManyRoutes, OneTokenRows, PickedTokens, Product, Qwen4, ReadShape, Reads,
    RowShare, Rows, ScoreBlock, Stq, TileSums, Vision, Warps, WriteReads,
};
use crate::gpu::{At, Bytes, Case, Held, Setting, TimedOn};
use crate::kernels::Entry;
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use std::ops::Range;

/// The backend `of` with settings `held`.
pub(crate) struct Holding {
    of: &'static dyn Backend,
    held: Vec<Held>,
    #[cfg(feature = "resized-kernels")]
    sizes: Option<Sizes>,
}

impl Holding {
    /// `of` with `held`, of which the last at a setting holds.
    pub(crate) fn new(of: &'static dyn Backend, held: &[Held]) -> Self {
        Self {
            of,
            held: held.to_vec(),
            #[cfg(feature = "resized-kernels")]
            sizes: None,
        }
    }

    /// The backend for the kernels of the build with `sizes`.
    #[cfg(feature = "resized-kernels")]
    pub(crate) fn with_sizes(self, sizes: Sizes) -> Self {
        let sizes = Some(sizes);
        Self { sizes, ..self }
    }

    /// Where `setting` is held, if it is.
    fn at(&self, setting: Setting) -> Option<At> {
        let held = self.held.iter().rfind(|held| held.setting == setting);
        held.map(|held| held.at)
    }

    /// The count that `setting` is held at, if it is, for which `off` stands where no launch takes what it is about.
    fn count(&self, setting: Setting, off: u32) -> Option<u32> {
        self.at(setting).map(|at| at.count_or(off))
    }

    /// Whether `setting` is held where no launch takes what it is about.
    fn is_off(&self, setting: Setting) -> bool {
        self.at(setting) == Some(At::Off)
    }
}

/// The functions that give what the backend gives.
macro_rules! as_before {
    ($(fn $name:ident($($arg:ident: $of:ty),*) -> $gives:ty;)+) => {
        $(fn $name(&self, $($arg: $of),*) -> $gives {
            self.of.$name($($arg),*)
        })+
    };
}

impl Backend for Holding {
    fn product(&self, kind: WeightType) -> Product {
        let mut product = self.of.product(kind);
        let held = self.count(Setting::DecodeAMatrixToF16Once, u32::MAX);
        if let (Many::Decoded { from, .. }, Some(held)) = (product.many_mut(), held) {
            *from = held as usize;
        }
        product
    }

    fn counts(&self) -> Counts {
        let own = self.of.counts();
        let sized = |setting, off, else_at| {
            self.count(setting, off)
                .map_or(else_at, |count| count as usize)
        };
        let warps = self.count(Setting::LeastWarpsOfSpreadRows, 1);
        let blocks = self.count(Setting::BlocksOfPicksBesideLongerWork, 1);
        Counts {
            tiled_from: sized(Setting::MultiplyFloatsInTiles, u32::MAX, own.tiled_from),
            // TODO: try more than 48 once passes count the memory of more parts: 48 still gained on 24 (A40).
            split_blocks: (self.count(Setting::SplitAMatrixByColumns, 1))
                .unwrap_or(own.split_blocks),
            least_warps: warps.map_or(own.least_warps, Warps),
            blocks_beside: blocks.unwrap_or(own.blocks_beside),
            index_few_tokens: sized(Setting::IndexScoresATokenAtATime, 0, own.index_few_tokens),
            splits: sized(Setting::AttendOverSharedRows, 0, own.splits),
            float_tiles: sized(Setting::TilesOfFloatsAMultiprocessor, 1, own.float_tiles),
            stq_decoded_from: sized(
                Setting::DecodeStqMatricesOnce,
                u32::MAX,
                own.stq_decoded_from,
            ),
            starts_from: match self.at(Setting::StartKernelsBesideThoseBefore) {
                Some(At::Count(from)) => Some(from as usize),
                _ => own.starts_from,
            },
            #[cfg(feature = "resized-kernels")]
            bulk: (self.sizes).map_or(own.bulk, |sizes| sizes.bulk(own.bulk)),
            #[cfg(not(feature = "resized-kernels"))]
            bulk: own.bulk,
        }
    }

    fn attend_eight(&self) -> Option<[Entry; 2]> {
        let off = self.is_off(Setting::AttendWithEightHeadsAKey);
        self.of.attend_eight().filter(|_| !off)
    }

    fn attend_held(&self) -> Option<AttendHeld> {
        let own = self.of.attend_held()?;
        match self.at(Setting::AttendWithQueriesInRegisters) {
            None => Some(own),
            Some(At::Off) => None,
            Some(At::Count(past)) => Some(AttendHeld {
                past: [[past as usize; 2]; 2],
                ..own
            }),
        }
    }

    fn delta_many(&self, net: DeltaNet) -> DeltaMany {
        let mut many = self.of.delta_many(net);
        match (&mut many, self.at(Setting::DeltaNetInChunks)) {
            (_, Some(At::Off)) => return DeltaMany::Steps,
            (DeltaMany::Chunks(chunks), Some(At::Count(from))) => chunks.from = from as usize,
            _ => {}
        }
        many
    }

    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount {
        let held = self.count(Setting::TakeADeltaNetBackInTheNextScan, 0);
        held.map_or_else(|| self.of.delta_scans_back(net), TokenCount)
    }

    fn attend_wide(&self) -> AttendWide {
        if self.is_off(Setting::AttendInWideTiles) {
            AttendWide::Parts
        } else {
            self.of.attend_wide()
        }
    }

    fn index_wide(&self) -> IndexWide {
        if self.is_off(Setting::ScoreWideIndexKeysInTiles) {
            return IndexWide::Scores;
        }
        let mut wide = self.of.index_wide();
        let held = self.count(Setting::PickIndexKeysFromF16Scores, u32::MAX);
        if let (IndexWide::Tiles { near_from, .. }, Some(held)) = (&mut wide, held) {
            near_from.tokens = held as usize;
        }
        wide
    }

    fn score_block(&self) -> ScoreBlock {
        let own = self.of.score_block();
        #[cfg(feature = "resized-kernels")]
        let own = self.sizes.map_or(own, |sizes| sizes.score_block(own));
        own
    }

    fn fp8(&self) -> Option<Fp8> {
        let own = self.of.fp8();
        #[cfg(feature = "resized-kernels")]
        let own = own.map(|own| self.sizes.map_or(own, |sizes| sizes.fp8(own)));
        own
    }

    fn starts_dependents(&self) -> bool {
        self.of.starts_dependents() && !self.is_off(Setting::StartKernelsBesideThoseBefore)
    }

    fn updates_graphs(&self) -> bool {
        self.of.updates_graphs() && !self.is_off(Setting::UpdateGraphsOfCapturedWork)
    }

    fn forks_all_aside(&self) -> bool {
        self.of.forks_all_aside() && !self.is_off(Setting::RunAllForkedWorkAside)
    }

    as_before! {
        fn common() -> Common;
        fn kept_tokens() -> usize;
        fn spread_warps(kind: WeightType, cols: usize) -> Warps;
        fn read_once_from() -> Bytes;
        fn streams_apart() -> Range<Bytes>;
        fn row_share() -> RowShare;
        fn one_token_rows() -> OneTokenRows;
        fn joined_in_parts() -> Bytes;
        fn picked_tokens(kind: WeightType) -> PickedTokens;
        fn experts_few(kind: WeightType) -> Option<ExpertsFew>;
        fn experts_few_halves(kind: WeightType) -> Option<ExpertsFew>;
        fn rows() -> Rows;
        fn heads() -> Heads;
        fn index() -> Index;
        fn attention() -> Attention;
        fn attention_shared() -> AttentionShared;
        fn delta() -> Delta;
        fn deepseek() -> DeepSeek;
        fn attend_latent() -> AttendLatent;
        fn qwen4() -> Qwen4;
        fn vision() -> Vision;
        fn stq() -> Stq;
        fn tile_sums(code: Code) -> TileSums;
        fn clustered() -> Option<Clustered>;
        fn in_bulk(kind: WeightType) -> Option<BulkRows>;
        fn many_routes() -> ManyRoutes;
        fn many_reads() -> &'static [ManyReads];
        fn write_reads() -> &'static [(ReadShape, WeightType, WriteReads)];
        fn reads() -> &'static [(ReadShape, WeightType, Reads)];
        fn timed_on(setting: Setting, kind: Option<WeightType>, case: Option<Case>) -> Option<TimedOn>;
    }
}
