//! What each GPU architecture runs for every operation: a form of its own, or one of an earlier
//! architecture by name.

#[cfg(feature = "cuda")]
mod ada;
#[cfg(feature = "cuda")]
mod ampere;
#[cfg(feature = "cuda")]
mod blackwell;
mod held;
#[cfg(feature = "arc")]
mod opencl;
#[cfg(feature = "amd")]
mod rdna;
#[cfg(feature = "resized-kernels")]
mod sizes;
#[cfg(test)]
mod tests;
#[cfg(feature = "cuda")]
mod turing;

#[cfg(feature = "cuda")]
pub(crate) use ada::Ada;
#[cfg(feature = "cuda")]
pub(crate) use ampere::Ampere;
#[cfg(feature = "cuda")]
pub(crate) use blackwell::Blackwell;
pub(crate) use held::Holding;
#[cfg(feature = "arc")]
pub(crate) use opencl::{OpenCl, Xe2};
#[cfg(feature = "amd")]
pub(crate) use rdna::{Rdna3, Rdna4};
#[cfg(feature = "resized-kernels")]
pub use sizes::Sizes;
#[cfg(feature = "cuda")]
pub(crate) use turing::Turing;

use crate::gpu::{Bytes, Case, Setting, TimedOn};
use crate::kernels::Entry;
use crate::quant::WeightType;
use crate::quant::stq::Code;
use crate::tokens::TokenCount;
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// `count` kibibytes.
const fn kib(count: usize) -> Bytes {
    Bytes(count << 10)
}

/// An architecture of GPUs, with the kernels it runs for each operation.
pub(crate) trait Backend: Sync {
    /// What multiplies matrices of `kind`.
    fn product(&self, kind: WeightType) -> Product;

    /// Whether launches that would take tiles can multiply matrices of some type in f16.
    fn leaves_tiles(&self) -> bool {
        WeightType::ALL.iter().any(|&kind| {
            let product = self.product(kind);
            matches!(product.many(), Many::Decoded { tiled_from, .. } if tiled_from.is_some())
        })
    }

    /// The kernels beside the products, for matrices of any type.
    fn common(&self) -> Common;

    /// The most tokens a warp to each row multiplies no later than the kernels of [`Few`], of one
    /// matrix or of several in a launch: the choice until a GPU has timed its own launches.
    fn kept_tokens(&self) -> usize;

    /// The most warps of a block of [`Few`]'s kernels without tables for rows of `kind` with `cols` columns.
    fn spread_warps(&self, kind: WeightType, cols: usize) -> Warps;

    /// The bytes of experts that a pass's tokens past the first pick on the GPU from which on reading an
    /// expert once for its picks outruns reading it for each.
    fn read_once_from(&self) -> Bytes;

    /// The bytes of a pass's residual streams between which a write takes less time before its one read than joined.
    fn streams_apart(&self) -> Range<Bytes>;

    /// How the blocks of the few-token float row kernels share a launch's tokens.
    fn row_share(&self) -> RowShare;

    /// How launches of one token's float rows begin.
    fn one_token_rows(&self) -> OneTokenRows;

    /// The most bytes that a write to residual streams and its reads touch in a launch of several blocks a token.
    fn joined_in_parts(&self) -> Bytes;

    /// Up to how many tokens each form of the kernels for picked matrices of `kind` is the faster one.
    fn picked_tokens(&self, kind: WeightType) -> PickedTokens;

    /// What multiplies a prompt's experts of `kind` with the few tokens that picked each, in int8, where
    /// that outruns the kernels of [`Backend::product`].
    fn experts_few(&self, kind: WeightType) -> Option<ExpertsFew>;

    /// [`Backend::experts_few`] in f16, for the types with [`Grouped::Halves`].
    fn experts_few_halves(&self, kind: WeightType) -> Option<ExpertsFew>;

    /// The kernels over rows that any model runs.
    fn rows(&self) -> Rows;

    /// The products of attention heads by a matrix of floats each.
    fn heads(&self) -> Heads;

    /// The lightning indexer's kernels that any model runs.
    fn index(&self) -> Index;

    /// What a block of [`Index::index_scores`] takes.
    // TODO: build kernels of other blocks, for yas to time in conversations of more keys than its passes have.
    fn score_block(&self) -> ScoreBlock;

    /// The attention over grouped heads that any model runs.
    fn attention(&self) -> Attention;

    /// What a block of each kernel of [`Backend::attention`] that attends takes.
    fn attention_shared(&self) -> AttentionShared;

    /// [`Attention::attend_groups`] and [`Attention::attend_groups_bytes`] for eight query heads to a
    /// key head, where kernels of that number outrun them.
    fn attend_eight(&self) -> Option<[Entry; 2]>;

    /// [`Attention::attend_groups`] with two blocks beside each other on a multiprocessor.
    // TODO: have yas time it and `attend_eight` in conversations of more rows than its passes have.
    fn attend_held(&self) -> Option<AttendHeld>;

    /// The delta net a token at a time.
    fn delta(&self) -> Delta;

    /// Many tokens of a delta net.
    fn delta_many(&self, net: DeltaNet) -> DeltaMany;

    /// Most tokens kept of a call through which the next scan takes `net` in less time than a launch ahead of it.
    // TODO: have yas time it, in passes after refused drafts.
    fn delta_scans_back(&self, net: DeltaNet) -> TokenCount;

    /// The kernels only `DeepSeek` runs.
    fn deepseek(&self) -> DeepSeek;

    /// Attention with heads 512 wide, in whole blocks of 32.
    fn attend_wide(&self) -> AttendWide;

    /// Multi-head latent attention, over keys that a token's heads share.
    fn attend_latent(&self) -> AttendLatent;

    /// The scores of index keys 128 wide that f16 holds.
    fn index_wide(&self) -> IndexWide;

    /// The kernels only `Qwen4` runs.
    fn qwen4(&self) -> Qwen4;

    /// The kernels of an image encoder.
    fn vision(&self) -> Vision;

    /// The products of matrices and tokens rounded to FP8, in place of those in f16, where the architecture has them.
    fn fp8(&self) -> Option<Fp8>;

    /// The steps before and after the products of matrices in STQ and EXL3.
    fn stq(&self) -> Stq;

    /// The products of matrices whose tiles are in codes like `code`.
    fn tile_sums(&self, code: Code) -> TileSums;

    /// The kernels that run in clusters of blocks, where the architecture has them.
    fn clustered(&self) -> Option<Clustered>;

    /// The kernels for a few tokens that copy the rows of a matrix of `kind` into shared memory in bulk, where the
    /// architecture has them.
    fn in_bulk(&self, kind: WeightType) -> Option<BulkRows>;

    /// Whether its kernels that wait for the kernels queued before them start while those run,
    /// launched as their dependents.
    fn starts_dependents(&self) -> bool;

    /// Whether work captured anew updates the graph of as many pieces of work.
    fn updates_graphs(&self) -> bool {
        true
    }

    /// Whether all work forked outside a capture runs aside, in place of one stretch at a time: in drafting layers, and in
    /// layers within a fork until a GPU has timed its own.
    fn forks_all_aside(&self) -> bool;

    /// The routes of many tokens by a router of floats.
    fn many_routes(&self) -> ManyRoutes;

    /// How `Qwen4` reads the streams of many tokens in f16, by how many a token has.
    fn many_reads(&self) -> &'static [ManyReads];

    /// How `Qwen4` adds a block's write to the streams as it reads them in one launch, by their
    /// shape and the type of their up projection.
    fn write_reads(&self) -> &'static [(ReadShape, WeightType, WriteReads)];

    /// How `Qwen4` reads hyper-connections in one launch, by their shape and the type of their up
    /// projection.
    fn reads(&self) -> &'static [(ReadShape, WeightType, Reads)];

    /// The counts that take the same value on every architecture.
    fn counts(&self) -> Counts {
        Counts::default()
    }

    /// The card that the value of `setting` was timed on, for `kind` and in `case` where it depends on those.
    fn timed_on(
        &self,
        setting: Setting,
        kind: Option<WeightType>,
        case: Option<Case>,
    ) -> Option<TimedOn>;
}

/// The counts at which launches change their kernel or their blocks on every architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Products of a row with a token that a multiprocessor makes, a warp a row, in the time a block of the
    /// tiled kernels takes for a tile, full or not.
    // TODO: have yas time it where products may differ slightly, as tiles add them in another order.
    pub(crate) tiled_from: usize,
    /// The blocks of a tile of tokens that a matrix split by its columns fills: with a chunk's tiles,
    /// enough to keep each multiprocessor busy.
    // TODO: time on Turing: 3,072 rows ran 14,183 tokens 12% sooner whole on a 2080 Ti; the parts set a product's bits.
    // TODO: time row tiles of fewer rows for 9 to 64 tokens: more blocks that keep every float.
    pub(crate) split_blocks: u32,
    /// The fewest warps of a block that spreads rows where the most allow them: fewer stage 8 tokens later on the
    /// GPUs timed.
    // TODO: have yas time fewer too.
    pub(crate) least_warps: Warps,
    /// Blocks of picks a multiprocessor takes beside longer work, one fewer than the kernels' `ROUNDS_AT_ONCE`.
    // TODO: have yas time it by whole passes, as it shortens the launches beside the picks.
    pub(crate) blocks_beside: u32,
    /// The longest pass that scores wide index keys a token at a time: past a quarter of the tokens that a block of
    /// several multiplies, reading each token's heads apart costs more than the empty rows.
    // TODO: have yas time it, in conversations of more keys than its passes have.
    pub(crate) index_few_tokens: usize,
    /// The parts that a token's rows are split in at most to fill the multiprocessors: where the units
    /// of `attend_shared` need no more, their fewer rows beat the splits of `attend_groups`.
    // TODO: have yas time it where products may differ slightly, as parts add up in another order.
    pub(crate) splits: usize,
    /// The tiles of floats that each multiprocessor may take before tiles of more tokens go in their place.
    pub(crate) float_tiles: usize,
    /// The least tokens of a matrix in STQ or EXL3 that is decoded before its products where some are.
    // TODO: time other counts on a Blackwell card.
    pub(crate) stq_decoded_from: usize,
    /// The blocks a multiprocessor from which a kernel starts beside those before it, else as many as fill it.
    pub(crate) starts_from: Option<usize>,
    /// What a block of [`BulkRows`] takes.
    pub(crate) bulk: BulkBlock,
}

/// What a block that copies rows in bulk takes: its threads, and the tiles whose bytes it holds or waits for at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BulkBlock {
    /// The kernels' `BULK_THREADS`.
    pub(crate) threads: u32,
    /// The kernels' `BULK_STAGES`.
    pub(crate) stages: usize,
    /// How many times the threads of a packed row its rows take at least.
    pub(crate) times: usize,
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            tiled_from: 1536,
            split_blocks: 48,
            least_warps: Warps(8),
            blocks_beside: 3,
            index_few_tokens: 8,
            splits: 3,
            float_tiles: 1,
            stq_decoded_from: 64,
            starts_from: None,
            bulk: BulkBlock {
                threads: 256,
                stages: 3,
                times: 1,
            },
        }
    }
}

/// A count of warps, of 32 threads each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Warps(pub(crate) u32);

impl Warps {
    /// Their threads.
    pub(crate) const fn threads(self) -> u32 {
        self.0 * 32
    }
}

/// What a block of [`Index::index_scores`] takes: keys, tokens, and bytes of shared memory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScoreBlock {
    pub(crate) keys: usize,
    pub(crate) tokens: usize,
    pub(crate) shared: u32,
}

#[cfg(feature = "warps")]
impl ScoreBlock {
    /// That of the kernels' `index_scores_block`: two tiles of its keys and two of its tokens' four
    /// heads, 32 columns each.
    const CUDA: Self = Self::of(128, 32);

    /// That of a build of the kernels whose blocks take `keys` keys and `tokens` tokens.
    const fn of(keys: u32, tokens: u32) -> Self {
        Self {
            keys: keys as usize,
            tokens: tokens as usize,
            shared: 2 * (keys + tokens * 4) * 32 * 4,
        }
    }
}

/// Bytes of shared memory that a block of the attention over grouped heads takes, over rows in f16
/// and in 8 bits alike.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionShared {
    /// Of [`Attention::attend_groups`].
    pub(crate) groups: u32,
    /// Of [`Attention::attend_lists`] and [`Attention::attend_lists_few`].
    pub(crate) lists: u32,
    /// Of [`Attention::attend_shared`].
    pub(crate) shared: u32,
}

/// The attention of long passes over grouped heads, its queries in registers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttendHeld<K = Entry> {
    /// Over rows in f16 and in 8 bits.
    pub(crate) kernels: [K; 2],
    /// Bytes of shared memory a block takes.
    pub(crate) shared: u32,
    /// For each of `kernels` the whole blocks a multiprocessor past which it is the faster one, over
    /// one key head and over more.
    pub(crate) past: [[usize; 2]; 2],
}

impl<K> AttendHeld<K> {
    /// Whether each of `kernels` is the faster one for `whole` blocks over `key_heads` key heads on a
    /// card of `processors` multiprocessors.
    pub(crate) fn outrun(&self, whole: usize, key_heads: usize, processors: usize) -> [bool; 2] {
        (self.past).map(|past| whole > past[usize::from(key_heads > 1)] * processors)
    }
}

/// Bytes of `rows` rows of a head 256 wide in f16, as the kernels of [`AttentionShared`] tile them.
#[cfg(feature = "warps")]
const fn head_rows(rows: u32) -> u32 {
    rows * 256 * 2
}

/// What multiplies any number of matrices with a few tokens of their own each, for the floats of their
/// types' [`Grouped`] kernels: matrices of any types that have the same blocks go in one launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpertsFew<K = Entry> {
    /// The blocks for matrices of fewer than `wide_from` columns, and for wider ones.
    pub(crate) narrow: FewBlocks<K>,
    pub(crate) wide: FewBlocks<K>,
    pub(crate) wide_from: usize,
    /// Whether it outruns the kernels that spread the rows of a type's matrices, too.
    pub(crate) outruns_spread: bool,
}

/// How a launch of [`ExpertsFew`] runs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FewBlocks<K = Entry> {
    pub(crate) kernel: K,
    /// The most tokens of a matrix that the kernel takes, up to which it outran the type's other kernels.
    pub(crate) most: TokenCount,
    /// The warps of a block, each of 16 rows.
    pub(crate) warps: Warps,
    /// Columns of its rows that a warp decodes into shared memory at a time.
    pub(crate) columns: usize,
    /// Shared memory that a block's tables take, and that a block takes at most.
    pub(crate) tables: Bytes,
    pub(crate) shared: Bytes,
    /// The kernel whose warps decode another count of columns at a time, where there is one.
    pub(crate) other: Option<OtherColumns<K>>,
}

/// A kernel as that of [`FewBlocks`], for matrices of up to `most` tokens, whose warps decode `columns` columns at a
/// time.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OtherColumns<K = Entry> {
    pub(crate) kernel: K,
    pub(crate) most: TokenCount,
    pub(crate) columns: usize,
}

/// Columns that a warp multiplies at a time by the kernels in f16, which decode none ahead.
const HALVES_COLUMNS: usize = 256;

/// The most entries of a decoder's table of signs, of which each thread of a block writes one.
const SIGN_ENTRIES: u32 = 256;

impl<K> FewBlocks<K> {
    /// Whether a block has the threads to fill the tables that it decodes with.
    const fn fills_tables(&self) -> bool {
        self.tables.0 == 0 || self.warps.threads() >= SIGN_ENTRIES
    }

    /// Columns that a warp takes at a time.
    pub(crate) const fn at_a_time(&self) -> usize {
        if self.columns == 0 {
            HALVES_COLUMNS
        } else {
            self.columns
        }
    }

    /// These blocks, by reference to their kernel.
    pub(crate) const fn as_ref(&self) -> FewBlocks<&K> {
        FewBlocks {
            kernel: &self.kernel,
            most: self.most,
            warps: self.warps,
            columns: self.columns,
            tables: self.tables,
            shared: self.shared,
            other: None,
        }
    }

    /// Such blocks of `warps` warps that take `columns` columns at a time, of any shared memory, where a kernel does.
    pub(crate) fn of(&self, warps: Warps, columns: usize) -> Option<FewBlocks<&K>> {
        let own = self.as_ref();
        let blocks = if columns == self.at_a_time() {
            own
        } else {
            let other = (self.other.as_ref()).filter(|other| other.columns == columns)?;
            FewBlocks {
                kernel: &other.kernel,
                most: other.most,
                columns,
                ..own
            }
        };
        let blocks = FewBlocks {
            warps,
            shared: Bytes(usize::MAX),
            ..blocks
        };
        blocks.fills_tables().then_some(blocks)
    }
}

impl ExpertsFew {
    /// The kernels with what `load` makes of them.
    ///
    /// # Panics
    ///
    /// When a block has fewer threads than its tables need: its products would be wrong.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<ExpertsFew<L>, E> {
        let loaded = |blocks: FewBlocks| {
            assert!(
                blocks.fills_tables(),
                "{SIGN_ENTRIES} threads fill the tables, not those of {:?}",
                blocks.warps
            );
            Ok(FewBlocks {
                kernel: load(blocks.kernel)?,
                most: blocks.most,
                warps: blocks.warps,
                columns: blocks.columns,
                tables: blocks.tables,
                shared: blocks.shared,
                other: (blocks.other)
                    .map(|other| {
                        Ok(OtherColumns {
                            kernel: load(other.kernel)?,
                            most: other.most,
                            columns: other.columns,
                        })
                    })
                    .transpose()?,
            })
        };
        Ok(ExpertsFew {
            narrow: loaded(self.narrow)?,
            wide: loaded(self.wide)?,
            wide_from: self.wide_from,
            outruns_spread: self.outruns_spread,
        })
    }
}

/// The kernels that read many tokens' `copies` streams each through projections in f16.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ManyReads<K = Entry> {
    pub(crate) copies: usize,
    /// The streams normed.
    pub(crate) norm: NormsHalf<K>,
    /// A block's write into the streams, then the same.
    pub(crate) write_norm: NormsHalf<K>,
    /// The bottleneck in f16.
    pub(crate) low: K,
    /// The product with the up projection and the mix in f16, with `shared` bytes of shared memory a block.
    pub(crate) up_mix_half: K,
    /// The same with the mix in f32 too.
    pub(crate) up_mix: K,
    /// The same with its int8 rows too.
    pub(crate) up_mix_rounded: K,
    /// Whether that goes before rounding them in a launch of its own until yas has timed both.
    pub(crate) rounds_with_rows: bool,
    pub(crate) shared: u32,
}

/// A kernel that norms streams in f16 by weights that its threads load before they sum the stream's squares, and one
/// that loads them after.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NormsHalf<K = Entry> {
    pub(crate) weights_first: K,
    pub(crate) weights_after: K,
}

impl NormsHalf {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<NormsHalf<L>, E> {
        Ok(NormsHalf {
            weights_first: load(self.weights_first)?,
            weights_after: load(self.weights_after)?,
        })
    }
}

/// Declares a group of kernels named as in their source, [`Entry`]s or loaded onto a GPU, and the
/// group of each architecture whose module holds them all.
macro_rules! group {
    ($(#[$about:meta])* $group:ident in $source:ident { $($kernel:ident,)+ }) => { pastey::paste! {
        $(#[$about])*
        #[derive(Clone, Copy, Debug)]
        #[allow(clippy::struct_field_names, reason = "fields are named as the kernels")]
        pub(crate) struct $group<K = Entry> {
            $(pub(crate) $kernel: K,)+
        }

        impl $group {
            #[cfg(feature = "cuda")]
            const AMPERE: Self = Self {
                $($kernel: crate::kernels::ampere::$source::[<$kernel:upper>],)+
            };
            #[cfg(feature = "cuda")]
            const BLACKWELL: Self = Self {
                $($kernel: crate::kernels::blackwell::$source::[<$kernel:upper>],)+
            };
            #[cfg(feature = "cuda")]
            const TURING: Self = Self {
                $($kernel: crate::kernels::turing::$source::[<$kernel:upper>],)+
            };
            #[cfg(feature = "amd")]
            const RDNA3: Self = Self {
                $($kernel: crate::kernels::rdna3::$source::[<$kernel:upper>],)+
            };
            #[cfg(feature = "arc")]
            const OPENCL: Self = Self {
                $($kernel: crate::kernels::opencl::$source::[<$kernel:upper>],)+
            };
            #[cfg(feature = "arc")]
            const XE2: Self = Self {
                $($kernel: crate::kernels::xe2::$source::[<$kernel:upper>],)+
            };

            /// The group with what `load` makes of each kernel.
            pub(crate) fn load<L, E>(
                self,
                load: impl Fn(Entry) -> Result<L, E>,
            ) -> Result<$group<L>, E> {
                Ok($group {
                    $($kernel: load(self.$kernel)?,)+
                })
            }
        }
    }};
    // A group with kernels of Ada's and of RDNA 4's own too.
    ($(#[$about:meta])* $group:ident in $source:ident and ada { $($kernel:ident,)+ }) => {
        group! { $(#[$about])* $group in $source { $($kernel,)+ } }
        pastey::paste! {
            impl $group {
                #[cfg(feature = "cuda")]
                const ADA: Self = Self {
                    $($kernel: crate::kernels::ada::$source::[<$kernel:upper>],)+
                };
                #[cfg(feature = "amd")]
                const RDNA4: Self = Self {
                    $($kernel: crate::kernels::rdna4::$source::[<$kernel:upper>],)+
                };
            }
        }
    };
}

group! {
    /// The kernels of `kernels/matrix.cuh` for any type, and those of `kernels/picked_mixed.cuh` .
    Common in matrix {
        round_to_int8,
        round_to_int8_rotated,
        sum_parts,
        to_half,
        gather_row_bytes,
        int8_picked_mixed_1,
        int8_picked_mixed_8,
    }
}

group! {
    /// The kernels of `kernels/rows.cuh`.
    Rows in rows {
        norm_rows,
        layer_norm_rows,
        keep_shares,
        read_streams,
        read_few_streams_3,
        read_few_streams_6,
        read_few_streams_floats_3,
        read_few_streams_floats_6,
        write_streams,
        write_and_read_streams,
        gather_rows,
        picks_and_rows,
        repeat_rows,
        scatter_add_rows,
        add_picks,
        add_given_picks,
        norm_sums,
        route,
        route_steered,
        activate,
        activate_given,
        activate_squared,
        activate_squared_given,
        add,
        likeliest,
        likeliest_shares,
        part_likeliest,
        candidate_rows,
        likeliest_candidate,
        pool_groups,
        ngram_gate,
        ngram_signal,
        next_rows,
        convolve_rows,
        mean_streams,
        gate_parts,
        gate_streams,
    }
}

group! {
    /// The kernels of `kernels/heads.cuh`.
    Heads in heads {
        heads_f32,
        heads_f16,
        heads_bf16,
    }
}

group! {
    /// The kernels of `kernels/index.cuh`.
    Index in index {
        index_scores,
        index_scores_few,
        index_pick_8,
        index_pick_16,
        index_pick_32,
        index_pick_64,
    }
}

group! {
    /// The kernels of `kernels/delta.cuh` that run a call's tokens in order, a block a value head,
    /// by the width of the heads, or of keys and values and the updates of a token.
    Delta in delta {
        delta_scan_16,
        delta_scan_128,
        delta_scan_128_64_3,
        delta_replay_16,
        delta_replay_128,
        delta_replay_128_64_3,
    }
}

group! {
    /// The kernels of `kernels/deepseek.cuh` that every architecture runs.
    DeepSeek in deepseek and ada {
        hyper_post_parts,
        hyper_finish,
        hyper_mix,
        rope_rows,
        fp8_rows,
        finish_keys,
        copy_columns,
        attend_part,
        attend_merge,
        average_streams,
        store_window,
        fp4_rows,
        write_fours,
        candidate_pick_8,
        candidate_pick_16,
        candidate_pick_32,
        candidate_pick_64,
        block_best,
        candidate_blocks_8,
        candidate_blocks_16,
        candidate_blocks_32,
        candidate_blocks_64,
        key_lists,
        halves,
    }
}

group! {
    /// The kernels of `kernels/attention.cuh`.
    Attention in attention {
        prepare_heads,
        prepare_heads_f32,
        prepare_heads_bytes,
        pool_blocks,
        pick_mask,
        attend_groups,
        attend_groups_bytes,
        attend_lists,
        attend_lists_bytes,
        attend_lists_few,
        attend_lists_few_bytes,
        share_blocks,
        attend_shared,
        attend_shared_bytes,
        merge_groups,
    }
}

group! {
    /// The kernels of `kernels/qwen4.cuh`.
    Qwen4 in qwen4 {
        hyper_low,
        hyper_mix,
        hyper_mix_ahead,
        hyper_write,
        hyper_write_parts,
        hyper_write_parts_gating,
        hyper_read_up_q4_k,
        hyper_read_up_q5_k,
        hyper_read_up_q6_k,
        hyper_read_up_q8_0,
        hyper_write_out_q4_k,
        hyper_write_out_q5_k,
        hyper_write_out_q6_k,
        hyper_write_out_q8_0,
        shared_gates,
        add_gated,
        ple_conv,
        ple_history,
    }
}

group! {
    /// The kernels of `kernels/vision.cuh`.
    Vision in vision {
        finish_rows,
        add_places,
        turn_heads,
        attend_patches_64,
        attend_patches_80,
        attend_patches_128,
    }
}

group! {
    /// The kernels of `kernels/stq.cuh` but the sums of products, for matrices in any code.
    Stq in stq {
        stq_prepare,
        stq_finish,
        stq_turn,
        stq_add,
        stq_prepare_picked,
        stq_finish_picked,
    }
}

/// The kernels that sum the products of tiles in the codes of one family with tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileSums<K = Entry> {
    /// For up to 8 tokens a matrix.
    pub(crate) few: K,
    /// For up to 32.
    pub(crate) many: K,
    /// `few` for a token of each pick from a table.
    pub(crate) few_picked: K,
    /// `many` with its sums in f16, where the architecture has it: they differ slightly from those in f32.
    pub(crate) many_in_half: Option<K>,
    /// `many` for tokens rounded by [`Fp8::from_half`], its weights rounded too.
    pub(crate) many_in_fp8: Option<K>,
    /// Decodes matrices to MXFP8, for [`Fp8Experts::mxfp8`] with tokens that [`Stq::stq_prepare`] prepared.
    pub(crate) to_mxfp8: Option<K>,
}

impl TileSums {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<TileSums<L>, E> {
        Ok(TileSums {
            few: load(self.few)?,
            many: load(self.many)?,
            few_picked: load(self.few_picked)?,
            many_in_half: self.many_in_half.map(&load).transpose()?,
            many_in_fp8: self.many_in_fp8.map(&load).transpose()?,
            to_mxfp8: self.to_mxfp8.map(&load).transpose()?,
        })
    }
}

/// The [`TileSums`] for tiles in `$code` that the modules of `$kernels` hold, with `many_in_half` where asked.
macro_rules! tile_sums {
    ($kernels:ident $code:expr) => {
        match $code {
            Code::Stq(_) => tile_sums!(@of $kernels stq),
            Code::Exl3(_) => tile_sums!(@of $kernels exl3),
        }
    };
    ($kernels:ident $code:expr, in_half) => {
        match $code {
            Code::Stq(_) => tile_sums!(@of $kernels stq in_half),
            Code::Exl3(_) => tile_sums!(@of $kernels exl3 in_half),
        }
    };
    (@of $kernels:ident $source:ident $($half:ident)?) => { pastey::paste! {
        TileSums {
            few: crate::kernels::$kernels::$source::[<$source:upper _FEW>],
            many: crate::kernels::$kernels::$source::[<$source:upper _MANY>],
            few_picked: crate::kernels::$kernels::$source::[<$source:upper _FEW_PICKED>],
            many_in_half: tile_sums!(@half $kernels $source $($half)?),
            many_in_fp8: None,
            to_mxfp8: None,
        }
    }};
    (@half $kernels:ident $source:ident) => { None };
    (@half $kernels:ident $source:ident in_half) => { pastey::paste! {
        Some(crate::kernels::$kernels::$source::[<$source:upper _MANY_IN_HALF>])
    }};
}
use tile_sums;

/// The kernels that read `Qwen4`'s streams in one launch whose blocks wait for each other, through
/// projections of one shape and pair of types.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reads<K = Entry> {
    /// A single token, where there is a kernel for one.
    pub(crate) one: Option<K>,
    /// Two tokens, where there is a kernel for two alone.
    pub(crate) two: Option<K>,
    /// Up to 8 tokens.
    pub(crate) few: K,
    /// The fewest tokens that they read before launches of a step each do until yas has timed both.
    pub(crate) begins: TokenCount,
    /// The same by columns.
    pub(crate) columns: Option<ByColumns<K>>,
    /// Tokens and their route.
    pub(crate) routed: Option<RoutedReads<K>>,
    /// The bytes of shared memory a launch of `one` or `few` for so many tokens gives a block, where the
    /// kernels leave that to it.
    pub(crate) shared: Option<fn(usize) -> u32>,
}

impl Reads {
    /// The kernels with what `one` makes of those for a single token, and `few` of that for up to 8.
    pub(crate) fn load<L, E>(
        self,
        one: impl Fn(Entry) -> Result<L, E>,
        few: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<Reads<L>, E> {
        Ok(Reads {
            one: self.one.map(&one).transpose()?,
            two: self.two.map(&few).transpose()?,
            few: few(self.few)?,
            begins: self.begins,
            columns: self.columns.map(|columns| columns.load(&few)).transpose()?,
            routed: self
                .routed
                .map(|routed| routed.load(&one, &few))
                .transpose()?,
            shared: self.shared,
        })
    }
}

/// A kernel of [`Reads`] or [`WriteReads`] for up to 8 tokens whose blocks share out the columns of
/// the down projection, where the others share out its rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ByColumns<K = Entry> {
    pub(crate) kernel: K,
    /// The fewest tokens for which it outruns the kernel by rows.
    pub(crate) from: TokenCount,
}

impl ByColumns {
    /// The kernel with what `load` makes of it.
    fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<ByColumns<L>, E> {
        Ok(ByColumns {
            kernel: load(self.kernel)?,
            from: self.from,
        })
    }
}

/// The kernels that add a block's write to `Qwen4`'s streams and read them in one launch, through
/// projections of one shape and pair of types.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WriteReads<K = Entry> {
    /// A single token.
    pub(crate) one: K,
    /// Two tokens, where there is a kernel for two alone.
    pub(crate) two: Option<K>,
    /// Up to 8 tokens.
    pub(crate) few: K,
    /// The same by columns.
    pub(crate) columns: Option<ByColumns<K>>,
    /// The picked experts a token of an output that comes in parts.
    pub(crate) picks: usize,
    /// The fewest tokens for which the launch outruns a summed output's write and the read, where
    /// any do.
    pub(crate) summed: Option<TokenCount>,
    /// The same for an output in parts.
    pub(crate) parts: Option<TokenCount>,
}

impl WriteReads {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<WriteReads<L>, E> {
        Ok(WriteReads {
            one: load(self.one)?,
            two: self.two.map(&load).transpose()?,
            few: load(self.few)?,
            columns: self
                .columns
                .map(|columns| columns.load(&load))
                .transpose()?,
            picks: self.picks,
            summed: self.summed,
            parts: self.parts,
        })
    }
}

/// The kernels that read up to 8 tokens of `Qwen4`'s streams through projections of one shape and pair of types in
/// two launches, with the write that waits for the read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterReads<K = Entry> {
    /// The norms and the down projection, with a cluster to every 8 rows.
    pub(crate) down: K,
    /// The write, the mix through the up projection, and the injections where a matrix of their own gives them.
    pub(crate) mix: K,
    /// The picked experts a token of an output that comes in parts.
    pub(crate) picks: usize,
    /// The bytes of shared memory that a launch gives each block of `down`.
    pub(crate) shared: u32,
}

impl ClusterReads {
    /// The kernels with what `load` makes of each and the shared memory that a launch gives its blocks.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry, u32) -> Result<L, E>,
    ) -> Result<ClusterReads<L>, E> {
        Ok(ClusterReads {
            down: load(self.down, self.shared)?,
            mix: load(self.mix, 0)?,
            picks: self.picks,
            shared: self.shared,
        })
    }
}

/// The kernels of [`Reads`] that route their tokens: a single one by the type of the router, and a few.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoutedReads<K = Entry> {
    pub(crate) f32: K,
    pub(crate) bf16: K,
    pub(crate) few: Option<RoutedFew<K>>,
}

impl RoutedReads {
    /// The kernels with what `one` makes of those for a single token, and `few` of that for a few.
    fn load<L, E>(
        self,
        one: impl Fn(Entry) -> Result<L, E>,
        few: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<RoutedReads<L>, E> {
        Ok(RoutedReads {
            f32: one(self.f32)?,
            bf16: one(self.bf16)?,
            few: self.few.map(|routed| routed.load(few)).transpose()?,
        })
    }
}

impl<K> RoutedReads<K> {
    /// The kernel for `tokens` tokens and a router of type `router`, where there is one.
    pub(crate) fn by(&self, router: WeightType, tokens: TokenCount) -> Option<&K> {
        match (router, tokens) {
            (WeightType::F32, TokenCount(1)) => Some(&self.f32),
            (WeightType::BF16, TokenCount(1)) => Some(&self.bf16),
            (WeightType::BF16, _) => {
                let few = self.few.as_ref()?;
                (few.from..=few.to).contains(&tokens).then_some(&few.kernel)
            }
            _ => None,
        }
    }
}

/// A kernel of [`RoutedReads`] for a few tokens and a router of `BF16`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoutedFew<K = Entry> {
    pub(crate) kernel: K,
    /// The fewest tokens whose passes it speeds up.
    pub(crate) from: TokenCount,
    /// The most that it takes: the kernels' `ROUTED_TOKENS`.
    pub(crate) to: TokenCount,
}

impl RoutedFew {
    /// The kernel with what `load` makes of it.
    fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<RoutedFew<L>, E> {
        Ok(RoutedFew {
            kernel: load(self.kernel)?,
            from: self.from,
            to: self.to,
        })
    }
}

/// A shape of streams that `Qwen4`'s reads in one launch have kernels for: `copies` streams of `dim`
/// values, projected through a bottleneck of `rank` by a matrix of the type `down`, the injections by a
/// matrix of their own where `apart`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ReadShape {
    pub(crate) down: WeightType,
    pub(crate) copies: usize,
    pub(crate) dim: usize,
    pub(crate) rank: usize,
    pub(crate) apart: bool,
}

/// The kernel by columns of a row of [`write_reads`] or [`reads`] from `$from` tokens on, where it names any.
macro_rules! by_columns {
    ($qwen4:ident $kernel:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?;) => {
        None
    };
    ($qwen4:ident $kernel:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?; $from:literal) => {
        pastey::paste! {
            Some(crate::backend::ByColumns {
                kernel: $qwen4::[<$kernel _ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)?>],
                from: crate::tokens::TokenCount($from),
            })
        }
    };
}

/// A row of [`Backend::write_reads`]: the types of the down and the up projection, the shape, the
/// picked experts a token, the fewest tokens of a summed output and of one in parts that the launch is
/// for, `two` where a kernel takes two tokens alone, and those that its kernel by columns takes, where
/// there is one.
macro_rules! write_reads {
    (@ $qwen4:ident $name:ident two) => {
        pastey::paste! {
            Some($qwen4::[<$name _TWO>])
        }
    };
    (@ $qwen4:ident $name:ident) => {
        None
    };
    ($qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?, $picks:literal, $summed:expr, $parts:expr $(, $two:ident)? $(; columns from $from:literal)?) => {
        pastey::paste! {
            (
                crate::backend::ReadShape {
                    down: crate::quant::WeightType::$down,
                    copies: $copies,
                    dim: $dim,
                    rank: $rank,
                    apart: crate::backend::reads!(@ $($apart)?),
                },
                crate::quant::WeightType::$up,
                crate::backend::WriteReads {
                    one: $qwen4::[<HYPER_WRITE_READ_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)?>],
                    two: crate::backend::write_reads!(@ $qwen4 [<HYPER_WRITE_READ_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)?>] $($two)?),
                    few: $qwen4::[<HYPER_WRITE_READ_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)? _FEW>],
                    columns: crate::backend::by_columns!($qwen4 HYPER_WRITE_READ_COLUMNS, $down $up, $copies $dim $rank $($apart)?; $($from)?),
                    picks: $picks,
                    summed: $summed,
                    parts: $parts,
                },
            )
        }
    };
}

/// The [`Reads`] of `$copies` streams of `$dim` through `$rank`, their injections `apart` if so named,
/// by a down projection of `$down` and an up projection of `$up` in the module `$qwen4`, with the forms
/// named and, for `BF16` and `HC8`, the `shared` given, beside that shape and the type of up; they begin with the
/// tokens said, or the fewest that they take, and the kernel by columns with those said, where there is one;
/// `$few` routes a few tokens.
macro_rules! reads {
    ($qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?, $($form:ident)+ $(, $shared:expr)? $(; from $begins:literal)? $(; columns from $from:literal)? $(; few routed by $few:expr)?) => {
        (
            crate::backend::ReadShape {
                down: crate::quant::WeightType::$down,
                copies: $copies,
                dim: $dim,
                rank: $rank,
                apart: crate::backend::reads!(@ $($apart)?),
            },
            crate::quant::WeightType::$up,
            crate::backend::Reads {
                columns: crate::backend::by_columns!($qwen4 HYPER_READ_COLUMNS, $down $up, $copies $dim $rank $($apart)?; $($from)?),
                shared: crate::backend::reads!(@ shared $up $(, $shared)?),
                $(begins: crate::tokens::TokenCount($begins),)?
                ..crate::backend::reads!(@ $qwen4, $down $up, $copies $dim $rank $($apart)?, $($form)+ $(, $few)?)
            },
        )
    };
    (@ shared BF16, $shared:expr) => {
        $shared
    };
    (@ shared HC8, $shared:expr) => {
        $shared
    };
    (@ shared BF16) => {
        compile_error!("a row of BF16 says what shared memory its launches give")
    };
    (@ shared HC8) => {
        compile_error!("a row of HC8 says what shared memory its launches give")
    };
    (@ shared $up:ident) => {
        None
    };
    (@) => {
        false
    };
    (@ apart) => {
        true
    };
    (@ few) => {
        None
    };
    (@ few $few:expr) => {
        $few
    };
    (@ $qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?, few) => {
        pastey::paste! {
            crate::backend::Reads {
                one: None,
                two: None,
                begins: crate::tokens::TokenCount(2),
                few: $qwen4::[<HYPER_READ_PERSISTENT_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)? _FEW>],
                columns: None,
                routed: None,
                shared: None,
            }
        }
    };
    (@ $qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal, few routed $(, $few:expr)?) => {
        pastey::paste! {
            crate::backend::Reads {
                routed: Some(crate::backend::RoutedReads {
                    f32: $qwen4::[<HYPER_READ_ROUTED_ $down _ $up _ $copies _ $dim _ $rank _256_8_F32>],
                    bf16: $qwen4::[<HYPER_READ_ROUTED_ $down _ $up _ $copies _ $dim _ $rank _256_8_BF16>],
                    few: crate::backend::reads!(@ few $($few)?),
                }),
                ..crate::backend::reads!(@ $qwen4, $down $up, $copies $dim $rank, few)
            }
        }
    };
    (@ $qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?, two $($form:ident)+ $(, $few:expr)?) => {
        pastey::paste! {
            crate::backend::Reads {
                two: Some($qwen4::[<HYPER_READ_PERSISTENT_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)? _TWO>]),
                ..crate::backend::reads!(@ $qwen4, $down $up, $copies $dim $rank $($apart)?, $($form)+ $(, $few)?)
            }
        }
    };
    (@ $qwen4:ident, $down:ident $up:ident, $copies:literal $dim:literal $rank:literal $($apart:ident)?, one $($form:ident)+ $(, $few:expr)?) => {
        pastey::paste! {
            crate::backend::Reads {
                one: Some($qwen4::[<HYPER_READ_PERSISTENT_ $down _ $up _ $copies _ $dim _ $rank $(_ $apart:upper)?>]),
                begins: crate::tokens::TokenCount(1),
                ..crate::backend::reads!(@ $qwen4, $down $up, $copies $dim $rank $($apart)?, $($form)+ $(, $few)?)
            }
        }
    };
}
use {by_columns, reads, write_reads};

/// The shared memory of CUDA's reads of `tokens` tokens through `BF16` or `HC8` matrices: the kernels'
/// `FLOAT_SHARED`, or `FLOATS_SHARED` with `FLOATS_SHARED_EACH` for each of a few.
#[cfg(feature = "warps")]
fn float_reads_shared(tokens: usize) -> u32 {
    match u32::try_from(tokens).expect("tokens fit in u32") {
        1 => 73_856,
        tokens => 12_416 + 4096 * tokens,
    }
}

/// The delta nets that have kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeltaNet {
    /// Keys and values 16 wide, an update a token, outputs gated last.
    Small,
    /// Keys and values 128 wide, an update a token, outputs gated last.
    Once,
    /// Keys 128 wide and values 64, three updates a token, outputs gated first.
    Thrice,
}

/// How a GPU runs many tokens of a delta net.
#[derive(Clone, Copy)]
#[cfg_attr(
    not(feature = "warps"),
    expect(dead_code, reason = "CUDA's architectures run the other forms")
)]
pub(crate) enum DeltaMany {
    /// In chunks on the tensor cores.
    Chunks(DeltaChunks),
    /// A token at a time, as a few of them.
    Steps,
}

/// The kernels that run many tokens of a delta net in chunks.
#[derive(Clone, Copy)]
pub(crate) struct DeltaChunks {
    /// Works out each chunk's normalized keys and queries, and its matrices and scalars by value head.
    pub(crate) prep: Entry,
    /// Takes the value heads through the chunks in order, a block a head.
    pub(crate) whole: DeltaWalk,
    /// Takes them split into blocks of some columns, for a GPU that runs all the blocks at once.
    pub(crate) split: DeltaWalk,
    /// The fewest tokens that take less time in chunks than one after another.
    pub(crate) from: usize,
}

/// A kernel that takes columns of value heads through a call's chunks.
#[derive(Clone, Copy)]
pub(crate) struct DeltaWalk {
    pub(crate) kernel: Entry,
    /// Columns a block takes of a value head.
    pub(crate) columns: usize,
    /// Threads of a block.
    pub(crate) threads: u32,
    /// Bytes of shared memory a block takes.
    pub(crate) shared: u32,
}

/// How a GPU attends with heads 512 wide, in whole blocks of 32.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "warps"),
    expect(dead_code, reason = "OpenCL's architectures run one form")
)]
pub(crate) enum AttendWide<K = Entry> {
    /// In f16 on the tensor cores, in one launch of `all` or `few` or in two, `scores` then `sums`.
    /// A block of `sums` takes `SUMS_SHARED` bytes of shared memory, one of the others `shared`.
    Tiles {
        all: K,
        few: K,
        shared: u32,
        scores: K,
        sums: K,
    },
    /// In f32 as heads of any other width, in parts merged after.
    Parts,
}

/// How a GPU attends over latents.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttendLatent<K = Entry> {
    /// For passes whose blocks give each multiprocessor work, and for those of fewer tokens.
    pub(crate) many: LatentForm<K>,
    pub(crate) few: LatentForm<K>,
    /// Merges the parts of a token's keys.
    pub(crate) merge: K,
    /// Gates what the heads give.
    pub(crate) gate: K,
}

/// A kernel of [`AttendLatent`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct LatentForm<K = Entry> {
    pub(crate) kernel: K,
    /// The heads of a token that a block takes, and its threads.
    pub(crate) heads: usize,
    pub(crate) threads: u32,
    /// Bytes of shared memory a block takes, the kernels' `TileAttention::BYTES`.
    pub(crate) shared: u32,
}

/// How a GPU scores index keys 128 wide that f16 holds.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "warps"),
    expect(dead_code, reason = "OpenCL's architectures run one form")
)]
pub(crate) enum IndexWide<K = Entry> {
    /// On the tensor cores, the passes of a few tokens with `few`. Keys that f16 does not hold are scored in f16 by the
    /// first of `near`, and the second picks from those scores as from ones in f32, in passes `near_from` tells.
    Tiles {
        all: K,
        few: K,
        near: [K; 2],
        near_from: NearFrom,
    },
    /// As any other keys.
    Scores,
}

/// The passes that pick index keys from scores in f16 sooner than from ones in f32.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NearFrom {
    /// The fewest tokens.
    pub(crate) tokens: usize,
    /// The fewest scores in all of a few tokens.
    pub(crate) scores_of_few: usize,
    /// The fewest keys a token of many.
    pub(crate) keys_of_many: usize,
}

/// How a GPU picks the experts of many tokens by a router of floats.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ManyRoutes<K = Entry> {
    /// From logits in f16, of a router in `BF16`: `bf16` works out in f32 those that may be among the
    /// picked, which it knows by the `norms` of the router's rows.
    Near { norms: K, bf16: K },
    /// From logits in f32, as a few tokens'.
    Full,
}

impl ManyRoutes {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<ManyRoutes<L>, E> {
        Ok(match self {
            Self::Near { norms, bf16 } => ManyRoutes::Near {
                norms: load(norms)?,
                bf16: load(bf16)?,
            },
            Self::Full => ManyRoutes::Full,
        })
    }
}

/// How a GPU multiplies matrices of one type.
#[derive(Clone, Debug)]
pub(crate) enum Product<K = Entry> {
    Floats(Floats<K>),
    Levels(Box<Levels<K>>),
}

impl<K> Product<K> {
    /// How it multiplies many tokens.
    pub(crate) fn many(&self) -> &Many<K> {
        match self {
            Product::Floats(floats) => &floats.many,
            Product::Levels(levels) => &levels.many,
        }
    }

    /// [`Product::many`], to change.
    fn many_mut(&mut self) -> &mut Many<K> {
        match self {
            Product::Floats(floats) => &mut floats.many,
            Product::Levels(levels) => &mut levels.many,
        }
    }
}

impl Product {
    /// The mark of the build of its kernels.
    pub(crate) fn build(&self) -> &'static str {
        let entry = match self {
            Self::Floats(floats) => &floats.rows,
            Self::Levels(levels) => &levels.int8.wide.words,
        };
        entry.module.build()
    }
}

#[cfg(feature = "warps")]
impl Product {
    /// The product, of int8 levels, with `kernels` for many tokens in f32.
    fn in_order(mut self, kernels: InOrder) -> Self {
        if let Product::Levels(levels) = &mut self {
            levels.in_order = Some(kernels);
        }
        self
    }

    /// The product with `kernel`'s tiles of 256 tokens, where its type has them, beside those of 128; launches
    /// begin with them from `rounds` on, as [`Many::Wider`] says.
    fn wider(mut self, kernel: Option<Entry>, rounds: Option<u32>) -> Self {
        if let (Product::Levels(levels), Some(kernel)) = (&mut self, kernel) {
            levels.many = Many::Wider {
                kernel,
                shared: WIDER_SHARED,
                rounds,
            };
        }
        self
    }

    /// The product with `kernel` for packed picks by 16 bytes, where its type has one, beside those by words, which
    /// launches begin with unless it `begins`.
    fn picked_by_16_bytes(mut self, kernel: Option<Entry>, begins: bool) -> Self {
        if let Product::Levels(levels) = &mut self {
            levels.int8.picked_by_16_bytes = kernel.map(|kernel| By16Bytes { kernel, begins });
        }
        self
    }

    /// The product with `kernels` that spread its rows by 8 bytes, where its type has them, beside those by words, which
    /// launches begin with.
    fn spread_by_8_bytes(mut self, kernels: Option<SpreadRows>) -> Self {
        if let Product::Levels(levels) = &mut self
            && let Few::Rows { by_8_bytes, .. } = &mut levels.few
        {
            *by_8_bytes = kernels;
        }
        self
    }

    /// The product with `kernels` by `ldmatrix` beside its tiles of 128 tokens, of one matrix and of
    /// many, where its type has them; launches of each begin with the form of `first`.
    fn by_ldmatrix(mut self, kernels: Option<[Entry; 2]>, first: [TileForm; 2]) -> Self {
        if let (Product::Levels(levels), Some(kernels)) = (&mut self, kernels) {
            let tiles = [&mut levels.int8.wide, &mut levels.int8.grouped_wide];
            for ((wide, kernel), first) in tiles.into_iter().zip(kernels).zip(first) {
                (wide.ldmatrix, wide.first) = (Some(kernel), first);
            }
        }
        self
    }

    /// The product with `tiles`, where given, for experts of `from` tokens and more whose activation is the squared
    /// `ReLU`.
    fn squared(mut self, tiles: Option<Wide>, from: TokenCount) -> Self {
        if let Product::Levels(levels) = &mut self {
            levels.int8.grouped_squared = tiles.map(|tiles| SquaredTiles { tiles, from });
        }
        self
    }
}

/// Shared memory a block of the tiles of 256 tokens takes, the kernels' `INT8_WIDER_SHARED`.
#[cfg(feature = "warps")]
const WIDER_SHARED: Bytes = Bytes(63_488);

/// The tiles of 256 tokens in the module `$matrix` of `$kind`, where many tokens multiply in tiles.
#[cfg(feature = "warps")]
macro_rules! wider {
    ($matrix:ident, $kind:expr) => {
        crate::backend::wider!(
            $matrix, $kind,
            IQ2_XXS IQ2_XS IQ1_M MXFP4 IQ3_XXS IQ1_S IQ3_S IQ2_S IQ4_NL S8_K S6_K S3_K S2_E8P
        )
    };
    ($matrix:ident, $kind:expr, $($type:ident)+) => {
        pastey::paste! {
            match $kind {
                $(WeightType::$type => Some($matrix::[<INT8_ $type _256>]),)+
                _ => None,
            }
        }
    };
}
#[cfg(feature = "warps")]
use wider;

/// The packed picks by 16 bytes in the module `$matrix` of `$kind`, where its blocks align to fewer.
// TODO: build them for OpenCL too, once an Arc card can time them.
#[cfg(feature = "warps")]
macro_rules! by_16_bytes {
    ($matrix:ident, $kind:expr) => {
        match $kind {
            WeightType::Q6_K => Some($matrix::INT8_PICKED_QUADS_Q6_K_8),
            WeightType::S8_K => Some($matrix::INT8_PICKED_QUADS_S8_K_8),
            WeightType::IQ4_NL => Some($matrix::INT8_PICKED_QUADS_IQ4_NL_8),
            _ => None,
        }
    };
}
#[cfg(feature = "warps")]
use by_16_bytes;

/// The kernels in the module `$matrix` that spread rows of `$kind` by 8 bytes, where its blocks align to fewer.
#[cfg(feature = "warps")]
macro_rules! spread_by_8_bytes {
    ($matrix:ident, $kind:expr) => {
        crate::backend::spread_by_8_bytes!(
            $matrix, $kind,
            IQ2_XXS WHOLE, IQ2_XS WHOLE, IQ3_XXS TILES, IQ3_S TILES, IQ2_S TILES, IQ1_S TILES
        )
    };
    ($matrix:ident, $kind:expr, $($type:ident $sums:ident),+) => {
        pastey::paste! {
            match $kind {
                $(WeightType::$type => Some(crate::backend::SpreadRows {
                    two: $matrix::[<INT8_SPREAD_PAIRS_ $type _2>],
                    eight: $matrix::[<INT8_SPREAD_PAIRS_ $type _8>],
                    whole: $matrix::[<INT8_SPREAD_ $sums _PAIRS_ $type>],
                }),)+
                _ => None,
            }
        }
    };
}
#[cfg(feature = "warps")]
use spread_by_8_bytes;

/// The tiles by `ldmatrix` in the module `$matrix` of `$kind`, of one matrix and of many, where its
/// fragments hold as many levels as share a scale.
#[cfg(feature = "warps")]
macro_rules! by_ldmatrix {
    ($matrix:ident, $kind:expr) => {
        crate::backend::by_ldmatrix!(
            $matrix, $kind,
            IQ2_XXS Q4_K Q5_K Q8_0 Q8_F32 MXFP4 IQ3_XXS IQ1_S IQ3_S IQ4_NL IQ4_XS Q4_0 Q4_1 Q5_0 Q5_1
            Q2_0 S8_K S6_K S3_K S2_E8P T4_K T5_K
        )
    };
    ($matrix:ident, $kind:expr, $($type:ident)+) => {
        pastey::paste! {
            match $kind {
                $(WeightType::$type => Some([
                    $matrix::[<INT8_ $type _LDMATRIX>],
                    $matrix::[<INT8_GROUPED_ $type _128_LDMATRIX>],
                ]),)+
                _ => None,
            }
        }
    };
}
#[cfg(feature = "warps")]
use by_ldmatrix;

/// The tiles in the module `$matrix` of `$kind` for experts whose activation is the squared `ReLU`, for the types
/// that experts multiply in tiles.
#[cfg(feature = "warps")]
macro_rules! squared {
    ($matrix:ident, $kind:expr) => {
        crate::backend::squared!(
            $matrix, $kind, [Q2_K Q3_K Q6_K NVFP4],
            [Q4_K Q5_K Q8_0 Q8_F32 MXFP4 IQ3_S IQ4_NL IQ4_XS Q4_0 Q4_1 Q5_0 Q5_1 Q2_0 S8_K S6_K S3_K S2_E8P]
        )
    };
    ($matrix:ident, $kind:expr, [$($words:ident)+], [$($both:ident)+]) => {
        pastey::paste! {
            match $kind {
                $(WeightType::$words => Some(crate::backend::Wide::words(
                    $matrix::[<INT8_GROUPED_ $words _128_SQUARED>],
                )),)+
                $(WeightType::$both => Some(crate::backend::Wide::by_ldmatrix(
                    $matrix::[<INT8_GROUPED_ $both _128_SQUARED>],
                    $matrix::[<INT8_GROUPED_ $both _128_LDMATRIX_SQUARED>],
                )),)+
                _ => None,
            }
        }
    };
}
#[cfg(feature = "warps")]
use squared;

/// Tokens a tile of each tiled kernel takes, the most first: `tiled_<type>`, then the kernels named by their tokens.
pub(crate) const TILE_TOKENS: [u32; 3] = [128, 64, 32];

/// Most tokens each kernel of [`Floats::grouped`] multiplies.
pub(crate) const GROUPED_TOKENS: [usize; 3] = [1, 3, 8];

/// A float row kernel whose warps take several rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowForm {
    /// Rows of a warp.
    pub(crate) rows: u32,
    /// Tokens a warp takes at once.
    pub(crate) tokens: u32,
    /// Blocks of it that a multiprocessor holds.
    pub(crate) resident: u32,
}

/// The forms of `matrix_<type>_2x2`, `matrix_<type>_4x2` and `matrix_<type>_8x4`.
pub(crate) const ROW_FORMS: [RowForm; 3] = [
    RowForm {
        rows: 2,
        tokens: 2,
        resident: 4,
    },
    RowForm {
        rows: 2,
        tokens: 4,
        resident: 4,
    },
    RowForm {
        rows: 4,
        tokens: 8,
        resident: 2,
    },
];

/// The float row kernels whose warps take several rows, a product then costing fewer loads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WarpRows<K = Entry> {
    /// A kernel for each of [`ROW_FORMS`].
    pub(crate) kernels: [K; ROW_FORMS.len()],
    /// Products of a row with a token from which each kernel outruns the one before it.
    pub(crate) from: [usize; ROW_FORMS.len()],
    /// Tokens from which a launch of that work takes each kernel.
    pub(crate) tokens: [usize; ROW_FORMS.len()],
}

/// The kernels that multiply matrices of one type of floats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Floats<K = Entry> {
    /// Any tokens, a warp a row.
    pub(crate) rows: K,
    /// A warp a row, the blocks sharing the tokens evenly: up to 8 tokens, or less work than `warp_rows` takes.
    pub(crate) few: K,
    /// `few` for a token a block, a lane loading several steps of its row before their products: of types that take a value
    /// a lane, where `grouped` loads ahead in the others.
    pub(crate) ahead: Option<K>,
    /// A warp several rows, from the work and the tokens each form is timed to win at.
    pub(crate) warp_rows: Option<WarpRows<K>>,
    /// Many tokens in tiles of each of [`TILE_TOKENS`], a block reusing its tokens and rows from shared memory.
    pub(crate) tiled: [K; TILE_TOKENS.len()],
    /// Up to 8 matrices of one shape, each with its own columns of up to each of [`GROUPED_TOKENS`], a warp a row whose
    /// lanes load several steps of it before their sums.
    pub(crate) grouped: Option<[K; GROUPED_TOKENS.len()]>,
    /// The same by longer steps in half the blocks, for rows that leave multiprocessors idle.
    pub(crate) grouped_long: Option<[K; GROUPED_TOKENS.len()]>,
    pub(crate) many: Many<K>,
}

impl Floats {
    /// The kernels with what `load` makes of each, and `sharing` of each that takes shared memory.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
        sharing: impl Fn(Entry, u32) -> Result<L, E>,
    ) -> Result<Floats<L>, E> {
        let [whole, half, quarter] = self.tiled.map(&load);
        let warp_rows = |forms: WarpRows| {
            let [first, second, third] = forms.kernels.map(&load);
            Ok(WarpRows {
                kernels: [first?, second?, third?],
                from: forms.from,
                tokens: forms.tokens,
            })
        };
        let grouped = |kernels: [Entry; GROUPED_TOKENS.len()]| {
            let [one, three, eight] = kernels.map(&load);
            Ok([one?, three?, eight?])
        };
        Ok(Floats {
            rows: load(self.rows)?,
            few: load(self.few)?,
            ahead: self.ahead.map(&load).transpose()?,
            warp_rows: self.warp_rows.map(warp_rows).transpose()?,
            tiled: [whole?, half?, quarter?],
            grouped: self.grouped.map(grouped).transpose()?,
            grouped_long: self.grouped_long.map(grouped).transpose()?,
            many: self.many.load(load, sharing)?,
        })
    }
}

/// How a GPU multiplies matrices of one type of int8 levels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Levels<K = Entry> {
    pub(crate) int8: Int8<K>,
    /// Many tokens in f32 in tiles, where the type's rows can have columns the int8 kernels do not take.
    pub(crate) in_order: Option<InOrder<K>>,
    pub(crate) many: Many<K>,
    pub(crate) grouped: Grouped<K>,
    pub(crate) few: Few<K>,
}

/// How the kernels of a type's tiles multiply, with the same bits in each form but [`TileForm::Halves`] and
/// [`TileForm::Fp8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TileForm {
    /// In tiles of 128 tokens, or of 32 for a matrix in STQ or EXL3, a lane loading the words of its fragments.
    Words,
    /// As [`TileForm::Words`], a warp loading its fragments by `ldmatrix`.
    Ldmatrix,
    /// In tiles of 256 tokens.
    Wider,
    /// As [`TileForm::Words`] for a matrix in STQ or EXL3, with sums in f16.
    Halves,
    /// As [`TileForm::Words`] for a matrix in STQ or EXL3, with weights and tokens in FP8.
    Fp8,
}

impl TileForm {
    pub(crate) const ALL: [Self; 5] = [
        Self::Words,
        Self::Ldmatrix,
        Self::Wider,
        Self::Halves,
        Self::Fp8,
    ];
}

/// A kernel of tiles of 128 tokens, in the forms that its type has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wide<K = Entry> {
    words: K,
    ldmatrix: Option<K>,
    /// The form that launches begin with.
    first: TileForm,
}

/// Tiles of 128 tokens whose products go on as the int8 rows that `activate_squared` makes of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SquaredTiles<K = Entry> {
    pub(crate) tiles: Wide<K>,
    /// Tokens of a matrix from which they outrun its products and `activate_squared` after them.
    // TODO: have yas time it on each card, and list it among the settings in `yas profile`.
    pub(crate) from: TokenCount,
}

impl<K> Wide<K> {
    /// The kernel in `form`, where the type has it.
    pub(crate) fn of(&self, form: TileForm) -> Option<&K> {
        match form {
            TileForm::Words => Some(&self.words),
            TileForm::Ldmatrix => self.ldmatrix.as_ref(),
            TileForm::Wider | TileForm::Halves | TileForm::Fp8 => None,
        }
    }

    /// The kernel in `form`, or where the type lacks it in the form that launches begin with.
    pub(crate) fn in_form(&self, form: TileForm) -> &K {
        let first = || self.of(self.first).unwrap_or(&self.words);
        self.of(form).unwrap_or_else(first)
    }

    /// The form that launches begin with.
    pub(crate) fn first_form(&self) -> TileForm {
        self.first
    }
}

impl Wide {
    /// The kernel `words`, for a type that has no other form.
    pub(crate) const fn words(words: Entry) -> Self {
        Self {
            words,
            ldmatrix: None,
            first: TileForm::Words,
        }
    }

    /// The kernels `words` and `ldmatrix`, which launches begin with.
    #[cfg(feature = "warps")]
    pub(crate) const fn by_ldmatrix(words: Entry, ldmatrix: Entry) -> Self {
        Self {
            words,
            ldmatrix: Some(ldmatrix),
            first: TileForm::Ldmatrix,
        }
    }

    /// The kernels with what `load` makes of each.
    fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<Wide<L>, E> {
        Ok(Wide {
            words: load(self.words)?,
            ldmatrix: self.ldmatrix.map(load).transpose()?,
            first: self.first,
        })
    }
}

/// The kernels every architecture has for a type of int8 levels: those on the tensor cores in
/// tiles of 128 tokens and of 32, and those of a single token and a few, a warp a row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Int8<K = Entry> {
    /// Any tokens in f32, for columns the int8 kernels do not take, where the type's rows can have them.
    pub(crate) floats: Option<K>,
    /// Tiles of 128 tokens, and of 32.
    pub(crate) wide: Wide<K>,
    pub(crate) narrow: K,
    /// The same over several matrices that read a span of tokens each.
    pub(crate) grouped_wide: Wide<K>,
    pub(crate) grouped: K,
    pub(crate) grouped_squared: Option<SquaredTiles<K>>,
    /// A single token.
    pub(crate) single: K,
    /// Up to 8 tokens.
    pub(crate) few: K,
    /// Several matrices that read a token each, or a row of each of up to 8 tokens.
    pub(crate) grouped_single: K,
    pub(crate) grouped_few: K,
    /// Several matrices that read a span of up to 8 tokens each.
    pub(crate) spans_few: K,
    /// Matrices picked from a table on the GPU, a token each, or with rows packed to leave no lanes
    /// idle, for all of up to 8 tokens that pick one, or for a single token.
    pub(crate) picked: K,
    pub(crate) picked_packed: K,
    pub(crate) picked_packed_single: K,
    /// All matrices of a table in their order, each with a row of its own of each of up to 8 tokens.
    pub(crate) whole_table: K,
    /// The packed ones of up to 8 tokens with their levels loaded 16 bytes at a time, where there are such.
    pub(crate) picked_by_16_bytes: Option<By16Bytes<K>>,
    /// Matrices of any rows that read one token, or up to 8.
    pub(crate) one_row: K,
    pub(crate) one_row_few: K,
}

/// A kernel of [`Int8`] that loads 16 bytes at a time.
#[derive(Clone, Copy, Debug)]
pub(crate) struct By16Bytes<K = Entry> {
    pub(crate) kernel: K,
    /// Whether it goes before those that load a word at a time until yas has timed both.
    pub(crate) begins: bool,
}

impl Int8 {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<Int8<L>, E> {
        Ok(Int8 {
            floats: self.floats.map(&load).transpose()?,
            wide: self.wide.load(&load)?,
            narrow: load(self.narrow)?,
            grouped_wide: self.grouped_wide.load(&load)?,
            grouped: load(self.grouped)?,
            grouped_squared: (self.grouped_squared)
                .map(|SquaredTiles { tiles, from }| {
                    let tiles = tiles.load(&load)?;
                    Ok(SquaredTiles { tiles, from })
                })
                .transpose()?,
            single: load(self.single)?,
            few: load(self.few)?,
            grouped_single: load(self.grouped_single)?,
            grouped_few: load(self.grouped_few)?,
            spans_few: load(self.spans_few)?,
            picked: load(self.picked)?,
            picked_packed: load(self.picked_packed)?,
            picked_packed_single: load(self.picked_packed_single)?,
            whole_table: load(self.whole_table)?,
            picked_by_16_bytes: (self.picked_by_16_bytes)
                .map(|by| {
                    Ok(By16Bytes {
                        kernel: load(by.kernel)?,
                        begins: by.begins,
                    })
                })
                .transpose()?,
            one_row: load(self.one_row)?,
            one_row_few: load(self.one_row_few)?,
        })
    }
}

/// How the blocks of a few-token float row kernel share a launch's tokens, as timed with 1 to 8 tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowShare {
    /// Blocks a multiprocessor takes with a token each before blocks take more tokens.
    pub(crate) alone: u32,
    /// Tokens a block takes before another block shares them.
    pub(crate) tokens: u32,
}

/// How a launch of one token's float rows begins until yas timed its ways, as whole passes ran soonest.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OneTokenRows {
    /// Whether its blocks take half as many rows as those of more tokens.
    pub(crate) half_blocks: bool,
    /// Whether a lane loads several steps of its row before their products.
    pub(crate) ahead: bool,
}

/// The kernels that multiply tokens in f32 in tiles and add up in the order of [`Int8::floats`], so that they
/// give its bits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InOrder<K = Entry> {
    /// Tiles of 16 tokens and 128 rows.
    pub(crate) narrow: K,
    /// Tiles of 32 tokens and 64 rows.
    pub(crate) wide: K,
}

impl InOrder {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<InOrder<L>, E> {
        Ok(InOrder {
            narrow: load(self.narrow)?,
            wide: load(self.wide)?,
        })
    }
}

/// How a GPU multiplies many tokens with one matrix.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "warps"),
    expect(dead_code, reason = "CUDA's architectures run the other forms")
)]
pub(crate) enum Many<K = Entry> {
    /// From `from` tokens on, `decode` writes the matrix in f16 once and `multiply` takes that on
    /// the tensor cores, a block with `shared` bytes of shared memory.
    // TODO: `TokenCount` for `from`, and `Bytes` for `shared` as `Wider` has, through `load`'s `sharing`.
    // TODO: have yas time `from` where products may differ slightly, as those in f16 do from the tiles'.
    Decoded {
        decode: K,
        multiply: K,
        from: usize,
        /// Tokens from which a launch of floats that would take tiles may take this too: sooner, its products
        /// slightly different.
        tiled_from: Option<usize>,
        shared: u32,
    },
    /// In the tiles of [`Int8`] or [`Floats`], which read the matrix for each tile of tokens.
    Tiles,
    /// As [`Many::Tiles`], and in `kernel`'s tiles of 256 tokens, `shared` of shared memory a block:
    /// launches of more than 128 tokens begin with these where the blocks of the tiles of 128 fill the
    /// GPU's multiprocessors `rounds` times or more, if it is given.
    // TODO: a type for `rounds`, with the blocks and multiprocessors it is counted in.
    Wider {
        kernel: K,
        shared: Bytes,
        rounds: Option<u32>,
    },
}

impl Many {
    /// The kernels with what `load` makes of each, and `sharing` of each that takes shared memory.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
        sharing: impl Fn(Entry, u32) -> Result<L, E>,
    ) -> Result<Many<L>, E> {
        Ok(match self {
            Many::Decoded {
                decode,
                multiply,
                from,
                tiled_from,
                shared,
            } => Many::Decoded {
                decode: load(decode)?,
                multiply: sharing(multiply, shared)?,
                from,
                tiled_from,
                shared,
            },
            Many::Tiles => Many::Tiles,
            Many::Wider {
                kernel,
                shared,
                rounds,
            } => Many::Wider {
                kernel: sharing(
                    kernel,
                    u32::try_from(shared.0).expect("a block's shared memory fits in u32"),
                )?,
                shared,
                rounds,
            },
        })
    }
}

impl<K> Many<K> {
    /// The kernels that decode a matrix of `kind` with `cols` columns to f16 for `tokens` tokens and then multiply
    /// them, and the second's shared memory, where a launch takes them.
    pub(crate) fn in_half(
        &self,
        kind: WeightType,
        tokens: usize,
        cols: usize,
    ) -> Option<(&K, &K, u32)> {
        match self {
            Many::Decoded { from, .. } if tokens >= *from => self.decoding(kind, cols),
            Many::Decoded { .. } | Many::Tiles | Many::Wider { .. } => None,
        }
    }

    /// The kernels of [`Many::in_half`] for any count of tokens, where they take the rows.
    pub(crate) fn decoding(&self, kind: WeightType, cols: usize) -> Option<(&K, &K, u32)> {
        // TODO: decode Q2_0 rows of an odd count of blocks, which end within the words that its decoding reads.
        let layout = kind.format().layout();
        let on_words = cols.is_multiple_of(128)
            || (cols / layout.block * layout.bytes).is_multiple_of(size_of::<u32>());
        match self {
            Many::Decoded {
                decode,
                multiply,
                shared,
                ..
            } if cols.is_multiple_of(64) && on_words => Some((decode, multiply, *shared)),
            Many::Decoded { .. } | Many::Tiles | Many::Wider { .. } => None,
        }
    }

    /// Whether [`Many::in_half_over_tiles`] leaves the tiles for matrices of `cols` columns from some count of tokens on.
    pub(crate) const fn decodes_tiled(&self, cols: usize) -> bool {
        matches!(
            self,
            Many::Decoded {
                tiled_from: Some(_),
                ..
            }
        ) && cols.is_multiple_of(64)
    }

    /// [`Many::in_half`] of a launch that would take tiles, from fewer tokens on where that is `allowed`.
    pub(crate) fn in_half_over_tiles(
        &self,
        kind: WeightType,
        tokens: usize,
        cols: usize,
        allowed: bool,
    ) -> Option<(&K, &K, u32)> {
        match self {
            Many::Decoded {
                decode,
                multiply,
                tiled_from: Some(from),
                shared,
                ..
            } if allowed && tokens >= *from && cols.is_multiple_of(64) => {
                Some((decode, multiply, *shared))
            }
            Many::Decoded { .. } | Many::Tiles | Many::Wider { .. } => {
                self.in_half(kind, tokens, cols)
            }
        }
    }
}

/// The values of a row in FP8 that share a power of two, the least that keeps them within what FP8 holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "Ada's kernels scale whole rows")
)]
pub(crate) enum Scaled {
    /// All of them, by an f32.
    ByRow,
    /// Those of 32 columns, by a byte 127 above the exponent, four a word.
    ByColumns,
}

impl Scaled {
    /// The words of 32 bits that hold the scales of a row of `cols` values.
    pub(crate) const fn words(self, cols: usize) -> usize {
        match self {
            Self::ByRow => 1,
            Self::ByColumns => cols.div_ceil(4 * 32),
        }
    }
}

/// The kernels whose blocks see each other's shared memory, in clusters of [`crate::gpu::Gpu::cluster`] along x: each does
/// what others do in other blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clustered {
    /// [`Rows::likeliest`] and [`Rows::likeliest_shares`] in one launch.
    pub(crate) likeliest: Entry,
    /// [`Rows::likeliest_candidate`].
    pub(crate) likeliest_candidate: Entry,
    /// [`Rows::write_and_read_streams`] with a cluster to each token.
    pub(crate) write_and_read_streams: Entry,
    /// [`Index::index_pick_8`] and [`Index::index_pick_16`] with a cluster to each token.
    pub(crate) index_pick: [Entry; 2],
    /// `index_pick_near`, the second of [`IndexWide::Tiles`]'s `near`, with a cluster to each token.
    pub(crate) index_pick_near: Entry,
    /// [`DeepSeek::candidate_pick_8`] and [`DeepSeek::candidate_pick_16`] with a cluster to each token.
    pub(crate) candidate_pick: [Entry; 2],
    /// [`DeepSeek::candidate_blocks_8`] and [`DeepSeek::candidate_blocks_16`] with a cluster to each token.
    pub(crate) candidate_blocks: [Entry; 2],
    /// [`Attention::attend_lists`] or [`Attention::attend_lists_few`] and [`Attention::merge_groups`] in one launch, over
    /// rows in f16 and in 8 bits.
    pub(crate) attend_lists: [Entry; 2],
    /// DeepSeek-V4.1's index keys from their latents, with a cluster to each group.
    pub(crate) index_keys: Entry,
    /// [`Delta::delta_scan_128`] and [`Delta::delta_scan_128_64_3`] with a cluster to each value head.
    pub(crate) delta_scan_128: Entry,
    pub(crate) delta_scan_128_64_3: Entry,
    /// [`Reads`] and [`WriteReads`] in two launches, by shape and type of up projection.
    pub(crate) stream_reads: &'static [(ReadShape, WeightType, ClusterReads)],
}

/// The kernels that give a type's products with up to 8 tokens as those of [`Int8`] do, from rows that a block copies into
/// shared memory a tile at a time ahead of their products.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BulkRows<K = Entry> {
    /// [`Int8::one_row_few`].
    pub(crate) one_row: K,
    /// [`Int8::picked_packed`].
    pub(crate) picked: K,
}

impl BulkRows {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<BulkRows<L>, E> {
        Ok(BulkRows {
            one_row: load(self.one_row)?,
            picked: load(self.picked)?,
        })
    }
}

/// The kernels that round rows to FP8 and multiply them so.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp8<K = Entry> {
    pub(crate) scaled: Scaled,
    /// Rounds rows of f16.
    pub(crate) from_half: K,
    /// Takes the rows of a matrix in MXFP8, which are in FP8 but for their scales.
    pub(crate) from_mxfp8: K,
    /// As [`Many::Decoded`] multiplies.
    pub(crate) multiply: K,
    pub(crate) shared: u32,
    pub(crate) experts: Option<Fp8Experts<K>>,
}

/// The kernels that multiply experts' matrices, their weights as they are, each with a span of tokens rounded to FP8.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp8Experts<K = Entry> {
    pub(crate) mxfp8: Fp8Tiles<K>,
    pub(crate) mxfp4: Fp8Tiles<K>,
}

/// One of [`Fp8Experts`], with the tokens of its tiles and the bytes of shared memory that a block takes, and where there
/// is one, the kernel for spans that fit tiles of `INT8_NARROW` tokens with the bytes of that.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp8Tiles<K = Entry> {
    pub(crate) kernel: K,
    pub(crate) tokens: usize,
    pub(crate) shared: u32,
    pub(crate) narrow: Option<(K, u32)>,
}

impl<K> Fp8Experts<K> {
    /// The kernel for matrices of `kind`, where there is one.
    pub(crate) const fn of(&self, kind: WeightType) -> Option<&Fp8Tiles<K>> {
        match kind {
            WeightType::MXFP8 => Some(&self.mxfp8),
            WeightType::MXFP4 => Some(&self.mxfp4),
            _ => None,
        }
    }
}

impl Fp8 {
    /// The kernels with what `load` makes of each, and `sharing` of each that takes shared memory.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
        sharing: impl Fn(Entry, u32) -> Result<L, E>,
    ) -> Result<Fp8<L>, E> {
        let tiles = |tiles: Fp8Tiles| {
            let narrow = tiles
                .narrow
                .map(|(kernel, shared)| Ok((sharing(kernel, shared)?, shared)));
            Ok(Fp8Tiles {
                kernel: sharing(tiles.kernel, tiles.shared)?,
                tokens: tiles.tokens,
                shared: tiles.shared,
                narrow: narrow.transpose()?,
            })
        };
        let experts = |experts: Fp8Experts| {
            Ok(Fp8Experts {
                mxfp8: tiles(experts.mxfp8)?,
                mxfp4: tiles(experts.mxfp4)?,
            })
        };
        Ok(Fp8 {
            experts: self.experts.map(experts).transpose()?,
            scaled: self.scaled,
            from_half: load(self.from_half)?,
            from_mxfp8: load(self.from_mxfp8)?,
            multiply: sharing(self.multiply, self.shared)?,
            shared: self.shared,
        })
    }
}

/// How a GPU multiplies spans of several tokens with many matrices at once.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "warps"),
    expect(dead_code, reason = "CUDA's architectures run the other forms")
)]
pub(crate) enum Grouped<K = Entry> {
    /// In int8, a whole block of the matrix at a time, each block of the kernel with `shared` bytes
    /// of shared memory.
    Whole { kernel: K, shared: u32 },
    /// In f16, in tiles of 32 tokens and of 128.
    Halves {
        narrow: K,
        wide: K,
        /// The rows of all matrices spread over the multiprocessors, a warp to sixteen, with up to 8
        /// tokens.
        few: K,
        /// Bytes of shared memory a block's tables take in `few`, the `TABLES` of its decoder.
        tables: usize,
    },
    /// In the tiles of [`Int8`].
    Tiles,
}

/// Tokens of a pass up to which a form of the kernels for picked matrices outruns the packed rows beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PickedTokens {
    /// A warp to a row of 4,096 columns or more whose steps fill the warp's lanes.
    pub(crate) whole_warps: usize,
    /// A warp to a row of 4,096 columns or more whose last step leaves lanes idle.
    pub(crate) idle_warps: usize,
    /// Twice the threads to a packed row of each of [`TWICE_COLS`].
    pub(crate) twice: [usize; TWICE_COLS.len()],
}

/// Columns of the packed rows that were timed with twice their threads.
pub(crate) const TWICE_COLS: [usize; 5] = [640, 768, 1536, 2048, 2304];

impl PickedTokens {
    const fn of([whole_warps, idle_warps]: [usize; 2], twice: [usize; TWICE_COLS.len()]) -> Self {
        Self {
            whole_warps,
            idle_warps,
            twice,
        }
    }

    /// As timed on an A40 at 1, 2, 4 and 8 tokens, wide rows at 4,096, 5,120 and 7,168 columns.
    pub(crate) const fn on_a40(kind: WeightType) -> Self {
        match kind {
            WeightType::IQ1_S => Self::of([8, 8], [0, 0, 0, 1, 0]),
            WeightType::IQ2_XS => Self::of([8, 4], [0, 4, 0, 1, 0]),
            WeightType::IQ2_XXS | WeightType::IQ2_S => Self::of([8, 4], [0, 2, 0, 1, 0]),
            WeightType::IQ1_M => Self::of([8, 2], [0, 1, 0, 1, 0]),
            WeightType::IQ3_XXS => Self::of([2, 1], [2, 8, 0, 2, 0]),
            WeightType::S8_K | WeightType::Q8_0 | WeightType::Q8_F32 => {
                Self::of([1, 1], [8, 8, 8, 8, 8])
            }
            WeightType::Q5_K | WeightType::S6_K | WeightType::T4_K | WeightType::T5_K => {
                Self::of([1, 1], [8, 8, 8, 4, 8])
            }
            WeightType::Q5_0 | WeightType::Q5_1 => Self::of([1, 1], [8, 8, 2, 4, 8]),
            WeightType::Q6_K => Self::of([1, 1], [4, 8, 8, 2, 8]),
            WeightType::MXFP4 | WeightType::NVFP4 | WeightType::Q4_0 | WeightType::Q4_1 => {
                Self::of([1, 1], [2, 8, 2, 2, 8])
            }
            WeightType::Q4_K => Self::of([1, 1], [0, 8, 2, 2, 8]),
            WeightType::IQ4_NL => Self::of([1, 1], [0, 8, 1, 2, 8]),
            WeightType::IQ3_S => Self::of([1, 1], [0, 8, 1, 2, 2]),
            WeightType::IQ4_XS => Self::of([1, 1], [0, 4, 2, 2, 4]),
            WeightType::Q2_K => Self::of([1, 1], [0, 4, 1, 1, 0]),
            WeightType::Q3_K => Self::of([1, 0], [2, 8, 1, 2, 4]),
            WeightType::Q2_0 => Self::of([1, 0], [0, 4, 1, 1, 1]),
            WeightType::S3_K => Self::of([0, 0], [0, 4, 1, 1, 2]),
            WeightType::S2_E8P => Self::of([0, 0], [0, 2, 0, 1, 0]),
            WeightType::F32
            | WeightType::F16
            | WeightType::BF16
            | WeightType::MXFP8
            | WeightType::HC8 => Self::of([0; 2], [0; 5]),
        }
    }
}

/// The kernels of matrices that tokens pick from a table: for a few tokens, and for one whose picks read one row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpreadPicked<K = Entry> {
    pub(crate) few: K,
    pub(crate) single: K,
}

/// The kernels that spread matrices reading one run of up to 8 tokens, a warp to a row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SameTokens<K = Entry> {
    /// Of matrices of any rows.
    pub(crate) one_row: K,
    /// Of one matrix, each product added to its token's streams: loaded with its first launch.
    pub(crate) streams: Entry,
}

impl SameTokens {
    /// The kernels with what `load` makes of those loaded at once.
    fn load<L, E>(self, load: impl Fn(Entry) -> Result<L, E>) -> Result<SameTokens<L>, E> {
        Ok(SameTokens {
            one_row: load(self.one_row)?,
            streams: self.streams,
        })
    }
}

/// The kernels that spread the rows of all matrices over the multiprocessors, a warp to one, with up to 8 tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpreadRow<K = Entry> {
    /// Of matrices of one shape, each with tokens of its own.
    pub(crate) row: K,
    /// Of those that read the same.
    pub(crate) same: SameTokens<K>,
    /// The same, each warp's first chunk decoded before its block stages the tokens.
    pub(crate) ahead: SameTokens<K>,
    /// These by plain loads, of a type whose others load whole lines of the L2.
    pub(crate) ahead_plain: Option<SameTokens<K>>,
}

impl SpreadRow {
    /// The kernels with what `load` makes of those loaded at once.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<SpreadRow<L>, E> {
        Ok(SpreadRow {
            row: load(self.row)?,
            same: self.same.load(&load)?,
            ahead: self.ahead.load(&load)?,
            ahead_plain: self.ahead_plain.map(|same| same.load(&load)).transpose()?,
        })
    }
}

/// The kernels of [`Few::Rows`] that load their matrices' words alike.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpreadRows<K = Entry> {
    /// Two rows a warp, for the floats of the single-token kernels.
    pub(crate) two: K,
    /// Eight that each read one token, for the same floats where a row ends in a few chunks.
    pub(crate) eight: K,
    /// Eight, for the floats of [`Grouped::Whole`] or else of [`Int8`]'s tiles.
    pub(crate) whole: K,
}

impl SpreadRows {
    /// The kernels with what `load` makes of each.
    pub(crate) fn load<L, E>(
        self,
        load: impl Fn(Entry) -> Result<L, E>,
    ) -> Result<SpreadRows<L>, E> {
        Ok(SpreadRows {
            two: load(self.two)?,
            eight: load(self.eight)?,
            whole: load(self.whole)?,
        })
    }
}

/// How a GPU multiplies a few tokens with many matrices at once.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(all(feature = "warps", feature = "arc")),
    expect(
        dead_code,
        reason = "CUDA's architectures run the spread forms and OpenCL the other"
    )
)]
pub(crate) enum Few<K = Entry> {
    /// The rows of all matrices spread over the multiprocessors, a warp to one, with up to 8 tokens.
    Row(SpreadRow<K>),
    /// As [`Few::Row`], and for the floats of [`Int8`]'s tiles a warp to eight rows, with up to 4
    /// tokens.
    RowAndTiles { rows: SpreadRow<K>, tiles: K },
    /// The rows of all matrices spread over the multiprocessors, a warp to several, with up to 4
    /// tokens.
    Rows {
        /// Those that load a word at a time, or as many as a type's blocks align to.
        rows: SpreadRows<K>,
        /// Those that load 8 bytes at a time, of the types whose blocks align to fewer.
        by_8_bytes: Option<SpreadRows<K>>,
        /// Four, of the matrices that tokens pick from a table on the GPU, for the floats of the
        /// single-token kernels.
        picked: SpreadPicked<K>,
        /// As `picked` with eight rows a warp, for rows whose steps eight lanes do not divide.
        picked_narrow: SpreadPicked<K>,
        /// A warp to one, of the picked matrices of [`Int8::picked`], each block several of that
        /// kernel's in turn.
        picked_rounds: K,
        /// Bytes of shared memory a block's tables take, the `TABLES` of the kernels' decoder.
        tables: usize,
    },
    /// A block to each matrix's rows, with the kernels of [`Int8`].
    Apart,
}

/// The product of `$kind`, levels of a few bits, in the module `$matrix`: `$grouped` beside
/// [`Few::Rows`], whose `whole` gives the floats of `$sums`, whole blocks or tiles.
#[cfg(feature = "warps")]
macro_rules! few_bit {
    ($matrix:ident, $kind:ident, $grouped:expr, $sums:ident) => {
        pastey::paste! {
            crate::backend::levels!(
                $matrix,
                $kind,
                crate::backend::Many::Tiles,
                $grouped,
                // TODO: a kernel that spreads matrices reading the same tokens for the types with tables.
                crate::backend::Few::Rows {
                    rows: crate::backend::SpreadRows {
                        two: $matrix::[<INT8_SPREAD_ $kind _2>],
                        eight: $matrix::[<INT8_SPREAD_ $kind _8>],
                        whole: $matrix::[<INT8_SPREAD_ $sums _ $kind>],
                    },
                    by_8_bytes: None,
                    picked: crate::backend::SpreadPicked {
                        few: $matrix::[<INT8_SPREAD_PICKED_ $kind>],
                        single: $matrix::[<INT8_SPREAD_PICKED_ $kind _1>],
                    },
                    picked_narrow: crate::backend::SpreadPicked {
                        few: $matrix::[<INT8_SPREAD_PICKED_NARROW_ $kind>],
                        single: $matrix::[<INT8_SPREAD_PICKED_NARROW_ $kind _1>],
                    },
                    picked_rounds: $matrix::[<INT8_PICKED_ $kind _ROUNDS>],
                    tables: crate::backend::[<$kind _TABLES>],
                }
            )
        }
    };
}
#[cfg(feature = "warps")]
use few_bit;

/// The [`SpreadRow`] of `$kind` in the module `$matrix`.
#[cfg(feature = "warps")]
macro_rules! spread_row {
    ($matrix:ident, Q5_K) => {
        crate::backend::SpreadRow {
            ahead_plain: Some(crate::backend::SameTokens {
                one_row: $matrix::INT8_SPREAD_ONE_ROW_AHEAD_PLAIN_Q5_K,
                streams: $matrix::INT8_SPREAD_STREAMS_AHEAD_PLAIN_Q5_K,
            }),
            ..crate::backend::spread_row!(all $matrix, Q5_K)
        }
    };
    ($matrix:ident, $kind:ident) => {
        crate::backend::spread_row!(all $matrix, $kind)
    };
    (all $matrix:ident, $kind:ident) => {
        pastey::paste! {
            crate::backend::SpreadRow {
                row: $matrix::[<INT8_SPREAD_ $kind>],
                same: crate::backend::SameTokens {
                    one_row: $matrix::[<INT8_SPREAD_ONE_ROW_ $kind>],
                    streams: $matrix::[<INT8_SPREAD_STREAMS_ $kind>],
                },
                ahead: crate::backend::SameTokens {
                    one_row: $matrix::[<INT8_SPREAD_ONE_ROW_AHEAD_ $kind>],
                    streams: $matrix::[<INT8_SPREAD_STREAMS_AHEAD_ $kind>],
                },
                ahead_plain: None,
            }
        }
    };
}
#[cfg(feature = "warps")]
use spread_row;

/// [`Few::RowAndTiles`] of `$kind` in the module `$matrix`.
#[cfg(feature = "warps")]
macro_rules! row_and_tiles {
    ($matrix:ident, $kind:ident) => {
        pastey::paste! {
            crate::backend::Few::RowAndTiles {
                rows: crate::backend::spread_row!($matrix, $kind),
                tiles: $matrix::[<INT8_SPREAD_TILES_ $kind>],
            }
        }
    };
}
#[cfg(feature = "warps")]
use row_and_tiles;

/// Bytes of the spread kernels' tables of grids and signs, by type.
#[cfg(feature = "warps")]
const IQ2_XXS_TABLES: usize = (256 + 128) * 4;
#[cfg(feature = "warps")]
const IQ2_XS_TABLES: usize = (512 + 128) * 4;
#[cfg(feature = "warps")]
const IQ1_M_TABLES: usize = 2 * 2048 * 4;
#[cfg(feature = "warps")]
const IQ3_XXS_TABLES: usize = 256 * 4 + 128 * 8;
#[cfg(feature = "warps")]
const IQ3_S_TABLES: usize = 512 * 4 + 256 * 8;
#[cfg(feature = "warps")]
const IQ2_S_TABLES: usize = (1024 + 256) * 4;
#[cfg(feature = "warps")]
const IQ1_S_TABLES: usize = 2048 * 4;

/// `$kind`'s product, floats, in `$matrix`: many tokens as `$many`, several rows a warp from `$from` and `$tokens`,
/// several matrices in a launch by `$grouped`.
macro_rules! floats {
    ($matrix:ident, $kind:ident, $many:expr) => {
        crate::backend::floats!(
            @ $matrix, $kind, $many, None, crate::backend::floats!(@ ahead $matrix, $kind), None, None
        )
    };
    ($matrix:ident, $kind:ident, $many:expr, grouped) => {
        crate::backend::floats!(
            @ $matrix, $kind, $many, None, None, Some(crate::backend::floats!(@ grouped $matrix, $kind, GROUPED)), None
        )
    };
    ($matrix:ident, $kind:ident, $many:expr, from $from:expr, tokens $tokens:expr) => {
        crate::backend::floats!(
            @ $matrix,
            $kind,
            $many,
            Some(crate::backend::floats!(@ forms $matrix, $kind, $from, $tokens)),
            crate::backend::floats!(@ ahead $matrix, $kind),
            None,
            None
        )
    };
    ($matrix:ident, $kind:ident, $many:expr, from $from:expr, tokens $tokens:expr, grouped) => {
        crate::backend::floats!(
            @ $matrix,
            $kind,
            $many,
            Some(crate::backend::floats!(@ forms $matrix, $kind, $from, $tokens)),
            None,
            Some(crate::backend::floats!(@ grouped $matrix, $kind, GROUPED)),
            Some(crate::backend::floats!(@ grouped $matrix, $kind, GROUPED_LONG))
        )
    };
    (@ forms $matrix:ident, $kind:ident, $from:expr, $tokens:expr) => {
        pastey::paste! {
            crate::backend::WarpRows {
                kernels: [
                    $matrix::[<MATRIX_ $kind _2X2>],
                    $matrix::[<MATRIX_ $kind _4X2>],
                    $matrix::[<MATRIX_ $kind _8X4>],
                ],
                from: $from,
                tokens: $tokens,
            }
        }
    };
    (@ ahead $matrix:ident, $kind:ident) => {
        pastey::paste! { Some($matrix::[<MATRIX_ $kind _AHEAD>]) }
    };
    (@ grouped $matrix:ident, $kind:ident, $steps:ident) => {
        pastey::paste! {
            [
                $matrix::[<MATRIX_ $kind _ $steps>],
                $matrix::[<MATRIX_ $kind _ $steps _3>],
                $matrix::[<MATRIX_ $kind _ $steps _8>],
            ]
        }
    };
    (@ $matrix:ident, $kind:ident, $many:expr, $warp_rows:expr, $ahead:expr, $grouped:expr, $grouped_long:expr) => {
        pastey::paste! {
            crate::backend::Product::Floats(crate::backend::Floats {
                rows: $matrix::[<MATRIX_ $kind>],
                few: $matrix::[<MATRIX_ $kind _FEW>],
                ahead: $ahead,
                warp_rows: $warp_rows,
                tiled: [
                    $matrix::[<TILED_ $kind>],
                    $matrix::[<TILED_ $kind _64>],
                    $matrix::[<TILED_ $kind _32>],
                ],
                grouped: $grouped,
                grouped_long: $grouped_long,
                many: $many,
            })
        }
    };
}
use floats;

/// The product of `$kind`, int8 levels, in the module `$matrix`: its [`Int8`] kernels beside `$many`,
/// `$grouped` and `$few`.
macro_rules! levels {
    ($matrix:ident, $kind:ident, $many:expr, $grouped:expr, $few:expr) => {
        pastey::paste! {
            crate::backend::levels!(
                $matrix, $kind, Some($matrix::[<MATRIX_ $kind>]), $many, $grouped, $few
            )
        }
    };
    ($matrix:ident, $kind:ident, $floats:expr, $many:expr, $grouped:expr, $few:expr) => {
        pastey::paste! {
            crate::backend::Product::Levels(Box::new(crate::backend::Levels {
                int8: crate::backend::Int8 {
                    floats: $floats,
                    wide: crate::backend::Wide::words($matrix::[<INT8_ $kind>]),
                    narrow: $matrix::[<INT8_ $kind _32>],
                    grouped_wide: crate::backend::Wide::words($matrix::[<INT8_GROUPED_ $kind _128>]),
                    grouped: $matrix::[<INT8_GROUPED_ $kind>],
                    grouped_squared: None,
                    single: $matrix::[<INT8_ $kind _1>],
                    few: $matrix::[<INT8_ $kind _8>],
                    grouped_single: $matrix::[<INT8_GROUPED_ $kind _1>],
                    grouped_few: $matrix::[<INT8_GROUPED_ $kind _8>],
                    spans_few: $matrix::[<INT8_SPANS_ $kind _8>],
                    picked: $matrix::[<INT8_PICKED_ $kind _1>],
                    picked_packed: $matrix::[<INT8_PICKED_ $kind _8>],
                    picked_packed_single: $matrix::[<INT8_PICKED_ $kind _PACKED_1>],
                    whole_table: $matrix::[<INT8_TABLE_ $kind _8>],
                    picked_by_16_bytes: None,
                    one_row: $matrix::[<INT8_ONE_ROW_ $kind _1>],
                    one_row_few: $matrix::[<INT8_ONE_ROW_ $kind _8>],
                },
                in_order: None,
                many: $many,
                grouped: $grouped,
                few: $few,
            }))
        }
    };
}
use levels;

/// The [`InOrder`] kernels of `$kind` in the module `$matrix`.
#[cfg(feature = "warps")]
macro_rules! in_order {
    ($matrix:ident, $kind:ident) => {
        pastey::paste! {
            crate::backend::InOrder {
                narrow: $matrix::[<IN_ORDER_ $kind _16>],
                wide: $matrix::[<IN_ORDER_ $kind _32>],
            }
        }
    };
}
#[cfg(feature = "warps")]
use in_order;

/// The product of `$kind`, rotated int8 levels, whose tokens are rotated as they are rounded: the tiles of
/// [`Int8`] beside `$few`.
// TODO: `Many::Decoded` for these types on the user's word: `half_gemm` alone ran S8_K 3 to 29% sooner, with other bits.
macro_rules! rotated {
    ($matrix:ident, $kind:ident, $few:expr) => {
        crate::backend::levels!(
            $matrix,
            $kind,
            None,
            crate::backend::Many::Tiles,
            crate::backend::Grouped::Tiles,
            $few
        )
    };
}
use rotated;
