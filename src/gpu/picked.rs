//! Which kernels multiply the matrices that tokens pick from a table on the GPU.

#[cfg(test)]
mod tests;

use super::bulk::BulkTiles;
use super::spread::{POSITIVE, Sums, THREADS};
use super::{FEW_TOKENS, Way, idles, packed_lanes, single_lanes};
use crate::backend::{BulkBlock, PickedTokens, TWICE_COLS};
use std::collections::BTreeMap;
use std::ops::Range;

/// Most picks of a run that the spread kernels take, the kernels' `PICKED_MOST`.
const MOST: usize = 128;

/// Columns below which the spread kernels take rows of four lanes; timed at 768 and 2304.
pub(super) const FOUR_LANES: usize = 1536;

/// Columns of the rows that take four lanes in the kernels of the mixed types up to so many tokens, timed there.
// TODO: time this one launch against a launch for each type.
pub(super) const FOUR_LANES_MIXED: (usize, usize) = (768, 2);

/// Columns of one token's packed rows that the kernel for several tokens takes too; timed at 2304.
pub(super) const AS_SEVERAL: Range<usize> = 1024..WIDE;

/// Bytes of shared memory a block of the spread kernels takes past its tables and staged rows, the
/// size of the kernels' `PickedRun`.
const RUN: usize = 2720;

/// Bytes of shared memory a block of the spread kernels of one token takes for a matrix's address.
const ADDRESS: usize = size_of::<u64>();

/// Warps of a block of the few-bit types' kernels of one token, the kernels' `Levels::ROWS`.
const WARPS: usize = 8;

/// Columns from which a row takes a warp several steps; timed at 4096, 5120 and 7168.
pub(super) const WIDE: usize = 4096;

/// Fewest columns that the spread kernels take, timed at 768, 1536, 2048 and 2560.
pub(super) const NARROW: usize = 768;

/// The most threads of a row.
const MOST_LANES: usize = 32;

/// Picks of one matrix that share a read of it in the kernels that share reads, their `PACKED_TOKENS`.
pub(super) const SHARING: usize = 4;

/// Matrices of one shape that tokens pick from a table, by what the choice of their kernel goes by.
#[derive(Clone, Copy, Debug)]
pub(super) struct Picked {
    pub(super) rows: usize,
    pub(super) cols: usize,
    /// Picks in each of `runs` equal runs of the table.
    pub(super) count: usize,
    pub(super) runs: usize,
    pub(super) tokens: usize,
    /// How many picks in turn read the same int8 row.
    pub(super) per_row: usize,
    /// Whether the picks' next products wait for these, as an expert's downs do for its ups.
    pub(super) awaited: bool,
    /// Whether each token picks all of the table's matrices in their order.
    pub(super) in_order: bool,
    /// The most blocks that the picks take at once, where longer work runs beside them.
    pub(super) aside: Option<u32>,
}

/// A type of matrices, by what the choice of their kernel goes by.
#[derive(Clone, Copy, Debug)]
pub(super) struct Kind {
    pub(super) tokens: PickedTokens,
    /// Bytes of the tables of the type's spread kernels, if it has those.
    pub(super) tables: Option<usize>,
    /// Whether packed rows begin with the kernel that loads 16 bytes at a time, if the type has one.
    pub(super) by_16_bytes: Option<bool>,
    /// Bytes of a row and what a block takes, where the type has kernels that copy rows in bulk.
    pub(super) bulk_row: Option<(usize, BulkBlock)>,
}

/// A type's kernel for packed rows: for one token, for several, or for several that loads 16 bytes at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Packing {
    One,
    Several,
    By16Bytes,
}

/// What multiplies [`Picked`] matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PickedBy {
    /// Blocks of `shared` bytes of shared memory that spread over the rows of all the matrices, `narrow` ones with
    /// four lanes each, `single` in the kernel for one token.
    Spread {
        single: bool,
        narrow: bool,
        shared: usize,
    },
    /// Blocks of one matrix's rows, `lanes` threads to each.
    Packed { kernel: Packing, lanes: usize },
    /// Blocks of one matrix's rows, [`single_lanes`] threads to each.
    Rows,
    /// Blocks that each take the rows of as many blocks of [`PickedBy::Rows`] in turn.
    Rounds(u32),
    /// Blocks of one matrix's rows, copied into shared memory in such tiles.
    Bulk(BulkTiles),
    /// Blocks of one matrix's rows for all tokens, [`single_lanes`] threads to each row.
    WholeTable,
}

impl PickedBy {
    /// How many picks of one matrix share a read of it.
    pub(super) fn sharing(self) -> usize {
        match self {
            Self::Spread { .. } | Self::Packed { .. } | Self::WholeTable => SHARING,
            Self::Rows | Self::Rounds(_) => 1,
            Self::Bulk(_) => FEW_TOKENS,
        }
    }
}

/// What a kernel reads of the matrices that picks name in each of `runs` equal runs of a table.
#[derive(Debug)]
pub(super) struct PickedReads {
    /// Bytes of the matrix at each place of the table, 0 where the kernel leaves it out.
    pub(super) places: Vec<usize>,
    pub(super) runs: usize,
    /// How many picks of one matrix share a read of it.
    pub(super) sharing: usize,
}

impl PickedReads {
    /// The bytes read for `picks`, each a place in a run.
    pub(super) fn bytes(&self, picks: impl IntoIterator<Item = u32>) -> usize {
        let mut naming = BTreeMap::<usize, usize>::new();
        for pick in picks {
            *naming.entry(pick as usize).or_default() += 1;
        }
        let runs = self.places.chunks_exact(self.places.len() / self.runs);
        runs.flat_map(|run| {
            (naming.iter()).map(|(&pick, &count)| run[pick] * count.div_ceil(self.sharing))
        })
        .sum()
    }
}

impl Picked {
    /// The way they are multiplied until the ways are timed, of the type `of`, whose spread kernels take at most `room`
    /// bytes of shared memory a block.
    pub(super) fn begun(self, of: Kind, room: usize) -> Way {
        if self.in_way(Way::WholeTable, of, room).is_some() {
            Way::WholeTable
        } else if self.spreads_soon() && self.in_way(Way::Spread, of, room).is_some() {
            Way::Spread
        } else if self.takes_warps(of) {
            Way::WarpARow
        } else {
            self.packed(of)
        }
    }

    /// What multiplies them in `way`, as in [`Picked::begun`]; none where no kernel does.
    pub(super) fn in_way(self, way: Way, of: Kind, room: usize) -> Option<PickedBy> {
        // A token picks no matrix twice. Its kernel's blocks all start at once, so that other streams'
        // launches would come before the products that wait for these.
        let single = self.tokens == 1 && !self.awaited;
        let lanes = packed_lanes(self.cols);
        let twice = matches!(
            way,
            Way::PackedTwice | Way::PackedTwiceAsSeveral | Way::PackedTwiceBy16Bytes
        );
        let packed = |kernel| {
            let lanes = if twice { 2 * lanes } else { lanes };
            Some(PickedBy::Packed { kernel, lanes })
        };
        match way {
            Way::Spread => self.spread(of.tables?, room),
            Way::WarpARow => {
                // The types with spread kernels have the one of several rounds too.
                // TODO: time several rounds where a warp's last step idles, as in Mistral 5 Flash's downs.
                let rounds = (of.tables.filter(|_| !idles(self.cols))).map_or(1, |_| self.rounds());
                Some(if rounds > 1 {
                    PickedBy::Rounds(rounds)
                } else {
                    PickedBy::Rows
                })
            }
            Way::PackedAsSeveral | Way::PackedTwiceAsSeveral if !single => None,
            Way::PackedBy16Bytes | Way::PackedTwiceBy16Bytes if of.by_16_bytes.is_none() => None,
            Way::PackedTwice | Way::PackedTwiceAsSeveral | Way::PackedTwiceBy16Bytes
                if 2 * lanes > MOST_LANES =>
            {
                None
            }
            Way::Packed | Way::PackedTwice if single => packed(Packing::One),
            Way::Packed | Way::PackedTwice | Way::PackedAsSeveral | Way::PackedTwiceAsSeveral => {
                packed(Packing::Several)
            }
            Way::PackedBy16Bytes | Way::PackedTwiceBy16Bytes => packed(Packing::By16Bytes),
            Way::InBulk => (of.bulk_row)
                .and_then(|(bytes, block)| BulkTiles::of(self.cols, bytes, block, room))
                .filter(|tiles| tiles.take(self.rows))
                .map(PickedBy::Bulk),
            Way::WholeTable => {
                let in_a_step = self.cols <= 64 * MOST_LANES;
                let own_rows = self.per_row == 1 && self.runs == 1;
                (self.in_order && own_rows && in_a_step).then_some(PickedBy::WholeTable)
            }
            _ => None,
        }
    }

    /// The way that the picks of several types take in their one launch until its ways are timed.
    pub(super) fn begun_mixed(self) -> Way {
        let (cols, most) = FOUR_LANES_MIXED;
        if self.cols == cols && self.tokens <= most {
            Way::PackedTwice
        } else {
            Way::Packed
        }
    }

    /// Threads a row takes in the kernels of the mixed types in `way`, whose lanes all have as many steps.
    pub(super) fn mixed_lanes(self, way: Way) -> Option<usize> {
        let lanes = packed_lanes(self.cols);
        match way {
            Way::Packed => Some(lanes),
            Way::PackedTwice => {
                let even = self.cols.is_multiple_of(64 * 2 * lanes);
                (even && 2 * lanes <= MOST_LANES).then_some(2 * lanes)
            }
            _ => None,
        }
    }

    /// The way of packed rows of the type `of`.
    pub(super) fn packed(self, of: Kind) -> Way {
        let timed = TWICE_COLS.iter().zip(of.tokens.twice);
        let twice = timed.filter(|&(&cols, _)| cols == self.cols);
        let doubled = twice
            .map(|(_, tokens)| tokens)
            .any(|tokens| self.tokens <= tokens);
        let several = self.tokens == 1 && !self.awaited && AS_SEVERAL.contains(&self.cols);
        if of.by_16_bytes == Some(true) {
            return if doubled {
                Way::PackedTwiceBy16Bytes
            } else {
                Way::PackedBy16Bytes
            };
        }
        match (doubled, several) {
            (false, false) => Way::Packed,
            (false, true) => Way::PackedAsSeveral,
            (true, false) => Way::PackedTwice,
            (true, true) => Way::PackedTwiceAsSeveral,
        }
    }

    /// Whether a warp a row outruns packed rows, which leave no lanes idle and are read once for several tokens.
    fn takes_warps(self, of: Kind) -> bool {
        match (self.cols, idles(self.cols)) {
            (..WIDE, idles) => !idles,
            (_, false) => self.tokens <= of.tokens.whole_warps,
            (_, true) => self.tokens <= of.tokens.idle_warps,
        }
    }

    /// The rounds of a block: one, but for one token's last picks so many that longer work starts beside them.
    // TODO: time several for 2 to 4 tokens' downs: a layer 2.1 us less at 2, 10 at 4 on an A40, 3.4 to 3.9 at 2 on an RTX 2080 Ti.
    fn rounds(self) -> u32 {
        let last = self.tokens == 1 && !self.awaited;
        let Some(most) = self.aside.filter(|_| last) else {
            return 1;
        };
        let blocks = (self.rows).div_ceil(WARPS * 32 / single_lanes(self.cols));
        let [blocks, picks] =
            [blocks, self.runs * self.count].map(|n| u32::try_from(n).expect("fits in u32"));
        rounds_of(blocks, picks, most)
    }

    /// Whether the spread kernels outran the others at as many columns and tokens on the cards timed.
    // TODO: begin with them at one token's 6,144 columns on Turing: GLM's IQ1_M gates and ups take 147 us for 349 on an RTX 2080 Ti.
    fn spreads_soon(self) -> bool {
        let narrow = !self.cols.is_multiple_of(64 * 8);
        self.cols >= NARROW
            && if narrow {
                self.cols < FOUR_LANES
            } else {
                self.cols < WIDE || packed_lanes(self.cols) == 8 || self.tokens > 1
            }
    }

    /// The spread kernels, as in [`Picked::in_way`]; none where they do not take the shape or lack room.
    fn spread(self, tables: usize, room: usize) -> Option<PickedBy> {
        let Self {
            rows, cols, count, ..
        } = self;
        // One row is one token's, which picks no matrix twice.
        let single = count == self.per_row && self.runs * count <= THREADS as usize;
        let noted = if single {
            self.runs * count * ADDRESS + POSITIVE
        } else {
            RUN
        };
        let shared = tables + count / self.per_row * Sums::Single.staged_bytes(cols) + noted;
        // TODO: time two lanes for 640 columns: Flash-Next's downs 0.06 ms a pass less without drafts, 0.2 more with three (A40).
        let narrow = !cols.is_multiple_of(64 * 8);
        let lanes = if narrow { 4 } else { 8 };
        (cols.is_multiple_of(64 * lanes)
            && rows.is_multiple_of(32 / lanes)
            && count <= MOST
            && shared <= room)
            .then_some(PickedBy::Spread {
                single,
                narrow,
                shared,
            })
    }
}

/// The fewest rounds a block with which `picks` picks of `blocks` rounds fit in `most` blocks.
fn rounds_of(blocks: u32, picks: u32, most: u32) -> u32 {
    blocks.div_ceil((most / picks).max(1))
}
