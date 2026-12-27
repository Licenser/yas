//! Which kernels multiply the matrices that tokens pick from a table on the GPU.

#[cfg(test)]
mod tests;

use super::spread::{POSITIVE, Sums, THREADS};
use super::{idles, packed_lanes, single_lanes};
use crate::backend::{PickedTokens, TWICE_COLS};
use std::collections::BTreeMap;
use std::ops::Range;

/// Most picks of a run that the spread kernels take, the kernels' `PICKED_MOST`.
const MOST: usize = 128;

/// Columns below which the spread kernels take rows of four lanes; timed at 768 and 2304.
// TODO: take 2,304 columns on Turing, where 5,120 rows of IQ2_S come 38% sooner than packed on a 2080 Ti.
pub(super) const FOUR_LANES: usize = 1536;

/// Columns of the rows that take four lanes in the kernels of the mixed types up to so many tokens, timed there.
// TODO: time 512 and 2,048 columns, and there against a launch for each type.
pub(super) const FOUR_LANES_MIXED: (usize, usize) = (768, 2);

/// Columns of one token's packed rows that the kernel for several tokens takes too; timed at 2304.
// TODO: take few-bit rows of 2,304 columns in the kernel for one token on Ampere, 1 to 8% sooner on an A40.
pub(super) const AS_SEVERAL: Range<usize> = 1024..WIDE;

/// Bytes of shared memory a block of the spread kernels takes past its tables and staged rows, the
/// size of the kernels' `PickedRun`.
const RUN: usize = 2720;

/// Bytes of shared memory a block of the spread kernels of one token takes for a matrix's address.
const ADDRESS: usize = size_of::<u64>();

/// Warps of a block of the few-bit types' kernels of one token, the kernels' `Levels::ROWS`.
const WARPS: usize = 8;

/// Blocks of picks a multiprocessor takes beside longer work, one fewer than the kernels' `ROUNDS_AT_ONCE`.
pub(super) const BLOCKS_BESIDE: u32 = 3;

/// Columns from which a row takes a warp several steps; timed at 4096, 5120 and 7168.
pub(super) const WIDE: usize = 4096;

/// Fewest columns that the spread kernels take, timed at 768, 1536, 2048 and 2560.
// TODO: time 1,024 and 1,280 columns.
pub(super) const NARROW: usize = 768;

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
    /// The GPU's multiprocessors, where longer work runs beside the picks.
    pub(super) aside: Option<u32>,
}

/// A type of matrices, by what the choice of their kernel goes by.
#[derive(Clone, Copy, Debug)]
pub(super) struct Kind {
    pub(super) tokens: PickedTokens,
    /// Bytes of the tables of the type's spread kernels, if it has those.
    pub(super) tables: Option<usize>,
}

/// What multiplies [`Picked`] matrices, `single` in the kernel for one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PickedBy {
    /// Blocks of `shared` bytes of shared memory that spread over the rows of all the matrices, `narrow` ones with
    /// four lanes each.
    Spread {
        single: bool,
        narrow: bool,
        shared: usize,
    },
    /// Blocks of one matrix's rows, `lanes` threads to each.
    Packed { single: bool, lanes: usize },
    /// Blocks of one matrix's rows, [`single_lanes`] threads to each.
    Rows,
    /// Blocks that each take the rows of as many blocks of [`PickedBy::Rows`] in turn.
    Rounds(u32),
}

impl PickedBy {
    /// How many picks of one matrix share a read of it.
    pub(super) fn sharing(self) -> usize {
        match self {
            Self::Spread { .. } | Self::Packed { .. } => SHARING,
            Self::Rows | Self::Rounds(_) => 1,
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
    /// What multiplies them, of the type `of`, whose spread kernels take at most `room` bytes of shared memory
    /// a block.
    pub(super) fn by(self, of: Kind, room: usize) -> PickedBy {
        if let Some(spread) = of.tables.and_then(|tables| self.spread(tables, room)) {
            return spread;
        }
        if self.takes_warps(of) {
            // The types with spread kernels have the one of several rounds too.
            // TODO: time several rounds where a warp's last step idles, as in Mistral 5 Flash's downs.
            let rounds = (of.tables.filter(|_| !idles(self.cols))).map_or(1, |_| self.rounds());
            return if rounds > 1 {
                PickedBy::Rounds(rounds)
            } else {
                PickedBy::Rows
            };
        }
        self.packed(of)
    }

    /// Threads a row takes in the kernels of the mixed types.
    pub(super) fn mixed_lanes(self) -> usize {
        let (cols, most) = FOUR_LANES_MIXED;
        if self.cols == cols && self.tokens <= most {
            4
        } else {
            packed_lanes(self.cols)
        }
    }

    /// Packed rows of the type `of`.
    pub(super) fn packed(self, of: Kind) -> PickedBy {
        let lanes = self.lanes(of);
        // A token picks no matrix twice. Its kernel's blocks all start at once, so that other streams'
        // launches would come before the products that wait for these.
        let single = self.tokens == 1 && !self.awaited && !AS_SEVERAL.contains(&self.cols);
        PickedBy::Packed { single, lanes }
    }

    /// Threads a packed row of the type `of` takes: those of [`packed_lanes`], or twice as many.
    fn lanes(self, of: Kind) -> usize {
        let timed = TWICE_COLS.iter().zip(of.tokens.twice);
        let twice = timed.filter(|&(&cols, _)| cols == self.cols);
        let doubled = twice
            .map(|(_, tokens)| tokens)
            .any(|tokens| self.tokens <= tokens);
        packed_lanes(self.cols) << u32::from(doubled)
    }

    /// Whether a warp a row outruns packed rows, which leave no lanes idle and are read once for several tokens.
    // TODO: pack 512 and 2,048 columns from the tokens on that each type gains from, IQ4_NL at 2 by 8% on both cards.
    fn takes_warps(self, of: Kind) -> bool {
        match (self.cols, idles(self.cols)) {
            (..WIDE, idles) => !idles,
            (_, false) => self.tokens <= of.tokens.whole_warps,
            (_, true) => self.tokens <= of.tokens.idle_warps,
        }
    }

    /// The rounds of a block: one, but for one token's last picks so many that longer work starts beside them.
    fn rounds(self) -> u32 {
        let last = self.tokens == 1 && !self.awaited;
        let Some(multiprocessors) = self.aside.filter(|_| last) else {
            return 1;
        };
        let blocks = (self.rows).div_ceil(WARPS * 32 / single_lanes(self.cols));
        let [blocks, picks] =
            [blocks, self.runs * self.count].map(|n| u32::try_from(n).expect("fits in u32"));
        rounds_of(blocks, picks, multiprocessors * BLOCKS_BESIDE)
    }

    /// The spread kernels, as in [`Picked::by`]; none where they do not take the shape or lack room.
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
        let narrow = !cols.is_multiple_of(64 * 8);
        let (lanes, takes) = if narrow {
            (4, cols < FOUR_LANES)
        } else {
            (8, cols < WIDE || packed_lanes(cols) == 8)
        };
        (takes
            && cols >= NARROW
            && cols.is_multiple_of(64 * lanes)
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
