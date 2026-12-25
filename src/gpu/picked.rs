//! Which kernels multiply the matrices that tokens pick from a table on the GPU.

#[cfg(test)]
mod tests;

use super::spread::{POSITIVE, Sums, THREADS};
use super::{idles, packed_lanes, single_lanes};
use crate::quant::WeightType;

/// Most picks of a run that the spread kernels take, the kernels' `PICKED_MOST`.
const MOST: usize = 128;

/// Columns below which the spread kernels take rows of four lanes; timed at 768 and 2304.
// TODO: take 2,304 columns on Turing, where 5,120 rows of IQ2_S come 38% sooner than packed on a 2080 Ti.
const FOUR_LANES: usize = 1536;

/// Bytes of shared memory a block of the spread kernels takes past its tables and staged rows, the
/// size of the kernels' `PickedRun`.
const RUN: usize = 2720;

/// Bytes of shared memory a block of the spread kernels of one token takes for a matrix's address.
const ADDRESS: usize = size_of::<u64>();

/// Warps of a block of the few-bit types' kernels of one token, the kernels' `Levels::ROWS`.
const WARPS: usize = 8;

/// Blocks of picks a multiprocessor takes beside longer work, one fewer than the kernels' `ROUNDS_AT_ONCE`.
const BLOCKS_BESIDE: u32 = 3;

// TODO: time the bounds below on an Intel card.
/// Columns from which a row takes a warp several steps; timed at 4096, 5120 and 7168.
const WIDE: usize = 4096;

/// Fewest columns that the spread kernels take, timed at 768, 1536, 2048 and 2560.
const NARROW: usize = 768;

/// Bytes of 256 weights, 3 bits each, from which wide rows whose last step idles are better read once for
/// several tokens in the types with spread kernels too.
const READ_ONCE: usize = 96;

/// Bytes of 256 weights above which 768 packed columns take four lanes for more than [`FOUR_LANE_TOKENS`] tokens too, and
/// those from which 640 do, whose last turn then idles; timed on an A40 and a 2080 Ti.
const LIGHT: usize = 102;
const HEAVY: usize = 176;

/// Tokens up to which four lanes to 768 packed columns outrun two in every type.
const FOUR_LANE_TOKENS: usize = 2;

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
    /// Bytes of 256 weights.
    pub(super) bytes: usize,
    /// Bytes of the tables of the type's spread kernels, if it has those.
    pub(super) tables: Option<usize>,
}

impl Kind {
    pub(super) fn new(kind: WeightType, tables: Option<usize>) -> Self {
        let layout = kind.format().layout();
        Self {
            bytes: 256 * layout.bytes / layout.block,
            tables,
        }
    }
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

    /// Threads a row takes in the kernels of the mixed types: four to 768 columns up to two tokens, timed there.
    // TODO: time 512 and 2,048 columns, and there against a launch for each type.
    pub(super) fn mixed_lanes(self) -> usize {
        match (self.cols, self.tokens) {
            (768, ..=FOUR_LANE_TOKENS) => 4,
            _ => packed_lanes(self.cols),
        }
    }

    /// Packed rows of the type `of`.
    pub(super) fn packed(self, of: Kind) -> PickedBy {
        let lanes = self.lanes(of);
        // A token picks no matrix twice. Its kernel's blocks all start at once, so that other streams'
        // launches would come before the products that wait for these. Timed faster with two lanes.
        let single = self.tokens == 1 && !self.awaited && lanes == 2;
        PickedBy::Packed { single, lanes }
    }

    /// Threads a packed row of the type `of` takes: those of [`packed_lanes`], or four in place of two.
    fn lanes(self, of: Kind) -> usize {
        let (steps, lanes) = (self.cols / 64, packed_lanes(self.cols));
        let four = if steps.is_multiple_of(4) {
            self.tokens <= FOUR_LANE_TOKENS || of.bytes > LIGHT
        } else {
            steps > 4 && of.bytes >= HEAVY
        };
        if four { lanes.max(4) } else { lanes }
    }

    /// Whether a warp a row outruns packed rows, which leave no lanes idle and are read once for several tokens.
    fn takes_warps(self, of: Kind) -> bool {
        let whole = !idles(self.cols);
        if self.cols < WIDE {
            return whole;
        }
        // As timed on an A40 and a 2080 Ti; one token shares no reads.
        self.tokens == 1 || of.tables.is_some() && (whole || of.bytes < READ_ONCE)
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
