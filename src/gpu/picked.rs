//! Which kernels multiply the matrices that tokens pick from a table on the GPU.

#[cfg(test)]
mod tests;

use super::spread::{POSITIVE, Sums, THREADS};
use super::{idles, packed_lanes, single_lanes};

/// Most picks of a run that the spread kernels take, the kernels' `PICKED_MOST`.
const MOST: usize = 128;

/// Lanes that a row takes in the spread kernels, and rows a warp, the kernels' `PICKED_LANES`.
const LANES: usize = 8;
const ROWS: usize = 32 / LANES;

/// Bytes of shared memory a block of the spread kernels takes past its tables and staged rows, the
/// size of the kernels' `PickedRun`.
const RUN: usize = 2720;

/// Bytes of shared memory a block of the spread kernels of one token takes for a matrix's address.
const ADDRESS: usize = size_of::<u64>();

/// Warps of a block of the few-bit types' kernels of one token, the kernels' `Levels::ROWS`.
const WARPS: usize = 8;

/// Blocks of picks a multiprocessor takes beside longer work, one fewer than the kernels' `ROUNDS_AT_ONCE`.
const BLOCKS_BESIDE: u32 = 3;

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

/// What multiplies [`Picked`] matrices, `single` in the kernel for one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PickedBy {
    /// Blocks of `shared` bytes of shared memory that spread over the rows of all the matrices.
    Spread { single: bool, shared: usize },
    /// Blocks of one matrix's rows, [`packed_lanes`] threads to each.
    Packed { single: bool },
    /// Blocks of one matrix's rows, [`single_lanes`] threads to each.
    Rows,
    /// Blocks that each take the rows of as many blocks of [`PickedBy::Rows`] in turn.
    Rounds(u32),
}

impl Picked {
    /// What multiplies them, where the spread kernels of their type, if it has those, take `tables` bytes
    /// of the at most `room` bytes of shared memory of a block.
    pub(super) fn by(self, tables: Option<usize>, room: usize) -> PickedBy {
        if let Some(spread) = tables.and_then(|tables| self.spread(tables, room)) {
            return spread;
        }
        // Packed rows leave no lanes idle, which outruns a warp to a row where that would.
        if !idles(self.cols) {
            // The types with spread kernels have the one of several rounds too.
            let rounds = tables.map_or(1, |_| self.rounds());
            return if rounds > 1 {
                PickedBy::Rounds(rounds)
            } else {
                PickedBy::Rows
            };
        }
        // A token picks no matrix twice. Its kernel's blocks all start at once, so that other streams'
        // launches would come before the products that wait for these.
        let single = self.tokens == 1 && !self.awaited;
        PickedBy::Packed { single }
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
        (packed_lanes(cols) == LANES
            && rows.is_multiple_of(ROWS)
            && count <= MOST
            && shared <= room)
            .then_some(PickedBy::Spread { single, shared })
    }
}

/// The fewest rounds a block with which `picks` picks of `blocks` rounds fit in `most` blocks.
fn rounds_of(blocks: u32, picks: u32, most: u32) -> u32 {
    blocks.div_ceil((most / picks).max(1))
}
