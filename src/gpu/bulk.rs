//! Rows of matrices that blocks copy into shared memory a tile at a time, by a bulk copy each, ahead of their products
//! with a few tokens.

#[cfg(test)]
mod tests;

use super::{Gpu, GpuMatrix, Kernel, packed_lanes};
use crate::backend::{BulkBlock, BulkRows};
use std::iter::successors;

/// The multiple of bytes at which a tile starts in shared memory, the kernels' `BULK_ALIGN`.
const ALIGN: usize = 128;

/// The multiple of bytes that a bulk copy takes, as the instruction asks.
const COPIED: usize = 16;

/// The most threads of a row.
const MOST_LANES: usize = 32;

/// Threads that a multiprocessor runs at once.
const AT_ONCE: u32 = 2048;

/// The tiles that a block takes a matrix's rows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BulkTiles {
    /// Threads of a block.
    pub(super) threads: u32,
    /// Threads to a row.
    pub(super) lanes: u32,
    /// Rows of a tile.
    rows: u32,
    /// Bytes of shared memory of a block.
    pub(super) shared: u32,
}

impl BulkTiles {
    /// Those of a block that takes `block`, of rows of `cols` columns and `bytes` bytes, with `times` the threads a row that
    /// packed rows take, or where `room` bytes of shared memory do not hold these, the fewest more with which they do.
    // TODO: time smaller tiles of more threads a row, blocks of 128 threads and two stages of three, on a Blackwell card.
    pub(super) fn of(cols: usize, bytes: usize, block: BulkBlock, room: usize) -> Option<Self> {
        let BulkBlock {
            threads,
            stages,
            times,
        } = block;
        let fewest = (times * packed_lanes(cols).max(2)).min(MOST_LANES);
        let lanes = successors(Some(fewest), |lanes| Some(2 * lanes));
        let mut tiles = lanes.take_while(|&lanes| lanes <= MOST_LANES).map(|lanes| {
            let rows = threads as usize / lanes;
            let stage = (rows * bytes).next_multiple_of(ALIGN) + size_of::<u64>();
            [lanes, rows, stages * stage]
        });
        let whole = (fewest_rows(threads) * bytes).is_multiple_of(COPIED);
        let fits = |&[_, _, shared]: &[usize; 3]| whole && shared <= room;
        let [lanes, rows, shared] =
            (tiles.find(fits)?).map(|n| u32::try_from(n).expect("fits in u32"));
        Some(Self {
            threads,
            lanes,
            rows,
            shared,
        })
    }

    /// Whether the bulk copies take the tiles of a matrix of `rows` rows, its last one too.
    pub(super) fn take(self, rows: usize) -> bool {
        rows.is_multiple_of(fewest_rows(self.threads))
    }

    /// The tiles of `rows` rows.
    pub(super) fn over(self, rows: usize) -> u32 {
        let rows = u32::try_from(rows).expect("rows fit in u32");
        rows.div_ceil(self.rows)
    }
}

/// The fewest rows of a tile that a block of `threads` threads takes, those of a warp each.
const fn fewest_rows(threads: u32) -> usize {
    threads as usize / MOST_LANES
}

impl Gpu {
    /// The kernels that copy the rows of `matrices`, of one type and width, in bulk, and the tiles they take them in.
    pub(super) fn in_bulk(
        &self,
        matrices: &[&GpuMatrix],
    ) -> Option<(&BulkRows<Kernel>, BulkTiles)> {
        let first = matrices.first()?;
        let kernels = self.bulk[first.kind()? as usize].as_ref()?;
        let row = first.at.len().checked_div(first.rows())?;
        let tiles = BulkTiles::of(first.cols(), row, self.counts.bulk, self.spread_shared)?;
        let take = |matrix: &&GpuMatrix| tiles.take(matrix.rows());
        matrices.iter().all(take).then_some((kernels, tiles))
    }

    /// Blocks of `tiles` that the GPU has the shared memory and the threads to run at once.
    pub(super) fn bulk_blocks(&self, tiles: BulkTiles) -> u32 {
        let threads = (self.multiprocessors * (AT_ONCE / tiles.threads)) as usize;
        let blocks = self.blocks_sharing(tiles.shared).min(threads);
        u32::try_from(blocks).expect("blocks fit in u32")
    }
}
