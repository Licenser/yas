//! Rows of matrices that blocks copy into shared memory a tile at a time, by a bulk copy each, ahead of their products
//! with a few tokens.

#[cfg(test)]
mod tests;

use super::{Gpu, GpuMatrix, Kernel, packed_lanes};
use crate::backend::BulkRows;
use std::iter::successors;

/// Threads of a block, the kernels' `BULK_THREADS`.
pub(super) const THREADS: u32 = 256;

/// Tiles whose bytes a block holds or waits for at once, the kernels' `BULK_STAGES`.
const STAGES: usize = 3;

/// The multiple of bytes at which a tile starts in shared memory, the kernels' `BULK_ALIGN`.
const ALIGN: usize = 128;

/// The multiple of bytes that a bulk copy takes, as the instruction asks.
const COPIED: usize = 16;

/// The fewest rows of a tile, those of a warp each.
const FEWEST: usize = THREADS as usize / MOST_LANES;

/// The most threads of a row.
const MOST_LANES: usize = 32;

/// Threads that a multiprocessor runs at once.
const AT_ONCE: u32 = 2048;

/// The tiles that a block takes a matrix's rows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BulkTiles {
    /// Threads to a row.
    pub(super) lanes: u32,
    /// Rows of a tile.
    rows: u32,
    /// Bytes of shared memory of a block.
    pub(super) shared: u32,
}

impl BulkTiles {
    /// Those of rows of `cols` columns and `bytes` bytes, with as many threads a row as packed rows take, or where a
    /// block of `room` bytes of shared memory does not hold these, the fewest more with which it does.
    // TODO: time smaller tiles of more threads a row, blocks of 128 threads and two stages of three, on a Blackwell card.
    pub(super) fn of(cols: usize, bytes: usize, room: usize) -> Option<Self> {
        let fewest = packed_lanes(cols).max(2);
        let lanes = successors(Some(fewest), |lanes| Some(2 * lanes));
        let mut tiles = lanes.take_while(|&lanes| lanes <= MOST_LANES).map(|lanes| {
            let rows = THREADS as usize / lanes;
            let stage = (rows * bytes).next_multiple_of(ALIGN) + size_of::<u64>();
            [lanes, rows, STAGES * stage]
        });
        let whole = (FEWEST * bytes).is_multiple_of(COPIED);
        let fits = |&[_, _, shared]: &[usize; 3]| whole && shared <= room;
        let [lanes, rows, shared] =
            (tiles.find(fits)?).map(|n| u32::try_from(n).expect("fits in u32"));
        Some(Self {
            lanes,
            rows,
            shared,
        })
    }

    /// Whether the bulk copies take the tiles of a matrix of `rows` rows, its last one too.
    pub(super) fn take(rows: usize) -> bool {
        rows.is_multiple_of(FEWEST)
    }

    /// The tiles of `rows` rows.
    pub(super) fn over(self, rows: usize) -> u32 {
        let rows = u32::try_from(rows).expect("rows fit in u32");
        rows.div_ceil(self.rows)
    }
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
        let tiles = BulkTiles::of(first.cols(), row, self.spread_shared)?;
        let take = |matrix: &&GpuMatrix| BulkTiles::take(matrix.rows());
        matrices.iter().all(take).then_some((kernels, tiles))
    }

    /// Blocks of `tiles` that the GPU has the shared memory and the threads to run at once.
    pub(super) fn bulk_blocks(&self, tiles: BulkTiles) -> u32 {
        let threads = (self.multiprocessors * (AT_ONCE / THREADS)) as usize;
        let blocks = self.blocks_sharing(tiles.shared).min(threads);
        u32::try_from(blocks).expect("blocks fit in u32")
    }
}
