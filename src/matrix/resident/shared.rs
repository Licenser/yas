//! Matrices in memory shared with later runs, where they need not lie one after another.

use super::Region;
use crate::matrix::Matrix;
use crate::probes;
use memmap2::MmapMut;

impl Region {
    /// `memory`, which holds each of `matrices` from its byte of `starts` on.
    pub(crate) fn shared(memory: MmapMut, matrices: &[Matrix<'_>], starts: Vec<usize>) -> Self {
        let total = matrices.iter().map(|matrix| matrix.bytes.len()).sum();
        probes::read_in_start(matrices.len(), total);
        Self {
            memory,
            unlocked: None,
            layouts: matrices.iter().map(|matrix| matrix.layout).collect(),
            starts,
            total,
        }
    }
}
