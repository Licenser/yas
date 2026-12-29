//! The builds of Blackwell's kernels with other sizes than yas runs, for `yas profile --thorough` to time beside those:
//! the counts of launches that go by such a size.

#[cfg(test)]
mod tests;

use super::{BulkBlock, Fp8, ScoreBlock};
use serde::Serialize;

/// One of the builds, by its number: `SIZES` in `kernels/sizes.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Sizes(pub(crate) u8);

impl Sizes {
    pub const ALL: [Self; 3] = [Self(1), Self(2), Self(3)];

    /// What a block that scores an index takes, where that of yas's build takes `own`.
    pub(super) fn score_block(self, own: ScoreBlock) -> ScoreBlock {
        match self.0 {
            1 => ScoreBlock::of(64, 32),
            2 => ScoreBlock::of(128, 16),
            _ => own,
        }
    }

    /// The kernels of 8-bit floats, where those of yas's build are `own`.
    pub(super) fn fp8(self, mut own: Fp8) -> Fp8 {
        if let (1, Some(experts)) = (self.0, &mut own.experts) {
            // Experts of few tokens go with the others in one launch.
            experts.mxfp8.narrow = None;
            experts.mxfp4.narrow = None;
        }
        own
    }

    /// What a block takes that copies rows in bulk, where that of yas's build takes `own`.
    pub(super) fn bulk(self, own: BulkBlock) -> BulkBlock {
        match self.0 {
            1 => BulkBlock { stages: 2, ..own },
            2 => BulkBlock {
                threads: 128,
                ..own
            },
            _ => BulkBlock { times: 2, ..own },
        }
    }
}
