//! The further kernels of launches that spread rows, which yas times beside those that launches begin with.

use super::{Spreading, Sums, chunks_left};
use crate::backend::SpreadRows;
use crate::gpu::{Choice, Gpu, GpuError, GpuMatrix, Way};
use crate::kernels::Kernel;
use crate::quant::WeightType;

/// The kernel of a launch, and the one for matrices that each read one token.
pub(super) type Spreaders<'a> = [&'a Kernel; 2];

impl SpreadRows<Kernel> {
    /// Those of them that give `sums` of rows of `cols` columns.
    pub(super) fn spreaders(&self, sums: Sums, cols: usize) -> Spreaders<'_> {
        // A few chunks left over fill the lanes of eight rows' last step.
        let few_left = (1..=4).contains(&chunks_left(cols));
        match sums {
            Sums::Single if few_left => [&self.two, &self.eight],
            Sums::Single => [&self.two; 2],
            Sums::Grouped | Sums::Halves => [&self.whole; 2],
        }
    }
}

impl Gpu {
    /// Runs `launch` with those of the kernels of `spreading` that ran the soonest for `sums` of matrices of `kind` like
    /// `like` with `picks` tokens in all, and until that is timed those that load by words.
    pub(super) fn by_loads(
        &self,
        spreading: &Spreading<'_>,
        (sums, kind, like): (Sums, WeightType, &GpuMatrix),
        picks: usize,
        launch: impl FnOnce(Spreaders<'_>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Some(by_8_bytes) = spreading.by_8_bytes else {
            return launch(spreading.kernels);
        };
        let choice = Choice::SpreadLoads {
            kind,
            rows: like.rows.unsigned_abs(),
            columns: like.cols.unsigned_abs(),
            grouped: sums == Sums::Grouped,
        };
        let tokens = 1 << picks.max(1).ilog2();
        self.choose(
            choice,
            tokens,
            Way::ByWords,
            |_| true,
            |way| {
                launch(if way == Way::By8Bytes {
                    by_8_bytes
                } else {
                    spreading.kernels
                })
            },
        )
    }
}
