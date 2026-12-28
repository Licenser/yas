//! The further kernels of launches that spread rows, which yas times beside those that launches begin with.

use super::{Spreading, Sums, chunks_left};
use crate::backend::{SameTokens, SpreadRow, SpreadRows};
#[cfg(test)]
use crate::gpu::Ranked;
use crate::gpu::{Choice, Gpu, GpuError, GpuMatrix, Way};
use crate::kernels::Kernel;
use crate::quant::WeightType;
#[cfg(test)]
use crate::tokens::TokenCount;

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

impl Choice {
    /// Of the kernels that spread `rows` rows like `like`'s for one run of tokens.
    fn first_chunk(like: &GpuMatrix, rows: usize) -> Self {
        Self::FirstChunk {
            kind: like.kind,
            rows: u32::try_from(rows).expect("rows fit in u32"),
            columns: like.cols.unsigned_abs(),
        }
    }
}

impl SpreadRow<Kernel> {
    /// The kernels for tokens that all matrices read, in `way`.
    pub(crate) fn same_in(&self, way: Way) -> &SameTokens<Kernel> {
        match way {
            Way::ChunkFirst => &self.ahead,
            Way::PlainChunkFirst => self.ahead_plain.as_ref().unwrap_or(&self.ahead),
            _ => &self.same,
        }
    }
}

impl Gpu {
    /// Runs `launch` with the way of [`Gpu::one_row_spread`]'s kernels that ran the soonest for `rows` rows like `like`'s
    /// with `tokens` tokens, and until that is timed with those that stage the tokens first.
    pub(super) fn by_first_chunk<T>(
        &self,
        like: &GpuMatrix,
        rows: usize,
        tokens: usize,
        launch: impl FnOnce(Way) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let kernels = self.one_row_spread(&[like], tokens);
        let plain = kernels.is_some_and(|(kernels, _)| kernels.ahead_plain.is_some());
        let runs = |way| way != Way::PlainChunkFirst || plain;
        let choice = Choice::first_chunk(like, rows);
        self.choose(choice, tokens, Way::TokensFirst, runs, launch)
    }

    /// Has launches of `rows` rows like `like`'s with `tokens` tokens take `way` of [`Gpu::one_row_spread`]'s kernels.
    #[cfg(test)]
    pub(crate) fn first_chunk_in(&self, way: Way, like: &GpuMatrix, rows: usize, tokens: usize) {
        let ranked = Ranked {
            tokens: TokenCount::of(tokens),
            ways: vec![way],
            begun: Way::TokensFirst,
        };
        self.know_choices([(Choice::first_chunk(like, rows), vec![ranked])]);
    }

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
