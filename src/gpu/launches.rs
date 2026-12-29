//! How a launch multiplies a few tokens, of one matrix or of several reading the same: spread over the GPU, or a
//! warp to each row.

use super::choices::{Choice, Way};
use super::{Gpu, GpuMatrix, Sums};
use serde::{Deserialize, Serialize};

/// Whose kernels a launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Launched {
    /// Those of a matrix alone.
    Alone,
    /// Those of several matrices.
    Together,
}

/// The choice of a launch that multiplies a few tokens, the way it begins with, and whether it could be spread or copy
/// its rows in bulk.
pub(super) struct Few {
    pub(super) choice: Choice,
    pub(super) begun: Way,
    spreads: bool,
    in_bulk: bool,
}

impl Few {
    /// Of `matrices` as `launched` says with `tokens` tokens, whose rows a kernel `spreads` or not.
    // TODO: time one token's widest product spread beside a branch: 55 us a pass less on an RTX 2080 Ti, 98 more on an A40 (Mistral 5 Nano).
    fn of(
        gpu: &Gpu,
        launched: Launched,
        matrices: &[&GpuMatrix],
        tokens: usize,
        spreads: bool,
    ) -> Self {
        let first = matrices[0];
        // A single token is read once either way, from caches or from shared memory.
        let spreads = tokens > 1 && spreads;
        let begun = if spreads && tokens > gpu.backend().kept_tokens() {
            Way::Spread
        } else {
            Way::WarpARow
        };
        let choice = Choice::FewTokens {
            launched,
            kind: first.kind,
            rows: matrices
                .iter()
                .map(|matrix| matrix.rows.unsigned_abs())
                .sum(),
            columns: first.cols.unsigned_abs(),
        };
        let in_bulk = gpu.multiplies_one_row(matrices, tokens) && gpu.in_bulk(matrices).is_some();
        Self {
            choice,
            begun,
            spreads,
            in_bulk,
        }
    }

    /// Whether a kernel does it in `way`.
    pub(super) fn runs(&self, way: Way) -> bool {
        match way {
            Way::WarpARow => true,
            Way::Spread => self.spreads,
            Way::InBulk => self.in_bulk,
            _ => false,
        }
    }
}

impl Gpu {
    /// How a launch of `matrix` alone gives `tokens` tokens' products.
    pub(super) fn few_alone(&self, matrix: &GpuMatrix, tokens: usize) -> Few {
        let spreads = self.spreads(Sums::Single, matrix, tokens);
        Few::of(self, Launched::Alone, &[matrix], tokens, spreads)
    }

    /// [`Gpu::few_alone`] for a launch of `matrices` that all read the same `tokens` tokens.
    pub(super) fn few_together(&self, matrices: &[&GpuMatrix], tokens: usize) -> Few {
        let spreads = self.one_row_spread(matrices, tokens).is_some();
        Few::of(self, Launched::Together, matrices, tokens, spreads)
    }
}
