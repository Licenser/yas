//! Matrices of a trellis's numbers as Aether's files hold them, which interleave the words of rows.
//!
//! The order is that of Aether's packed dense matrices (`packed_dense.hpp`, Basalt's file), under the two projects' MIT
//! licences in `third_party/`. A row is of runs of 256 weights, and as many rows as have 256 runs, or just fewer, form
//! a group. The first words of all runs come first, then their second ones, up to the last: a group after another, in a
//! group run after run, and in a run row after row. The scales' bytes follow in the same order.

use super::{place, planes};
use crate::model_files::NumberFormat;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// The weights of a run, and how many times 32 they are.
const RUN: usize = 256;
const SUBS: usize = RUN / super::SHARED;

/// How a matrix lies in its bytes, and the table that all its runs share.
#[derive(Clone, Debug, PartialEq)]
pub struct Interleaved {
    levels: Vec<u8>,
    middle: f32,
    unit: f32,
    rows: usize,
    /// Runs of a row.
    runs: usize,
    /// All the matrix's bytes.
    size: usize,
}

impl Interleaved {
    /// The matrix of `rows` rows of `runs` runs under a table of `levels`, their `middle` and `unit`; `None` where yas
    /// has no format for such a table or shape.
    #[must_use]
    pub fn new(
        levels: Vec<u8>,
        [middle, unit]: [f32; 2],
        [rows, runs]: [usize; 2],
    ) -> Option<Self> {
        let table = matches!(levels.len(), 32 | 64) && levels.iter().all(|&level| level < 128);
        let sound = (0.0..=127.0).contains(&middle) && unit > 0.0 && unit.is_finite();
        let shape = rows > 0 && (1..=RUN).contains(&runs);
        let of_run = SUBS + 4 * SUBS * planes(levels.len().max(32));
        let size = rows.checked_mul(runs)?.checked_mul(of_run)?;
        (table && sound && shape).then_some(Self {
            levels,
            middle,
            unit,
            rows,
            runs,
            size,
        })
    }

    /// The format of its runs as blocks.
    #[must_use]
    pub fn kind(&self) -> NumberFormat {
        match self.levels.len() {
            32 => NumberFormat::T4_K,
            _ => NumberFormat::T5_K,
        }
    }

    /// Its rows, and the weights of each.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.runs * RUN]
    }

    /// How many bytes hold it.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The blocks of `rows` of the matrix in `bytes`, one range of them after another.
    ///
    /// # Panics
    ///
    /// When `bytes` are not as many as hold it, or it has not such rows.
    #[must_use]
    pub fn blocks(&self, bytes: &[u8], rows: &[Range<usize>]) -> Vec<u8> {
        assert_eq!(bytes.len(), self.size, "the matrix's bytes");
        match self.levels.len() {
            32 => self.laid::<32>(bytes, rows),
            _ => self.laid::<64>(bytes, rows),
        }
    }

    /// [`Self::blocks`] of `LEVELS` levels.
    fn laid<const LEVELS: usize>(&self, bytes: &[u8], rows: &[Range<usize>]) -> Vec<u8> {
        let all = self.rows * self.runs;
        let (words, scales) = bytes.split_at(4 * SUBS * planes(LEVELS) * all);
        let words = words.as_chunks::<4>().0;
        let mut block = [
            &self.levels[..],
            &self.middle.to_le_bytes(),
            &self.unit.to_le_bytes(),
        ]
        .concat();
        block.resize(self.kind().layout().bytes, 0);
        let mut blocks = Vec::with_capacity(
            rows.iter().map(Range::len).sum::<usize>() * self.runs * block.len(),
        );
        for row in rows.iter().cloned().flatten() {
            assert!(row < self.rows, "a row of the matrix");
            let group = RUN / self.runs;
            let first = row / group * group;
            // The last group may be of fewer rows.
            let rows = group.min(self.rows - first);
            for run in 0..self.runs {
                let at = first * self.runs + run * rows + (row - first);
                for sub in 0..SUBS {
                    block[LEVELS + 8 + sub] = scales[sub * all + at];
                    for plane in 0..planes(LEVELS) {
                        let word = words[(plane * SUBS + sub) * all + at];
                        block[place::<LEVELS>(plane, sub)..][..4].copy_from_slice(&word);
                    }
                }
                blocks.extend_from_slice(&block);
            }
        }
        blocks
    }
}
