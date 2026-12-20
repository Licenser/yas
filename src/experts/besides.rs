//! What layers take besides their experts in passes of a few tokens, timed one layer a pass.

#[cfg(test)]
mod tests;

use crate::gpu::{GpuError, Reached, TimedWork};
use crate::stats::{Milliseconds, age};
use crate::timings::Rate;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::BTreeMap;
use std::ops::Range;
use std::time::{Duration, Instant};

/// The latest times of each layer, by the tokens of their passes.
#[derive(Debug, Default)]
pub(super) struct Besides {
    passes: BTreeMap<TokenCount, Turns>,
    /// The layer timed last, until the GPU is done with it.
    timing: Option<Timing>,
}

/// The times of a pass's layers by their rows, in seconds, and how many passes were to time one.
#[derive(Debug, Default)]
struct Turns {
    rows: BTreeMap<usize, Rate<3, 15>>,
    taken: usize,
}

/// The layer of row `row` in a pass of `tokens` tokens, whose experts took `experts`.
#[derive(Debug)]
struct Timing {
    tokens: TokenCount,
    row: usize,
    layer: TimedWork,
    experts: Duration,
}

/// The layer a pass is to time.
#[derive(Debug)]
pub(super) struct Turn {
    pub(super) row: usize,
    /// Where the GPU was done with the layer before, and how many layers had waited for the disk.
    pub(super) began: Option<(Reached, usize)>,
    /// What its experts took, the longest of the places that ran them, once known.
    pub(super) experts: Option<Duration>,
}

impl Besides {
    /// The layer of those of `rows` that a pass of `tokens` tokens is to time, each in turn; none
    /// while the GPU is at the one before.
    pub(super) fn turn(&mut self, tokens: TokenCount, rows: &Range<usize>) -> Option<Turn> {
        if self.timing.is_some() || rows.is_empty() {
            return None;
        }
        let turns = self.passes.entry(tokens).or_default();
        let row = rows.start + turns.taken % rows.len();
        turns.taken += 1;
        Some(Turn {
            row,
            began: None,
            experts: None,
        })
    }

    /// Takes the layer of `turn` in a pass of `tokens` tokens, done at `end`, unless it waited for the
    /// disk, as `read` layers had by then, or what its experts took is unknown.
    pub(super) fn ended(&mut self, turn: Turn, tokens: TokenCount, end: Reached, read: usize) {
        let Some(((began, before), experts)) = turn.began.zip(turn.experts) else {
            return;
        };
        self.timing = (before == read).then(|| Timing {
            tokens,
            row: turn.row,
            layer: began.until(end),
            experts,
        });
    }

    /// Learns what the layer timed took, once it is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when its work failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        let Some(timing) = &self.timing else {
            return Ok(());
        };
        if let Some(took) = timing.layer.took()? {
            let (tokens, row) = (timing.tokens, timing.row);
            // A layer quicker than its experts usually are tells nothing of the rest.
            if let Some(besides) = took.checked_sub(timing.experts) {
                self.push(tokens, row, besides);
            }
            self.timing = None;
        }
        Ok(())
    }

    /// Adds that the layer of row `row` took `took` besides its experts in a pass of `tokens` tokens.
    fn push(&mut self, tokens: TokenCount, row: usize, took: Duration) {
        let turns = self.passes.entry(tokens).or_default();
        turns.rows.entry(row).or_default().push(took.as_secs_f64());
    }

    /// Each layer's time that was timed often enough, by the tokens of the passes, then by the rows.
    pub(super) fn times(&self) -> Vec<LayerTime> {
        let layers = self.passes.iter().flat_map(|(&tokens, turns)| {
            (turns.rows.iter()).map(move |(&row, times)| (tokens, row, times))
        });
        layers
            .filter_map(|(tokens, row, times)| {
                Some(LayerTime {
                    row,
                    tokens,
                    milliseconds: Milliseconds(times.typical()? * 1e3),
                    timed: times.last()?,
                })
            })
            .collect()
    }
}

/// What the layer of row `row` took of late besides its experts in a pass of `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LayerTime {
    row: usize,
    tokens: TokenCount,
    milliseconds: Milliseconds,
    #[serde(rename = "age_seconds", serialize_with = "age")]
    timed: Instant,
}
