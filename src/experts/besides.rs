//! What passes of a few tokens take besides their experts, timed one part a pass.

#[cfg(test)]
mod tests;

use crate::gpu::{GpuError, Reached, TimedWork};
use crate::stats::Took;
use crate::timings::Rate;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Duration;
use yas_plan::live;

/// The latest times of each part of a pass, by the tokens of the passes.
#[derive(Debug, Default)]
pub(super) struct Besides {
    passes: BTreeMap<TokenCount, Turns>,
    /// The part timed last, until the GPU is done with it.
    timing: Option<Timing>,
}

/// A part of a pass that is timed by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Part {
    /// From the pass's start to its first layer.
    Begin,
    /// The layer of a row, but for its experts.
    Layer(usize),
    /// From the last layer's end to the pass's, which gives the logits.
    Head,
}

/// The times of a pass's parts, in seconds, and how many passes were to time one.
#[derive(Debug, Default)]
struct Turns {
    parts: BTreeMap<Part, Rate<3, 15>>,
    taken: usize,
}

/// The work of `part` in a pass of `tokens` tokens, whose experts took `experts`.
#[derive(Debug)]
struct Timing {
    tokens: TokenCount,
    part: Part,
    work: TimedWork,
    experts: Duration,
}

/// The part a pass is to time.
#[derive(Debug)]
pub(super) struct Turn {
    pub(super) part: Part,
    /// Where the GPU was done with what came before, and how many layers had waited for the disk.
    pub(super) began: Option<(Reached, usize)>,
    /// What its experts took, the longest of the places that ran them, once known.
    pub(super) experts: Option<Duration>,
}

impl Besides {
    /// The part that a pass of `tokens` tokens through the layers of `rows` is to time, each in turn;
    /// none while the GPU is at the one before.
    pub(super) fn turn(&mut self, tokens: TokenCount, rows: &Range<usize>) -> Option<Turn> {
        if self.timing.is_some() || rows.is_empty() {
            return None;
        }
        let turns = self.passes.entry(tokens).or_default();
        let part = match turns.taken % (rows.len() + 2) {
            0 => Part::Begin,
            nth if nth <= rows.len() => Part::Layer(rows.start + nth - 1),
            _ => Part::Head,
        };
        turns.taken += 1;
        Some(Turn {
            part,
            began: None,
            experts: (!matches!(part, Part::Layer(_))).then_some(Duration::ZERO),
        })
    }

    /// Takes the part of `turn` in a pass of `tokens` tokens, done at `end`, unless it waited for the
    /// disk, as `read` layers had by then, or what its experts took is unknown.
    pub(super) fn ended(&mut self, turn: Turn, tokens: TokenCount, end: Reached, read: usize) {
        let Some(((began, before), experts)) = turn.began.zip(turn.experts) else {
            return;
        };
        self.timing = (before == read).then(|| Timing {
            tokens,
            part: turn.part,
            work: began.until(end),
            experts,
        });
    }

    /// Learns what the part timed took, once it is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when its work failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        let Some(timing) = &self.timing else {
            return Ok(());
        };
        if let Some(took) = timing.work.took()? {
            let (tokens, part) = (timing.tokens, timing.part);
            // A layer quicker than its experts usually are tells nothing of the rest.
            if let Some(besides) = took.checked_sub(timing.experts) {
                self.push(tokens, part, besides);
            }
            self.timing = None;
        }
        Ok(())
    }

    /// Adds that `part` took `took` besides its experts in a pass of `tokens` tokens.
    fn push(&mut self, tokens: TokenCount, part: Part, took: Duration) {
        let turns = self.passes.entry(tokens).or_default();
        turns
            .parts
            .entry(part)
            .or_default()
            .push(took.as_secs_f64());
    }

    /// The time of each part timed often enough, by the tokens of the passes, then in their order.
    fn times(&self) -> impl Iterator<Item = (TokenCount, Part, Took)> {
        let parts = self.passes.iter().flat_map(|(&tokens, turns)| {
            (turns.parts.iter()).map(move |(&part, times)| (tokens, part, times))
        });
        parts.filter_map(|(tokens, part, times)| Some((tokens, part, times.took()?)))
    }

    /// Each layer's time, by the tokens of the passes, then by the rows.
    pub(super) fn layers(&self) -> Vec<LayerTime> {
        let layers = self.times().filter_map(|(tokens, part, took)| match part {
            Part::Layer(row) => Some(LayerTime { row, tokens, took }),
            Part::Begin | Part::Head => None,
        });
        layers.collect()
    }

    /// The time passes take before their first layer, by their tokens.
    pub(super) fn begins(&self) -> Vec<PassTime> {
        self.of(Part::Begin)
    }

    /// The time passes take after their last layer, by their tokens.
    pub(super) fn heads(&self) -> Vec<PassTime> {
        self.of(Part::Head)
    }

    /// The time of `part`, by the tokens of the passes.
    fn of(&self, part: Part) -> Vec<PassTime> {
        let its = self.times().filter(|(_, other, _)| *other == part);
        its.map(|(tokens, _, took)| PassTime { tokens, took })
            .collect()
    }
}

impl From<LayerTime> for live::LayerTime {
    fn from(LayerTime { row, tokens, took }: LayerTime) -> Self {
        let (tokens, took) = (tokens.0, took.into());
        Self { row, tokens, took }
    }
}

impl From<PassTime> for live::PassTime {
    fn from(PassTime { tokens, took }: PassTime) -> Self {
        let (tokens, took) = (tokens.0, took.into());
        Self { tokens, took }
    }
}

/// What the layer of row `row` took of late besides its experts in a pass of `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LayerTime {
    row: usize,
    tokens: TokenCount,
    #[serde(flatten)]
    took: Took,
}

/// What a part that every pass has once took of late in a pass of `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PassTime {
    tokens: TokenCount,
    #[serde(flatten)]
    took: Took,
}
