//! What passes of a few tokens take besides their experts, timed one part a pass, or every part where that
//! is asked for.

#[cfg(test)]
mod tests;

use crate::gpu::{GpuError, Reached, TimedWork};
use crate::stats::Took;
use crate::timings::Rate;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::time::Duration;
use yas_plan::live;

/// The latest times of each part of a pass, by the tokens of the passes.
#[derive(Debug, Default)]
pub(super) struct Besides {
    passes: BTreeMap<TokenCount, Turns>,
    /// Whether each pass times every part.
    every: bool,
    /// The parts timed last, until the GPU is done with them.
    timing: VecDeque<Timing>,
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

/// What a pass is to time.
#[derive(Debug, Default)]
pub(super) struct Turn {
    /// The only part to time, or every one.
    only: Option<Part>,
    under_way: Option<UnderWay>,
    /// What the experts of the layers run so far took, by the rows, where known.
    experts: BTreeMap<usize, Duration>,
}

/// A part that a pass is at.
#[derive(Debug)]
struct UnderWay {
    part: Part,
    /// Where the GPU was done with what came before, and how many layers had waited for the disk.
    began: (Reached, usize),
}

impl Turn {
    /// Whether `part` is to be timed.
    pub(super) fn times(&self, part: Part) -> bool {
        self.only.is_none_or(|only| only == part)
    }

    /// Has `part` begin where the GPU has `reached`, once `read` layers had waited for the disk.
    pub(super) fn begin(&mut self, part: Part, reached: Reached, read: usize) {
        let began = (reached, read);
        self.under_way = Some(UnderWay { part, began });
    }

    /// The part being timed.
    pub(super) fn under_way(&self) -> Option<Part> {
        self.under_way.as_ref().map(|under_way| under_way.part)
    }

    /// Notes that the experts of the layer of row `row` took `took`, the longest of the places that ran
    /// them, where that is known.
    pub(super) fn ran(&mut self, row: usize, took: Option<Duration>) {
        self.experts.extend(took.map(|took| (row, took)));
    }
}

impl Besides {
    /// Has each pass from now on time every part, or one in turn.
    pub(super) fn time_every(&mut self, every: bool) {
        self.every = every;
    }

    /// What a pass of `tokens` tokens through the layers of `rows` is to time: every part, or each in
    /// turn; nothing while the GPU is at what was timed before.
    pub(super) fn turn(&mut self, tokens: TokenCount, rows: &Range<usize>) -> Option<Turn> {
        if !self.timing.is_empty() || rows.is_empty() {
            return None;
        }
        if self.every {
            return Some(Turn::default());
        }
        let turns = self.passes.entry(tokens).or_default();
        let part = match turns.taken % (rows.len() + 2) {
            0 => Part::Begin,
            nth if nth <= rows.len() => Part::Layer(rows.start + nth - 1),
            _ => Part::Head,
        };
        turns.taken += 1;
        Some(Turn {
            only: Some(part),
            ..Turn::default()
        })
    }

    /// Whether every part that passes were to time and came to has a time.
    pub(super) fn all_timed(&self) -> bool {
        let mut parts = self.passes.values().flat_map(|turns| turns.parts.values());
        parts.all(|times| times.typical().is_some())
    }

    /// Takes the part of `turn` under way in a pass of `tokens` tokens, done at `end`, unless it waited for
    /// the disk, as `read` layers had by then, or what its experts took is unknown.
    pub(super) fn ended(&mut self, turn: &mut Turn, tokens: TokenCount, end: Reached, read: usize) {
        let Some(UnderWay { part, began }) = turn.under_way.take() else {
            return;
        };
        // Known as a part of these passes from now on, with or without a time.
        let turns = self.passes.entry(tokens).or_default();
        turns.parts.entry(part).or_default();
        let experts = match part {
            Part::Layer(row) => turn.experts.remove(&row),
            Part::Begin | Part::Head => Some(Duration::ZERO),
        };
        let (began, before) = began;
        let timing = experts.filter(|_| before == read).map(|experts| Timing {
            tokens,
            part,
            work: began.until(end),
            experts,
        });
        self.timing.extend(timing);
    }

    /// Learns what the parts timed took, as far as they are done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when their work failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        while let Some(timing) = self.timing.front() {
            let Some(took) = timing.work.took()? else {
                break;
            };
            self.push(timing.tokens, timing.part, took, timing.experts);
            self.timing.pop_front();
        }
        Ok(())
    }

    /// Adds that `part` took `took` in a pass of `tokens` tokens, with experts that usually take `experts`.
    fn push(&mut self, tokens: TokenCount, part: Part, took: Duration, experts: Duration) {
        // One quicker than its experts usually are counts as well, so that every part gets a time.
        let besides = took.saturating_sub(experts);
        let turns = self.passes.entry(tokens).or_default();
        turns
            .parts
            .entry(part)
            .or_default()
            .push(besides.as_secs_f64());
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
