//! What passes of a few tokens take besides their experts, timed one part a pass, or every part where that
//! is asked for.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, GpuError, Reached, TimedWork};
use crate::stats::{Milliseconds, Took};
use crate::threads::crew;
use crate::timings::Timings;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::time::{Duration, Instant};
use yas_plan::live;

/// How many of the latest times of a part are kept, and from how many on it has one.
const HELD: usize = 15;
const ENOUGH: usize = 3;

/// The most layers whose waits for a place are compared.
const LAYERS: usize = 256;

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

/// What ran the experts of a layer: how long the host took, and the bytes each card went over.
#[derive(Clone, Debug, Default)]
pub(super) struct Ran {
    pub(super) host: Duration,
    pub(super) cards: Vec<(usize, Bytes)>,
}

/// The latest times of a part, its experts included, with what ran them, and when the last was taken.
#[derive(Debug, Default)]
struct Times {
    latest: VecDeque<(Duration, Ran)>,
    last: Option<Instant>,
}

/// The times of a pass's parts, and how many passes were to time one.
#[derive(Debug, Default)]
struct Turns {
    parts: BTreeMap<Part, Times>,
    taken: usize,
}

/// The work of `part` in a pass of `tokens` tokens, whose experts `ran` ran.
#[derive(Debug)]
struct Timing {
    tokens: TokenCount,
    part: Part,
    work: TimedWork,
    ran: Ran,
}

/// What a pass is to time.
#[derive(Debug, Default)]
pub(super) struct Turn {
    /// The only part to time, or every one.
    only: Option<Part>,
    under_way: Option<UnderWay>,
    /// What ran the experts of the layers run so far, by the rows.
    experts: BTreeMap<usize, Ran>,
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

    /// Notes that `ran` ran the experts of the layer of row `row`.
    pub(super) fn ran(&mut self, row: usize, ran: Ran) {
        self.experts.insert(row, ran);
    }
}

impl Ran {
    /// How long the slowest place took, a card what `price` gives for it and its bytes, once all have one.
    fn longest(&self, price: impl Fn(usize, Bytes) -> Option<Duration>) -> Option<Duration> {
        let mut cards = self.cards.iter();
        cards.try_fold(self.host, |most, &(card, bytes)| {
            Some(most.max(price(card, bytes)?))
        })
    }
}

/// A place that runs experts beside the card that runs the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Elsewhere {
    Host,
    Card(usize),
}

impl Ran {
    /// The places beside the first card that ran some.
    fn beside(&self) -> impl Iterator<Item = Elsewhere> {
        let host = (!self.host.is_zero()).then_some(Elsewhere::Host);
        let cards = self
            .cards
            .iter()
            .map(|&(card, _)| card)
            .filter(|&card| card > 0);
        host.into_iter().chain(cards.map(Elsewhere::Card))
    }
}

impl Times {
    /// How many seconds longer the part takes besides its experts where `beside` runs some than where the first card runs
    /// all, once both were timed often enough.
    fn trip(
        &self,
        beside: Elsewhere,
        price: impl Fn(usize, Bytes) -> Option<Duration>,
    ) -> Option<f64> {
        let typical = |places: &[Elsewhere]| {
            let mut times = Timings::<ENOUGH, HELD>::default();
            for (took, ran) in &self.latest {
                if ran.beside().eq(places.iter().copied()) {
                    times.push(took.saturating_sub(ran.longest(&price)?).as_secs_f64());
                }
            }
            times.typical()
        };
        Some((typical(&[beside])? - typical(&[])?).max(0.0))
    }

    /// Adds the latest, which takes the place of the oldest once `HELD` are there.
    fn push(&mut self, took: Duration, ran: Ran) {
        if self.latest.len() == HELD {
            self.latest.pop_front();
        }
        self.latest.push_back((took, ran));
        self.last = Some(Instant::now());
    }

    /// What the part typically takes besides its experts, which take what `price` gives for a card and its
    /// bytes.
    fn besides(&self, price: impl Fn(usize, Bytes) -> Option<Duration>) -> Option<Took> {
        let mut times = Timings::<ENOUGH, HELD>::default();
        for (took, ran) in &self.latest {
            // One quicker than its experts usually are counts as well, so that every part gets a time.
            times.push(took.saturating_sub(ran.longest(&price)?).as_secs_f64());
        }
        Some(Took {
            milliseconds: Milliseconds(times.typical()? * 1e3),
            timed: self.last?,
        })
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
        parts.all(|times| times.latest.len() >= ENOUGH)
    }

    /// Takes the part of `turn` under way in a pass of `tokens` tokens, done at `end`, unless it waited for
    /// the disk, as `read` layers had by then, or what ran its experts is unknown.
    pub(super) fn ended(&mut self, turn: &mut Turn, tokens: TokenCount, end: Reached, read: usize) {
        let Some(UnderWay { part, began }) = turn.under_way.take() else {
            return;
        };
        // Known as a part of these passes from now on, with or without a time.
        let turns = self.passes.entry(tokens).or_default();
        turns.parts.entry(part).or_default();
        let ran = match part {
            Part::Layer(row) => turn.experts.remove(&row),
            Part::Begin | Part::Head => Some(Ran::default()),
        };
        let (began, before) = began;
        let timing = ran.filter(|_| before == read).map(|ran| Timing {
            tokens,
            part,
            work: began.until(end),
            ran,
        });
        self.timing.extend(timing);
    }

    /// Learns what the parts timed took, as far as they are done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when their work failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        while let Some(timing) = self.timing.pop_front() {
            let Some(took) = timing.work.took()? else {
                self.timing.push_front(timing);
                break;
            };
            self.push(timing.tokens, timing.part, took, timing.ran);
        }
        Ok(())
    }

    /// Adds that `part` took `took` in a pass of `tokens` tokens, with the experts that `ran` ran.
    fn push(&mut self, tokens: TokenCount, part: Part, took: Duration, ran: Ran) {
        let turns = self.passes.entry(tokens).or_default();
        turns.parts.entry(part).or_default().push(took, ran);
    }

    /// The time of each part timed often enough besides its experts, which take what `price` gives for a card,
    /// a pass's tokens and bytes, by the tokens of the passes, then in their order.
    fn times(
        &self,
        of: impl Fn(Part) -> bool,
        price: impl Fn(usize, TokenCount, Bytes) -> Option<Duration> + Sync,
    ) -> impl Iterator<Item = (TokenCount, Part, Took)> {
        let parts = self.passes.iter().flat_map(|(&tokens, turns)| {
            (turns.parts.iter()).map(move |(&part, times)| (tokens, part, times))
        });
        let parts = parts.filter(move |&(_, part, _)| of(part));
        let took = |(tokens, part, times): (_, _, &Times)| {
            let took = times.besides(|card, bytes| price(card, tokens, bytes))?;
            Some((tokens, part, took))
        };
        crew().map(parts.collect(), took).into_iter().flatten()
    }

    /// Each layer's time besides its experts, which take what `price` gives for a card, a pass's tokens and
    /// bytes, by the tokens of the passes, then by the rows.
    pub(super) fn layers(
        &self,
        price: impl Fn(usize, TokenCount, Bytes) -> Option<Duration> + Sync,
    ) -> Vec<LayerTime> {
        let layers = self
            .times(|part| matches!(part, Part::Layer(_)), price)
            .filter_map(|(tokens, part, took)| match part {
                Part::Layer(row) => Some(LayerTime { row, tokens, took }),
                Part::Begin | Part::Head => None,
            });
        layers.collect()
    }

    /// What a layer of a pass of `tokens` tokens waits for `beside` besides its run of experts, which `price` gives for a
    /// card's: for the rows' way there and the sums' way back.
    pub(super) fn trip(
        &self,
        tokens: TokenCount,
        beside: Elsewhere,
        price: impl Fn(usize, Bytes) -> Option<Duration>,
    ) -> Option<Took> {
        let mut trips = Timings::<1, LAYERS>::default();
        let mut timed = None;
        for (part, times) in &self.passes.get(&tokens)?.parts {
            if let (Part::Layer(_), Some(trip)) = (part, times.trip(beside, &price)) {
                trips.push(trip);
                timed = timed.max(times.last);
            }
        }
        Some(Took {
            milliseconds: Milliseconds(trips.typical()? * 1e3),
            timed: timed?,
        })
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
        let its = self.times(move |other| other == part, |_, _, _| None);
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
