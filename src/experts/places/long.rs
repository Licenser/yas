//! What it saves a long pass that a card holds an expert: a layer ends once its card, its copies and the host are
//! all done, so an expert is worth only what its layer waits for without it.

#[cfg(test)]
mod tests;

use super::{Loan, State};
use crate::experts::ExpertId;
use crate::experts::costs::Prices;
use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::{Bytes, GpuError, Reached, TimedWork};
use crate::timings::{Timings, count};
use std::collections::{BTreeMap, VecDeque};
use yas_plan::heat::Heats;
use yas_plan::units::Experts;

/// What long passes took of late in their layers besides the experts, for each token.
#[derive(Debug, Default)]
pub(super) struct LongPasses {
    layers: BTreeMap<usize, Parts>,
    timing: VecDeque<Timing>,
    /// The tokens of the last.
    tokens: usize,
}

/// The seconds a token of a layer's parts took of late.
#[derive(Debug, Default)]
struct Parts {
    /// Up to its routes, what runs beside its experts' picks included.
    before: Timings<1, 5>,
    /// Once its experts' outputs are there.
    after: Timings<1, 5>,
}

/// A layer's parts on a card, until it is done with them.
#[derive(Debug)]
struct Timing {
    row: usize,
    tokens: usize,
    before: TimedWork,
    after: TimedWork,
}

/// A layer under way in a long pass.
#[derive(Debug)]
pub(super) struct UnderWay {
    row: usize,
    tokens: usize,
    at: At,
}

/// How far a layer is.
#[derive(Debug)]
enum At {
    Start(Reached),
    Experts(TimedWork),
    After(TimedWork, Reached),
}

impl UnderWay {
    /// The layer of row `row`, which starts at `start`.
    pub(super) fn new(row: usize, start: Reached) -> Self {
        Self {
            row,
            tokens: 0,
            at: At::Start(start),
        }
    }

    /// Notes that its experts are to run for `tokens` tokens once the card has `reached` here.
    pub(super) fn routed(self, tokens: usize, reached: Reached) -> Self {
        let at = match self.at {
            At::Start(start) => At::Experts(start.until(reached)),
            at => at,
        };
        Self { tokens, at, ..self }
    }

    /// Notes that its experts' outputs are there once the card has `reached` here.
    pub(super) fn summed(self, reached: Reached) -> Self {
        let at = match self.at {
            At::Experts(before) => At::After(before, reached),
            at => at,
        };
        Self { at, ..self }
    }
}

/// What a layer takes in a long pass, in seconds, and how its experts can run.
#[derive(Clone, Copy, Debug)]
struct LayerTakes {
    /// The card's work up to the routes, and all of its work.
    before: f64,
    card: f64,
    /// Whether copies go over before its routes are known, beside the layer before.
    ahead: bool,
    /// The most bytes of experts copied over for the layer.
    room: Bytes,
}

/// An expert of a layer in a long pass, and how many of its tokens are expected to pick it.
#[derive(Clone, Copy, Debug)]
struct Expected {
    id: ExpertId,
    tokens: f64,
    bytes: Bytes,
}

impl Expected {
    /// The bytes the host is expected to go over for it: its own once if any token picks it, and once for each.
    fn on_host(&self) -> f64 {
        count(self.bytes.0) * (1.0 - (-self.tokens).exp() + self.tokens)
    }
}

impl LongPasses {
    /// Notes that a pass of `tokens` tokens comes, as those to come may be if it is a long one.
    pub(super) fn pass(&mut self, tokens: usize) {
        if tokens >= PREFETCH_TOKENS {
            self.tokens = tokens;
        }
    }

    /// Ends `layer`, once the card has reached `end`.
    pub(super) fn ended(&mut self, layer: UnderWay, end: Reached) {
        let UnderWay { row, tokens, at } = layer;
        if let At::After(before, from) = at {
            self.timing.push_back(Timing {
                row,
                tokens,
                before,
                after: from.until(end),
            });
        }
    }

    /// Learns what the layers took that the cards are done with.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when their work failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        while let Some(timing) = self.timing.front() {
            let (Some(before), Some(after)) = (timing.before.took()?, timing.after.took()?) else {
                break;
            };
            let parts = self.layers.entry(timing.row).or_default();
            let tokens = count(timing.tokens.max(1));
            parts.before.push(before.as_secs_f64() / tokens);
            parts.after.push(after.as_secs_f64() / tokens);
            self.timing.pop_front();
        }
        Ok(())
    }

    /// The seconds `tokens` tokens in the layer of row `row` take the card before its routes and after its experts,
    /// once timed.
    fn besides(&self, row: usize, tokens: usize) -> Option<(f64, f64)> {
        let parts = self.layers.get(&row)?;
        let all = |each: f64| each * count(tokens);
        Some((all(parts.before.typical()?), all(parts.after.typical()?)))
    }
}

impl State<'_> {
    /// How much each expert of the layers of `rows`, of up to `experts` each, saves a long pass where a card holds
    /// it, as a planner takes heats; none until long passes and what runs experts were timed.
    pub(super) fn saved_in_reads(&self, rows: &[usize], experts: Experts) -> Option<Heats> {
        if self.long.layers.is_empty() {
            return None;
        }
        // TODO: count what goes to the other cards for a layer alone too.
        let copied = |loan: &Loan| Some((loan.card, loan.long.as_ref()?.each_layer()));
        let (c, room) = self.loans.iter().find_map(copied)?;
        let card = &self.cards[c];
        let weight = self.read_heats.weight();
        let each_layer = experts.0 as usize;
        let mut rates = vec![0.0; rows.len() * each_layer];
        for &row in rows {
            let owner = self.owner(row);
            let layer = self.layer(owner);
            let rate = |id| self.read_heats.rate((owner, id), weight);
            let ids = || (0..layer.routed.count()).map(ExpertId);
            let tokens = self.long.tokens.min(layer.runs.reads.0 as usize);
            let (before, after) = self.long.besides(row, tokens).unwrap_or_default();
            let all: f64 = ids().map(rate).sum();
            let each = if all > 0.0 {
                count(tokens * layer.used) / all
            } else {
                0.0
            };
            let expected = ids().map(|id| Expected {
                id,
                tokens: rate(id) * each,
                bytes: layer.needs(id),
            });
            let expected: Vec<Expected> = expected.collect();
            let picked = expected
                .iter()
                .map(|expert| expert.tokens * count(expert.bytes.0));
            let ran = card.takes(tokens, whole(picked.sum())).unwrap_or_default();
            let takes = LayerTakes {
                before,
                card: before + ran.as_secs_f64() + after,
                ahead: rows.first() != Some(&row) && tokens >= PREFETCH_TOKENS,
                room,
            };
            let at = rows.binary_search(&owner).ok()? * each_layer;
            let own = &mut rates[at..at + each_layer];
            let saved = saved(takes, expected.clone(), &card.link.up.prices, &self.host)?;
            let save = saved.iter().filter(|(_, saved)| *saved > 0.0).count();
            for (id, saved) in saved {
                own[id.0] += order(saved, expected[id.0].tokens);
            }
            tracing::debug!(
                "a long pass of {tokens} tokens takes the card {:.0} ms for layer {row}, {:.0} before its routes, and \
                 {save} of its experts save it time",
                takes.card * 1e3,
                before * 1e3
            );
        }
        Some(Heats::at_rates(experts, rates))
    }
}

/// The seconds that each of `experts`, a layer's, saves a long pass where a card holds it and those before it, in the
/// order they are best held: the most picked first. Those that end the layer sooner only together share what they
/// save. None before the `link` and the `host` have prices.
fn saved(
    layer: LayerTakes,
    mut experts: Vec<Expected>,
    link: &Prices,
    host: &Prices,
) -> Option<Vec<(ExpertId, f64)>> {
    experts.sort_by(|a, b| b.tokens.total_cmp(&a.tokens).then(a.id.cmp(&b.id)));
    let sums = |of: &dyn Fn(&Expected) -> f64| {
        let mut sums = vec![0.0];
        sums.extend(experts.iter().scan(0.0, |sum, expert| {
            *sum += of(expert);
            Some(*sum)
        }));
        sums
    };
    let (copied, hosted) = (
        sums(&|expert| count(expert.bytes.0)),
        sums(&Expected::on_host),
    );
    let last = experts.len();
    let seconds = |prices: &Prices, bytes: f64| {
        if bytes > 0.0 {
            prices.seconds(whole(bytes))
        } else {
            Some(0.0)
        }
    };
    let from = if layer.ahead { 0.0 } else { layer.before };
    // How long the layer takes with those from `held` on missing, of which the most picked are copied over.
    let takes = |held: usize| {
        let room = count(layer.room.0);
        let most = copied.partition_point(|&bytes| bytes - copied[held] <= room) - 1;
        let both = |copies: usize| {
            let link = from + seconds(link, copied[copies] - copied[held])?;
            let host = seconds(host, hosted[last] - hosted[copies])?;
            Some((link, layer.before + host))
        };
        let (mut low, mut high) = (held, most.max(held));
        while low < high {
            let mid = low.midpoint(high);
            let (link, host) = both(mid)?;
            if link < host {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let longest = |copies| both(copies).map(|(link, host)| link.max(host));
        let less = longest(low.saturating_sub(1).max(held))?;
        Some(longest(low)?.min(less).max(layer.card))
    };
    let times: Option<Vec<f64>> = (0..=last).map(takes).collect();
    let each = falls(&times?);
    Some(experts.iter().map(|expert| expert.id).zip(each).collect())
}

/// How much each step of `times` falls along the line below them that only flattens.
fn falls(times: &[f64]) -> Vec<f64> {
    let mut line: Vec<usize> = Vec::new();
    let fall = |from: usize, to: usize| (times[from] - times[to]) / count(to - from);
    for at in 0..times.len() {
        while let [.., before, last] = line[..]
            && fall(before, last) <= fall(last, at)
        {
            line.pop();
        }
        line.push(at);
    }
    let steps = line.windows(2);
    steps
        .flat_map(|ends| {
            let each = fall(ends[0], ends[1]).max(0.0);
            std::iter::repeat_n(each, ends[1] - ends[0])
        })
        .collect()
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bytes of a layer's experts, far below 2^52 and never negative"
)]
fn whole(bytes: f64) -> Bytes {
    Bytes(bytes as usize)
}

/// `saved` as rates that order experts by it, equal ones by how many tokens pick them.
fn order(saved: f64, tokens: f64) -> f64 {
    /// So little that it orders only experts that save the same.
    const LEAST: f64 = 1e-9;
    saved + LEAST * tokens
}
