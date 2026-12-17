//! Which experts that lie on no card are copied to the pass's card and which the host runs, by what
//! both took of late.

#[cfg(test)]
mod tests;

use crate::experts::ExpertId;
use crate::experts::limits::HOST_TOKENS;
use crate::gpu::{Bytes, GpuError, TimedCopies};
use crate::timings::{Timings, count};
use std::cmp::Reverse;
use std::time::Duration;

/// The latest times of work alike, in seconds for each byte gone over.
pub(super) type Rate = Timings<3, 15>;

/// The way from memory to a card.
#[derive(Debug, Default)]
pub(super) struct Link {
    pub(super) rate: Rate,
    /// Copies of so many bytes that are being timed.
    timing: Option<(Bytes, TimedCopies)>,
}

impl Link {
    /// Learns what the copies timed took, once they are done, and then times `copies`.
    pub(super) fn learn(&mut self, copies: Option<(Bytes, TimedCopies)>) -> Result<(), GpuError> {
        if let Some((bytes, timed)) = &self.timing {
            let Some(took) = timed.took()? else {
                return Ok(());
            };
            self.rate.push(took.as_secs_f64() / count(bytes.0));
        }
        self.timing = copies;
        Ok(())
    }
}

/// An expert of a layer that no card holds, and how many tokens picked it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Loose {
    pub(super) id: ExpertId,
    pub(super) tokens: usize,
    pub(super) bytes: Bytes,
}

impl Loose {
    /// The bytes the host goes over to run it: its own once to read them, and once for each token.
    pub(super) fn gone_over(&self) -> f64 {
        count(self.bytes.0) * (1.0 + count(self.tokens))
    }
}

/// The tokens of a pass whose rows the host gets for its experts, and sends sums back for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    pub(super) tokens: usize,
    pub(super) row: Bytes,
    /// Whether other cards need rows whatever the host runs.
    pub(super) anyway: bool,
}

/// What passes timed of a layer: copies of so many bytes to its card, and the bytes the host went
/// over for the experts it ran.
#[derive(Debug, Default)]
pub(super) struct Timed {
    pub(super) copies: Option<(Bytes, TimedCopies)>,
    pub(super) host: Option<(f64, Duration)>,
}

/// What the host's work costs: the bytes the link copies while the host goes over one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Costs(f64);

impl Costs {
    /// Those by the times of the `link` and the `host`; until both are known, the two take as long
    /// for an expert of [`HOST_TOKENS`] tokens.
    pub(super) fn of(link: &Link, host: &Rate) -> Self {
        let timed = host.typical().zip(link.rate.typical());
        Self(timed.map_or(1.0 / count(1 + HOST_TOKENS), |(host, link)| host / link))
    }

    /// Those of `loose` to copy, in their order there, for the layer to end the soonest: copies and the
    /// host run side by side, so the experts of the most tokens are copied until both take as long.
    /// The host keeps those it runs sooner than they are copied, unless it then has no part at all.
    pub(super) fn copied(self, loose: &[Loose], rows: Rows) -> Vec<ExpertId> {
        let mut order: Vec<&Loose> = loose.iter().collect();
        order.sort_by_key(|expert| Reverse(expert.tokens));
        let mut split = Split {
            copies: 0.0,
            host: loose.iter().map(|expert| self.run(expert)).sum(),
            picks: loose.iter().map(|expert| expert.tokens).sum(),
        };
        let slower = order.iter().position(|e| self.run(e) <= count(e.bytes.0));
        let (mut best, mut most) = (split.time(rows), 0);
        for (i, expert) in order.iter().enumerate() {
            split.copies += count(expert.bytes.0);
            split.host -= self.run(expert);
            split.picks -= expert.tokens;
            let time = split.time(rows);
            let may = slower.is_none_or(|slower| i < slower) || split.picks == 0;
            if may && time < best {
                (best, most) = (time, i + 1);
            }
        }
        let mut copied: Vec<ExpertId> = order[..most].iter().map(|expert| expert.id).collect();
        copied.sort_unstable();
        copied
    }

    /// What the host takes to run `expert`, in bytes copied meanwhile.
    fn run(self, expert: &Loose) -> f64 {
        expert.gone_over() * self.0
    }
}

/// A layer's loose experts split between copies and the host, in bytes copied meanwhile.
#[derive(Clone, Copy, Debug)]
struct Split {
    copies: f64,
    host: f64,
    /// The picks of the host's experts.
    picks: usize,
}

impl Split {
    /// How long the layer takes for both: the host waits for its rows, the card for the host's sums.
    fn time(self, rows: Rows) -> f64 {
        let tokens = if rows.anyway {
            rows.tokens
        } else {
            rows.tokens.min(self.picks)
        };
        let rows = count(tokens) * count(rows.row.0);
        self.copies.max(rows + self.host) + rows
    }
}
