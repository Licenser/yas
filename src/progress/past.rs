//! How fast a load goes, by looking at it again and again.

#[cfg(test)]
mod tests;

use super::{LoadProgress, Snapshot, Tally};
use crate::gpu::Bytes;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::scene::{Coming, Load};
use yas_plan::units::{self, Rate, Seconds};

/// How far back the speeds go, long enough for steady figures.
const SPAN: Duration = Duration::from_secs(1);

/// A load, and how it stood when it was looked at of late.
#[derive(Debug)]
pub struct Past {
    progress: Arc<LoadProgress>,
    /// The oldest first.
    looks: VecDeque<(Instant, Snapshot)>,
    /// The first look at as much to read as there is now, and what was read by then.
    since: Option<(Instant, Tally)>,
}

impl Past {
    /// The load that `progress` tells of, not looked at yet.
    #[must_use]
    pub fn of(progress: Arc<LoadProgress>) -> Self {
        Self {
            progress,
            looks: VecDeque::new(),
            since: None,
        }
    }

    /// Whether it is of the load that `progress` tells of.
    #[must_use]
    pub fn is_of(&self, progress: &Arc<LoadProgress>) -> bool {
        Arc::ptr_eq(&self.progress, progress)
    }

    /// The load as it stands at `at`, with the speeds of what still comes since a look about [`SPAN`] ago; none before
    /// it is known which GPUs it goes to.
    pub fn look(&mut self, at: Instant) -> Option<Load> {
        let now = self.progress.snapshot();
        let ago = |then: Instant| at.saturating_duration_since(then);
        while (self.looks.get(1)).is_some_and(|(then, _)| ago(*then) >= SPAN) {
            self.looks.pop_front();
        }
        let before = self.looks.front();
        let coming = |tally: fn(&Snapshot, usize) -> Tally, card| {
            let its = tally(&now, card);
            let coming = before.filter(|_| its.done < its.total);
            let since = coming.map(|(then, look)| (ago(*then), tally(look, card)));
            Coming {
                done: bytes(its.done),
                total: bytes(its.total),
                rate: since.and_then(|(took, then)| rate(its.done.0 - then.done.0, took)),
            }
        };
        let since = self.since.filter(|(_, then)| then.total == now.read.total);
        let (then, read) = since.unwrap_or((at, now.read));
        let left = left(now.read, read, ago(then));
        let cards = now.cards.iter().enumerate();
        let cards = cards.map(|(card, gpu)| {
            let number = u32::try_from(gpu.0).unwrap_or(u32::MAX);
            (number, coming(Snapshot::on_card, card))
        });
        let load = Load {
            step: now.phase.words().to_owned(),
            read: coming(|look, _| look.read, 0),
            left,
            memory: coming(|look, _| look.memory, 0),
            cards: cards.collect(),
        };
        self.since = Some((then, read));
        self.looks.push_back((at, now));
        (!load.cards.is_empty()).then_some(load)
    }
}

/// How long the rest of what is read takes, as `now` it stands and `took` ago stood as `then`: as fast as it went all
/// that time, which a short stall of the disk changes little.
fn left(now: Tally, then: Tally, took: Duration) -> Option<Seconds> {
    let Rate(rate) = rate(now.done.0 - then.done.0, took)?;
    let rest = now.total.0 - now.done.0;
    (took >= SPAN && rest > 0).then(|| units::Bytes(rest as u64).at(Rate(rate)))
}

/// The speed at which `count` bytes came in `took`, where any did.
#[expect(
    clippy::cast_precision_loss,
    reason = "a speed needs no more than f64's 53 bits"
)]
fn rate(count: usize, took: Duration) -> Option<Rate> {
    (count > 0 && !took.is_zero()).then_some(Rate(count as f64 / took.as_secs_f64()))
}

fn bytes(bytes: Bytes) -> units::Bytes {
    units::Bytes(bytes.0 as u64)
}
