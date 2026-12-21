//! Readies the cards for a read after an answer, and weighs whether it is worth it: what the read would save,
//! against what a short request in its place would cost.

#[cfg(test)]
mod tests;

use super::Desk;
use super::between::Work;
use super::following::{After, Followed};
use crate::experts::places::ForReads;
use std::fmt;
use std::time::Duration;

/// Readying the cards for a read between answers, every other time a long read may follow, so that reads after
/// both tell what it saves.
#[derive(Debug, Default)]
pub(super) struct Readying {
    /// The answer that ended last, what followed such answers, and whether a long read may follow it; until weighed.
    ended: Option<(After, Followed, bool)>,
    /// Whether the places are being readied.
    under_way: bool,
    /// Whether the cards were readied the last time a long read might follow.
    took: bool,
}

impl Readying {
    /// Notes that an answer ended as `after`, such answers having been `followed` as they were, and whether a `long`
    /// read may follow it.
    pub(super) fn ended(&mut self, after: After, followed: &Followed, long: bool) {
        self.ended = Some((after, followed.clone(), long));
    }

    /// Whether to ready the cards after an answer that a `long` read may follow: every other time one may.
    fn readies(&mut self, long: bool) -> bool {
        if long {
            self.took = !self.took;
        }
        long && self.took
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Readying {
    /// Weighs readying the cards for a read and tells the outcome, readies them where it is their turn, and goes on
    /// with their moves.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let places = desk.model.places();
        if self.under_way {
            self.under_way = places.ready_slice().unwrap_or_else(|err| {
                tracing::warn!("the cards stay as they are for a read: {err}");
                false
            });
            if !self.under_way {
                tracing::info!("the cards are ready for a read");
            }
            return true;
        }
        let Some((after, followed, long)) = self.ended.take() else {
            return false;
        };
        if let Some(odds) = places
            .for_reads()
            .and_then(|reads| Odds::of(&followed, reads))
        {
            tracing::info!("after {after}, {odds}");
        } else {
            tracing::debug!("after {after}, no reads yet tell what readying for one saves");
        }
        if self.readies(long) {
            self.under_way = places.ready().unwrap_or_else(|err| {
                tracing::warn!("the cards stay as they are for a read: {err}");
                false
            });
            let readied = if self.under_way {
                "readied"
            } else {
                "left, as no plan readies them,"
            };
            tracing::info!("after {after}, the cards are {readied} for a read");
        } else if long {
            tracing::info!(
                "after {after}, the cards stay as they are, as every other time a long read may follow"
            );
        }
        true
    }

    /// The next answer puts the weighing out of date, and its first pass ends readying.
    fn give_way(&mut self) {
        self.ended = None;
        self.under_way = false;
    }
}

/// What readying the cards for a read after an answer hinges on.
#[derive(Clone, Copy, Debug)]
struct Odds {
    /// The share of the requests after such answers that read long.
    long: f64,
    /// The picks of such a long read on average.
    picks: f64,
    /// The share of a read's picks that readying adds to those the cards hold.
    gained: f64,
    /// What a pick a read missed takes.
    missed: Duration,
    /// The share of readying done before the next request, on average.
    done: f64,
    /// What the links take to bring back the loan and what readying moved.
    back: Duration,
}

impl Odds {
    /// Those after answers `followed` as they were, the reads so far telling `reads`; none until they tell what a
    /// missed pick takes.
    fn of(followed: &Followed, reads: ForReads) -> Option<Self> {
        let done = followed.done(reads.moves);
        Some(Self {
            long: followed.long(),
            picks: followed.long_read() * reads.picks,
            gained: reads.gained,
            missed: reads.missed?,
            done,
            back: reads.lent + reads.moves.mul_f64(done),
        })
    }

    /// What readying saves on the next read, on average.
    fn saves(&self) -> Duration {
        let picks = self.long * self.picks * self.gained * self.done;
        seconds(self.missed.as_secs_f64() * picks)
    }

    /// What readying costs where a short request comes in place of the read, on average.
    fn costs(&self) -> Duration {
        seconds(self.back.as_secs_f64() * (1.0 - self.long))
    }

    /// Whether readying saves more than it costs.
    fn worth(&self) -> bool {
        self.saves() > self.costs()
    }
}

/// A span of `seconds`, none where they are fewer than none.
fn seconds(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds.max(0.0)).unwrap_or(Duration::MAX)
}

impl fmt::Display for Odds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (saves, costs) = (self.saves(), self.costs());
        let worth = if self.worth() {
            "worth it"
        } else {
            "not worth it"
        };
        let (long, gained, done) = (self.long * 100.0, self.gained * 100.0, self.done * 100.0);
        let (picks, missed, back) = (self.picks, self.missed, self.back);
        write!(
            f,
            "readying the cards for a read saves {saves:.1?} and costs {costs:.1?}, {worth}: {long:.0}% of the \
             requests after it read long, of {picks:.0} picks; readying adds {gained:.1}% of them to the cards, a \
             missed pick takes {missed:?}, {done:.0}% of it is done in time, and the links take {back:.1?} to bring \
             back the loan and what it moved"
        )
    }
}
