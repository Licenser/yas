//! Whether readying the cards for a read after an answer is worth it: what the read would save, against what a
//! short request in its place would cost.

#[cfg(test)]
mod tests;

use super::Desk;
use super::between::Work;
use super::following::{After, Followed};
use crate::experts::places::ForReads;
use std::fmt;
use std::time::Duration;

/// The answer that ended last and what followed such answers, weighed once between answers.
#[derive(Debug, Default)]
pub(super) struct Readying(Option<(After, Followed)>);

impl Readying {
    /// Notes that an answer ended as `after`, such answers having been `followed` as they were.
    pub(super) fn ended(&mut self, after: After, followed: &Followed) {
        self.0 = Some((after, followed.clone()));
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Readying {
    /// Weighs readying the cards for a read and tells the outcome.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let Some((after, followed)) = self.0.take() else {
            return false;
        };
        let reads = desk.model.places().for_reads();
        if let Some(odds) = reads.and_then(|reads| Odds::of(&followed, reads)) {
            tracing::info!("after {after}, {odds}");
        } else {
            tracing::debug!("after {after}, no reads yet tell what readying for one saves");
        }
        true
    }

    /// The next answer puts the weighing out of date.
    fn give_way(&mut self) {
        self.0 = None;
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
