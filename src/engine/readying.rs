//! Readies the cards for a read after an answer where that is worth it: what requests took after readying and after
//! none tells what it saves long reads and what it costs the answers to short requests.

#[cfg(test)]
mod tests;

use super::Desk;
use super::between::Work;
use super::following::{After, Followed};
use crate::tokens::TokenCount;
use std::fmt;
use std::time::Duration;

/// Readying the cards for a read between answers, as what requests took after it and after none tells.
#[derive(Debug)]
pub(super) struct Readying {
    /// The answer that ended last, what followed such answers, and whether a long read may follow it; until weighed.
    ended: Option<(After, Followed, bool)>,
    /// Whether the places are being readied.
    under_way: bool,
    /// Whether the cards were readied after the last answer.
    readied: bool,
    /// Whether the last answer that a long read might follow readied the cards, while requests tell too little.
    turn: bool,
    outcomes: Outcomes,
    /// The fewest tokens of a long read.
    long: TokenCount,
}

impl Readying {
    /// One for reads of `long` tokens or more being long.
    pub(super) fn new(long: TokenCount) -> Self {
        Self {
            ended: None,
            under_way: false,
            readied: false,
            turn: false,
            outcomes: Outcomes::default(),
            long,
        }
    }

    /// Notes what the request after the last answer took: its prompt's `read` and its `answer`, each as its tokens and
    /// their time.
    pub(super) fn took(
        &mut self,
        read: Option<(TokenCount, Duration)>,
        answer: Option<(TokenCount, Duration)>,
    ) {
        let took = if self.readied {
            &mut self.outcomes.readied
        } else {
            &mut self.outcomes.not
        };
        took.add(read, answer, self.long);
    }

    /// Notes that an answer ended as `after`, such answers having been `followed` as they were, and whether a `long`
    /// read may follow it.
    pub(super) fn ended(&mut self, after: After, followed: &Followed, long: bool) {
        self.ended = Some((after, followed.clone(), long));
        self.readied = false;
    }

    /// Whether to ready the cards after an answer that a `long` read may follow while requests tell too little: every
    /// other time one may.
    fn alternates(&mut self, long: bool) -> bool {
        if long {
            self.turn = !self.turn;
        }
        long && self.turn
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Readying {
    /// Weighs readying the cards for a read and tells the outcome, readies them where that is worth it, and goes on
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
        let readies = if let Some(odds) = Odds::of(&followed, &self.outcomes) {
            tracing::info!("after {after}, {odds}");
            long && odds.worth()
        } else {
            if long {
                tracing::info!(
                    "after {after}, too few requests after readying and after none tell what it saves, so the \
                     cards are readied every other time a long read may follow"
                );
            }
            self.alternates(long)
        };
        if readies {
            self.under_way = places.ready().unwrap_or_else(|err| {
                tracing::warn!("the cards stay as they are for a read: {err}");
                false
            });
            self.readied = self.under_way;
            let state = if self.readied {
                "readied"
            } else {
                "left, as no plan readies them,"
            };
            tracing::info!("after {after}, the cards are {state} for a read");
        }
        true
    }

    /// The next answer puts the weighing out of date, and its first pass ends readying.
    fn give_way(&mut self) {
        self.ended = None;
        self.under_way = false;
    }
}

/// The mean of some values.
#[derive(Clone, Copy, Debug, Default)]
struct Mean {
    count: u64,
    sum: f64,
}

impl Mean {
    fn add(&mut self, value: f64) {
        self.count += 1;
        self.sum += value;
    }

    /// Their mean, none before any.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    fn of(self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }
}

/// What requests took after one choice: the seconds of a token of their long reads, by the doubling of their tokens,
/// and those of a token of the answers to the others.
#[derive(Clone, Debug, Default)]
struct Took {
    reads: Vec<Mean>,
    answers: Mean,
}

impl Took {
    /// Notes a request whose prompt's `read` and `answer` took as long as they tell, a read of `long` tokens or more
    /// being long.
    fn add(
        &mut self,
        read: Option<(TokenCount, Duration)>,
        answer: Option<(TokenCount, Duration)>,
        long: TokenCount,
    ) {
        let per_token = |(tokens, took): (TokenCount, Duration)| {
            (tokens.0 > 0).then(|| took.as_secs_f64() / f64::from(tokens.0))
        };
        if let Some(read) = read.filter(|&(tokens, _)| tokens >= long) {
            let doubling = read.0.0.max(1).ilog2() as usize;
            if self.reads.len() <= doubling {
                self.reads.resize(doubling + 1, Mean::default());
            }
            if let Some(took) = per_token(read) {
                self.reads[doubling].add(took);
            }
        } else if let Some(took) = answer.and_then(per_token) {
            self.answers.add(took);
        }
    }
}

/// What requests took after the cards were readied for a read, and after they were not.
#[derive(Clone, Debug, Default)]
struct Outcomes {
    readied: Took,
    not: Took,
}

impl Outcomes {
    /// The seconds of a token that readying saved long reads: of the doublings of tokens that reads after both had,
    /// each weighing as many reads as it had; none before such reads.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    fn saved(&self) -> Option<f64> {
        let (mut reads, mut saved) = (0.0, 0.0);
        for (not, readied) in self.not.reads.iter().zip(&self.readied.reads) {
            if let (Some(before), Some(after)) = (not.of(), readied.of()) {
                let these = (not.count + readied.count) as f64;
                reads += these;
                saved += these * (before - after);
            }
        }
        (reads > 0.0).then(|| saved / reads)
    }

    /// The seconds of a token that readying cost the answers to short requests; none before answers after both.
    fn cost(&self) -> Option<f64> {
        Some(self.readied.answers.of()? - self.not.answers.of()?)
    }
}

/// What readying the cards for a read after an answer hinges on.
#[derive(Clone, Copy, Debug)]
struct Odds {
    /// The share of the requests after such answers that read long.
    long: f64,
    /// The tokens of such a long read on average.
    read: f64,
    /// The tokens the requests after such answers answered on average.
    answered: f64,
    /// The seconds of a token that readying saved long reads.
    saved: f64,
    /// The seconds of a token that readying cost the answers to short requests.
    cost: f64,
}

impl Odds {
    /// Those after answers `followed` as they were, by what requests after readying and after none took; none until
    /// those tell both what it saves and what it costs.
    fn of(followed: &Followed, outcomes: &Outcomes) -> Option<Self> {
        Some(Self {
            long: followed.long(),
            read: followed.long_read(),
            answered: followed.answered(),
            saved: outcomes.saved()?,
            cost: outcomes.cost()?,
        })
    }

    /// The seconds readying saves the next request, on average.
    fn saves(&self) -> f64 {
        self.long * self.read * self.saved
    }

    /// The seconds readying costs the next request, on average.
    fn costs(&self) -> f64 {
        (1.0 - self.long) * self.answered * self.cost
    }

    /// Whether readying saves more than it costs.
    fn worth(&self) -> bool {
        self.saves() > self.costs()
    }
}

impl fmt::Display for Odds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |seconds: f64| seconds * 1e3;
        let us = |seconds: f64| seconds * 1e6;
        let (saves, costs) = (ms(self.saves()), ms(self.costs()));
        let worth = if self.worth() {
            "worth it"
        } else {
            "not worth it"
        };
        let (long, read, answered) = (self.long * 100.0, self.read, self.answered);
        let (per_read, per_answer) = (us(self.saved), us(self.cost));
        write!(
            f,
            "readying the cards for a read saves the next request {saves:.1} ms and costs it {costs:.1} ms, \
             {worth}: {long:.0}% of the requests after it read long, {read:.0} tokens, and readying saved long \
             reads {per_read:.2} us a token; the requests after it answered {answered:.0} tokens, and readying \
             cost the answers to short ones {per_answer:.2} us a token"
        )
    }
}
