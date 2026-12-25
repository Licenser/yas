//! Readies the cards for a read after an answer where that is worth it: what requests took after readying and after
//! none tells what it saves long reads and what it costs the answers to short requests, and how sure that is.

#[cfg(test)]
mod tests;

use super::Desk;
use super::between::Work;
use super::following::{After, Followed};
use crate::tokens::TokenCount;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};
use std::f64::consts::TAU;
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
    /// Whether readying began after the last answer that a long read might follow, while requests tell too little.
    turn: bool,
    outcomes: Outcomes,
    /// The fewest tokens of a long read.
    long: TokenCount,
    /// Draws what readying may save and cost, so that the choice less sure to pay is still made as often as it may.
    rng: StdRng,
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
            rng: rand::make_rng(),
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

    /// Whether to ready the cards after an answer that a `long` read may follow while requests tell too little: where
    /// the last such answer left them as they were.
    fn alternates(&self, long: bool) -> bool {
        long && !self.turn
    }

    /// Notes whether readying `began` after an answer that a long read may follow while requests tell too little.
    fn alternated(&mut self, began: bool) {
        self.turn = began;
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
        let odds = Odds::of(&followed, &self.outcomes);
        let readies = if let Some(odds) = odds {
            let drawn = long && odds.drawn(&mut self.rng);
            let choice = match (long, drawn == odds.worth()) {
                (false, _) => "",
                (true, true) => ", and so drawn",
                (true, false) => ", but drawn otherwise",
            };
            tracing::info!("after {after}, {odds}{choice}");
            drawn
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
            // TODO: end the steps' plan and give the lent memory back a slice at a time: a request that comes
            // meanwhile waits for all of it.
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
        if odds.is_none() && long {
            self.alternated(self.readied);
        }
        true
    }

    /// The next answer puts the weighing out of date, and its first pass ends readying.
    fn give_way(&mut self) {
        self.ended = None;
        self.under_way = false;
    }
}

/// The mean of some values, and how far it may lie from theirs.
#[derive(Clone, Copy, Debug, Default)]
struct Measured {
    count: u64,
    mean: f64,
    /// The sum of the squares of the values' distances from their mean.
    squares: f64,
}

impl Measured {
    fn add(&mut self, value: f64) {
        self.count += 1;
        let off = value - self.mean;
        #[expect(
            clippy::cast_precision_loss,
            reason = "counts of requests, far below 2^52"
        )]
        let count = self.count as f64;
        self.mean += off / count;
        self.squares += off * (value - self.mean);
    }

    /// Their mean and its spread; none before two values.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    fn guess(self) -> Option<Guess> {
        let count = self.count as f64;
        (self.count > 1).then(|| Guess {
            mean: self.mean,
            spread: self.squares / (count - 1.0) / count,
        })
    }
}

/// A value as measured: its mean, and the variance of that mean.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Guess {
    mean: f64,
    spread: f64,
}

impl Guess {
    /// By how much `self` exceeds `other`.
    fn less(self, other: Self) -> Self {
        Self {
            mean: self.mean - other.mean,
            spread: self.spread + other.spread,
        }
    }

    /// A value it may well be, drawn as likely as the measurements make it.
    fn draw(self, rng: &mut impl Rng) -> f64 {
        self.mean + self.spread.sqrt() * normal(rng)
    }
}

/// A draw of the standard normal, by the Box-Muller transform.
fn normal(rng: &mut impl Rng) -> f64 {
    let (above, turn) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
    (-2.0 * above.ln()).sqrt() * (TAU * turn).cos()
}

/// What requests took after one choice: the seconds of a token of their long reads, by the doubling of their tokens,
/// and those of a token of the answers to the others.
#[derive(Clone, Debug, Default)]
struct Took {
    reads: Vec<Measured>,
    answers: Measured,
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
                self.reads.resize(doubling + 1, Measured::default());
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
    /// The seconds of a token that readying saved long reads: of the doublings of tokens that two reads after each
    /// had, each weighing as many reads as it had; none before such reads.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    fn saved(&self) -> Option<Guess> {
        let alike = self.not.reads.iter().zip(&self.readied.reads);
        let saved = alike.filter_map(|(not, readied)| {
            let these = (not.count + readied.count) as f64;
            Some((these, not.guess()?.less(readied.guess()?)))
        });
        let saved: Vec<_> = saved.collect();
        let reads: f64 = saved.iter().map(|&(these, _)| these).sum();
        (reads > 0.0).then(|| {
            let share = |these: f64| these / reads;
            Guess {
                mean: saved
                    .iter()
                    .map(|&(these, saved)| share(these) * saved.mean)
                    .sum(),
                spread: (saved.iter())
                    .map(|&(these, saved)| share(these).powi(2) * saved.spread)
                    .sum(),
            }
        })
    }

    /// The seconds of a token that readying cost the answers to short requests; none before two answers after each.
    fn cost(&self) -> Option<Guess> {
        Some(
            self.readied
                .answers
                .guess()?
                .less(self.not.answers.guess()?),
        )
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
    saved: Guess,
    /// The seconds of a token that readying cost the answers to short requests.
    cost: Guess,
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

    /// The seconds readying saves the next request, on average, where it saves long reads `saved` a token.
    fn saves(&self, saved: f64) -> f64 {
        self.long * self.read * saved
    }

    /// The seconds readying costs the next request, on average, where it costs short answers `cost` a token.
    fn costs(&self, cost: f64) -> f64 {
        (1.0 - self.long) * self.answered * cost
    }

    /// Whether readying saves more than it costs, as measured.
    fn worth(&self) -> bool {
        self.saves(self.saved.mean) > self.costs(self.cost.mean)
    }

    /// Whether readying saves more than it costs, as drawn from what it may well save and cost: the less sure the
    /// measurements, the more often the choice they favour less is drawn.
    fn drawn(&self, rng: &mut impl Rng) -> bool {
        self.saves(self.saved.draw(rng)) > self.costs(self.cost.draw(rng))
    }
}

impl fmt::Display for Odds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |seconds: f64| seconds * 1e3;
        let us = |seconds: f64| seconds * 1e6;
        let (saves, costs) = (
            ms(self.saves(self.saved.mean)),
            ms(self.costs(self.cost.mean)),
        );
        let worth = if self.worth() {
            "worth it"
        } else {
            "not worth it"
        };
        let (long, read, answered) = (self.long * 100.0, self.read, self.answered);
        let (per_read, per_answer) = (us(self.saved.mean), us(self.cost.mean));
        let (read_off, answer_off) = (us(self.saved.spread.sqrt()), us(self.cost.spread.sqrt()));
        write!(
            f,
            "readying the cards for a read saves the next request {saves:.1} ms and costs it {costs:.1} ms, \
             {worth}: {long:.0}% of the requests after it read long, {read:.0} tokens, and readying saved long \
             reads {per_read:.2} ± {read_off:.2} us a token; the requests after it answered {answered:.0} tokens, \
             and readying cost the answers to short ones {per_answer:.2} ± {answer_off:.2} us a token"
        )
    }
}
