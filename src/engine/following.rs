//! What follows an answer, by how it ended: how long until the next request comes, and how many tokens that
//! request reads and answers.

#[cfg(test)]
mod tests;

use crate::openai::FinishReason;
use crate::tokens::TokenCount;
use std::fmt;
use std::time::{Duration, Instant};

/// How the answer before a request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum After {
    /// No answer came before it since the load.
    Load,
    /// The model ended its answer.
    Stop,
    /// The answer reached its token limit.
    Length,
    /// The model ended its answer to have its tools run.
    ToolCalls,
    /// The answer was cut short.
    CutShort,
}

impl After {
    /// Each way, in the order `Following` keeps them.
    const ALL: [Self; 5] = [
        Self::Load,
        Self::Stop,
        Self::Length,
        Self::ToolCalls,
        Self::CutShort,
    ];

    /// That of an answer that ended for `reason`, none if it was cut short.
    pub(super) fn of(reason: Option<FinishReason>) -> Self {
        match reason {
            Some(FinishReason::Stop) => Self::Stop,
            Some(FinishReason::Length) => Self::Length,
            Some(FinishReason::ToolCalls) => Self::ToolCalls,
            None => Self::CutShort,
        }
    }

    fn at(self) -> usize {
        Self::ALL.iter().position(|&one| one == self).unwrap_or(0)
    }
}

impl fmt::Display for After {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Load => "the load",
            Self::Stop => "an answer the model ended",
            Self::Length => "an answer at its token limit",
            Self::ToolCalls => "an answer that called tools",
            Self::CutShort => "an answer cut short",
        })
    }
}

/// One doubling for each bit of a count of milliseconds.
const DOUBLINGS: usize = u64::BITS as usize;

/// What followed the answers that ended one way.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Followed {
    /// The requests that came after them.
    requests: u64,
    /// The tokens those requests read and answered.
    read: u64,
    answered: u64,
    /// Those of them that read long, and the tokens they read.
    long: u64,
    long_read: u64,
    /// How many of them came after a gap of each doubling of milliseconds, by the doubling.
    gaps: Vec<u64>,
}

impl Followed {
    /// Notes a request that came `gap` after the answer, read `read` tokens, a long read if `long`, and answered
    /// `answered`.
    fn add(&mut self, gap: Duration, read: TokenCount, long: bool, answered: TokenCount) {
        self.requests += 1;
        self.read += u64::from(read.0);
        self.answered += u64::from(answered.0);
        if long {
            self.long += 1;
            self.long_read += u64::from(read.0);
        }
        if self.gaps.is_empty() {
            self.gaps = vec![0; DOUBLINGS];
        }
        let millis = u64::try_from(gap.as_millis()).unwrap_or(u64::MAX);
        self.gaps[millis.max(1).ilog2() as usize] += 1;
    }

    /// The tokens a request read on average.
    #[expect(
        clippy::cast_precision_loss,
        reason = "tokens of requests, far below 2^52"
    )]
    fn read(&self) -> f64 {
        self.read as f64 / self.requests.max(1) as f64
    }

    /// The tokens a request answered on average.
    #[expect(
        clippy::cast_precision_loss,
        reason = "tokens of requests, far below 2^52"
    )]
    fn answered(&self) -> f64 {
        self.answered as f64 / self.requests.max(1) as f64
    }

    /// The share of the requests that read long.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    pub(super) fn long(&self) -> f64 {
        self.long as f64 / self.requests.max(1) as f64
    }

    /// The tokens a long read read on average.
    #[expect(
        clippy::cast_precision_loss,
        reason = "tokens of requests, far below 2^52"
    )]
    pub(super) fn long_read(&self) -> f64 {
        self.long_read as f64 / self.long.max(1) as f64
    }

    /// The share of work that `takes` long which was done before the next request, on average over the requests,
    /// each gap taken at the least of its doubling; all of it before any request came.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of requests, far below 2^52"
    )]
    pub(super) fn done(&self, takes: Duration) -> f64 {
        if self.requests == 0 || takes.is_zero() {
            return 1.0;
        }
        let doublings = self.gaps.iter().enumerate();
        let done = doublings.map(|(doubling, &gaps)| {
            let least = Duration::from_millis(if doubling == 0 { 0 } else { 1 << doubling });
            gaps as f64 * (least.as_secs_f64() / takes.as_secs_f64()).min(1.0)
        });
        done.sum::<f64>() / self.requests as f64
    }

    /// The span within which half the requests came, to the doubling: none before any came.
    fn half_within(&self) -> Option<Duration> {
        let half = self.requests.div_ceil(2);
        let mut came = 0;
        let doubling = self.gaps.iter().position(|&gaps| {
            came += gaps;
            came >= half
        })?;
        let above = u32::try_from(doubling + 1).ok()?;
        (self.requests > 0).then(|| Duration::from_millis(2_u64.saturating_pow(above)))
    }
}

impl fmt::Display for Followed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (requests, read, answered) = (self.requests, self.read(), self.answered());
        write!(
            f,
            "{requests} requests read {read:.0} and answered {answered:.0} tokens on average"
        )?;
        match self.half_within() {
            Some(within) => write!(f, ", half of them within {within:?}"),
            None => Ok(()),
        }
    }
}

/// What followed answers by how they ended, and how and when the last one ended.
#[derive(Debug)]
pub(super) struct Following {
    /// By the order of [`After::ALL`].
    by: Vec<Followed>,
    last: (After, Instant),
    /// The fewest tokens of a long read.
    long: TokenCount,
}

impl Following {
    /// One for a model loaded at `at`, reads of `long` tokens or more being long.
    pub(super) fn new(at: Instant, long: TokenCount) -> Self {
        Self {
            by: vec![Followed::default(); After::ALL.len()],
            last: (After::Load, at),
            long,
        }
    }

    /// Notes that a request began at `at`: what it follows, and after how long.
    pub(super) fn began(&self, at: Instant) -> (After, Duration) {
        let (after, ended) = self.last;
        (after, at.saturating_duration_since(ended))
    }

    /// Notes that the request that `began` read `read` tokens and answered `answered`, its answer ending as `ended`
    /// at `at`; gives what followed such answers so far.
    pub(super) fn ended(
        &mut self,
        (after, gap): (After, Duration),
        read: TokenCount,
        answered: TokenCount,
        ended: After,
        at: Instant,
    ) -> &Followed {
        self.last = (ended, at);
        let followed = &mut self.by[after.at()];
        followed.add(gap, read, read >= self.long, answered);
        followed
    }

    /// Whether a long read may follow an answer that ended as `after`: one followed such an answer, or, where none
    /// did yet, any answer.
    pub(super) fn long_may_follow(&self, after: After) -> bool {
        let followed = &self.by[after.at()];
        let any = || self.by.iter().any(|followed| followed.long > 0);
        followed.long > 0 || (followed.requests == 0 && any())
    }

    /// What followed answers that ended as `after`.
    pub(super) fn after(&self, after: After) -> &Followed {
        &self.by[after.at()]
    }
}
