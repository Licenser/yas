//! Whether a drafter drafts: answers whose drafts do not pay have it rest, and after a wait an
//! answer tries it again, the wait doubling while such answers fail.

#[cfg(test)]
mod tests;

use crate::tokens::TokenCount;
use std::str::FromStr;

/// The fewest tokens of an answer that is judged.
const JUDGED: TokenCount = TokenCount(64);

/// When a drafter rests and how long until it is tried again, read from
/// `<failed answers>:<first wait>:<longest wait>`; the waits count tokens decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The failed answers in a row that have the drafter rest.
    failed: usize,
    /// The tokens decoded before it is tried again the first time.
    first: TokenCount,
    /// The longest wait the doubling reaches.
    longest: TokenCount,
}

/// Limits that are not `<failed answers>:<first wait>:<longest wait>`, each at least 1 and the
/// longest wait at least the first.
#[derive(Debug, thiserror::Error)]
#[error(
    "`{0}` is not <failed answers>:<first wait>:<longest wait>, each at least 1 and the longest \
     wait at least the first"
)]
pub struct LimitsError(String);

impl FromStr for Limits {
    type Err = LimitsError;

    fn from_str(limits: &str) -> Result<Self, Self::Err> {
        let invalid = || LimitsError(limits.to_owned());
        let parts: Vec<&str> = limits.split(':').collect();
        let [failed, first, longest] = parts[..] else {
            return Err(invalid());
        };
        let wait = |wait: &str| wait.parse().ok().map(TokenCount);
        let failed = failed.parse::<usize>().ok().filter(|failed| *failed >= 1);
        let first = wait(first).filter(|first| first.0 >= 1);
        match (failed, first, wait(longest)) {
            (Some(failed), Some(first), Some(longest)) if longest >= first => Ok(Self {
                failed,
                first,
                longest,
            }),
            _ => Err(invalid()),
        }
    }
}

/// What the end of an answer changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Due {
    /// The drafter rests from the next answer on.
    Rest,
    /// It drafts again from the next answer on.
    Return,
}

/// Whether a drafter drafts, judged by whether the drafts of each answer paid. It rests after
/// `failed` failed answers in a row and drafts again once the answers since decoded the wait; where
/// the answer that tries it fails, it rests for twice the wait, up to the longest, and only one that
/// pays puts the wait back to the first.
#[derive(Clone, Debug, PartialEq)]
pub struct Breaker {
    limits: Limits,
    /// The tokens decoded while it rests before it is tried again.
    wait: TokenCount,
    state: State,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// The drafter drafts, after this many answers in a row that did not pay.
    Drafts { failed: usize },
    /// It drafts after a rest, until an answer is judged.
    Tried,
    /// It rests, and this many tokens were decoded since.
    Rests { waited: TokenCount },
}

impl Breaker {
    /// A breaker whose drafter drafts.
    #[must_use]
    pub const fn new(limits: Limits) -> Self {
        Self {
            limits,
            wait: limits.first,
            state: State::Drafts { failed: 0 },
        }
    }

    /// Whether the drafter rests.
    #[must_use]
    pub const fn rests(&self) -> bool {
        matches!(self.state, State::Rests { .. })
    }

    /// Weighs an answer that decoded `tokens` tokens and whose drafts paid as `pays` tells. While
    /// the drafter drafts, an answer is judged from 64 tokens on, where `pays` can tell; while it
    /// rests, the tokens count towards the wait.
    #[must_use]
    pub fn answered(&mut self, pays: Option<bool>, tokens: TokenCount) -> Option<Due> {
        if let State::Rests { waited } = &mut self.state {
            *waited = TokenCount(waited.0.saturating_add(tokens.0));
            if *waited < self.wait {
                return None;
            }
            self.state = State::Tried;
            return Some(Due::Return);
        }
        let pays = pays.filter(|_| tokens >= JUDGED)?;
        if pays {
            self.wait = self.limits.first;
            self.state = State::Drafts { failed: 0 };
            return None;
        }
        if let State::Drafts { failed } = &mut self.state {
            *failed += 1;
            if *failed < self.limits.failed {
                return None;
            }
        } else {
            self.wait = TokenCount(self.wait.0.saturating_mul(2)).min(self.limits.longest);
        }
        self.state = State::Rests {
            waited: TokenCount(0),
        };
        Some(Due::Rest)
    }
}
