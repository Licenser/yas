//! Whether a drafter drafts: answers whose drafts do not pay send it out, and tests of it at rest
//! over later answers bring it back, the wait between tests doubling while they fail.

#[cfg(test)]
mod tests;

use super::{DraftCounts, Verify};
use crate::tokens::TokenCount;
use std::str::FromStr;

/// The fewest tokens of an answer that is judged.
const JUDGED: TokenCount = TokenCount(64);

/// When a drafter leaves and how long it waits for a test, read from
/// `<failed answers>:<first wait>:<longest wait>`; the waits count tokens decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The failed answers in a row that send the drafter out.
    failed: usize,
    /// The tokens decoded after the drafter left before its first test.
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

/// What the end of an answer asks of the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Due {
    /// The drafter leaves: answers decode without its drafts until a test brings it back.
    Leave,
    /// A test of the drafter at rest over the answer's tokens.
    Test,
}

/// Whether a drafter drafts under a gated rule, judged by the rule's `least` from the counts of
/// each answer while it is in and of each test while it is out. It leaves after `failed` failed
/// answers in a row and is tested once the answers since it left decoded the wait; each failed
/// test doubles the wait up to the longest, and only an answer that pays puts it back to the first.
#[derive(Clone, Debug, PartialEq)]
pub struct Breaker {
    limits: Limits,
    /// The drafts a step that read drafts keeps on average for counts to pay.
    least: f32,
    /// Answers in a row that did not pay, while the drafter is in.
    failed: usize,
    /// The tokens decoded while out before a test is due.
    wait: TokenCount,
    /// The tokens decoded since the drafter left or a test failed; none while it is in.
    waited: Option<TokenCount>,
}

impl Breaker {
    /// Steps a test's verdict needs.
    pub const TEST: usize = 16;

    /// A breaker with its drafter in, if `verify` is a gated rule: it judges by the rule's `least`.
    #[must_use]
    pub fn new(limits: Limits, verify: Verify) -> Option<Self> {
        match verify {
            Verify::Gated { least, .. } => Some(Self {
                limits,
                least,
                failed: 0,
                wait: limits.first,
                waited: None,
            }),
            Verify::Fixed(_) | Verify::Sure(_) => None,
        }
    }

    /// Whether the drafter is out.
    #[must_use]
    pub const fn out(&self) -> bool {
        self.waited.is_some()
    }

    /// Weighs an answer that ended after decoding `tokens` tokens with the drafts `counts` counts.
    /// While the drafter is in, an answer of at least 64 tokens is judged: one that pays starts
    /// the row of failed answers anew and puts the wait back to the first, and the `failed`-th
    /// failed one in a row sends the drafter out. While it is out, the tokens count towards the
    /// wait, and a test is due from the answer that reaches it until a test's verdict.
    #[must_use]
    pub fn answered(&mut self, counts: DraftCounts, tokens: TokenCount) -> Option<Due> {
        if let Some(waited) = &mut self.waited {
            *waited = TokenCount(waited.0.saturating_add(tokens.0));
            return (*waited >= self.wait).then_some(Due::Test);
        }
        if tokens < JUDGED {
            return None;
        }
        if self.pays(counts) {
            self.failed = 0;
            self.wait = self.limits.first;
            return None;
        }
        self.failed += 1;
        if self.failed < self.limits.failed {
            return None;
        }
        self.failed = 0;
        self.waited = Some(TokenCount(0));
        Some(Due::Leave)
    }

    /// Weighs a test that scored the drafter at rest with the drafts `counts` counts, and says
    /// whether the drafter comes back in. A test of fewer than [`Self::TEST`] steps counts neither
    /// way; one that pays brings the drafter in; one that does not doubles the wait, up to the
    /// longest, and starts it anew. While the drafter is in, a test changes nothing.
    #[must_use]
    pub fn tested(&mut self, counts: DraftCounts) -> bool {
        if self.waited.is_none() || counts.steps < Self::TEST {
            return false;
        }
        if self.pays(counts) {
            self.waited = None;
            return true;
        }
        self.wait = TokenCount(self.wait.0.saturating_mul(2)).min(self.limits.longest);
        self.waited = Some(TokenCount(0));
        false
    }

    /// Whether `counts` pay: their steps that read drafts kept `least` drafts on average, as the
    /// gated rule weighs them.
    fn pays(&self, counts: DraftCounts) -> bool {
        let count = |n: usize| u32::try_from(n).map_or(f64::from(u32::MAX), f64::from);
        counts.read > 0 && count(counts.kept) >= f64::from(self.least) * count(counts.read)
    }
}
