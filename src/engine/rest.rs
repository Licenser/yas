//! Rests a drafter that does not pay, and tests it between answers.

use super::Desk;
use super::between::Work;
use crate::deepseek41::model::draft::{Breaker, DraftCounts, Drafter, Drafting, Due, Trial};
use crate::model::Model;
use crate::tokens::{Position, TokenCount};
use std::fmt;
use std::time::{Duration, Instant};

/// A drafter's breaker, which weighs its answers, and the test of the drafter at rest that runs
/// between jobs.
pub(super) struct Rest {
    pub(super) breaker: Breaker,
    pub(super) test: Option<Test>,
}

/// A test of a drafter at rest, run a slice at a time.
pub(super) struct Test {
    pub(super) trial: Trial,
    /// The slices run so far.
    pub(super) slices: usize,
    /// The longest of them.
    pub(super) longest: Duration,
}

/// How a test ended.
#[derive(Debug)]
pub(super) struct Tested {
    pub(super) counts: DraftCounts,
    pub(super) slices: usize,
    /// The longest slice.
    pub(super) longest: Duration,
    /// Whether the drafter came back in.
    pub(super) back: bool,
}

/// The tokens the ring of `drafter` at rest holds: a window before a test's first step, and the
/// tokens of a test's steps, each the token drafted after and a block.
pub(super) fn room(drafter: &Drafter) -> TokenCount {
    let tokens = drafter.reads(usize::MAX) + Breaker::TEST * (drafter.settings().block + 1);
    TokenCount(u32::try_from(tokens).unwrap_or(u32::MAX))
}

impl Test {
    /// A test that runs `trial`.
    pub(super) fn new(trial: Trial) -> Self {
        Self {
            trial,
            slices: 0,
            longest: Duration::ZERO,
        }
    }
}

impl Rest {
    /// Rests and tests a drafter by `breaker`, no test running.
    pub(super) fn new(breaker: Breaker) -> Self {
        Self {
            breaker,
            test: None,
        }
    }

    /// Rests the drafting of `drafts` while the drafter is out, and wakes one at rest once it is
    /// back in: the drafter may have left or come back over another conversation's answers.
    pub(super) fn align(&self, (drafter, drafting): &mut (&Drafter, Drafting)) {
        match (self.breaker.out(), drafting.ring().is_some()) {
            (true, false) => drafting.rest(room(drafter)),
            (false, true) => drafting.wake(drafter),
            _ => {}
        }
    }

    /// Weighs an answer of the drafter of `drafts`, when there is one, that began at `from` and
    /// decoded `tokens` tokens with the drafts `counts` counts: rests the drafting when the drafter
    /// leaves, and starts a test over its ring when one is due.
    pub(super) fn answered(
        &mut self,
        drafts: Option<&mut (&Drafter, Drafting)>,
        counts: DraftCounts,
        tokens: TokenCount,
        from: Position,
    ) {
        let Some(drafts) = drafts else {
            return;
        };
        let (drafter, drafting) = drafts;
        match self.breaker.answered(counts, tokens) {
            Some(Due::Leave) => {
                drafting.rest(room(drafter));
                tracing::info!(
                    "the drafter rests: an answer of {} tokens kept {} of {} drafts read at {} of \
                     {} steps",
                    tokens.0,
                    counts.kept,
                    counts.drafted,
                    counts.read,
                    counts.steps
                );
            }
            Some(Due::Test) => {
                let test = drafting.ring().zip(drafting.verify());
                self.test =
                    test.map(|(ring, verify)| Test::new(Trial::new(drafter, verify, ring, from)));
            }
            None => {}
        }
    }

    /// Runs a slice of the running test over the ring of the drafting of `drafts`, in `model`. The
    /// test ends with the steps of a verdict or where the ring has no step left: the breaker weighs
    /// it, and one that pays wakes the drafting. Gives how an ended test went; without `drafts` the
    /// test goes unweighed.
    pub(super) fn step(
        &mut self,
        model: &Model,
        drafts: Option<&mut (&Drafter, Drafting)>,
    ) -> Option<Tested> {
        let (Some((drafter, drafting)), Model::DeepSeek(model)) = (drafts, model) else {
            self.test = None;
            return None;
        };
        let test = self.test.as_mut()?;
        let started = Instant::now();
        // A drafting awake holds no ring, which leaves its test no step.
        let left = (drafting.ring()).is_some_and(|ring| test.trial.slice(drafter, model, ring));
        test.slices += 1;
        test.longest = test.longest.max(started.elapsed());
        let counts = test.trial.counts();
        if left && counts.steps < Breaker::TEST {
            return None;
        }
        let Test {
            slices, longest, ..
        } = self.test.take()?;
        let back = self.breaker.tested(counts);
        if back {
            drafting.wake(drafter);
        }
        let tested = Tested {
            counts,
            slices,
            longest,
            back,
        };
        tracing::info!("{tested}");
        Some(tested)
    }
}

/// Tests the drafter over the conversation answered last.
impl Work<Desk<'_, '_, '_, '_>> for Rest {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        if self.test.is_none() {
            return false;
        }
        let latest = desk.idle.latest();
        self.step(desk.model, latest.and_then(|latest| latest.drafts.as_mut()));
        true
    }

    /// Drops a running test unweighed, as the answer changes the ring it reads: a test is due
    /// again after the answer.
    fn give_way(&mut self) {
        if let Some(test) = self.test.take() {
            let (slices, steps) = (test.slices, test.trial.counts().steps);
            tracing::debug!(
                "a job drops the test of the drafter after {slices} slices, {steps} steps"
            );
        }
    }
}

impl fmt::Display for Tested {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            counts,
            slices,
            longest,
            back,
        } = self;
        let ms = longest.as_secs_f64() * 1e3;
        let state = if *back { "back" } else { "at rest" };
        write!(
            f,
            "a test of the drafter: {} steps, {} of them read drafts, {} drafts read, {} kept; \
             {slices} slices, the longest {ms:.1} ms; the drafter is {state}",
            counts.steps, counts.read, counts.drafted, counts.kept
        )
    }
}
