//! The rules set by hand for how many of a drafter's drafts a step reads.

#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::str::FromStr;

/// How many of a block's drafts a step reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verify {
    /// This many, or all the block holds.
    Fixed(usize),
    /// Those the confidence head gives at least this chance that they and all before them hit.
    Sure(f32),
    /// As `Sure(sure)` while the latest steps that read drafts kept `least` of them on average;
    /// else the drafter drafts at one step in [`PROBE`].
    Gated { least: f32, sure: f32 },
}

impl Verify {
    /// The rule decode-bench reads drafts by when none is given.
    pub const DEFAULT: &'static str = "gated:2:0.3";
}

/// A rule that is none of `fixed:<drafts>`, `sure:<chance from 0 to 1>` and
/// `gated:<drafts kept>:<chance>`.
#[derive(Debug, thiserror::Error)]
#[error(
    "`{0}` is none of fixed:<drafts>, sure:<chance from 0 to 1> and gated:<drafts kept>:<chance>"
)]
pub struct VerifyError(String);

impl FromStr for Verify {
    type Err = VerifyError;

    fn from_str(rule: &str) -> Result<Self, Self::Err> {
        let invalid = || VerifyError(rule.to_owned());
        let chance = |p: &str| p.parse::<f32>().ok().filter(|p| (0.0..=1.0).contains(p));
        let kept = |k: &str| k.parse::<f32>().ok().filter(|k| *k >= 0.0);
        match rule.split_once(':') {
            Some(("fixed", n)) => n.parse().map(Self::Fixed).map_err(|_| invalid()),
            Some(("sure", p)) => chance(p).map(Self::Sure).ok_or_else(invalid),
            Some(("gated", rest)) => match rest.split_once(':') {
                Some((k, p)) => (kept(k).zip(chance(p)))
                    .map(|(least, sure)| Self::Gated { least, sure })
                    .ok_or_else(invalid),
                None => Err(invalid()),
            },
            _ => Err(invalid()),
        }
    }
}

/// How many of the latest steps that read drafts a gated rule weighs.
pub(crate) const LATEST: u8 = 8;

/// A gated rule's drafter, while the drafts were not kept, drafts at one step in this many.
pub(crate) const PROBE: usize = 16;

/// What the latest steps that read drafts kept, for a gated rule.
#[derive(Clone, Debug, Default)]
pub struct History {
    /// The drafts each kept, oldest first.
    kept: VecDeque<f32>,
    /// Steps since the drafter last drafted.
    resting: usize,
}

impl History {
    /// Whether the next step drafts under `verify`; counts it.
    pub(crate) fn drafts(&mut self, verify: Verify) -> bool {
        let drafts = match verify {
            Verify::Gated { least, .. } => {
                self.kept.len() < usize::from(LATEST)
                    || self.kept.iter().sum::<f32>() >= least * f32::from(LATEST)
                    || self.resting + 1 >= PROBE
            }
            Verify::Fixed(_) | Verify::Sure(_) => true,
        };
        self.resting = if drafts { 0 } else { self.resting + 1 };
        drafts
    }

    /// Adds a step that kept `kept` of the drafts it read.
    pub(crate) fn push(&mut self, kept: usize) {
        if self.kept.len() == usize::from(LATEST) {
            self.kept.pop_front();
        }
        self.kept
            .push_back(u16::try_from(kept).map_or(f32::MAX, f32::from));
    }
}
