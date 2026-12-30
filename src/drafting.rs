//! What decoding with drafts shares, whatever makes the drafts.

pub mod behind;
pub mod copied;
mod decode;
pub mod dflash2;
pub mod head_ids;
pub mod next_token;
pub mod rough_head;
#[cfg(test)]
mod tests;

pub use decode::{Drafting, Drafts, Made, SavedDrafting};

use crate::stats::Took;
use crate::timings::{Rate, count};
use serde::Serialize;
use std::time::Duration;

/// What decoding with drafts has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftCounts {
    /// Passes after a sampled token, each with the drafts it read.
    pub steps: usize,
    /// Steps that read drafts.
    pub read: usize,
    /// Drafts read.
    pub drafted: usize,
    /// Drafts the sampler picked.
    pub kept: usize,
}

/// A pass of a token the sampler picked and of the drafts after it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pass {
    /// The chance of each draft that the drafter scored, that it and all before it hit.
    pub chances: Vec<f32>,
    /// The drafts read, those copied from the text last.
    pub read: usize,
    pub copied: usize,
    /// The drafts the sampler has picked so far.
    pub kept: usize,
    /// From the token to the logits.
    pub time: Duration,
    /// What making the first draft took of it, and those after it.
    pub first: Duration,
    pub further: Duration,
}

/// The latest times of making drafts, in seconds.
#[derive(Clone, Debug, Default)]
struct DraftTimes {
    first: Rate<3, 15>,
    further: Rate<3, 15>,
}

impl DraftTimes {
    /// Adds a step that made `drafts` drafts in `took`, those after the first in `further` of it.
    fn push(&mut self, drafts: usize, took: Duration, further: Duration) {
        if drafts > 0 {
            self.first.push(took.saturating_sub(further).as_secs_f64());
        }
        if drafts > 1 {
            self.further.push(further.as_secs_f64() / count(drafts - 1));
        }
    }

    fn took(&self) -> Option<DraftTook> {
        Some(DraftTook {
            first: self.first.took()?,
            further: self.further.took()?,
        })
    }
}

/// What making a step's drafts took of late, the drafter's experts included.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct DraftTook {
    /// Until the first was made.
    pub first: Took,
    /// Each one after it.
    pub further: Took,
}
