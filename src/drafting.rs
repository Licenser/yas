//! What decoding with drafts shares, whatever makes the drafts.

// TODO: drafts copied from the text so far, for every model.
pub mod behind;
mod decode;
pub mod head_ids;
pub mod next_token;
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
