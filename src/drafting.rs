//! What decoding with drafts shares, whatever makes the drafts.

pub mod behind;
mod decode;
pub mod head_ids;

pub use decode::{Drafting, Drafts, Made, SavedDrafting};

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
