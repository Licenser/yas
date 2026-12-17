//! What decoding with drafts shares, whatever makes the drafts.

pub mod behind;
mod breaker;
mod decode;
pub mod head_ids;
pub(crate) mod verify;

pub use breaker::{Breaker, Due, Limits, LimitsError};
pub use decode::{Drafting, Drafts, Made, SavedDrafting};
pub use verify::{History, Verify, VerifyError};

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
