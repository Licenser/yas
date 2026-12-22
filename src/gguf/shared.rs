//! Files whose tensors lie in memory shared with later runs.

use super::Gguf;
use crate::shared::{Share, Shared, SharedError};
use std::sync::Arc;

impl Gguf {
    /// Has the tensors that loads read lie in `memory`, for the files as they are by now.
    ///
    /// # Errors
    ///
    /// As [`Share::new`].
    pub fn lie_in(&mut self, memory: &Arc<Shared>) -> Result<(), SharedError> {
        self.share = Some(Share::new(memory, self.paths())?);
        Ok(())
    }

    /// The shared memory its tensors lie in, if they do.
    #[must_use]
    pub fn share(&self) -> Option<&Share> {
        self.share.as_ref()
    }
}
