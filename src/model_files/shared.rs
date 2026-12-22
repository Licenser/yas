//! Files whose tensors lie in memory shared with later runs.

use super::ModelFiles;
use crate::shared::{Share, Shared, SharedError};
use std::sync::Arc;

impl ModelFiles {
    /// Has the tensors that loads read lie in `memory`, for the files as they are by now.
    ///
    /// # Errors
    ///
    /// As [`Share::new`].
    pub fn lie_in(&mut self, memory: &Arc<Shared>) -> Result<(), SharedError> {
        let files = self.files.iter().map(|mapped| {
            let from = mapped.rounded_from.as_ref().unwrap_or(&mapped.path);
            (from.as_path(), mapped.map.len())
        });
        self.share = Some(Share::new(memory, files)?);
        Ok(())
    }

    /// The shared memory its tensors lie in, if they do.
    #[must_use]
    pub fn share(&self) -> Option<&Share> {
        self.share.as_ref()
    }
}
