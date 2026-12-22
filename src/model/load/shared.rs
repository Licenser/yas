//! Has a model's files share their weights with later runs.

use super::LoadError;
use crate::model_files::ModelFiles;
use crate::shared::Shared;
use std::path::Path;

/// Lays the weights of `files` in the memory shared at `path`, if one is given.
pub(super) fn lie_in<'f>(
    path: Option<&Path>,
    files: impl Iterator<Item = &'f mut ModelFiles>,
) -> Result<(), LoadError> {
    if let Some(path) = path {
        let memory = Shared::open(path)?;
        for file in files {
            file.lie_in(&memory)?;
        }
    }
    Ok(())
}
