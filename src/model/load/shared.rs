//! Has a model's files share their weights with later runs.

use super::LoadError;
use crate::gguf::Gguf;
use crate::shared::Shared;
use std::path::Path;

/// `gguf` and `drafter` with their weights in the memory shared at `path`, if one is given.
pub(super) fn lie_in(
    path: Option<&Path>,
    mut gguf: Gguf,
    mut drafter: Option<Gguf>,
) -> Result<(Gguf, Option<Gguf>), LoadError> {
    if let Some(path) = path {
        let memory = Shared::open(path)?;
        for file in [&mut gguf].into_iter().chain(&mut drafter) {
            file.lie_in(&memory)?;
        }
    }
    Ok((gguf, drafter))
}
