//! What `yas tune --with-scissors` found for a model, by which it runs from then on.

#[cfg(test)]
mod tests;

use super::Scissors;
use crate::engine::learned::file::replace;
use crate::experts::ExpertBonus;
use crate::losses::Nats;
use serde::{Deserialize, Serialize};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::{fmt, fs};

/// What stands above it in its file.
const ABOUT: &str = "\
# Written by `yas tune --with-scissors`: the faster ways that this model runs in, which change its answers.
# `yas run --with-scissors=none` leaves them out once, `yas tune --with-scissors=none` for good.
";

/// A bonus that steers a model's picks, with what it costs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Steered {
    pub bonus: ExpertBonus,
    /// How much more the tokens that the model would write without it surprise the model.
    pub loss: Nats,
}

impl fmt::Display for Steered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { bonus, loss } = self;
        write!(f, "an expert bonus of {bonus}, at a loss of {loss} a token")
    }
}

/// The ways that a model was tuned in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(super) struct Tuned {
    /// Those that were allowed.
    pub with_scissors: Vec<Scissors>,
    /// What steers its picks, where that is faster.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experts: Option<Steered>,
}

/// The file of the model `name` in `folder`.
pub(super) fn path(folder: &Path, name: &str) -> PathBuf {
    folder.join(format!("{name}-tuned.toml"))
}

impl Tuned {
    /// What the file at `path` holds, if it is there and can be read.
    pub fn read(path: &Path) -> Option<Self> {
        let told = |err: &dyn fmt::Display| {
            let path = path.display();
            tracing::warn!("{path}: the model runs as if it was not tuned with scissors: {err}");
        };
        match fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).inspect_err(|err| told(err)).ok(),
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => {
                told(&err);
                None
            }
        }
    }

    /// Writes it to the file at `path`.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let text = toml::to_string(self).map_err(io::Error::other)?;
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder)?;
        }
        replace(path, format!("{ABOUT}{text}").as_bytes())
    }
}

/// Removes the file at `path`; gives whether there was one.
pub(super) fn forget(path: &Path) -> io::Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}
