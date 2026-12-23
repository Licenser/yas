//! The models that can be started by a name, each a TOML file in a folder of the user's.

#[cfg(test)]
mod tests;

use crate::lora;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{PathBuf, absolute};
use std::str::FromStr;

/// The name of an installed model, which its file is called by.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModelName(String);

/// Why a text is no model's name.
#[derive(Debug, thiserror::Error)]
#[error("a name is of letters, digits, `.`, `_` and `-`, a letter or digit first")]
pub struct NameError;

impl FromStr for ModelName {
    type Err = NameError;

    fn from_str(text: &str) -> Result<Self, NameError> {
        let first = text.chars().next().is_some_and(char::is_alphanumeric);
        let rest = |c: char| c.is_alphanumeric() || "._-".contains(c);
        let named = first && text.chars().all(rest);
        named.then(|| Self(text.to_owned())).ok_or(NameError)
    }
}

impl fmt::Display for ModelName {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The files a model runs with, by the names of the options that give them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct Entry {
    pub model: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub own_drafts: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora: Vec<lora::Source>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<PathBuf>,
}

impl Entry {
    /// Every file it names.
    fn files(&mut self) -> impl Iterator<Item = &mut PathBuf> {
        let one = [&mut self.model].into_iter();
        let lora = self.lora.iter_mut().map(|lora| &mut lora.path);
        (one.chain(&mut self.drafter).chain(&mut self.tables))
            .chain(lora)
            .chain(&mut self.chat_template)
    }

    /// The files it names that are not there.
    #[must_use]
    pub fn missing(&self) -> Vec<PathBuf> {
        let mut entry = self.clone();
        let files = entry.files().filter(|file| !file.exists());
        files.map(|file| file.clone()).collect()
    }
}

/// Why the installed models cannot be read or changed.
#[derive(Debug, thiserror::Error)]
pub enum InstalledError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{} is not how a model is written: {source}", path.display())]
    Entry {
        path: PathBuf,
        source: toml::de::Error,
    },
    #[error("cannot write the model: {0}")]
    Written(#[from] toml::ser::Error),
    #[error("{0} is installed already; `yas remove {0}` forgets it")]
    There(ModelName),
    #[error("no model called {0} is installed; `yas models` lists those that are")]
    Unknown(ModelName),
}

/// The folder of the installed models.
#[derive(Clone, Debug)]
pub struct Installed(pub PathBuf);

impl Installed {
    /// The file of the model `name`.
    #[must_use]
    pub fn path(&self, name: &ModelName) -> PathBuf {
        self.0.join(format!("{name}.toml"))
    }

    /// The model `name`, if it is installed; paths in its file go from the folder.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when its file cannot be read.
    pub fn find(&self, name: &ModelName) -> Result<Option<Entry>, InstalledError> {
        let path = self.path(name);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(InstalledError::Io { path, source }),
        };
        let mut entry: Entry =
            toml::from_str(&text).map_err(|source| InstalledError::Entry { path, source })?;
        for file in entry.files() {
            *file = self.0.join(&file);
        }
        Ok(Some(entry))
    }

    /// The names of all installed models, in order.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn names(&self) -> Result<Vec<ModelName>, InstalledError> {
        let failed = |source| InstalledError::Io {
            path: self.0.clone(),
            source,
        };
        let files = match fs::read_dir(&self.0) {
            Ok(files) => files,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(failed(err)),
        };
        let mut names = Vec::new();
        for file in files {
            let file = file.map_err(failed)?.file_name();
            let name = file.to_str().and_then(|file| file.strip_suffix(".toml"));
            names.extend(name.and_then(|name| name.parse::<ModelName>().ok()));
        }
        names.sort();
        Ok(names)
    }

    /// Installs `entry` as `name`, its files by their whole paths, and gives the file it is written to.
    ///
    /// # Errors
    ///
    /// [`InstalledError::There`] when a model of that name is installed, or another when its file cannot be
    /// written.
    pub fn add(&self, name: &ModelName, mut entry: Entry) -> Result<PathBuf, InstalledError> {
        let path = self.path(name);
        let failed = |source| InstalledError::Io {
            path: path.clone(),
            source,
        };
        for file in entry.files() {
            *file = absolute(&file).map_err(failed)?;
        }
        let text = toml::to_string_pretty(&entry)?;
        fs::create_dir_all(&self.0).map_err(failed)?;
        let file = OpenOptions::new().write(true).create_new(true).open(&path);
        let mut file = file.map_err(|err| match err.kind() {
            ErrorKind::AlreadyExists => InstalledError::There(name.clone()),
            _ => failed(err),
        })?;
        file.write_all(text.as_bytes()).map_err(failed)?;
        Ok(path)
    }

    /// Forgets the model `name`, whose own files stay.
    ///
    /// # Errors
    ///
    /// [`InstalledError::Unknown`] when it is not installed, or another when its file cannot be removed.
    pub fn remove(&self, name: &ModelName) -> Result<(), InstalledError> {
        let path = self.path(name);
        fs::remove_file(&path).map_err(|source| match source.kind() {
            ErrorKind::NotFound => InstalledError::Unknown(name.clone()),
            _ => InstalledError::Io { path, source },
        })
    }
}
