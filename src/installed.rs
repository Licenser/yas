//! The models that can be started by a name and the LoRAs that can be added to them, each a TOML file in a folder
//! of the user's.

#[cfg(test)]
mod tests;

use crate::lora;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf, absolute};
use std::str::FromStr;

/// The name of an installed model or LoRA, which its file is called by.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ModelName(String);

/// Why a text is no name.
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

impl TryFrom<String> for ModelName {
    type Error = NameError;

    fn try_from(text: String) -> Result<Self, NameError> {
        text.parse()
    }
}

impl From<ModelName> for String {
    fn from(name: ModelName) -> Self {
        name.0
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

/// A LoRA and the models it is for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct LoraEntry {
    pub lora: PathBuf,
    /// How many times over its changes apply.
    #[serde(default = "lora::once")]
    pub scale: f32,
    /// The installed models it was made for.
    #[serde(rename = "for")]
    pub models: Vec<ModelName>,
}

impl LoraEntry {
    /// Its file at `scale`, or without one at its own.
    fn at(self, scale: Option<f32>) -> lora::Source {
        lora::Source {
            path: self.lora,
            scale: scale.unwrap_or(self.scale),
        }
    }
}

/// An installed LoRA that a client asks for.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AskedLora {
    pub id: ModelName,
    /// How many times over its changes apply; none for the scale it was installed with.
    pub scale: Option<f32>,
}

/// Why the installed models and LoRAs cannot be read or changed.
#[derive(Debug, thiserror::Error)]
pub enum InstalledError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{} cannot be read as an installed model or LoRA: {source}", path.display())]
    Entry {
        path: PathBuf,
        source: toml::de::Error,
    },
    #[error("cannot write what is installed: {0}")]
    Written(#[from] toml::ser::Error),
    #[error("{0} is installed already; `yas remove {0}` forgets it")]
    There(ModelName),
    #[error("no model called {0} is installed; `yas models` lists those that are")]
    Unknown(ModelName),
    #[error("{0} is neither an installed LoRA nor a file; `yas models` lists the installed ones")]
    UnknownLora(ModelName),
    #[error("nothing called {0} is installed; `yas models` lists what is")]
    Absent(ModelName),
    #[error("the LoRA {lora} is not for {model}; if it is meant to be, add {model} to `for` in {}", path.display())]
    NotFor {
        lora: ModelName,
        model: ModelName,
        path: PathBuf,
    },
}

/// What the file at `path` holds, if there is one.
fn read<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, InstalledError> {
    let path = path.to_owned();
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(InstalledError::Io { path, source }),
    };
    let entry = toml::from_str(&text).map_err(|source| InstalledError::Entry { path, source })?;
    Ok(Some(entry))
}

/// The names of the entries in `folder`, in order.
fn names_in(folder: &Path) -> Result<Vec<ModelName>, InstalledError> {
    let failed = |source| InstalledError::Io {
        path: folder.to_owned(),
        source,
    };
    let files = match fs::read_dir(folder) {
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

/// The whole path of `file`.
fn whole(file: &Path) -> Result<PathBuf, InstalledError> {
    absolute(file).map_err(|source| InstalledError::Io {
        path: file.to_owned(),
        source,
    })
}

/// The installed models and LoRAs, in the folder yas keeps its data in.
#[derive(Clone, Debug)]
pub struct Installed(pub PathBuf);

impl Installed {
    /// The folder of the models.
    fn models(&self) -> PathBuf {
        self.0.join("models")
    }

    /// The folder of the LoRAs.
    fn loras(&self) -> PathBuf {
        self.0.join("loras")
    }

    /// The file of the model `name`.
    #[must_use]
    pub fn path(&self, name: &ModelName) -> PathBuf {
        self.models().join(format!("{name}.toml"))
    }

    /// The file of the LoRA `name`.
    #[must_use]
    pub fn lora_path(&self, name: &ModelName) -> PathBuf {
        self.loras().join(format!("{name}.toml"))
    }

    /// The model `name`, if it is installed; paths in its file go from the folder it is in.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when its file cannot be read.
    pub fn find(&self, name: &ModelName) -> Result<Option<Entry>, InstalledError> {
        let mut entry: Option<Entry> = read(&self.path(name))?;
        for file in entry.iter_mut().flat_map(Entry::files) {
            *file = self.models().join(&file);
        }
        Ok(entry)
    }

    /// The LoRA `name`, if it is installed; the path in its file goes from the folder it is in.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when its file cannot be read.
    pub fn find_lora(&self, name: &ModelName) -> Result<Option<LoraEntry>, InstalledError> {
        let mut entry: Option<LoraEntry> = read(&self.lora_path(name))?;
        if let Some(entry) = &mut entry {
            entry.lora = self.loras().join(&entry.lora);
        }
        Ok(entry)
    }

    /// The LoRA that `path` stands for: an installed one where it is the name of one, or else a file. It applies at
    /// `scale`, or without one as it was installed or trained. An installed LoRA goes only with the installed models it
    /// is for.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when `path` is neither, or not for `model`.
    pub fn lora(
        &self,
        path: &Path,
        scale: Option<f32>,
        model: Option<&ModelName>,
    ) -> Result<lora::Source, InstalledError> {
        let name = path.to_str().and_then(|text| text.parse().ok());
        let found = match &name {
            Some(name) => self.find_lora(name)?,
            None => None,
        };
        match (name, found) {
            (Some(name), Some(entry)) => {
                if let Some(model) = model {
                    self.check_for(&name, &entry, model)?;
                }
                Ok(entry.at(scale))
            }
            (Some(name), None) if !path.exists() => Err(InstalledError::UnknownLora(name)),
            _ => Ok(lora::Source {
                path: path.to_owned(),
                scale: scale.unwrap_or_else(lora::once),
            }),
        }
    }

    /// The file and scale of the installed LoRA `asked`, for the installed `model`.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when it is not installed, or not for `model`.
    pub fn asked_lora(
        &self,
        asked: &AskedLora,
        model: &ModelName,
    ) -> Result<lora::Source, InstalledError> {
        let entry = (self.find_lora(&asked.id)?)
            .ok_or_else(|| InstalledError::UnknownLora(asked.id.clone()))?;
        self.check_for(&asked.id, &entry, model)?;
        Ok(entry.at(asked.scale))
    }

    /// Checks that the LoRA `name`, installed as `entry`, is for `model`.
    fn check_for(
        &self,
        name: &ModelName,
        entry: &LoraEntry,
        model: &ModelName,
    ) -> Result<(), InstalledError> {
        if entry.models.contains(model) {
            return Ok(());
        }
        Err(InstalledError::NotFor {
            lora: name.clone(),
            model: model.clone(),
            path: self.lora_path(name),
        })
    }

    /// The names of all installed models, in order.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn names(&self) -> Result<Vec<ModelName>, InstalledError> {
        names_in(&self.models())
    }

    /// The names of all installed LoRAs, in order.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn lora_names(&self) -> Result<Vec<ModelName>, InstalledError> {
        names_in(&self.loras())
    }

    /// Installs the model `entry` as `name`, its files by their whole paths, and gives the file it is written to.
    ///
    /// # Errors
    ///
    /// [`InstalledError::There`] when a model or LoRA of that name is installed, or another when its file cannot be
    /// written.
    pub fn add(&self, name: &ModelName, mut entry: Entry) -> Result<PathBuf, InstalledError> {
        for file in entry.files() {
            *file = whole(file)?;
        }
        self.write(name, self.path(name), &entry)
    }

    /// Installs the LoRA `entry` as `name`, its file by its whole path, and gives the file it is written to.
    ///
    /// # Errors
    ///
    /// Those of [`Installed::add`].
    pub fn add_lora(
        &self,
        name: &ModelName,
        mut entry: LoraEntry,
    ) -> Result<PathBuf, InstalledError> {
        entry.lora = whole(&entry.lora)?;
        self.write(name, self.lora_path(name), &entry)
    }

    /// Writes `entry` to `path`, a new file, where nothing is installed as `name`.
    fn write<T: Serialize>(
        &self,
        name: &ModelName,
        path: PathBuf,
        entry: &T,
    ) -> Result<PathBuf, InstalledError> {
        if self.path(name).exists() || self.lora_path(name).exists() {
            return Err(InstalledError::There(name.clone()));
        }
        let failed = |source| InstalledError::Io {
            path: path.clone(),
            source,
        };
        let text = toml::to_string_pretty(entry)?;
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder).map_err(failed)?;
        }
        let file = OpenOptions::new().write(true).create_new(true).open(&path);
        let mut file = file.map_err(|err| match err.kind() {
            ErrorKind::AlreadyExists => InstalledError::There(name.clone()),
            _ => failed(err),
        })?;
        file.write_all(text.as_bytes()).map_err(failed)?;
        Ok(path)
    }

    /// Forgets the model or LoRA `name`, whose own files stay.
    ///
    /// # Errors
    ///
    /// [`InstalledError::Absent`] when neither is installed, or another when its file cannot be removed.
    pub fn remove(&self, name: &ModelName) -> Result<(), InstalledError> {
        for path in [self.path(name), self.lora_path(name)] {
            match fs::remove_file(&path) {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == ErrorKind::NotFound => {}
                Err(source) => return Err(InstalledError::Io { path, source }),
            }
        }
        Err(InstalledError::Absent(name.clone()))
    }
}
