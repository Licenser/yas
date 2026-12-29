//! The models that can be started by a name and the LoRAs that can be added to them, each a TOML file in a folder
//! of the user's.

#[cfg(test)]
mod tests;

use crate::engine::learned::file::replace;
use crate::lora;
use crate::model_files::{BitsPerWeight, Metadata};
use crate::tokens::TokenCount;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf, absolute};
use std::str::FromStr;
use toml_edit::DocumentMut;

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

/// What models are versions of: they differ in how they were made smaller or trained on, and take the same LoRAs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Family(String);

/// Why a text is no family's name.
#[derive(Debug, thiserror::Error)]
#[error("a family's name is not empty and holds no comma")]
pub struct FamilyError;

impl FromStr for Family {
    type Err = FamilyError;

    fn from_str(text: &str) -> Result<Self, FamilyError> {
        let text = text.trim();
        let named = !text.is_empty() && !text.contains(|c: char| c == ',' || c.is_control());
        named.then(|| Self(text.to_owned())).ok_or(FamilyError)
    }
}

impl TryFrom<String> for Family {
    type Error = FamilyError;

    fn try_from(text: String) -> Result<Self, FamilyError> {
        text.parse()
    }
}

impl From<Family> for String {
    fn from(family: Family) -> Self {
        family.0
    }
}

impl From<&ModelName> for Family {
    /// The family of a model that is given none, which is its own.
    fn from(name: &ModelName) -> Self {
        Self(name.0.clone())
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Family {
    /// Whether `other` names the same family, in whatever case.
    #[must_use]
    pub fn is(&self, other: &Self) -> bool {
        self.0.eq_ignore_ascii_case(&other.0)
    }

    /// What sets the file `path` apart in the family: its name without its part's number and the family's words that
    /// it starts with.
    fn version(&self, path: &Path) -> Option<String> {
        let stem = path.file_stem()?.to_str()?;
        let whole = stem.rsplit_once("-of-").and_then(|(rest, _)| {
            let (whole, part) = rest.rsplit_once('-')?;
            part.bytes().all(|c| c.is_ascii_digit()).then_some(whole)
        });
        let whole = whole.unwrap_or(stem);
        let mut rest = whole;
        for word in self.0.split([' ', '-']).filter(|word| !word.is_empty()) {
            let (first, after) = rest.split_once('-').unwrap_or((rest, ""));
            if !first.eq_ignore_ascii_case(word) {
                break;
            }
            rest = after;
        }
        Some(if rest.is_empty() { whole } else { rest }.to_owned())
    }
}

/// What a reader chooses a model by, as its files tell.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields, default)]
pub struct About {
    /// What sets it apart in its family.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Who trained the family.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trained_by: Option<String>,
    /// Who made this version.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub made_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// The most tokens of a conversation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<TokenCount>,
    /// The size of its files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// How far its experts are rounded, or its layers where it has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bits_per_weight: Option<BitsPerWeight>,
}

impl About {
    /// What the files at `paths` tell of a model of `family`, the first of them its own with `metadata`, for up to
    /// `context` tokens and of `bits_per_weight`.
    pub fn read<'a>(
        family: &Family,
        metadata: &Metadata,
        context: TokenCount,
        bits_per_weight: Option<BitsPerWeight>,
        paths: impl Iterator<Item = &'a Path>,
    ) -> Self {
        let text = |key| metadata.str(key).ok().map(ToOwned::to_owned);
        let mut paths = paths.peekable();
        let version = paths.peek().and_then(|path| family.version(path));
        let sizes = paths.map(|path| fs::metadata(path).map(|file| file.len()));
        Self {
            version,
            trained_by: text("general.base_model.0.organization"),
            made_by: text("general.quantized_by"),
            license: text("general.license.name").or_else(|| text("general.license")),
            context: Some(context),
            bytes: sizes.sum::<io::Result<u64>>().ok(),
            bits_per_weight,
        }
    }
}

/// The files a model runs with, by the names of the options that give them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct Entry {
    pub model: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<Family>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<PathBuf>,
    /// A key without effect, which the files that yas 0.3.7 wrote may have.
    #[serde(default, skip_serializing)]
    pub own_drafts: IgnoredAny,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora: Vec<lora::Source>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<PathBuf>,
    /// The image encoder that the model is shown pictures by.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<PathBuf>,
    #[serde(default)]
    pub about: About,
}

impl Entry {
    /// The family of the model, which is installed as `name`.
    #[must_use]
    pub fn family(&self, name: &ModelName) -> Family {
        self.family.clone().unwrap_or_else(|| name.into())
    }

    /// Every file it names.
    fn files(&mut self) -> impl Iterator<Item = &mut PathBuf> {
        let one = [&mut self.model].into_iter();
        let lora = self.lora.iter_mut().map(|lora| &mut lora.path);
        (one.chain(&mut self.drafter).chain(&mut self.tables))
            .chain(lora)
            .chain(&mut self.chat_template)
            .chain(&mut self.mmproj)
    }

    /// The files it names that are not there.
    #[must_use]
    pub fn missing(&self) -> Vec<PathBuf> {
        let mut entry = self.clone();
        let files = entry.files().filter(|file| !file.exists());
        files.map(|file| file.clone()).collect()
    }
}

/// A LoRA and the family it is for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct LoraEntry {
    pub lora: PathBuf,
    /// How many times over its changes apply.
    #[serde(default = "lora::once")]
    pub scale: f32,
    /// The family whose models take it.
    pub family: Family,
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
    #[error("{} cannot be changed: {source}", path.display())]
    Edit {
        path: PathBuf,
        source: toml_edit::TomlError,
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
    #[error("no installed model is a {0}; `yas models` lists the families")]
    UnknownFamily(Family),
    #[error("the LoRA {lora} is not for {family}; if it is meant to be, make that its `family` in {}", path.display())]
    NotFor {
        lora: ModelName,
        family: Family,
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

    /// Checks that nothing is installed as `name`.
    ///
    /// # Errors
    ///
    /// [`InstalledError::There`] when something is.
    pub fn free(&self, name: &ModelName) -> Result<(), InstalledError> {
        if self.path(name).exists() || self.lora_path(name).exists() {
            return Err(InstalledError::There(name.clone()));
        }
        Ok(())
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
    /// `scale`, or without one as it was installed or trained. An installed LoRA goes only with the family it is
    /// for.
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
        let family = self.find(model)?.map(|entry| entry.family(model));
        let family = family.unwrap_or_else(|| model.into());
        if entry.family == family {
            return Ok(());
        }
        Err(InstalledError::NotFor {
            lora: name.clone(),
            family,
            path: self.lora_path(name),
        })
    }

    /// Every installed model that can be read, by name; the others are left out with a warning.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn entries(&self) -> Result<Vec<(ModelName, Entry)>, InstalledError> {
        let read = self.names()?.into_iter().filter_map(|name| {
            let entry = self.find(&name).unwrap_or_else(|err| {
                tracing::warn!("{name} is left out: {err}");
                None
            });
            Some((name, entry?))
        });
        Ok(read.collect())
    }

    /// Every installed LoRA that can be read, by name; the others are left out with a warning.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn lora_entries(&self) -> Result<Vec<(ModelName, LoraEntry)>, InstalledError> {
        let read = self.lora_names()?.into_iter().filter_map(|name| {
            let entry = self.find_lora(&name).unwrap_or_else(|err| {
                tracing::warn!("the LoRA {name} is left out: {err}");
                None
            });
            Some((name, entry?))
        });
        Ok(read.collect())
    }

    /// The family of installed models that `asked` names, in its spelling, if there is one.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when the folder cannot be read.
    pub fn family(&self, asked: &Family) -> Result<Option<Family>, InstalledError> {
        let entries = self.entries()?;
        let mut families = entries.iter().map(|(name, entry)| entry.family(name));
        Ok(families.find(|family| family.is(asked)))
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
        self.free(name)?;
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

    /// Gives the model `name` the drafter, the image encoder and the family of `entry` where its file has none, and notes
    /// the bytes and the bits per weight that `entry` tells where its file tells the bytes; the rest of the file stays as
    /// it was written.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when its file cannot be read or written.
    pub fn complete(&self, name: &ModelName, mut entry: Entry) -> Result<(), InstalledError> {
        for file in entry.files() {
            *file = whole(file)?;
        }
        let path = self.path(name);
        let failed = |source| InstalledError::Io {
            path: path.clone(),
            source,
        };
        let read = |text: &str| {
            text.parse::<DocumentMut>()
                .map_err(|source| InstalledError::Edit {
                    path: path.clone(),
                    source,
                })
        };
        let from = read(&toml::to_string(&entry)?)?;
        let mut into = read(&fs::read_to_string(&path).map_err(failed)?)?;
        for key in ["drafter", "mmproj", "family"] {
            if let (Some(its), None) = (from.get(key), into.get(key)) {
                into.insert(key, its.clone());
            }
        }
        let told = |file: &DocumentMut, key| file.get("about")?.get(key).cloned();
        if told(&into, "bytes").is_some() {
            for key in ["bytes", "bits-per-weight"] {
                if let Some(its) = told(&from, key) {
                    into["about"][key] = its;
                }
            }
        }
        replace(&path, into.to_string().as_bytes()).map_err(failed)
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
