//! The file yas keeps of a model from one start to the next: JSON in sections, each with a version of its own.

#[cfg(test)]
mod tests;

use crate::experts::profile::Profile;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::{fs, process};

/// The section of how often each expert was picked, and the version of it that yas writes.
const PICKS: &str = "picks";
const VERSION: u64 = 1;

/// The experts whose picks a file counts.
#[derive(Clone, Debug)]
pub struct Counted {
    /// The model's name, which its file is called by.
    pub model: String,
    pub layers: usize,
    /// The experts of each layer.
    pub experts: usize,
    /// The name of the network that drafts for the model, and its layers.
    pub drafter: Option<(String, usize)>,
}

impl Counted {
    /// The file for them in `folder`.
    pub(super) fn path(&self, folder: &Path) -> PathBuf {
        folder.join(format!(
            "{}-{}x{}.json",
            self.model, self.layers, self.experts
        ))
    }
}

/// Why a model's file is of no use.
#[derive(Debug, thiserror::Error)]
pub enum FileError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("it is damaged: {0}")]
    Damaged(#[from] serde_json::Error),
    #[error("its picks are in a version of the format that this yas does not read")]
    Version,
    #[error("its picks are of other layers than the model's")]
    Shape,
}

/// Each layer's picks of each of its experts.
type Rows = Vec<Vec<u32>>;

#[derive(Serialize, Deserialize)]
struct Section {
    version: u64,
    model: Rows,
    /// The rows of each network that drafted for the model, by its name.
    drafters: BTreeMap<String, Rows>,
}

/// A model's file, as last read or written.
#[derive(Debug)]
pub(super) struct File {
    path: PathBuf,
    of: Counted,
    sections: Map<String, Value>,
    drafters: BTreeMap<String, Rows>,
}

impl File {
    /// The file in `folder` for the picks of `of`, with the profile it holds, if it is there.
    pub(super) fn open(folder: &Path, of: Counted) -> Result<(Self, Option<Profile>), FileError> {
        fs::create_dir_all(folder)?;
        let path = of.path(folder);
        let mut sections: Map<String, Value> = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => Map::new(),
            Err(err) => return Err(err.into()),
        };
        let (mut drafters, mut profile) = (BTreeMap::new(), None);
        if let Some(picks) = sections.remove(PICKS) {
            if picks["version"] != VERSION {
                return Err(FileError::Version);
            }
            let section: Section = serde_json::from_value(picks)?;
            let sized = |rows: &Rows| rows.iter().all(|row| row.len() == of.experts);
            let whole = section.model.len() == of.layers && sized(&section.model);
            if !whole || !section.drafters.values().all(sized) {
                return Err(FileError::Shape);
            }
            let drafter = of.drafter.as_ref().and_then(|(name, layers)| {
                let rows = section.drafters.get(name)?;
                (rows.len() == *layers).then_some(rows)
            });
            let rows = section.model.iter().chain(drafter.into_iter().flatten());
            profile = Some(Profile::of_rows(of.experts, rows.map(Vec::as_slice)));
            drafters = section.drafters;
        }
        let file = Self {
            path,
            of,
            sections,
            drafters,
        };
        Ok((file, profile))
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Replaces the picks in the file with those of `profile`, and keeps all else that it holds.
    pub(super) fn write(&mut self, profile: &Profile) -> Result<(), FileError> {
        let mut rows = profile.rows().map(<[u32]>::to_vec);
        let mut taken = |layers| {
            let mut own: Rows = rows.by_ref().take(layers).collect();
            own.resize(layers, vec![0; self.of.experts]);
            own
        };
        let model = taken(self.of.layers);
        if let Some((name, layers)) = &self.of.drafter {
            self.drafters.insert(name.clone(), taken(*layers));
        }
        let section = Section {
            version: VERSION,
            model,
            drafters: self.drafters.clone(),
        };
        (self.sections).insert(PICKS.to_owned(), serde_json::to_value(section)?);
        Ok(replace(&self.path, &serde_json::to_vec(&self.sections)?)?)
    }
}

/// Replaces the file at `path` with one of `bytes` that the same users may read and write, written whole beside it
/// first, under a name that another yas does not write to.
pub(crate) fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut beside = path.as_os_str().to_owned();
    beside.push(format!(".{}.tmp", process::id()));
    let mut file = fs::File::create(&beside)?;
    if let Ok(before) = fs::metadata(path) {
        file.set_permissions(before.permissions())?;
    }
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&beside, path)
}

/// The name of the model or drafter in the file at `path`: the file's, without its extension and the number of
/// its shard.
#[must_use]
pub fn name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let number = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let whole = stem.rsplit_once("-of-").and_then(|(rest, of)| {
        let (whole, no) = rest.rsplit_once('-')?;
        (number(of) && number(no)).then_some(whole)
    });
    whole.unwrap_or(&stem).to_owned()
}
