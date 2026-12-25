//! The part of the settings that yas writes itself: which forms of its kernels ran the soonest on each card, as
//! timed once.

#[cfg(test)]
mod tests;

use crate::engine::learned::file::replace;
use crate::gpu::{Identity, Soonest, TileShape};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use toml::{Table, Value};
use toml_edit::{DocumentMut, Item, Table as Section};

/// What the part is called in the settings.
pub(super) const KERNELS: &str = "kernels";

/// What stands above each card.
const ABOUT: &str = "\n# Written by yas: the forms of its kernels that ran the soonest on this card, by a launch's tiles.\n";

/// Why what was timed is not kept.
#[derive(Debug, thiserror::Error)]
pub enum KeepError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("it cannot be read: {0}")]
    Unread(#[from] toml_edit::TomlError),
    #[error(transparent)]
    Unwritten(#[from] toml::ser::Error),
}

/// What was timed on a card, which holds with one driver and one build of the kernels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Timed {
    driver: String,
    build: String,
    tiles: Vec<ShapeForms>,
}

impl Timed {
    fn holds_for(&self, card: &Identity) -> bool {
        (&self.driver, &self.build) == (&card.driver, &card.build)
    }
}

/// The soonest forms of the tiles of a shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ShapeForms {
    #[serde(flatten)]
    shape: TileShape,
    forms: Soonest,
}

/// The file of the settings, with what it keeps of the cards.
#[derive(Clone, Debug)]
pub struct Kept {
    path: PathBuf,
    /// By the cards' names.
    cards: BTreeMap<String, Timed>,
}

impl Kept {
    /// What the settings at `path` keep; the file may be yet to be made.
    #[must_use]
    pub fn open(path: PathBuf) -> Self {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let cards = cards(&text, &path);
        Self { path, cards }
    }

    /// Where it is.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What was timed on `card` with the driver and the kernels it has now.
    pub fn of(&self, card: &Identity) -> impl Iterator<Item = (TileShape, Soonest)> {
        let timed = self.cards.get(&card.name);
        let tiles = timed.filter(|timed| timed.holds_for(card));
        let tiles = tiles.into_iter().flat_map(|timed| &timed.tiles);
        tiles.map(|of| (of.shape, of.forms.clone()))
    }

    /// Writes `tiles`, timed on `card`, beside what the file has of the same card, driver and kernels, and in
    /// place of what it has of others; the rest of the file stays as it was written.
    ///
    /// # Errors
    ///
    /// [`KeepError`] when the file cannot be read or written.
    pub fn keep(
        &mut self,
        card: &Identity,
        tiles: BTreeMap<TileShape, Soonest>,
    ) -> Result<(), KeepError> {
        // A link stays one, to the file with the new text.
        let path = fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == ErrorKind::NotFound => String::new(),
            Err(err) => return Err(err.into()),
        };
        let mut file: DocumentMut = text.parse()?;
        self.cards = cards(&text, &path);
        let mut all: BTreeMap<_, _> = self.of(card).collect();
        all.extend(tiles);
        let shapes = all.into_iter();
        let timed = Timed {
            driver: card.driver.clone(),
            build: card.build.clone(),
            tiles: shapes
                .map(|(shape, forms)| ShapeForms { shape, forms })
                .collect(),
        };
        let entry = section(&timed)?;
        self.cards.insert(card.name.clone(), timed);
        if !file.get(KERNELS).is_some_and(Item::is_table_like) {
            let mut part = Section::new();
            part.set_implicit(true);
            file.insert(KERNELS, Item::Table(part));
        }
        if let Some(part) = file.get_mut(KERNELS).and_then(Item::as_table_like_mut) {
            part.insert(&card.name, Item::Table(entry));
        }
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder)?;
        }
        Ok(replace(&path, file.to_string().as_bytes())?)
    }
}

/// What the settings `text`, those at `path`, keep of the cards; one whose entry cannot be read is timed anew.
fn cards(text: &str, path: &Path) -> BTreeMap<String, Timed> {
    let settings = text.parse::<Table>().ok();
    let cards = match settings.and_then(|mut settings| settings.remove(KERNELS)) {
        Some(Value::Table(cards)) => cards,
        Some(_) => {
            tracing::warn!(
                "{}: `{KERNELS}` is no section, so the kernels are timed anew",
                path.display()
            );
            Table::new()
        }
        None => Table::new(),
    };
    let read = |(name, card): (String, Value)| match card.try_into() {
        Ok(timed) => Some((name, timed)),
        Err(err) => {
            let path = path.display();
            tracing::warn!(
                "{path}: the kernels are timed anew on {name}, as its entry cannot be read: {err}"
            );
            None
        }
    };
    cards.into_iter().filter_map(read).collect()
}

/// `timed` as a section of the file, a line for each shape.
fn section(timed: &Timed) -> Result<Section, KeepError> {
    let mut entry: DocumentMut = toml::to_string(timed)?.parse()?;
    entry["tiles"].make_value();
    entry.fmt();
    if let Some(lines) = entry["tiles"].as_array_mut() {
        lines
            .iter_mut()
            .for_each(|line| line.decor_mut().set_prefix("\n    "));
        lines.set_trailing("\n");
        lines.set_trailing_comma(true);
    }
    let mut section = entry.as_table().clone();
    section.decor_mut().set_prefix(ABOUT);
    section.set_position(None);
    Ok(section)
}
