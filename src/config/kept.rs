//! The part of the settings that yas writes itself: which forms of its kernels and which ways of its launches ran the
//! soonest on each card, as timed once.

#[cfg(test)]
mod tests;

use crate::alone::prices::{Price, Product};
use crate::engine::learned::file::replace;
use crate::gpu::{Choice, Identity, Ranked, Soonest, TileShape};
use crate::tokens::TokenCount;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use toml::{Table, Value};
use toml_edit::{DocumentMut, Item, Table as Section};

/// What the part is called in the settings.
pub(super) const KERNELS: &str = "kernels";

/// What stands above each card.
const ABOUT: &str =
    "\n# Written by yas: what it timed of its kernels on this card, the soonest first.\n";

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
    #[serde(default)]
    tiles: Vec<ShapeForms>,
    #[serde(default)]
    choices: Vec<ChoiceWays>,
    /// The models in whose passes all choices were timed.
    #[serde(default)]
    models: BTreeSet<TimedModel>,
    #[serde(default)]
    prices: Vec<Priced>,
}

/// What a product takes, by its name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Priced {
    product: String,
    #[serde(flatten)]
    price: Price,
}

/// A model in whose passes choices were timed, with what sets how long these are, and the options that add ways to them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TimedModel {
    pub model: String,
    pub context: TokenCount,
    pub f16_products: bool,
    pub fp8_products: bool,
}

/// The ways of a choice, the soonest first, for each count of tokens that they were timed with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ChoiceWays {
    #[serde(flatten)]
    choice: Choice,
    timed: Vec<Ranked>,
}

/// What a card timed.
#[derive(Clone, Debug, Default)]
pub struct New {
    pub tiles: BTreeMap<TileShape, Soonest>,
    pub choices: BTreeMap<Choice, Vec<Ranked>>,
    /// The model in whose passes it timed all choices.
    pub model: Option<TimedModel>,
    /// What products by themselves take.
    pub prices: Vec<(Product, Price)>,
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
    fn of(&self, card: &Identity) -> Option<&Timed> {
        let timed = self.cards.get(&card.name);
        timed.filter(|timed| timed.holds_for(card))
    }

    /// The forms of tiles that were timed on `card`.
    pub fn tiles_of(&self, card: &Identity) -> impl Iterator<Item = (TileShape, Soonest)> {
        let tiles = self.of(card).into_iter().flat_map(|timed| &timed.tiles);
        tiles.map(|of| (of.shape, of.forms.clone()))
    }

    /// The choices that were timed on `card`.
    pub fn choices_of(&self, card: &Identity) -> impl Iterator<Item = (Choice, Vec<Ranked>)> {
        let choices = self.of(card).into_iter().flat_map(|timed| &timed.choices);
        choices.map(|of| (of.choice, of.timed.clone()))
    }

    /// What `product` takes on `card`, where it was timed there.
    #[must_use]
    pub fn price_of(&self, card: &Identity, product: &Product) -> Option<Price> {
        let named = product.to_string();
        let mut prices = self.of(card)?.prices.iter();
        prices.find(|of| of.product == named).map(|of| of.price)
    }

    /// Whether all choices of the passes of `model` were timed on `card`.
    #[must_use]
    pub fn has_timed(&self, card: &Identity, model: &TimedModel) -> bool {
        self.of(card)
            .is_some_and(|timed| timed.models.contains(model))
    }

    /// Writes what is `new`, timed on `card`, beside what the file has of the same card, driver and kernels, and in
    /// place of what it has of others; the rest of the file stays as it was written.
    ///
    /// # Errors
    ///
    /// [`KeepError`] when the file cannot be read or written.
    pub fn keep(&mut self, card: &Identity, new: New) -> Result<(), KeepError> {
        // A link stays one, to the file with the new text.
        let path = fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == ErrorKind::NotFound => String::new(),
            Err(err) => return Err(err.into()),
        };
        let mut file: DocumentMut = text.parse()?;
        self.cards = cards(&text, &path);
        let mut tiles: BTreeMap<_, _> = self.tiles_of(card).collect();
        tiles.extend(new.tiles);
        let mut choices: BTreeMap<_, _> = self.choices_of(card).collect();
        for (choice, ranked) in new.choices {
            let before = choices.remove(&choice).unwrap_or_default().into_iter();
            let all = before.chain(ranked).map(|ranked| (ranked.tokens, ranked));
            let by_tokens: BTreeMap<_, _> = all.collect();
            choices.insert(choice, by_tokens.into_values().collect());
        }
        let models = self.of(card).map(|timed| timed.models.clone());
        let new_prices = new.prices.into_iter().map(|(product, price)| Priced {
            product: product.to_string(),
            price,
        });
        let new_prices: Vec<_> = new_prices.collect();
        let is_new = |of: &Priced| new_prices.iter().any(|new| new.product == of.product);
        let mut prices = (self.of(card)).map_or_else(Vec::new, |timed| timed.prices.clone());
        prices.retain(|of| !is_new(of));
        prices.extend(new_prices);
        let timed = Timed {
            driver: card.driver.clone(),
            build: card.build.clone(),
            tiles: (tiles.into_iter())
                .map(|(shape, forms)| ShapeForms { shape, forms })
                .collect(),
            choices: (choices.into_iter())
                .map(|(choice, timed)| ChoiceWays { choice, timed })
                .collect(),
            models: models.into_iter().flatten().chain(new.model).collect(),
            prices,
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

/// `timed` as a section of the file, a line for each shape, choice and model.
fn section(timed: &Timed) -> Result<Section, KeepError> {
    let mut entry: DocumentMut = toml::to_string(timed)?.parse()?;
    for part in ["tiles", "choices", "models"] {
        entry[part].make_value();
    }
    entry.fmt();
    for part in ["tiles", "choices", "models"] {
        if let Some(lines) = entry[part].as_array_mut()
            && !lines.is_empty()
        {
            let each = lines.iter_mut();
            each.for_each(|line| line.decor_mut().set_prefix("\n    "));
            lines.set_trailing("\n");
            lines.set_trailing_comma(true);
        }
    }
    let mut section = entry.as_table().clone();
    section.decor_mut().set_prefix(ABOUT);
    section.set_position(None);
    Ok(section)
}
