//! Where catalogs are: yas's own, which is published apart from its releases, and those that the user adds.

#[cfg(test)]
mod tests;

use super::{Catalog, CatalogError, Catalogs, Key, TextError};
use std::collections::BTreeMap;
use std::panic::resume_unwind;
use std::path::PathBuf;
use std::str::FromStr;
use std::thread;
use std::time::Duration;
use ureq::Agent;
use ureq::http::Uri;

/// What yas's own catalog is called.
const YAS: &str = "yas";
/// Where yas's own catalog is published.
const PUBLISHED: &str = "https://github.com/Licenser/yas/raw/main/catalog.toml";
/// How long to wait for a catalog before what is at hand has to do.
const PATIENCE: Duration = Duration::from_secs(5);

/// Why a text is no source of a catalog, or sources do not go together.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    #[error("`{0}` is not <name>=<web address or file>")]
    Unnamed(String),
    #[error(transparent)]
    Name(#[from] TextError),
    #[error("`{0}` is no web address")]
    Address(String),
    #[error("there are two catalogs called {0}")]
    Twice(Key),
}

/// Where a catalog is.
#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    Web(Uri),
    File(PathBuf),
}

impl Place {
    /// Whether `text` is an address rather than a path.
    #[must_use]
    pub fn is_address(text: &str) -> bool {
        text.contains("://")
    }

    fn read(&self) -> Result<Catalog, CatalogError> {
        match self {
            Self::File(path) => Catalog::open(path),
            Self::Web(address) => {
                let config = Agent::config_builder().timeout_global(Some(PATIENCE));
                let agent: Agent = config.build().into();
                let mut answer = agent.get(address).call()?;
                answer.body_mut().read_to_string()?.parse()
            }
        }
    }
}

impl FromStr for Place {
    type Err = SourceError;

    fn from_str(text: &str) -> Result<Self, SourceError> {
        if !Self::is_address(text) {
            return Ok(Self::File(text.into()));
        }
        let address = text.parse::<Uri>().ok();
        let address = address.filter(|address| {
            let scheme = address.scheme_str();
            scheme.is_some_and(|scheme| ["http", "https"].contains(&scheme))
        });
        let address = address.ok_or_else(|| SourceError::Address(text.to_owned()))?;
        Ok(Self::Web(address))
    }
}

/// A catalog that the user names, written <name>=<web address or file>.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    name: Key,
    place: Place,
}

impl FromStr for Source {
    type Err = SourceError;

    fn from_str(text: &str) -> Result<Self, SourceError> {
        let named = text.split_once('=').filter(|(_, place)| !place.is_empty());
        let (name, place) = named.ok_or_else(|| SourceError::Unnamed(text.to_owned()))?;
        Ok(Self {
            name: name.to_owned().try_into()?,
            place: place.parse()?,
        })
    }
}

/// A catalog that could not be had as it now is.
#[derive(Debug, thiserror::Error)]
#[error("the catalog {name} {}: {error}", if *.held { "may be out of date" } else { "is missing" })]
pub struct Lack {
    name: String,
    /// Whether an earlier state of it is at hand.
    held: bool,
    error: CatalogError,
}

/// The places of the catalogs to go by, by their names; yas's own has none.
#[derive(Clone, Debug)]
pub struct Sources {
    places: BTreeMap<Option<Key>, Place>,
    /// Whether yas's own is the one that it publishes.
    published: bool,
}

impl Sources {
    /// The catalogs of `given` beside yas's own, in whose place goes the one called `yas`.
    ///
    /// # Errors
    ///
    /// [`SourceError::Twice`] when two have one name.
    pub fn new(given: Vec<Source>) -> Result<Self, SourceError> {
        let mut places = BTreeMap::new();
        for Source { name, place } in given {
            let key = (name.0 != YAS).then(|| name.clone());
            if places.insert(key, place).is_some() {
                return Err(SourceError::Twice(name));
            }
        }
        let published = !places.contains_key(&None);
        if published {
            places.insert(None, PUBLISHED.parse()?);
        }
        Ok(Self { places, published })
    }

    /// The catalogs that are there before any is read: the one that yas is built with, for the one it publishes.
    ///
    /// # Errors
    ///
    /// [`CatalogError`] when it is wrong, which a test rules out.
    pub fn at_hand(&self) -> Result<Catalogs, CatalogError> {
        if self.published {
            Catalogs::built_in()
        } else {
            Ok(Catalogs::default())
        }
    }

    /// Each catalog as it now is, or as it is in `held` where it cannot be had, and those that could not be.
    #[must_use]
    pub fn read(&self, held: &Catalogs) -> (Catalogs, Vec<Lack>) {
        let mut catalogs = BTreeMap::new();
        let mut lacks = Vec::new();
        thread::scope(|scope| {
            let reads = self.places.iter();
            let reads = reads.map(|(name, place)| (name, scope.spawn(|| place.read())));
            for (name, read) in reads.collect::<Vec<_>>() {
                let earlier = held.0.get(name);
                let catalog = match read.join().unwrap_or_else(|panic| resume_unwind(panic)) {
                    Ok(catalog) => Some(catalog),
                    Err(error) => {
                        let name = name.as_ref().map_or(YAS.to_owned(), Key::to_string);
                        let held = earlier.is_some();
                        lacks.push(Lack { name, held, error });
                        earlier.cloned()
                    }
                };
                catalogs.extend(catalog.map(|catalog| (name.clone(), catalog)));
            }
        });
        (Catalogs(catalogs), lacks)
    }
}
