//! The catalogs of models and LoRAs tested with yas: what to choose them by, and which files of Hugging Face they are.

mod sources;
#[cfg(test)]
pub(crate) mod tests;

pub use sources::{Lack, Place, Source, SourceError, Sources};

use crate::gpu::Bytes;
use crate::installed::{self, About, ModelName};
use crate::losses::Steered;
use crate::model_files::Metadata;
use crate::tokens::TokenCount;
use semver::Version;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::{fmt, fs, io};

/// The catalog that yas is built with.
const BUILT_IN: &str = include_str!("../catalog.toml");

/// Why a text of the catalog cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    #[error("`{text}` is not {expected}")]
    Unfit {
        text: String,
        expected: &'static str,
    },
    #[error("`{text}` is not {digits} hexadecimal digits")]
    NotHex { text: String, digits: usize },
}

/// A text that `valid` holds for.
macro_rules! text {
    ($(#[$doc:meta])* $name:ident, $expected:literal, $valid:expr) => {
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl TryFrom<String> for $name {
            type Error = TextError;

            fn try_from(text: String) -> Result<Self, TextError> {
                let valid: fn(&str) -> bool = $valid;
                if valid(&text) {
                    return Ok(Self(text));
                }
                let expected = $expected;
                Err(TextError::Unfit { text, expected })
            }
        }

        impl From<$name> for String {
            fn from(text: $name) -> Self {
                text.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

text!(
    /// What a family, or something of it, is called in the catalog. Without a dot, so that <family>.<name> has one
    /// reading.
    Key,
    "a key of lowercase letters, digits and `-`, a letter or digit first",
    |text| {
        let of_key = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-';
        !text.is_empty() && !text.starts_with('-') && text.chars().all(of_key)
    }
);

text!(
    /// A repository of Hugging Face.
    Repo,
    "a repository, <owner>/<name>",
    |text| text.split('/').count() == 2 && text.split('/').all(is_file_name)
);

text!(
    /// A file's path in its repository, which leads nowhere outside.
    RepoPath,
    "a path inside a repository",
    |text| text.split('/').all(is_file_name)
);

impl RepoPath {
    /// The file's own name.
    fn name(&self) -> &str {
        self.0.rsplit('/').next().unwrap_or(&self.0)
    }
}

/// Whether `part` of a path is the name of a file or folder, in characters that a URL holds as they are.
fn is_file_name(part: &str) -> bool {
    let plain = |c: char| c.is_ascii_alphanumeric() || "._-+".contains(c);
    !part.is_empty() && part != "." && part != ".." && part.chars().all(plain)
}

/// `N` bytes, told in hexadecimal digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Hex<const N: usize>(pub [u8; N]);

/// A state of a repository.
pub type Commit = Hex<20>;

/// What a file's content is known by.
pub type Sha256 = Hex<32>;

impl<const N: usize> TryFrom<String> for Hex<N> {
    type Error = TextError;

    fn try_from(text: String) -> Result<Self, TextError> {
        let digit = |c: u8| {
            char::from(c)
                .to_digit(16)
                .and_then(|digit| u8::try_from(digit).ok())
        };
        let digits: Option<Vec<u8>> = text.bytes().map(digit).collect();
        let bytes = digits
            .filter(|digits| digits.len() == 2 * N)
            .and_then(|digits| {
                let bytes = digits
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[high, low]| high << 4 | low);
                <[u8; N]>::try_from(bytes.collect::<Vec<_>>()).ok()
            });
        let digits = 2 * N;
        (bytes.map(Self)).ok_or(TextError::NotHex { text, digits })
    }
}

impl<const N: usize> From<Hex<N>> for String {
    fn from(hex: Hex<N>) -> Self {
        hex.to_string()
    }
}

impl<const N: usize> fmt::Display for Hex<N> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// A file of a repository.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct File {
    pub path: RepoPath,
    pub bytes: Bytes,
    pub sha256: Sha256,
}

/// Files that are used together, all of one commit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Files {
    /// What sets them apart from the family's others.
    pub name: String,
    /// Who made them, which need not be who trained the family.
    pub made_by: String,
    pub repo: Repo,
    pub commit: Commit,
    /// The files, the one that yas opens first.
    pub files: Vec<File>,
}

/// The versions of yas that a model or LoRA is known to run with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Releases {
    /// The first one.
    pub min: Version,
    /// The last one it was run with.
    pub tested: Version,
}

/// A version of a family's model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Model {
    #[serde(flatten)]
    pub own: Files,
    pub yas: Releases,
    /// The drafter of the family that it was tested with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<Key>,
    /// The tables of the family that it runs with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tables: Option<Key>,
    /// The image encoder of the family that it was tested with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<Key>,
    /// The bonus that steers its picks where `--with-scissors` allows that, with the loss that it was measured at. How
    /// much a machine gains and loses by it depends on how many of the experts its GPUs hold.
    // TODO: measure it for the catalog's other models whose experts can lie in memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steered: Option<Steered>,
}

/// A LoRA for every version of a family's model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Lora {
    #[serde(flatten)]
    pub own: Files,
    /// What the model does better with it, in a few words.
    pub does: String,
    /// Its own license, which need not be the family's.
    pub license: String,
    pub yas: Releases,
}

/// What the files of a family's models tell alike.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Shape {
    pub architecture: String,
    /// The numbers of a token's embedding.
    pub width: u64,
    /// The experts of a layer, where it has any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experts: Option<u64>,
    /// What the files' names hold, where another release has the same sizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub named: Option<String>,
}

impl Shape {
    /// Whether it is that of the model with `metadata` whose first file is `file`.
    fn is_of(&self, metadata: &Metadata, file: &Path) -> bool {
        let size = |key| metadata.u64(&format!("{}.{key}", self.architecture)).ok();
        let holds = |text: &String| {
            let name = file.file_name();
            name.is_some_and(|name| name.to_string_lossy().contains(text))
        };
        metadata.str("general.architecture").ok() == Some(&self.architecture)
            && size("embedding_length") == Some(self.width)
            && size("expert_count") == self.experts
            && self.named.as_ref().is_none_or(holds)
    }
}

/// The versions of one trained model, and what goes with each of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct Family {
    pub name: installed::Family,
    pub trained_by: String,
    pub license: String,
    /// The most tokens of a conversation.
    pub context: TokenCount,
    /// What tells its models that the catalog does not have.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape: Option<Shape>,
    #[serde(default, rename = "model", skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<Key, Model>,
    #[serde(default, rename = "lora", skip_serializing_if = "BTreeMap::is_empty")]
    pub loras: BTreeMap<Key, Lora>,
    #[serde(
        default,
        rename = "drafter",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub drafters: BTreeMap<Key, Files>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tables: BTreeMap<Key, Files>,
    #[serde(default, rename = "mmproj", skip_serializing_if = "BTreeMap::is_empty")]
    pub mmprojs: BTreeMap<Key, Files>,
}

impl Family {
    /// The drafter of `model`, if it has one.
    #[must_use]
    pub fn drafter(&self, model: &Model) -> Option<&Files> {
        self.drafters.get(model.drafter.as_ref()?)
    }

    /// The tables of `model`, if it has any.
    #[must_use]
    pub fn tables(&self, model: &Model) -> Option<&Files> {
        self.tables.get(model.tables.as_ref()?)
    }

    /// The image encoder of `model`, if it has one.
    #[must_use]
    pub fn mmproj(&self, model: &Model) -> Option<&Files> {
        self.mmprojs.get(model.mmproj.as_ref()?)
    }

    /// Checks that what its models name is there, and that they and its LoRAs can be told apart.
    fn check(&self) -> Result<(), Fault> {
        for (key, model) in &self.models {
            let named = [
                (&model.drafter, &self.drafters),
                (&model.tables, &self.tables),
                (&model.mmproj, &self.mmprojs),
            ];
            for (named, there) in named {
                if let Some(named) = named.as_ref().filter(|named| !there.contains_key(named)) {
                    let (model, named) = (key.clone(), named.clone());
                    return Err(Fault::Absent { model, named });
                }
            }
            if self.loras.contains_key(key) {
                return Err(Fault::Twice(key.clone()));
            }
        }
        let models = (self.models.iter()).map(|(key, model)| (key, &model.own));
        let loras = (self.loras.iter()).map(|(key, lora)| (key, &lora.own));
        let others = [&self.drafters, &self.tables, &self.mmprojs];
        let others = others.into_iter().flatten();
        let mut all = models.chain(loras).chain(others);
        match all.find(|(_, files)| files.files.is_empty()) {
            Some((key, _)) => Err(Fault::NoFiles(key.clone())),
            None => Ok(()),
        }
    }
}

/// What the catalog has under a name.
#[derive(Clone, Copy, Debug)]
pub enum Item<'a> {
    Model(&'a Model),
    Lora(&'a Lora),
}

/// Something to install, as `name`.
#[derive(Clone, Debug)]
pub struct Offer<'a> {
    pub name: ModelName,
    /// The catalog that has it, unless that is yas's own.
    pub catalog: Option<&'a Key>,
    pub family: &'a Family,
    pub item: Item<'a>,
}

impl<'a> Offer<'a> {
    /// Its own files.
    #[must_use]
    pub fn own(&self) -> &'a Files {
        match self.item {
            Item::Model(model) => &model.own,
            Item::Lora(lora) => &lora.own,
        }
    }

    /// All that it runs with, its own files first.
    pub fn parts(&self) -> impl Iterator<Item = &'a Files> + use<'a> {
        let others = match self.item {
            Item::Model(model) => [
                self.family.drafter(model),
                self.family.tables(model),
                self.family.mmproj(model),
            ],
            Item::Lora(_) => [None; 3],
        };
        [self.own()].into_iter().chain(others.into_iter().flatten())
    }

    /// The LoRA that it is, if it is one.
    #[must_use]
    pub fn lora(&self) -> Option<&'a Lora> {
        match self.item {
            Item::Model(_) => None,
            Item::Lora(lora) => Some(lora),
        }
    }

    /// Puts what the catalog has on it in place of what its files tell `about` it.
    pub fn tell(&self, about: &mut About) {
        let own = self.own();
        about.version = Some(own.name.clone());
        about.trained_by = Some(self.family.trained_by.clone());
        about.made_by = Some(own.made_by.clone());
        about.license = Some(self.family.license.clone());
    }

    /// The bonus that steers the picks of a model whose files are these, if one is known.
    #[must_use]
    pub fn steered(&self) -> Option<Steered> {
        match self.item {
            Item::Model(model) => model.steered,
            Item::Lora(_) => None,
        }
    }

    /// The first yas that it runs with.
    #[must_use]
    pub fn min(&self) -> &'a Version {
        match self.item {
            Item::Model(model) => &model.yas.min,
            Item::Lora(lora) => &lora.yas.min,
        }
    }
}

/// The version of this yas.
#[must_use]
pub fn version() -> Version {
    let version = env!("CARGO_PKG_VERSION").parse();
    version.unwrap_or_else(|_| unreachable!("cargo takes no other"))
}

/// The bytes of all `files`.
pub fn size<'a>(files: impl IntoIterator<Item = &'a Files>) -> Bytes {
    let files = files.into_iter().flat_map(|files| &files.files);
    Bytes(files.map(|file| file.bytes.0).sum())
}

/// What is wrong with a family of a catalog.
#[derive(Debug, thiserror::Error)]
pub enum Fault {
    #[error("its model {model} names {named}, which it does not have")]
    Absent { model: Key, named: Key },
    #[error("{0} is both a model and a LoRA of it")]
    Twice(Key),
    #[error("its {0} has no files")]
    NoFiles(Key),
}

/// Why a catalog cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("it cannot be read: {0}")]
    Unread(#[from] toml::de::Error),
    #[error("it is wrong about {family}: {fault}")]
    Wrong { family: Key, fault: Fault },
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("it cannot be fetched: {0}")]
    Request(#[from] ureq::Error),
}

/// The families of models tested with yas. Fields that this yas does not know are passed over, so that it can read
/// the catalogs of later ones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Catalog {
    pub families: BTreeMap<Key, Family>,
}

impl Catalog {
    /// The catalog that yas is built with.
    ///
    /// # Errors
    ///
    /// [`CatalogError`] when it is wrong, which a test rules out.
    pub fn built_in() -> Result<Self, CatalogError> {
        BUILT_IN.parse()
    }

    /// The catalog in the file at `path`.
    ///
    /// # Errors
    ///
    /// [`CatalogError`] when it cannot be read or is wrong.
    pub fn open(path: &Path) -> Result<Self, CatalogError> {
        let text = fs::read_to_string(path).map_err(|source| CatalogError::Io {
            path: path.to_owned(),
            source,
        })?;
        text.parse()
    }

    /// What there is to install of each family, called <family>.<model or LoRA>, after the `name` of the catalog if it
    /// has one.
    fn offers<'a>(
        &'a self,
        name: Option<&'a Key>,
    ) -> impl Iterator<Item = (&'a Family, Vec<Offer<'a>>)> {
        self.families.iter().map(move |(key, family)| {
            let offer = |own: &Key, item| {
                let whole = match name {
                    Some(name) => format!("{name}.{key}.{own}"),
                    None => format!("{key}.{own}"),
                };
                Offer {
                    name: (whole.parse()).unwrap_or_else(|_| unreachable!("keys make a name")),
                    catalog: name,
                    family,
                    item,
                }
            };
            let models = family.models.iter();
            let models = models.map(|(own, model)| offer(own, Item::Model(model)));
            let loras = family.loras.iter();
            let loras = loras.map(|(own, lora)| offer(own, Item::Lora(lora)));
            (family, models.chain(loras).collect())
        })
    }
}

impl FromStr for Catalog {
    type Err = CatalogError;

    fn from_str(text: &str) -> Result<Self, CatalogError> {
        let catalog: Self = toml::from_str(text)?;
        for (family, its) in &catalog.families {
            its.check().map_err(|fault| CatalogError::Wrong {
                family: family.clone(),
                fault,
            })?;
        }
        Ok(catalog)
    }
}

/// The catalogs at hand, by their names; yas's own has none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalogs(BTreeMap<Option<Key>, Catalog>);

impl Catalogs {
    /// The catalog that yas is built with.
    ///
    /// # Errors
    ///
    /// [`CatalogError`] when it is wrong, which a test rules out.
    pub fn built_in() -> Result<Self, CatalogError> {
        Ok(Self([(None, Catalog::built_in()?)].into()))
    }

    /// What there is to install, by its families, each as the first catalog that has it tells of it: the models of all
    /// catalogs, the smallest first, then the LoRAs.
    #[must_use]
    pub fn offers(&self) -> Vec<(&Family, Vec<Offer<'_>>)> {
        let mut families: Vec<(&Family, Vec<Offer>)> = Vec::new();
        for (name, catalog) in &self.0 {
            for (family, offers) in catalog.offers(name.as_ref()) {
                let same = |(known, _): &&mut (&Family, _)| known.name.is(&family.name);
                match families.iter_mut().find(same) {
                    Some((_, known)) => known.extend(offers),
                    None => families.push((family, offers)),
                }
            }
        }
        for (_, offers) in &mut families {
            offers.sort_by_key(|offer| match offer.item {
                Item::Model(_) => (false, size(offer.parts())),
                Item::Lora(_) => (true, Bytes(0)),
            });
        }
        families
    }

    /// What there is to install as `name`.
    #[must_use]
    pub fn named(&self, name: &ModelName) -> Option<Offer<'_>> {
        let mut offers = self.offers().into_iter().flat_map(|(_, offers)| offers);
        offers.find(|offer| offer.name == *name)
    }

    /// The family that the model with `metadata` whose first file is `file` has the shape of, if it is one alone.
    #[must_use]
    pub fn family_of(&self, metadata: &Metadata, file: &Path) -> Option<&installed::Family> {
        let families = (self.0.values()).flat_map(|catalog| catalog.families.values());
        let mut alike = families.filter(|family| {
            let shape = family.shape.as_ref();
            shape.is_some_and(|shape| shape.is_of(metadata, file))
        });
        let first = &alike.next()?.name;
        alike.all(|other| other.name.is(first)).then_some(first)
    }

    /// The models that yas opens `file` for, those of yas's own catalog first, going by the file's name and size.
    /// Another release of a model can have both, so the content may differ.
    pub fn of(&self, file: &Path) -> impl Iterator<Item = Offer<'_>> {
        let name = file.file_name().map(OsStr::to_owned);
        let bytes = fs::metadata(file).ok().map(|its| its.len());
        let offers = (self.0.iter()).flat_map(|(name, catalog)| catalog.offers(name.as_ref()));
        let offers = offers.flat_map(|(_, offers)| offers);
        offers.filter(move |offer| {
            let first = offer.own().files.first();
            let is = |first: &File| {
                name.as_deref() == Some(first.path.name().as_ref())
                    && bytes == Some(first.bytes.0 as u64)
            };
            offer.lora().is_none() && first.is_some_and(is)
        })
    }
}
