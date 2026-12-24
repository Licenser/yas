//! Finds the models in a folder, and beside each what it runs with.

#[cfg(test)]
mod tests;

use crate::catalog::{self, Catalogs, Item, Offer};
use crate::cli::Parts;
use crate::installed::{Entry, Installed, InstalledError, ModelName};
use crate::model::load::{Kind, Lack, LoadError, Opened};
use crate::model_files::{in_container, names_in, shard_name, shard_paths};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::{fs, io};
use tracing::subscriber::{NoSubscriber, with_default};

/// Why a folder cannot be looked through.
#[derive(Debug, thiserror::Error)]
pub enum DiscoverError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Installed(#[from] InstalledError),
}

/// Why a file gives no model.
#[derive(Debug, thiserror::Error)]
pub enum Unused {
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error("{0}")]
    Lack(String),
    #[error("a copy of {0}")]
    Copy(ModelName),
    #[error("a LoRA, which `yas add <name> --lora <file> --for <family>` installs")]
    Lora,
    #[error("a drafter that no model here was given, which `--drafter` takes")]
    Drafter,
    #[error("a part of a model whose first part is not beside it")]
    Part,
    #[error(
        "other models have the names it could go by; `yas add <name> --model <file>` installs it"
    )]
    Named,
}

/// A model to install.
#[derive(Debug)]
pub struct Found<'a> {
    pub name: ModelName,
    pub entry: Entry,
    /// What a catalog has it as.
    pub offer: Option<Offer<'a>>,
}

/// What a folder holds.
#[derive(Debug, Default)]
pub struct Discovered<'a> {
    pub models: Vec<Found<'a>>,
    /// The models that are installed already.
    pub there: Vec<(ModelName, PathBuf)>,
    pub unused: Vec<(PathBuf, Unused)>,
}

/// Does `work` without a word in the log.
pub fn silently<T>(work: impl FnOnce() -> T) -> T {
    with_default(NoSubscriber::default(), work)
}

/// The models in `folder` and those within it, by what `catalogs` know of them, beside those `installed`.
///
/// # Errors
///
/// [`DiscoverError`] when the folder or what is installed cannot be read.
pub fn discover<'a>(
    folder: &Path,
    installed: &Installed,
    catalogs: &'a Catalogs,
) -> Result<Discovered<'a>, DiscoverError> {
    let mut files = files(folder)?;
    files = (files.into_par_iter())
        .filter(|path| {
            in_container(path).unwrap_or_else(|err| {
                tracing::warn!("{} is left out: {err}", path.display());
                false
            })
        })
        .collect();
    let later = |path: &PathBuf| shard_name(path).is_some_and(|(_, [no, _])| no > 1);
    let (parts, firsts): (Vec<_>, Vec<_>) = files.iter().cloned().partition(later);
    let kinds: Vec<_> = (firsts.into_par_iter())
        .map(|path| (silently(|| Kind::of(&path)), path))
        .collect();
    let mut discovered = Discovered::default();
    let (mut models, mut drafters) = (Vec::new(), Vec::new());
    for (kind, path) in kinds {
        match kind {
            Ok(Kind::Model) => models.push(path),
            Ok(Kind::Drafter) => drafters.push(path),
            Ok(Kind::Lora) => discovered.unused.push((path, Unused::Lora)),
            Err(err) => discovered.unused.push((path, err.into())),
        }
    }

    let mut known = Known::of(installed)?;
    models.retain(|path| match known.paths.get(&real(path)) {
        Some(name) => {
            discovered.there.push((name.clone(), path.clone()));
            false
        }
        None => true,
    });
    let around = Around {
        files: &files,
        drafters: &drafters,
        names: LazyLock::new(|| {
            let names = files.par_iter();
            let names = names.map(|path| silently(|| names_in(path)).unwrap_or_default());
            names.collect()
        }),
    };
    let entries: Vec<_> = (models.into_par_iter())
        .map(|path| {
            let offer = catalogs.of(&path).next();
            (around.entry(&path, offer.as_ref()), offer, path)
        })
        .collect();
    let mut used = HashSet::new();
    for (entry, offer, path) in entries {
        let named =
            entry.and_then(|entry| Ok((known.name(&path, offer.as_ref(), installed)?, entry)));
        match named {
            Ok((name, entry)) => {
                used.extend(entry.drafter.iter().chain(&entry.tables).cloned());
                discovered.models.push(Found { name, entry, offer });
            }
            Err(why) => discovered.unused.push((path, why)),
        }
    }
    for (_, entry) in installed.entries()? {
        used.extend(entry.drafter.into_iter().chain(entry.tables));
    }
    let used: HashSet<_> = used.iter().map(|path| real(path)).collect();
    let alone = |path: &PathBuf| !shard_paths(path).is_some_and(|shards| shards[0].exists());
    let parts = parts.into_iter().filter(alone);
    let parts = parts.map(|path| (path, Unused::Part));
    let drafters = drafters.into_iter().map(|path| (path, Unused::Drafter));
    let rest = parts.chain(drafters);
    (discovered.unused).extend(rest.filter(|(path, _)| !used.contains(&real(path))));
    discovered.unused.sort_by(|(a, _), (b, _)| a.cmp(b));
    Ok(discovered)
}

/// The file itself that `path` leads to.
fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

/// How much a path tells of the file it leads to: whether its name has an extension, and how many parts of its split
/// lie beside it.
fn told(path: &Path) -> (bool, usize) {
    let shards = shard_paths(path).into_iter().flatten();
    let beside = shards.filter(|shard| shard.exists()).count();
    (path.extension().is_some(), beside)
}

/// The files in `folder` and the folders within it but hidden ones, each once: by the path that tells most of it, and
/// outside of links where they tell no more.
fn files(folder: &Path) -> Result<Vec<PathBuf>, DiscoverError> {
    let (mut folders, mut links) = (VecDeque::from([folder.to_owned()]), VecDeque::new());
    let mut seen = HashSet::new();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut places = HashMap::<PathBuf, usize>::new();
    while let Some(next) = folders.pop_front().or_else(|| links.pop_front()) {
        if !seen.insert(real(&next)) {
            continue;
        }
        let entries = fs::read_dir(&next).and_then(Iterator::collect::<io::Result<Vec<_>>>);
        let mut entries = match entries {
            Ok(entries) => entries,
            Err(source) if next == folder => {
                return Err(DiscoverError::Io { path: next, source });
            }
            Err(err) => {
                tracing::warn!("{} is left out: {err}", next.display());
                continue;
            }
        };
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            if entry.file_name().as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let linked = entry.file_type().is_ok_and(|kind| kind.is_symlink());
            match fs::metadata(&path) {
                Ok(its) if its.is_dir() && linked => links.push_back(path),
                Ok(its) if its.is_dir() => folders.push_back(path),
                Ok(its) if its.is_file() => match places.get(&real(&path)) {
                    Some(&at) if told(&path) > told(&files[at]) => files[at] = path,
                    Some(_) => {}
                    None => {
                        places.insert(real(&path), files.len());
                        files.push(path);
                    }
                },
                Ok(_) => {}
                Err(err) => tracing::warn!("{} is left out: {err}", path.display()),
            }
        }
    }
    Ok(files)
}

/// A file's own name and size, which copies share.
type Print = (OsString, u64);

/// The print of the file at `path`.
fn print(path: &Path) -> Option<Print> {
    let bytes = fs::metadata(path).ok()?.len();
    Some((path.file_name()?.to_owned(), bytes))
}

/// The models that have a name.
struct Known {
    names: BTreeSet<ModelName>,
    paths: HashMap<PathBuf, ModelName>,
    prints: HashMap<Print, ModelName>,
}

impl Known {
    /// The `installed` ones.
    fn of(installed: &Installed) -> Result<Self, InstalledError> {
        let entries = installed.entries()?.into_iter();
        let entries: Vec<_> = entries.map(|(name, entry)| (entry.model, name)).collect();
        let prints = entries.iter();
        Ok(Self {
            names: BTreeSet::new(),
            prints: prints
                .filter_map(|(path, name)| Some((print(path)?, name.clone())))
                .collect(),
            paths: (entries.into_iter())
                .map(|(path, name)| (real(&path), name))
                .collect(),
        })
    }

    /// A name for the model at `path` that nothing `installed` or named before has: that of its `offer`, its file's, or
    /// its folder's and file's.
    fn name(
        &mut self,
        path: &Path,
        offer: Option<&Offer>,
        installed: &Installed,
    ) -> Result<ModelName, Unused> {
        let print = print(path);
        if let Some(name) = print.as_ref().and_then(|print| self.prints.get(print)) {
            return Err(Unused::Copy(name.clone()));
        }
        let stem = shard_name(path).map(|(prefix, _)| prefix);
        let stem = stem
            .or_else(|| path.file_stem()?.to_str())
            .unwrap_or_default();
        let folder = path
            .parent()
            .and_then(|folder| folder.file_name()?.to_str());
        let names = [
            offer.map(|offer| offer.name.clone()),
            name_of(stem),
            folder.and_then(|folder| name_of(&format!("{folder}.{stem}"))),
        ];
        let free = |name: &ModelName| !self.names.contains(name) && installed.free(name).is_ok();
        let name = names
            .into_iter()
            .flatten()
            .find(free)
            .ok_or(Unused::Named)?;
        self.names.insert(name.clone());
        self.prints.extend(print.map(|print| (print, name.clone())));
        Ok(name)
    }
}

/// `text` as a name, with `-` for what no name holds.
fn name_of(text: &str) -> Option<ModelName> {
    let fits = |c: char| c.is_alphanumeric() || "._-".contains(c);
    let text = text.replace(|c| !fits(c), "-");
    let text = text.trim_start_matches(|c: char| !c.is_alphanumeric());
    text.parse().ok()
}

/// How many folders lie between the folders `a` and `b`.
fn apart(a: &Path, b: &Path) -> usize {
    let shared = a.components().zip(b.components());
    let shared = shared.take_while(|(a, b)| a == b).count();
    a.components().count() + b.components().count() - 2 * shared
}

/// The folder of the file at `path`.
fn folder_of(path: &Path) -> &Path {
    path.parent().unwrap_or(Path::new(""))
}

/// What lies around the models of a folder.
struct Around<'f, N> {
    files: &'f [PathBuf],
    drafters: &'f [PathBuf],
    /// The names of the tensors that each file holds.
    names: LazyLock<Vec<Vec<String>>, N>,
}

/// What the model of `entry` lacks with the files named there, all of which go together.
fn lack(entry: &Entry) -> Result<Option<Lack>, LoadError> {
    let asked = Parts::from(entry.clone()).opening();
    let opened = silently(|| Opened::open(&entry.model, asked, &Arc::default()));
    opened.map(|(opened, _)| opened.into_lack())
}

/// Whether the model of `entry` runs with the files named there.
fn runs(entry: &Entry) -> bool {
    matches!(lack(entry), Ok(None))
}

/// Whether the file at `drafter` drafts for the model of `entry`.
fn drafts(entry: &Entry, drafter: &Path) -> bool {
    let drafter = Some(drafter.to_owned());
    runs(&Entry {
        drafter,
        ..entry.clone()
    })
}

impl<N: FnOnce() -> Vec<Vec<String>>> Around<'_, N> {
    /// The model at `path`, which a catalog has as `offer`, with the tables and the drafter it runs with.
    fn entry(&self, path: &Path, offer: Option<&Offer>) -> Result<Entry, Unused> {
        let mut entry = Entry {
            model: path.to_owned(),
            ..Entry::default()
        };
        if let Some((offer, Item::Model(model))) = offer.map(|offer| (offer, offer.item)) {
            let tables = offer.family.tables(model).and_then(|its| self.all(its));
            entry.tables = tables.unwrap_or_default();
            entry.own_drafts = model.own_drafts;
            let drafter = offer.family.drafter(model).and_then(|its| self.all(its));
            let drafter = drafter.and_then(|files| files.into_iter().next());
            let whole = Entry {
                drafter,
                ..entry.clone()
            };
            if whole.drafter.is_some() && runs(&whole) {
                return Ok(whole);
            }
        }
        match lack(&entry)? {
            None => {}
            Some(Lack::Tables(names)) => {
                let tables = self.tables(&entry, &names);
                let lacks = || Unused::Lack(Lack::Tables(names.clone()).to_string());
                entry.tables = tables.ok_or_else(lacks)?;
            }
            Some(other) => return Err(Unused::Lack(other.to_string())),
        }
        if !entry.own_drafts {
            entry.drafter = self.drafter(&entry);
        }
        Ok(entry)
    }

    /// Where all `files` of a catalog are, by their names and sizes.
    fn all(&self, files: &catalog::Files) -> Option<Vec<PathBuf>> {
        let at = |file: &catalog::File| {
            let path = PathBuf::from(file.path.to_string());
            let asked = (path.file_name()?.to_owned(), file.bytes.0 as u64);
            let mut here = self.files.iter();
            here.find(|here| print(here).as_ref() == Some(&asked))
                .cloned()
        };
        files.files.iter().map(at).collect()
    }

    /// The files of the closest folder that hold the tables `names`, which the model of `entry` runs with.
    fn tables(&self, entry: &Entry, names: &[String]) -> Option<Vec<PathBuf>> {
        let mut folders = BTreeMap::<(usize, &Path), Vec<(&PathBuf, &Vec<String>)>>::new();
        for (path, held) in self.files.iter().zip(&*self.names) {
            if held.iter().any(|name| names.contains(name)) {
                let folder = folder_of(path);
                let far = apart(folder_of(&entry.model), folder);
                folders.entry((far, folder)).or_default().push((path, held));
            }
        }
        folders.into_values().find_map(|mut files| {
            // A file of tables alone goes before a model's that has them too.
            files.sort_by_key(|(_, held)| held.len());
            let of = |name| files.iter().find(|(_, held)| held.contains(name));
            let tables = names
                .iter()
                .map(|name| of(name).map(|(path, _)| (*path).clone()));
            let mut tables = tables.collect::<Option<Vec<_>>>()?;
            tables.dedup();
            let with = Entry {
                tables: tables.clone(),
                ..entry.clone()
            };
            runs(&with).then_some(tables)
        })
    }

    /// The closest drafter for the model of `entry` in its folder, one around it or one within it, unless several are
    /// as close.
    fn drafter(&self, entry: &Entry) -> Option<PathBuf> {
        let own = folder_of(&entry.model);
        let near = |path: &&PathBuf| {
            let folder = folder_of(path);
            folder.starts_with(own) || own.starts_with(folder)
        };
        let fitting = (self.drafters.iter())
            .filter(near)
            .filter(|path| drafts(entry, path));
        let mut fitting: Vec<_> = fitting
            .map(|path| (apart(own, folder_of(path)), path))
            .collect();
        fitting.sort();
        match fitting[..] {
            [(_, path)] => Some(path.clone()),
            [(first, path), (second, _), ..] if first < second => Some(path.clone()),
            _ => None,
        }
    }
}
