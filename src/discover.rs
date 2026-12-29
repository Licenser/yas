//! Finds the models in a folder, and beside each what it runs with.

#[cfg(test)]
mod tests;

use crate::catalog::{self, Catalogs, Item, Offer};
use crate::cli::Parts;
use crate::installed::{Entry, Family, Installed, InstalledError, ModelName};
use crate::lora;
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
    #[error("an image encoder that no model here was given, which `--mmproj` takes")]
    Encoder,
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
    /// Whether it drafts with the next-token layer in its own file.
    pub itself: bool,
    /// What a catalog has it as.
    pub offer: Option<Offer<'a>>,
}

/// What a folder holds.
#[derive(Debug, Default)]
pub struct Discovered<'a> {
    pub models: Vec<Found<'a>>,
    /// The installed models that lacked a drafter or an image encoder and now have one.
    pub completed: Vec<(ModelName, Entry)>,
    /// The other installed models that were of no family, with the one they are of.
    pub joined: Vec<(ModelName, Entry)>,
    /// The other models that are installed already.
    pub there: Vec<(ModelName, PathBuf)>,
    pub unused: Vec<(PathBuf, Unused)>,
}

impl Discovered<'_> {
    /// Gives each model without a family the one that its files show.
    fn join(&mut self, installed: &Installed, catalogs: &Catalogs) -> Result<(), InstalledError> {
        let new = self.models.par_iter_mut().map(|found| &mut found.entry);
        let completed = self.completed.par_iter_mut().map(|(_, entry)| entry);
        let alone = new.chain(completed).filter(|entry| entry.family.is_none());
        alone.try_for_each(|entry| {
            entry.family = family_of(entry, installed, catalogs)?;
            Ok::<_, InstalledError>(())
        })?;
        let joined = self.there.par_iter().map(|(name, _)| {
            let entry = installed.find(name)?;
            let Some(mut entry) = entry.filter(|entry| entry.family.is_none()) else {
                return Ok(None);
            };
            entry.family = family_of(&entry, installed, catalogs)?;
            Ok(entry.family.is_some().then(|| (name.clone(), entry)))
        });
        let joined = joined.collect::<Result<Vec<_>, InstalledError>>()?;
        self.joined = joined.into_iter().flatten().collect();
        (self.there).retain(|(name, _)| self.joined.iter().all(|(joined, _)| joined != name));
        Ok(())
    }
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
    let (mut models, mut drafters, mut encoders) = (Vec::new(), Vec::new(), Vec::new());
    for (kind, path) in kinds {
        match kind {
            Ok(Kind::Model) => models.push(path),
            Ok(Kind::Drafter) => drafters.push(path),
            Ok(Kind::Encoder) => encoders.push(path),
            Ok(Kind::Lora) => discovered.unused.push((path, Unused::Lora)),
            Err(err) => discovered.unused.push((path, err.into())),
        }
    }

    let there = installed.entries()?;
    let mut known = Known::of(&there);
    let found: HashMap<_, _> = (models.iter())
        .map(|path| (real(path), path.clone()))
        .collect();
    models.retain(|path| !known.paths.contains(&real(path)));
    let around = Around {
        files: &files,
        drafters: &drafters,
        encoders: &encoders,
        known: known_beside(catalogs),
        names: LazyLock::new(|| {
            let names = files.par_iter();
            let names = names.map(|path| silently(|| names_in(path)).unwrap_or_default());
            names.collect()
        }),
    };
    let entries: Vec<_> = (models.into_par_iter())
        .map(|path| {
            let offer = catalogs.of(&path).next();
            (around.found(&path, offer.as_ref()), offer, path)
        })
        .collect();
    let mut used: HashSet<_> = there.iter().flat_map(|(_, entry)| beside(entry)).collect();
    // A model that is installed twice, once with a drafter, is meant to have none the other time.
    let drafting = there.iter().filter(|(_, entry)| entry.drafter.is_some());
    let drafting: HashSet<_> = drafting.map(|(_, entry)| real(&entry.model)).collect();
    let there: Vec<_> = (there.into_par_iter())
        .filter_map(|(name, entry)| {
            let model = real(&entry.model);
            let path = found.get(&model)?;
            let offer = catalogs.of(path).next();
            let lone = !drafting.contains(&model);
            let completed = around.completed(&entry, path, offer.as_ref(), lone);
            Some((name, path.clone(), completed))
        })
        .collect();
    for (name, path, completed) in there {
        match completed {
            Some(entry) => {
                used.extend(beside(&entry));
                discovered.completed.push((name, entry));
            }
            None => discovered.there.push((name, path)),
        }
    }
    for (entry, offer, path) in entries {
        let named =
            entry.and_then(|entry| Ok((known.name(&path, offer.as_ref(), installed)?, entry)));
        match named {
            Ok((name, (entry, itself))) => {
                used.extend(beside(&entry));
                discovered.models.push(Found {
                    name,
                    entry,
                    itself,
                    offer,
                });
            }
            Err(why) => discovered.unused.push((path, why)),
        }
    }
    let used: HashSet<_> = used.iter().map(|path| real(path)).collect();
    let alone = |path: &PathBuf| !shard_paths(path).is_some_and(|shards| shards[0].exists());
    let parts = parts.into_iter().filter(alone);
    let parts = parts.map(|path| (path, Unused::Part));
    let drafters = drafters.into_iter().map(|path| (path, Unused::Drafter));
    let encoders = encoders.into_iter().map(|path| (path, Unused::Encoder));
    let rest = parts.chain(drafters).chain(encoders);
    (discovered.unused).extend(rest.filter(|(path, _)| !used.contains(&real(path))));
    discovered.unused.sort_by(|(a, _), (b, _)| a.cmp(b));
    discovered.join(installed, catalogs)?;
    Ok(discovered)
}

/// The family of the model of `entry`: the one that `catalogs` have its file in, or else the one whose shape it has. It
/// is of none where a LoRA `installed` for that family does not fit it.
///
/// # Errors
///
/// [`InstalledError`] when what is installed cannot be read.
pub fn family_of(
    entry: &Entry,
    installed: &Installed,
    catalogs: &Catalogs,
) -> Result<Option<Family>, InstalledError> {
    let Ok(opened) = open(entry) else {
        return Ok(None);
    };
    let listed = catalogs.of(&entry.model).next();
    let listed = listed.map(|offer| &offer.family.name);
    let shown = || catalogs.family_of(opened.metadata(), &entry.model);
    let Some(family) = listed.or_else(shown) else {
        return Ok(None);
    };
    let family = installed.family(family)?.unwrap_or(family.clone());
    let loras = installed.lora_entries()?;
    let mut its = (loras.into_iter()).filter(|(_, lora)| lora.family == family);
    let fit = its.all(|(_, lora)| {
        let mut entry = entry.clone();
        entry.lora.push(lora::Source {
            path: lora.lora,
            scale: lora.scale,
        });
        open(&entry).is_ok()
    });
    Ok(fit.then_some(family))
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

/// The print of a file of a catalog.
fn print_of(file: &catalog::File) -> Option<Print> {
    let path = PathBuf::from(file.path.to_string());
    Some((path.file_name()?.to_owned(), file.bytes.0 as u64))
}

/// The first files of the drafters and image encoders that `catalogs` have.
fn known_beside(catalogs: &Catalogs) -> HashSet<Print> {
    let offers = catalogs.offers().into_iter().flat_map(|(_, offers)| offers);
    let its = offers.flat_map(|offer| {
        let drafters = offer.family.drafters.values();
        drafters.chain(offer.family.mmprojs.values())
    });
    let files = its.filter_map(|its| its.files.first());
    files.filter_map(print_of).collect()
}

/// The models that have a name.
struct Known {
    names: BTreeSet<ModelName>,
    paths: HashSet<PathBuf>,
    prints: HashMap<Print, ModelName>,
}

impl Known {
    /// The `installed` ones.
    fn of(installed: &[(ModelName, Entry)]) -> Self {
        let prints = (installed.iter())
            .filter_map(|(name, entry)| Some((print(&entry.model)?, name.clone())));
        Self {
            names: BTreeSet::new(),
            paths: (installed.iter())
                .map(|(_, entry)| real(&entry.model))
                .collect(),
            prints: prints.collect(),
        }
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
    encoders: &'f [PathBuf],
    /// The drafters and image encoders that a catalog has.
    known: HashSet<Print>,
    /// The names of the tensors that each file holds.
    names: LazyLock<Vec<Vec<String>>, N>,
}

/// The model of `entry`, opened with the files named there, all of which go together.
fn open(entry: &Entry) -> Result<Opened, LoadError> {
    let asked = Parts::from(entry.clone()).opening();
    let opened = silently(|| Opened::open(&entry.model, asked, &Arc::default()));
    opened.map(|(opened, _)| opened)
}

/// The files that the model of `entry` runs with beside its own.
fn beside(entry: &Entry) -> Vec<PathBuf> {
    let files = entry.drafter.iter().chain(&entry.tables);
    files.chain(&entry.mmproj).cloned().collect()
}

/// Whether the model of `entry` runs with the files named there.
fn runs(entry: &Entry) -> bool {
    open(entry).is_ok_and(|opened| opened.into_lack().is_none())
}

/// Whether the model of `entry` runs with drafts: those of the drafter there, or else of what drafts in its own file.
fn drafts(entry: &Entry) -> bool {
    open(entry).is_ok_and(|opened| opened.drafts().is_some() && opened.into_lack().is_none())
}

/// Whether the model of `entry` can be shown pictures: by the image encoder there, or else by that in its own file.
fn sees(entry: &Entry) -> bool {
    open(entry).is_ok_and(|opened| opened.sight().is_some())
}

/// `entry` with the image encoder at `path`.
fn with_encoder(entry: &Entry, path: &Path) -> Entry {
    Entry {
        mmproj: Some(path.to_owned()),
        ..entry.clone()
    }
}

/// `entry` with the drafter at `path`.
fn with_drafter(entry: &Entry, path: &Path) -> Entry {
    Entry {
        drafter: Some(path.to_owned()),
        ..entry.clone()
    }
}

impl<N: FnOnce() -> Vec<Vec<String>>> Around<'_, N> {
    /// The model at `path` as [`Around::entry`] gives it, with its image encoder, and whether it drafts with its own
    /// next-token layer.
    fn found(&self, path: &Path, offer: Option<&Offer>) -> Result<(Entry, bool), Unused> {
        let entry = self.shown(self.entry(path, offer)?, offer);
        let itself = entry.drafter.is_none() && drafts(&entry);
        Ok((entry, itself))
    }

    /// The model at `path`, which a catalog has as `offer`, with the tables and the drafter it runs with.
    fn entry(&self, path: &Path, offer: Option<&Offer>) -> Result<Entry, Unused> {
        let mut entry = Entry {
            model: path.to_owned(),
            ..Entry::default()
        };
        if let Some((offer, Item::Model(model))) = offer.map(|offer| (offer, offer.item)) {
            let tables = offer.family.tables(model).and_then(|its| self.all(its));
            entry.tables = tables.unwrap_or_default();
        }
        if let Some(whole) = self.as_offered(&entry, offer) {
            return Ok(whole);
        }
        match open(&entry)?.into_lack() {
            None => {}
            Some(Lack::Tables(names)) => {
                let tables = self.tables(&entry, &names);
                let lacks = || Unused::Lack(Lack::Tables(names.clone()).to_string());
                entry.tables = tables.ok_or_else(lacks)?;
            }
            Some(other) => return Err(Unused::Lack(other.to_string())),
        }
        Ok(self.drafted(entry, offer))
    }

    /// `entry`, installed for the model at `path`, with what it lacks and is here: an image encoder, and a drafter
    /// where it `may` have one and nothing drafts for the model.
    fn completed(
        &self,
        entry: &Entry,
        path: &Path,
        offer: Option<&Offer>,
        may: bool,
    ) -> Option<Entry> {
        let mut found = Entry {
            model: path.to_owned(),
            ..entry.clone()
        };
        if may && !drafts(&found) {
            found = self.drafted(found, offer);
        }
        let found = self.shown(found, offer);
        let gained = (&found.drafter, &found.mmproj) != (&entry.drafter, &entry.mmproj);
        gained.then(|| Entry {
            model: entry.model.clone(),
            ..found
        })
    }

    /// `entry` with the image encoder for its model, unless the model's own file holds one: that of its `offer`, the
    /// best around it, or one from elsewhere that a catalog has. Of several that are as good it gets none.
    fn shown(&self, entry: Entry, offer: Option<&Offer>) -> Entry {
        if entry.mmproj.is_some() || sees(&entry) {
            return entry;
        }
        let fits = |path: &Path| sees(&with_encoder(&entry, path));
        let offered = offer.and_then(|offer| match offer.item {
            Item::Model(model) => self.all(offer.family.mmproj(model)?)?.into_iter().next(),
            Item::Lora(_) => None,
        });
        if let Some(path) = offered.filter(|path| fits(path)) {
            return with_encoder(&entry, &path);
        }
        // A width alone tells whether an encoder fits, so one from elsewhere has to be known.
        let mut best = self.best(self.encoders, &entry, true, fits);
        if best.is_empty() {
            best = self.best(self.encoders, &entry, false, fits);
            best.retain(|path| self.knows(path));
        }
        match best[..] {
            [path] => with_encoder(&entry, path),
            _ => entry,
        }
    }

    /// Whether a catalog has the drafter or image encoder at `path`.
    fn knows(&self, path: &Path) -> bool {
        print(path).is_some_and(|print| self.known.contains(&print))
    }

    /// `entry` with what drafts for its model in `offer`, if that is here: the drafter there, or without one the model.
    fn as_offered(&self, entry: &Entry, offer: Option<&Offer>) -> Option<Entry> {
        let offer = offer?;
        let Item::Model(model) = offer.item else {
            return None;
        };
        let offered = match offer.family.drafter(model) {
            Some(files) => with_drafter(entry, self.all(files)?.first()?),
            None => entry.clone(),
        };
        Some(offered).filter(drafts)
    }

    /// Where all `files` of a catalog are, by their names and sizes.
    fn all(&self, files: &catalog::Files) -> Option<Vec<PathBuf>> {
        let at = |file: &catalog::File| {
            let asked = print_of(file)?;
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

    /// `entry` with what drafts best for its model: what its `offer` has, a drafter around it, its own next-token layer,
    /// or a drafter from elsewhere. Of several drafters that are as good it gets none.
    fn drafted(&self, entry: Entry, offer: Option<&Offer>) -> Entry {
        if let Some(offered) = self.as_offered(&entry, offer) {
            return offered;
        }
        let fits = |path: &Path| drafts(&with_drafter(&entry, path));
        let near = self.best(self.drafters, &entry, true, fits);
        if let [path] = near[..] {
            return with_drafter(&entry, path);
        }
        if drafts(&entry) {
            return entry;
        }
        if near.is_empty()
            && let [path] = self.best(self.drafters, &entry, false, fits)[..]
        {
            return with_drafter(&entry, path);
        }
        entry
    }

    /// The best `among` those that `fits` says fit the model of `entry`, those that a catalog has before others, then
    /// the closest: of those in its folder, one around it or one within it where `near`, else of the rest.
    fn best<'p>(
        &self,
        among: &'p [PathBuf],
        entry: &Entry,
        near: bool,
        fits: impl Fn(&Path) -> bool,
    ) -> Vec<&'p PathBuf> {
        let own = folder_of(&entry.model);
        let mut ranks = BTreeMap::<_, Vec<&PathBuf>>::new();
        for path in among {
            let folder = folder_of(path);
            if near == (folder.starts_with(own) || own.starts_with(folder)) {
                let rank = (!self.knows(path), apart(own, folder));
                ranks.entry(rank).or_default().push(path);
            }
        }
        let mut fitting = ranks.into_values().map(|mut paths| {
            paths.retain(|path| fits(path));
            paths
        });
        fitting.find(|paths| !paths.is_empty()).unwrap_or_default()
    }
}
