//! Downloads of what the catalog offers, as the clients of a server ask for them: one at a time, as one fills the
//! line, and the others in the order they were asked for.

#[cfg(test)]
mod tests;

use crate::catalog::{Catalog, NewestError, Offer, RepoPath, size, version};
use crate::download::{DownloadError, Hub};
use crate::gpu::Bytes;
use crate::installed::{Family, Installed, InstalledError, ModelName};
use crate::tokens::TokenCount;
use indicatif::DecimalBytes;
use semver::Version;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use std::{fmt, thread};

/// How far back the pace of a download is taken from.
const PACE: Duration = Duration::from_secs(10);
/// The least time between two looks at how far a download is, and to tell a pace from.
const LOOK: Duration = Duration::from_secs(1);

/// How old the catalog at hand may be, while a page shows it, before the newest is asked for.
const RENEW: Duration = Duration::from_mins(10);
/// The same where the newest could not be had.
const AGAIN: Duration = Duration::from_mins(1);

/// Why something is not to be downloaded.
#[derive(Debug, thiserror::Error)]
pub enum Unfit {
    #[error("the catalog has no {0}; `yas catalog` lists what it has")]
    NotInCatalog(ModelName),
    #[error("{name} needs yas {min}, and this is {}", version())]
    NeedsYas { name: ModelName, min: Version },
    #[error("{} are missing, and {} has room for {}", DecimalBytes(missing.0 as u64), cache.display(), DecimalBytes(room.0 as u64))]
    NoRoom {
        missing: Bytes,
        room: Bytes,
        cache: PathBuf,
    },
    #[error(transparent)]
    Installed(#[from] InstalledError),
    #[error(transparent)]
    Download(#[from] DownloadError),
}

impl Unfit {
    /// The reason in the few words that a row has room for.
    fn brief(&self) -> String {
        match self {
            Self::NeedsYas { min, .. } => format!("needs yas {min}"),
            Self::NoRoom { missing, .. } => format!("no room for {}", in_bytes(*missing)),
            Self::Installed(InstalledError::There(_)) => "installed".into(),
            Self::Installed(InstalledError::UnknownFamily(family)) => {
                format!("needs a {family} model")
            }
            other => other.to_string(),
        }
    }
}

/// What `catalog` offers as `name`.
///
/// # Errors
///
/// [`Unfit::NotInCatalog`] when that is nothing.
pub fn offer<'a>(catalog: &'a Catalog, name: &ModelName) -> Result<Offer<'a>, Unfit> {
    let offer = catalog.named(name);
    offer.ok_or_else(|| Unfit::NotInCatalog(name.clone()))
}

/// The bytes of `offer` that `hub` has not got yet.
#[must_use]
pub fn missing(offer: &Offer, hub: &Hub) -> Bytes {
    Bytes(offer.parts().map(|files| hub.missing(files).0).sum())
}

/// Checks that `offer` can be downloaded to `hub` and be `installed`.
///
/// # Errors
///
/// [`Unfit`] when it cannot.
pub fn check(offer: &Offer, installed: &Installed, hub: &Hub) -> Result<(), Unfit> {
    let name = &offer.name;
    installed.free(name)?;
    if let Some(min) = offer.min().filter(|min| **min > version()) {
        let (name, min) = (name.clone(), min.clone());
        return Err(Unfit::NeedsYas { name, min });
    }
    let family = &offer.family.name;
    if offer.is_lora() && installed.family(family)?.is_none() {
        return Err(InstalledError::UnknownFamily(family.clone()).into());
    }
    let (missing, room) = (missing(offer, hub), hub.room()?);
    if missing > room {
        let cache = hub.cache().to_owned();
        return Err(Unfit::NoRoom {
            missing,
            room,
            cache,
        });
    }
    Ok(())
}

/// How far a download is.
#[derive(Clone, Copy, Debug)]
pub struct Arrived<'a> {
    /// The file that is being read.
    pub path: &'a RepoPath,
    /// What is here of all files, as far as it is read.
    pub done: Bytes,
    pub total: Bytes,
    /// What is yet to arrive.
    pub missing: Bytes,
    /// Whether what is read was here before.
    pub checking: bool,
}

/// Has `hub` get all that `offer` runs with, and check what it has already; `told` how far it is, and says whether to
/// go on.
///
/// # Errors
///
/// [`DownloadError`] when a file cannot be had, or `told` ends it.
pub fn fetch(
    offer: &Offer,
    hub: &Hub,
    mut told: impl FnMut(Arrived) -> ControlFlow<()>,
) -> Result<(), DownloadError> {
    let total = size(offer.parts());
    let (mut before, mut after) = (0, missing(offer, hub).0);
    for files in offer.parts() {
        for file in &files.files {
            let missing = hub.missing_of(files, file).0;
            let had = file.bytes.0 - missing;
            after = after.saturating_sub(missing);
            hub.fetch(files, file, |here| {
                told(Arrived {
                    path: &file.path,
                    done: Bytes(before + here.0),
                    total,
                    missing: Bytes(after + missing.min(file.bytes.0 - here.0)),
                    checking: here.0 <= had,
                })
            })?;
            before += file.bytes.0;
        }
    }
    Ok(())
}

/// What a client can have done with a row of the catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Action {
    Download,
    /// Downloads the rest of what was stopped or broke off.
    Continue,
    /// Ends a download, whose files stay as far as they have arrived.
    Stop,
}

/// The catalog as a page draws it.
#[derive(Debug, Serialize)]
pub struct Shown {
    /// Why this is not the newest catalog, where it may not be.
    note: Option<String>,
    /// Where downloads go.
    folder: PathBuf,
    /// What is free there, in words; none where that is not told.
    free: Option<String>,
    families: Vec<ShownFamily>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
struct ShownFamily {
    family: Family,
    trained_by: String,
    license: String,
    context: TokenCount,
    /// Its models, the smallest first, then its LoRAs.
    offers: Vec<Row>,
}

/// Something that the catalog offers.
#[derive(Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
struct Row {
    id: ModelName,
    version: String,
    made_by: String,
    /// The size of all it runs with.
    bytes: Bytes,
    lora: bool,
    /// How it stands, in words.
    told: String,
    /// What can be done with it, if anything.
    action: Option<Action>,
    /// Why the last download of it failed.
    failure: Option<String>,
}

/// How a download, or something that may be one, stands: in words, and what can be done.
type Stand = (String, Option<Action>);

/// The download that runs.
struct Now {
    name: ModelName,
    done: Bytes,
    missing: Bytes,
    checking: bool,
    /// What was missing at some moments of the last while, the oldest first, once something arrives.
    seen: VecDeque<(Instant, Bytes)>,
    /// Whether it is to end.
    stopped: bool,
}

impl Now {
    fn new(name: ModelName) -> Self {
        Self {
            name,
            done: Bytes(0),
            missing: Bytes(0),
            checking: false,
            seen: VecDeque::new(),
            stopped: false,
        }
    }

    /// Notes what has `arrived` at `time`.
    fn see(&mut self, time: Instant, arrived: Arrived) {
        (self.done, self.missing) = (arrived.done, arrived.missing);
        self.checking = arrived.checking;
        if arrived.checking {
            // The pace is that of the line alone.
            self.seen.clear();
        }
        let last = self.seen.back();
        if last.is_none_or(|(last, _)| time.duration_since(*last) >= LOOK) {
            self.seen.push_back((time, arrived.missing));
        }
        // The one before the while begins stays, so that the pace is of all of it.
        while (self.seen.get(1)).is_some_and(|(second, _)| time.duration_since(*second) >= PACE) {
            self.seen.pop_front();
        }
    }

    /// How long the rest takes at the pace of the last while, once there is one at `time`.
    fn left(&self, time: Instant) -> Option<Duration> {
        let (first, before) = self.seen.front()?;
        let took = time.duration_since(*first);
        let arrived = before.0.checked_sub(self.missing.0)?;
        if took < LOOK || arrived == 0 {
            return None;
        }
        Some(took.mul_f64(ratio(self.missing.0, arrived)))
    }

    /// How it stands at `time`.
    fn told(&self, time: Instant) -> String {
        let done = in_bytes(self.done);
        match self.left(time) {
            _ if self.checking => format!("checking, {done}"),
            Some(left) => format!("{done}, {} left", in_words(left)),
            None => done,
        }
    }
}

/// How often `part` holds `whole`.
#[expect(
    clippy::cast_precision_loss,
    reason = "a share needs no more than f64's 53 bits"
)]
fn ratio(whole: usize, part: usize) -> f64 {
    whole as f64 / part as f64
}

/// `bytes` as a page tells sizes.
fn in_bytes(bytes: Bytes) -> String {
    match ratio(bytes.0, 1_000_000_000) {
        more if more >= 1000.0 => format!("{:.1} TB", more / 1000.0),
        few => format!("{few:.1} GB"),
    }
}

/// `time` in whole minutes, rounded up.
fn in_words(time: Duration) -> String {
    let minutes = time.as_secs().div_ceil(60).max(1);
    match (minutes / 60, minutes % 60) {
        (0, minutes) => format!("{minutes} min"),
        (hours, 0) => format!("{hours} h"),
        (hours, minutes) => format!("{hours} h {minutes} min"),
    }
}

#[derive(Default)]
struct State {
    now: Option<Now>,
    waiting: VecDeque<ModelName>,
    /// Why those that failed did, until they are asked for again.
    failed: BTreeMap<ModelName, String>,
}

impl State {
    /// The download that runs, unless it is to end.
    fn running(&self) -> Option<&Now> {
        self.now.as_ref().filter(|now| !now.stopped)
    }

    /// How `name` stands, if it is being downloaded or waits for that.
    fn stand(&self, name: &ModelName) -> Option<Stand> {
        let told = match self.running().filter(|now| now.name == *name) {
            Some(now) => now.told(Instant::now()),
            None if self.waiting.contains(name) => "waiting".into(),
            None => return None,
        };
        Some((told, Some(Action::Stop)))
    }
}

/// The catalog at hand.
struct Held {
    catalog: Arc<Catalog>,
    /// When the newest was last asked for.
    asked: Option<Instant>,
    /// Why it is not the newest, where that could not be had.
    failure: Option<NewestError>,
}

/// What the catalog offers, and the downloads of it.
pub struct Downloads {
    held: Mutex<Held>,
    /// Where the newest catalog is published, unless the one at hand is to stay.
    newest: Option<String>,
    installed: Installed,
    hub: Hub,
    state: Mutex<State>,
    /// Told when something waits.
    asked: Condvar,
}

impl Downloads {
    /// Downloads to `hub` of what `catalog` offers, to be `installed`; the catalog at `newest`, if that is given,
    /// takes its place once a page has asked.
    #[must_use]
    pub fn new(catalog: Catalog, newest: Option<String>, installed: Installed, hub: Hub) -> Self {
        let held = Held {
            catalog: Arc::new(catalog),
            asked: None,
            failure: None,
        };
        Self {
            held: Mutex::new(held),
            newest,
            installed,
            hub,
            state: Mutex::default(),
            asked: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The catalog at hand.
    fn catalog(&self) -> Arc<Catalog> {
        Arc::clone(&self.held().catalog)
    }

    /// Has the newest catalog fetched on a thread of its own, unless it was a moment ago.
    pub fn renew(self: &Arc<Self>) {
        if !self.due(Instant::now()) {
            return;
        }
        let downloads = Arc::clone(self);
        let fetch = thread::Builder::new().name("catalog".into());
        if let Err(err) = fetch.spawn(move || downloads.fetch_newest()) {
            tracing::warn!("cannot start a thread to fetch the newest catalog: {err}");
        }
    }

    /// Whether the newest catalog is to be asked for at `now`, which counts as done with that.
    fn due(&self, now: Instant) -> bool {
        let mut held = self.held();
        let pause = if held.failure.is_some() { AGAIN } else { RENEW };
        let asked = held.asked.map(|asked| now.duration_since(asked));
        let due = self.newest.is_some() && asked.is_none_or(|asked| asked >= pause);
        if due {
            held.asked = Some(now);
        }
        due
    }

    /// Puts the newest catalog in place of the one at hand, which stays where the newest cannot be had.
    fn fetch_newest(&self) {
        let Some(url) = &self.newest else {
            return;
        };
        let fetched = Catalog::fetch(url);
        let mut held = self.held();
        held.failure = match fetched {
            Ok(catalog) => {
                held.catalog = Arc::new(catalog);
                None
            }
            Err(err) => {
                tracing::warn!("{err}");
                Some(err)
            }
        };
    }

    /// Does `action` with what the catalog offers as `name`; a download that runs or waits already does so on.
    ///
    /// # Errors
    ///
    /// [`Unfit`] when it is not to be downloaded.
    pub fn order(&self, name: &ModelName, action: Action) -> Result<(), Unfit> {
        let catalog = self.catalog();
        let offer = offer(&catalog, name)?;
        if action == Action::Stop {
            let mut state = self.state();
            state.waiting.retain(|waiting| waiting != name);
            if let Some(now) = state.now.as_mut().filter(|now| now.name == *name) {
                now.stopped = true;
            }
            return Ok(());
        }
        if self.state().stand(name).is_some() {
            return Ok(());
        }
        check(&offer, &self.installed, &self.hub)?;
        let mut state = self.state();
        if state.stand(name).is_none() {
            state.failed.remove(name);
            state.waiting.push_back(name.clone());
            self.asked.notify_one();
        }
        Ok(())
    }

    /// Waits for the next download that is asked for and does it, after which `install` installs it.
    pub fn next<E: fmt::Display>(
        &self,
        install: impl FnOnce(&Catalog, &Offer, &Hub) -> Result<(), E>,
    ) {
        let state = (self.asked).wait_while(self.state(), |state| state.waiting.is_empty());
        let mut state = state.unwrap_or_else(PoisonError::into_inner);
        let Some(name) = state.waiting.pop_front() else {
            return;
        };
        state.now = Some(Now::new(name.clone()));
        drop(state);
        tracing::info!("downloading {name} to {}", self.hub.cache().display());
        let catalog = self.catalog();
        let failure = match self.fetch(&catalog, &name) {
            Ok(offer) => install(&catalog, &offer, &self.hub)
                .err()
                .map(|err| err.to_string()),
            Err(Unfit::Download(DownloadError::Stopped)) => {
                tracing::info!("stopped downloading {name}");
                self.state().now = None;
                return;
            }
            Err(unfit) => Some(unfit.to_string()),
        };
        if let Some(failure) = &failure {
            tracing::error!("cannot install {name}: {failure}");
        } else {
            tracing::info!("installed {name}");
        }
        let mut state = self.state();
        state.now = None;
        state.failed.extend(failure.map(|failure| (name, failure)));
    }

    /// Downloads what `catalog` offers as `name`.
    fn fetch<'a>(&self, catalog: &'a Catalog, name: &ModelName) -> Result<Offer<'a>, Unfit> {
        let offer = offer(catalog, name)?;
        check(&offer, &self.installed, &self.hub)?;
        fetch(&offer, &self.hub, |arrived| {
            let mut state = self.state();
            let Some(now) = state.now.as_mut().filter(|now| !now.stopped) else {
                return ControlFlow::Break(());
            };
            now.see(Instant::now(), arrived);
            ControlFlow::Continue(())
        })?;
        Ok(offer)
    }

    /// The catalog with how each of its offers stands.
    ///
    /// # Errors
    ///
    /// [`InstalledError`] when what is installed cannot be read.
    pub fn shown(&self) -> Result<Shown, InstalledError> {
        let catalog = self.catalog();
        // Before what is installed is read, so that a download that ends meanwhile is in one of them.
        let stands = catalog.offers().map(|(family, offers)| {
            let state = self.state();
            let of = |offer: &Offer| {
                (
                    state.stand(&offer.name),
                    state.failed.get(&offer.name).cloned(),
                )
            };
            let stands: Vec<_> = offers.iter().map(of).collect();
            (family, offers, stands)
        });
        let stands: Vec<_> = stands.collect();
        let entries = self.installed.entries()?;
        let models = entries.iter().map(|(_, entry)| &entry.model);
        let there = models.filter_map(|model| Some(catalog.find(model)?.name));
        let there: BTreeSet<_> = there.collect();
        let families = stands.into_iter().map(|(family, offers, stands)| {
            let rows = offers.iter().zip(stands).map(|(offer, (stand, failure))| {
                let own = offer.own();
                let (told, action) = stand.unwrap_or_else(|| self.stand(offer, &there));
                Row {
                    id: offer.name.clone(),
                    version: own.name.clone(),
                    made_by: own.made_by.clone(),
                    bytes: size(offer.parts()),
                    lora: offer.is_lora(),
                    told,
                    action,
                    failure,
                }
            });
            ShownFamily {
                family: family.name.clone(),
                trained_by: family.trained_by.clone(),
                license: family.license.clone(),
                context: family.context,
                offers: rows.collect(),
            }
        });
        let failure = &self.held().failure;
        let note = failure
            .as_ref()
            .map(|failure| format!("These may not be the latest models: {failure}."));
        Ok(Shown {
            note,
            folder: self.hub.cache().to_owned(),
            free: self.hub.room().ok().map(in_bytes),
            families: families.collect(),
        })
    }

    /// How `offer` stands, which nobody has asked for; `there` are those whose files are installed under any name.
    fn stand(&self, offer: &Offer, there: &BTreeSet<ModelName>) -> Stand {
        if there.contains(&offer.name) {
            return ("installed".into(), None);
        }
        if let Err(unfit) = check(offer, &self.installed, &self.hub) {
            return (unfit.brief(), None);
        }
        let own = offer.own();
        if self.hub.missing(own) == size([own]) {
            return (String::new(), Some(Action::Download));
        }
        let here = Bytes(size(offer.parts()).0 - missing(offer, &self.hub).0);
        let told = format!("{} downloaded", in_bytes(here));
        (told, Some(Action::Continue))
    }
}
