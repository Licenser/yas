//! A model's files: the settings they state, and their tensors mapped from disk.

mod aether;
mod bits;
#[cfg(test)]
pub(crate) mod fixture;
mod format;
mod gguf;
mod listing;
mod metadata;
mod names;
mod rounded;
#[cfg(feature = "share-weights")]
mod shared;
mod strata;
#[cfg(test)]
mod tests;

pub use aether::AetherProblem;
pub use bits::BitsPerWeight;
pub(crate) use format::scales_of;
pub use format::{Layout, NumberFormat, Order};
pub use gguf::GgufProblem;
use listing::{From as Origin, Placed, Recipe, RowScales, Span};
pub use listing::{Listing, MakeError, Source, TensorRef, Unmade};
pub use metadata::{Metadata, MetadataError, Value};
pub use names::NamesError;
pub use rounded::Saved;
pub use strata::StrataProblem;

use crate::gpu::Bytes;
use crate::progress::LoadProgress;
use crate::quant::Interleaved;
use crate::quant::basalt::Planes;
#[cfg(feature = "share-weights")]
use crate::shared::Share;
use memmap2::{Advice, Mmap};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read};
use std::iter;
use std::mem;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// The bytes read ahead at a time, between which other threads may change the process's maps.
const READ_AHEAD: usize = 4 << 20;

/// The pieces of [`READ_AHEAD`] each reader reads in a round, enough to tell its rate by.
const ROUND: usize = 16;

/// Bytes read in a round and the time they took.
#[derive(Clone, Copy, Debug)]
struct Rate {
    bytes: usize,
    took: Duration,
}

impl Rate {
    /// Whether it is at least a quarter faster than `other`.
    fn gains_on(self, other: Self) -> bool {
        let scaled = |rate: Self, to: Self| rate.bytes as u128 * to.took.as_nanos();
        4 * scaled(self, other) >= 5 * scaled(other, self)
    }
}

/// The threads that read a table ahead at once: twice as many after each round that read faster for
/// it, and measured anew where the rate changes, as where the part that memory held ends.
#[derive(Debug)]
struct Pace {
    readers: usize,
    /// The rate of the last round that gained.
    gained: Option<Rate>,
    settled: bool,
}

impl Pace {
    fn new() -> Self {
        Self {
            readers: 1,
            gained: None,
            settled: false,
        }
    }

    /// Takes in the rate of a round read with its readers.
    fn after(&mut self, rate: Rate) {
        if self.settled {
            let moved = |before: Rate| rate.gains_on(before) || before.gains_on(rate);
            if self.gained.is_some_and(moved) {
                *self = Self::new();
            }
            return;
        }
        if self.gained.is_none_or(|before| rate.gains_on(before)) {
            self.gained = Some(rate);
            self.readers *= 2;
        } else {
            self.readers /= 2;
            self.settled = true;
        }
    }
}

/// `bytes` in at most `most` shares that follow one another, each of whole pieces of [`READ_AHEAD`]
/// but the last.
fn shares(bytes: Range<usize>, most: usize) -> impl Iterator<Item = Range<usize>> {
    let pieces = bytes.len().div_ceil(READ_AHEAD);
    let each = pieces.div_ceil(most).max(1) * READ_AHEAD;
    let end = bytes.end;
    bytes.step_by(each).map(move |at| at..end.min(at + each))
}

/// Has the kernel read `share` of `map` from disk into memory, a piece at a time.
fn populate(map: &Mmap, share: Range<usize>) -> io::Result<()> {
    // SAFETY: setpriority only lowers the calling thread's own priority.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
    let end = share.end;
    let mut pieces = share.step_by(READ_AHEAD);
    pieces.try_for_each(|at| map.advise_range(Advice::PopulateRead, at, READ_AHEAD.min(end - at)))
}

/// Has `readers` threads read `round` of `map` into memory, a share each.
fn read_round(map: &Mmap, round: Range<usize>, readers: usize) -> io::Result<()> {
    thread::scope(|scope| {
        let readers: Vec<_> = shares(round, readers)
            .map(|share| scope.spawn(|| populate(map, share)))
            .collect();
        let lost = |_| {
            Err(io::Error::other(
                "a thread that read a table ahead panicked",
            ))
        };
        let results = readers
            .into_iter()
            .map(|reader| reader.join().unwrap_or_else(lost));
        results.collect()
    })
}

/// A model held in one or more files.
#[derive(Debug)]
pub struct ModelFiles {
    metadata: Metadata,
    tensors: Listing,
    /// Copies of some of its tensors, rounded to 8 bits, by their names.
    rounded: HashMap<String, Placed>,
    files: Vec<Mapped>,
    /// The image encoder that lies in its file as a file of its own.
    encoder: Option<Box<ModelFiles>>,
    /// The drafter that lies in its file as a file of its own.
    drafter: Option<Box<ModelFiles>>,
    /// The shards of its split that are not on disk, when any are.
    absent: Option<Absent>,
    /// The bytes of its tensors that loads copied elsewhere.
    copied: AtomicUsize,
    /// Where each read of its tensors tells how far it has come.
    progress: Arc<LoadProgress>,
    /// Whether its weights stay on disk, where plans give them their places alone.
    unread: bool,
    /// The shared memory its tensors lie in.
    #[cfg(feature = "share-weights")]
    share: Option<Share>,
}

#[derive(Debug)]
struct Mapped {
    path: PathBuf,
    map: Arc<Mmap>,
    /// Whether a tensor of it was looked up.
    looked_in: AtomicBool,
    /// A file of memory, kept open as readers open it by its descriptor.
    _memory: Option<File>,
    /// The file that the tensors in memory were rounded from.
    #[cfg(feature = "share-weights")]
    rounded_from: Option<PathBuf>,
}

/// Where bytes of a tensor lie: in which of the model's files, and from which byte of it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Location {
    pub file: usize,
    pub at: u64,
}

impl ModelFiles {
    /// Opens the model in `path`, and in the rest of its split when `path` is one shard of one, with
    /// its settings and tensors under the names yas reads.
    /// Shards after the first that are not on disk are left out and named by [`ModelFiles::absent`].
    ///
    /// # Errors
    ///
    /// [`FileError::Io`] when a file on disk or the split's first shard cannot be read,
    /// [`FileError::Invalid`] when one is malformed or its shards disagree.
    pub fn open(path: &Path) -> Result<Self, FileError> {
        let mut model = Self::stored(path)?;
        (model.translate()).map_err(|source| FileError::Names {
            path: path.to_owned(),
            source,
        })?;
        for (own, what) in [
            (&mut model.encoder, "image encoder"),
            (&mut model.drafter, "drafter"),
        ] {
            if let Some(files) = own
                && let Err(err) = files.translate()
            {
                tracing::warn!("cannot read the file's {what}: {err}");
                *own = None;
            }
        }
        Ok(model)
    }

    /// Gives its settings and tensors the names yas reads.
    fn translate(&mut self) -> Result<(), names::NamesError> {
        if let Some(translated) = names::translated(&self.metadata, &self.tensors)? {
            (self.metadata, self.tensors) = translated;
        }
        Ok(())
    }

    /// The model in `path` under the names that its files give.
    fn stored(path: &Path) -> Result<Self, FileError> {
        let first = Mapped::open(path)?;
        let header = first.parse()?;
        let Some(Part { of: count, .. }) = header.part.filter(|part| part.of > 1) else {
            let mut model = Self::empty(header.metadata);
            let files: Vec<_> = iter::once(first).chain(header.later).collect();
            let through = Through::new(0, &files);
            let copies = header.rounded.into_iter();
            model.rounded = copies.map(|tensor| tensor.placed(&through)).collect();
            let own = |header: Option<Box<Header>>| {
                let own = header.map(|header| {
                    let mut own = Self::empty(header.metadata);
                    own.place(files.iter().map(Mapped::again).collect(), header.tensors)?;
                    Ok::<_, FileError>(Box::new(own))
                });
                own.transpose()
            };
            model.encoder = own(header.encoder)?;
            model.drafter = own(header.drafter)?;
            model.place(files, header.tensors)?;
            return Ok(model);
        };
        let paths = shard_paths(path).filter(|paths| paths.len() as u64 == count);
        let paths = paths.ok_or_else(|| first.invalid(Problem::SplitName))?;
        let (head, header) = if paths[0] == first.path {
            (first, header)
        } else {
            let head = Mapped::open(&paths[0])?;
            let header = head.parse()?;
            (head, header)
        };
        head.expect(&header, 0, count)?;
        let total = header.part.and_then(|part| part.tensors);
        let mut found = header.tensors.len();
        let mut model = Self::empty(header.metadata);
        model.place(vec![head], header.tensors)?;
        let mut absent = Vec::new();
        for (no, shard_path) in (1..).zip(&paths[1..]) {
            // Absent when no entry has its name; a dangling link has one, and fails to open.
            let entry = fs::symlink_metadata(shard_path);
            if entry.is_err_and(|err| err.kind() == ErrorKind::NotFound) {
                absent.push(shard_path.clone());
                continue;
            }
            let shard = Mapped::open(shard_path)?;
            let header = shard.parse()?;
            shard.expect(&header, no, count)?;
            found += header.tensors.len();
            model.place(vec![shard], header.tensors)?;
        }
        let found = u64::try_from(found).unwrap_or(u64::MAX);
        // The shards on disk hold the split's total, or at most that when some are absent.
        match total {
            Some(total) if found > total || (found < total && absent.is_empty()) => {
                Err(FileError::Invalid {
                    path: paths[0].clone(),
                    problem: Problem::Split {
                        what: "tensors",
                        expected: total,
                        found,
                    },
                })
            }
            _ => {
                model.absent = (!absent.is_empty()).then_some(Absent {
                    paths: absent,
                    shards: count,
                    total,
                    present: found,
                });
                Ok(model)
            }
        }
    }

    /// The image encoder that the model's file holds beside the model, which leaves it there.
    pub fn take_encoder(&mut self) -> Option<Self> {
        self.encoder.take().map(|encoder| *encoder)
    }

    /// The drafter that the model's file holds beside the model, which leaves it there.
    pub fn take_drafter(&mut self) -> Option<Self> {
        self.drafter.take().map(|drafter| *drafter)
    }

    /// The files, whose reads tell `progress` how far they have come; the reads of several models'
    /// files add up in one.
    #[must_use]
    pub fn telling(self, progress: Arc<LoadProgress>) -> Self {
        Self { progress, ..self }
    }

    /// Where the reads of the files tell how far they have come.
    #[must_use]
    pub fn progress(&self) -> &LoadProgress {
        &self.progress
    }

    /// Leaves its weights on disk: plans give each its place and read none, for a model that is to run nothing.
    pub fn leave_unread(&mut self) {
        self.unread = true;
    }

    /// Whether plans give its weights their places alone.
    pub(crate) fn stays_unread(&self) -> bool {
        self.unread
    }

    /// Adds the tensors of the file at `path`, such as a lookup table shipped on its own.
    ///
    /// # Errors
    ///
    /// As [`ModelFiles::open`], and [`FileError::Duplicate`] when a tensor is already in the model.
    pub fn add(&mut self, path: &Path) -> Result<(), FileError> {
        let mapped = Mapped::open(path)?;
        let header = mapped.parse()?;
        let files = iter::once(mapped).chain(header.later).collect();
        self.place(files, header.tensors)
    }

    /// Takes every tensor whose name starts with `prefix` from the file at `path`, in place of the
    /// model's own.
    ///
    /// # Errors
    ///
    /// As [`ModelFiles::open`], and [`FileError::Invalid`] when the file has no such tensor.
    pub fn replace(&mut self, path: &Path, prefix: &str) -> Result<(), FileError> {
        let mut other = Self::open(path)?;
        other.tensors.0.retain(|name, _| name.starts_with(prefix));
        if other.tensors.0.is_empty() {
            return Err(FileError::Invalid {
                path: path.to_owned(),
                problem: Problem::Without(prefix.to_owned()),
            });
        }
        other.tensors.shift(self.files.len());
        self.tensors.0.retain(|name, _| !name.starts_with(prefix));
        self.tensors.0.extend(other.tensors.0);
        self.files.extend(other.files);
        Ok(())
    }

    /// Has threads read `part`, bytes of one of the model's tensors, from disk into memory, which the
    /// kernel takes back where it runs short; `None` where it lies outside the model's files.
    #[must_use]
    pub fn read_ahead(&self, part: &[u8]) -> Option<JoinHandle<io::Result<()>>> {
        let Location { file, at } = self.locate(part)?;
        let start = usize::try_from(at).ok()?;
        let (map, bytes) = (Arc::clone(&self.files[file].map), start..start + part.len());
        let progress = Arc::clone(&self.progress);
        progress.expect_table(Bytes(part.len()));
        let read = move || {
            let started = Instant::now();
            let (mut pace, mut left) = (Pace::new(), bytes.clone());
            let mut result = Ok(());
            while result.is_ok() && !left.is_empty() {
                let most = pace.readers * ROUND * READ_AHEAD;
                let round = left.start..left.end.min(left.start.saturating_add(most));
                left.start = round.end;
                let began = Instant::now();
                result = read_round(&map, round.clone(), pace.readers);
                if result.is_ok() {
                    progress.table_in_memory(Bytes(round.len()));
                }
                pace.after(Rate {
                    bytes: round.len(),
                    took: began.elapsed(),
                });
            }
            let readers = pace.readers;
            let (mib, seconds) = (bytes.len() >> 20, started.elapsed().as_secs_f64());
            match &result {
                Ok(()) => tracing::info!(
                    "read a table, {mib} MiB, into memory in {seconds:.1} s, at last with {readers} threads"
                ),
                Err(err) => tracing::warn!("cannot read a table into memory ahead: {err}"),
            }
            result
        };
        let thread = thread::Builder::new().name("read-ahead".into());
        thread.spawn(read).ok()
    }

    /// The size of the model's files.
    pub(crate) fn size(&self) -> Bytes {
        Bytes(self.files.iter().map(|file| file.map.len()).sum())
    }

    /// The model's metadata, from its first file.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The model's name: what its metadata tell, or else that of its file.
    #[must_use]
    pub fn name(&self) -> String {
        if let Ok(name) = self.metadata.str("general.name") {
            return name.to_owned();
        }
        let path = self.paths().next().unwrap_or(Path::new(""));
        let split = shard_name(path).map(|(split, _)| split.to_owned());
        split.unwrap_or_else(|| path.file_stem().unwrap_or_default().display().to_string())
    }

    /// The tensor called `name`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let placed = self.tensors.0.get(name)?;
        for span in placed.from.spans() {
            self.files[span.file]
                .looked_in
                .store(true, Ordering::Relaxed);
        }
        Some(self.view(placed))
    }

    /// Whether [`ModelFiles::tensor`] found a tensor in the file at `path`.
    #[must_use]
    pub fn looked_in(&self, path: &Path) -> bool {
        let mut files = self.files.iter().filter(|mapped| mapped.path == path);
        files.any(|mapped| mapped.looked_in.load(Ordering::Relaxed))
    }

    /// Where `part`, bytes of one of the model's tensors, lies in the model's files; none when it
    /// lies outside them.
    #[must_use]
    pub fn locate(&self, part: &[u8]) -> Option<Location> {
        let part = part.as_ptr_range();
        self.files.iter().enumerate().find_map(|(file, mapped)| {
            let map = mapped.map.as_ptr_range();
            let inside = map.start <= part.start && part.end <= map.end;
            let at = part.start.addr().wrapping_sub(map.start.addr()) as u64;
            inside.then_some(Location { file, at })
        })
    }

    /// Notes that a load copied `bytes` of its tensors elsewhere.
    pub(crate) fn copied(&self, bytes: Bytes) {
        self.copied.fetch_add(bytes.0, Ordering::Relaxed);
    }

    /// The bytes of its tensors that no load copied elsewhere: the model reads them in the files.
    #[must_use]
    pub fn read_in_place(&self) -> Bytes {
        let held = |placed: &Placed| match &placed.from {
            Origin::File(span) => span.bytes.len(),
            Origin::Ordered(order, span) if order.counts() => span.bytes.len(),
            Origin::Ordered(..) | Origin::Made(_) => 0,
        };
        let all: usize = self.tensors.0.values().map(held).sum();
        Bytes(all.saturating_sub(self.copied.load(Ordering::Relaxed)))
    }

    /// The paths of the model's files, in the order [`Location::file`] counts them.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.files.iter().map(|mapped| mapped.path.as_path())
    }

    /// The shards of the model's split that are not on disk; none when every one is.
    #[must_use]
    pub fn absent(&self) -> Option<&Absent> {
        self.absent.as_ref()
    }

    /// The length of the rows of tensor `name`, if there is one, which does not count as looking it up.
    pub(crate) fn row(&self, name: &str) -> Option<u64> {
        let placed = self.tensors.0.get(name)?;
        placed.shape.dims().first().copied()
    }

    /// Every tensor's name, in no particular order.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.names()
    }

    /// Whether some of the tensors are in STQ or EXL3.
    pub(crate) fn in_stq(&self) -> bool {
        let mut kinds = self.tensors.0.values().map(|placed| placed.kind);
        kinds.any(|kind| kind.code().is_some())
    }

    /// Every tensor, by name, in no particular order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, TensorRef<'_>)> {
        self.tensors
            .0
            .iter()
            .map(|(name, placed)| (name.as_str(), self.view(placed)))
    }

    /// Whether it holds copies of some of its tensors, rounded to 8 bits.
    #[must_use]
    pub fn holds_rounded(&self) -> bool {
        !self.rounded.is_empty()
    }

    /// Has the copies rounded to 8 bits stand for their tensors, and gives how many do.
    pub fn take_rounded(&mut self) -> usize {
        let mut taken = 0;
        for (name, copy) in mem::take(&mut self.rounded) {
            let its = self.tensors.0.get_mut(&name);
            if let Some(tensor) = its.filter(|its| its.shape.dims() == copy.shape.dims()) {
                *tensor = copy;
                taken += 1;
            }
        }
        taken
    }

    fn empty(metadata: Metadata) -> Self {
        Self {
            metadata,
            tensors: Listing::default(),
            rounded: HashMap::new(),
            files: Vec::new(),
            encoder: None,
            drafter: None,
            absent: None,
            copied: AtomicUsize::new(0),
            progress: Arc::default(),
            unread: false,
            #[cfg(feature = "share-weights")]
            share: None,
        }
    }

    fn view<'a>(&'a self, placed: &'a Placed) -> TensorRef<'a> {
        TensorRef {
            kind: placed.kind,
            shape: &placed.shape,
            source: match &placed.from {
                Origin::File(span) => {
                    Source::Mapped(&self.files[span.file].map[span.bytes.clone()])
                }
                Origin::Ordered(order, span) => {
                    Source::Ordered(*order, &self.files[span.file].map[span.bytes.clone()])
                }
                Origin::Made(recipe) => Source::Made(Unmade {
                    recipe,
                    files: &self.files,
                }),
            },
        }
    }

    /// Adds `files` and the `tensors` that lie in them, whose bytes are counted through them.
    fn place(&mut self, files: Vec<Mapped>, tensors: Vec<Parsed>) -> Result<(), FileError> {
        let through = Through::new(self.files.len(), &files);
        self.files.extend(files);
        for tensor in tensors {
            let (name, placed) = tensor.placed(&through);
            let path = |placed: &Placed| self.files[placed.from.spans()[0].file].path.clone();
            match self.tensors.0.entry(name) {
                Entry::Occupied(taken) => {
                    return Err(FileError::Duplicate {
                        name: taken.key().clone(),
                        first: path(taken.get()),
                        second: path(&placed),
                    });
                }
                Entry::Vacant(slot) => {
                    slot.insert(placed);
                }
            }
        }
        Ok(())
    }
}

impl Mapped {
    fn open(path: &Path) -> Result<Self, FileError> {
        let io = |source| FileError::Io {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        // SAFETY: model files are read-only while served; a writer changing one is outside our contract.
        let map = unsafe { Mmap::map(&file) }.map_err(io)?;
        Ok(Self {
            path: path.to_owned(),
            map: Arc::new(map),
            looked_in: AtomicBool::new(false),
            _memory: None,
            #[cfg(feature = "share-weights")]
            rounded_from: None,
        })
    }

    /// The same file for other tensors that lie in it.
    fn again(&self) -> Self {
        Self {
            path: self.path.clone(),
            map: Arc::clone(&self.map),
            looked_in: AtomicBool::new(false),
            _memory: None,
            #[cfg(feature = "share-weights")]
            rounded_from: None,
        }
    }

    fn parse(&self) -> Result<Header, FileError> {
        let container = CONTAINERS
            .iter()
            .find(|container| self.map.starts_with(container.magic))
            .ok_or_else(|| self.invalid(Problem::Container))?;
        (container.read)(&self.path, &self.map).map_err(|problem| self.invalid(problem))
    }

    fn invalid(&self, problem: Problem) -> FileError {
        FileError::Invalid {
            path: self.path.clone(),
            problem,
        }
    }

    /// Checks that `header`, its own, is of shard `no` of a split into `of`.
    fn expect(&self, header: &Header, no: u64, of: u64) -> Result<(), FileError> {
        let part = header.part.unwrap_or_default();
        for (what, expected, found) in [("shards", of, part.of), ("shard number", no, part.no)] {
            if found != expected {
                return Err(self.invalid(Problem::Split {
                    what,
                    expected,
                    found,
                }));
            }
        }
        Ok(())
    }
}

/// The paths of all shards of the split that the one at `path` is of by its name.
#[must_use]
pub fn shard_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let extension = path.extension()?.to_str()?;
    let (prefix, [_, count]) = shard_name(path)?;
    let shard = |no| path.with_file_name(format!("{prefix}-{no:05}-of-{count:05}.{extension}"));
    Some((1..=count).map(shard).collect())
}

/// What the name of a shard at `path` tells: the name of its split, its number from 1 on, and how many there are.
#[must_use]
pub fn shard_name(path: &Path) -> Option<(&str, [u64; 2])> {
    let (rest, of) = path.file_stem()?.to_str()?.rsplit_once("-of-")?;
    let (prefix, no) = rest.rsplit_once('-')?;
    let number = |text: &str| text.parse().ok().filter(|no| text.len() == 5 && *no > 0);
    Some((prefix, [number(no)?, number(of)?]))
}

/// The first file of the model that the one at `path` is a later file of, by their names and what it starts with;
/// `None` where it is no later one.
#[must_use]
pub fn first_of(path: &Path) -> Option<PathBuf> {
    if let Some((_, [no, _])) = shard_name(path) {
        return shard_paths(path)?.into_iter().next().filter(|_| no > 1);
    }
    let first = aether::part_path(path, 1)?;
    let mut start = Vec::new();
    let read = File::open(path).ok()?.take(64).read_to_end(&mut start);
    (read.is_ok() && aether::is_later(&start)).then_some(first)
}

/// Whether the file at `path` starts as one of a container that yas reads, whatever it is called.
///
/// # Errors
///
/// When it cannot be read.
pub fn in_container(path: &Path) -> io::Result<bool> {
    let mut start = Vec::new();
    File::open(path)?.take(16).read_to_end(&mut start)?;
    let mut containers = CONTAINERS.iter();
    Ok(containers.any(|container| start.starts_with(container.magic)))
}

/// The names of the tensors that the file at `path` holds itself, whatever split it is of.
///
/// # Errors
///
/// As [`ModelFiles::open`].
pub fn names_in(path: &Path) -> Result<Vec<String>, FileError> {
    let tensors = Mapped::open(path)?.parse()?.tensors;
    Ok(tensors.into_iter().map(|tensor| tensor.name).collect())
}

/// The shards of a split that are not on disk, and how many tensors they hold.
#[derive(Clone, Debug)]
pub struct Absent {
    /// Their paths, in the split's order.
    paths: Vec<PathBuf>,
    /// How many shards the split has.
    shards: u64,
    /// How many tensors the split holds, when its first shard says.
    total: Option<u64>,
    /// How many tensors the shards on disk hold, at most `total`.
    present: u64,
}

impl Absent {
    /// How many tensors they hold, when the split says.
    #[must_use]
    pub fn tensors(&self) -> Option<u64> {
        self.total.map(|total| total - self.present)
    }
}

impl fmt::Display for Absent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.paths.len();
        let verb = if count == 1 { "is" } else { "are" };
        write!(f, "{count} of {} shards {verb} not on disk", self.shards)?;
        if let Some((total, held)) = self.total.zip(self.tensors()) {
            write!(f, ", with {held} of the model's {total} tensors")?;
        }
        for (at, path) in self.paths.iter().enumerate() {
            let name = path.file_name().map_or(path.as_path(), Path::new);
            let before = if at == 0 { ": " } else { ", " };
            write!(f, "{before}{}", name.display())?;
        }
        Ok(())
    }
}

/// Why a model could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum FileError {
    #[error("cannot read {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{}: {problem}", path.display())]
    Invalid { path: PathBuf, problem: Problem },
    #[error("{}: {source}", path.display())]
    Names { path: PathBuf, source: NamesError },
    #[error("tensor `{name}` is in both {} and {}", first.display(), second.display())]
    Duplicate {
        name: String,
        first: PathBuf,
        second: PathBuf,
    },
}

/// What is wrong with a file.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Problem {
    #[error("not in a container yas reads: {}", CONTAINERS.map(|container| container.name).join(", "))]
    Container,
    #[error(transparent)]
    Gguf(#[from] GgufProblem),
    #[error(transparent)]
    Strata(#[from] StrataProblem),
    #[error(transparent)]
    Aether(#[from] AetherProblem),
    #[error("no tensor's name starts with `{0}`")]
    Without(String),
    #[error("the file name does not end in `-NNNNN-of-MMMMM` before its extension, as for a split")]
    SplitName,
    #[error("the split's {what}: {found}, expected {expected}")]
    Split {
        what: &'static str,
        expected: u64,
        found: u64,
    },
}

/// A container that files hold models in.
struct Container {
    name: &'static str,
    /// The bytes a file of it starts with.
    magic: &'static [u8],
    /// Reads the header of the file at a path out of its bytes.
    read: fn(&Path, &[u8]) -> Result<Header, Problem>,
}

/// The containers yas reads.
const CONTAINERS: [Container; 4] = [
    Container {
        name: "GGUF",
        magic: b"GGUF",
        read: |_, file| Ok(gguf::parse(file)?),
    },
    Container {
        name: "Strata",
        magic: b"STRATA\0\x01",
        read: |path, file| Ok(strata::parse(path, file)?),
    },
    Container {
        name: "Aether",
        magic: aether::MAGIC,
        read: aether::open,
    },
    Container {
        name: "Basalt",
        magic: aether::BASALT,
        read: aether::open,
    },
];

/// A tensor's dimensions, innermost first as ggml orders them, up to the last that is not one: to ggml
/// every tensor has four, those a file leaves out being one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(Vec<u64>);

impl Shape {
    /// The dimensions, innermost first.
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.0
    }

    /// The number of elements.
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.0.iter().product()
    }
}

impl From<Vec<u64>> for Shape {
    fn from(mut dims: Vec<u64>) -> Self {
        let last = dims.iter().rposition(|dim| *dim != 1).unwrap_or(0);
        dims.truncate(last + 1);
        Self(dims)
    }
}

/// What a file's header says.
#[derive(Default)]
struct Header {
    metadata: Metadata,
    tensors: Vec<Parsed>,
    /// Copies of some of the tensors, rounded to 8 bits.
    rounded: Vec<Parsed>,
    /// The header of an image encoder that lies in the file as a file of its own.
    encoder: Option<Box<Header>>,
    /// That of a drafter.
    drafter: Option<Box<Header>>,
    /// The files after its own that hold tensors of its list, whose bytes count on from those of the ones before.
    later: Vec<Mapped>,
    /// Which shard of a split it is, where it is one.
    part: Option<Part>,
}

/// A shard's place in its split.
#[derive(Clone, Copy, Debug, Default)]
struct Part {
    /// Its number, from 0 on.
    no: u64,
    /// How many shards there are.
    of: u64,
    /// How many tensors the whole split holds, where the shard says.
    tensors: Option<u64>,
}

/// Where the bytes of files lie that are counted through them, one file after another.
struct Through {
    /// The number of the first among the model's files.
    first: usize,
    /// The count at the end of each.
    ends: Vec<usize>,
}

impl Through {
    /// Of `files`, which come after `first` others of the model.
    fn new(first: usize, files: &[Mapped]) -> Self {
        let ends = files.iter().scan(0, |end, file| {
            *end += file.map.len();
            Some(*end)
        });
        let ends = ends.collect();
        Self { first, ends }
    }

    /// Where `bytes`, which lie in one of the files, are.
    fn span(&self, bytes: Range<usize>) -> Span {
        let file = self.ends.partition_point(|end| *end <= bytes.start);
        let before = file.checked_sub(1).map_or(0, |last| self.ends[last]);
        Span {
            file: self.first + file,
            bytes: bytes.start - before..bytes.end - before,
        }
    }
}

/// A tensor that a header lists.
struct Parsed {
    name: String,
    kind: NumberFormat,
    shape: Shape,
    bytes: Range<usize>,
    held: Held,
}

/// What the bytes of a listed tensor hold.
enum Held {
    /// Its blocks.
    Blocks(Order),
    /// The 8-bit levels of its rows alone, of which each of `scales` counts for as many in turn.
    Levels {
        scales: Range<usize>,
        row: RowScales,
    },
    /// The FP8 codes of its rows, which are read in BF16, each row under one of `scales`.
    Fp8 { scales: Range<usize> },
    /// The codes of all its weights and then their scales.
    Planes(Planes),
    /// The words of its blocks, those of many rows in turn.
    Interleaved(Interleaved),
    /// The first part of each of its rows, whose other parts are in `others`, one after another.
    Beside { others: Vec<Range<usize>> },
}

impl Parsed {
    /// Its name, and where its bytes come from, which are counted `through` files.
    fn placed(self, through: &Through) -> (String, Placed) {
        let (kind, shape) = (self.kind, self.shape);
        let span = |bytes| through.span(bytes);
        let bytes = span(self.bytes);
        let from = match self.held {
            Held::Blocks(order) => Origin::file(bytes, order),
            Held::Levels { scales, row } => Origin::Made(Recipe::Scaled {
                kind,
                levels: bytes,
                scales: span(scales),
                row,
            }),
            Held::Fp8 { scales } => Origin::Made(Recipe::Fp8 {
                codes: bytes,
                scales: span(scales),
            }),
            Held::Planes(of) => Origin::Made(Recipe::Planes { of, held: bytes }),
            Held::Interleaved(of) => Origin::Made(Recipe::Interleaved {
                rows: iter::once(0..of.shape()[0]).collect(),
                of: Arc::new(of),
                held: bytes,
            }),
            Held::Beside { others } => Origin::Made(Recipe::Beside {
                rows: shape.dims()[1..].iter().product::<u64>(),
                of: iter::once(bytes)
                    .chain(others.into_iter().map(span))
                    .collect(),
            }),
        };
        (self.name, Placed { kind, shape, from })
    }
}
