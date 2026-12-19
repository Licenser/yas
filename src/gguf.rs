//! Reads GGUF model files: their metadata, and their tensors mapped from disk.

use crate::gpu::Bytes;
use crate::progress::LoadProgress;
#[cfg(feature = "share-weights")]
use crate::shared::Share;
use memmap2::{Advice, Mmap};
pub use rounded::Saved;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// The bytes read ahead at a time, between which other threads may change the process's maps.
const READ_AHEAD: usize = 4 << 20;

/// A model held in one or more GGUF files.
#[derive(Debug)]
pub struct Gguf {
    metadata: Metadata,
    tensors: HashMap<String, Placed>,
    files: Vec<Mapped>,
    /// The shards of its split that are not on disk, when any are.
    absent: Option<Absent>,
    /// The bytes of its tensors that loads copied elsewhere.
    copied: AtomicUsize,
    /// Where each read of its tensors tells how far it has come.
    progress: Arc<LoadProgress>,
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

/// Where a tensor's bytes are.
#[derive(Debug)]
struct Placed {
    kind: GgmlType,
    shape: Shape,
    file: usize,
    bytes: Range<usize>,
}

/// A tensor's type, dimensions and bytes.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef<'a> {
    pub kind: GgmlType,
    pub shape: &'a Shape,
    pub bytes: &'a [u8],
}

impl Gguf {
    /// Opens the model in `path`, and in the rest of its split when `path` is one shard of one.
    /// Shards after the first that are not on disk are left out and named by [`Gguf::absent`].
    ///
    /// # Errors
    ///
    /// [`GgufError::Io`] when a file on disk or the split's first shard cannot be read,
    /// [`GgufError::Invalid`] when one is malformed or its shards disagree.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let first = Mapped::open(path)?;
        let header = first.parse()?;
        let count = header.metadata.split_value("split.count").unwrap_or(1);
        if count <= 1 {
            let mut model = Self::empty(header.metadata);
            model.place(first, header.tensors)?;
            return Ok(model);
        }
        let paths = shard_paths(path, count).ok_or_else(|| first.invalid(Problem::SplitName))?;
        let (head, header) = if paths[0] == first.path {
            (first, header)
        } else {
            let head = Mapped::open(&paths[0])?;
            let header = head.parse()?;
            (head, header)
        };
        head.expect(&header.metadata, "split.count", count)?;
        head.expect(&header.metadata, "split.no", 0)?;
        let total = header.metadata.split_value("split.tensors.count");
        let mut found = header.tensors.len();
        let mut model = Self::empty(header.metadata);
        model.place(head, header.tensors)?;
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
            shard.expect(&header.metadata, "split.count", count)?;
            shard.expect(&header.metadata, "split.no", no)?;
            found += header.tensors.len();
            model.place(shard, header.tensors)?;
        }
        let found = u64::try_from(found).unwrap_or(u64::MAX);
        // The shards on disk hold the split's total, or at most that when some are absent.
        match total {
            Some(total) if found > total || (found < total && absent.is_empty()) => {
                Err(GgufError::Invalid {
                    path: paths[0].clone(),
                    problem: Problem::Split {
                        key: "split.tensors.count",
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

    /// Adds the tensors of the file at `path`, such as a lookup table shipped on its own.
    ///
    /// # Errors
    ///
    /// As [`Gguf::open`], and [`GgufError::Duplicate`] when a tensor is already in the model.
    pub fn add(&mut self, path: &Path) -> Result<(), GgufError> {
        let mapped = Mapped::open(path)?;
        let header = mapped.parse()?;
        self.place(mapped, header.tensors)
    }

    /// Takes every tensor whose name starts with `prefix` from the file at `path`, in place of the
    /// model's own.
    ///
    /// # Errors
    ///
    /// As [`Gguf::open`], and [`GgufError::Invalid`] when the file has no such tensor.
    pub fn replace(&mut self, path: &Path, prefix: &str) -> Result<(), GgufError> {
        let mapped = Mapped::open(path)?;
        let mut tensors = mapped.parse()?.tensors;
        tensors.retain(|tensor| tensor.name.starts_with(prefix));
        if tensors.is_empty() {
            return Err(mapped.invalid(Problem::Without(prefix.to_owned())));
        }
        self.tensors.retain(|name, _| !name.starts_with(prefix));
        self.place(mapped, tensors)
    }

    /// Has a thread read the bytes of tensor `name` from disk into memory, which the kernel takes
    /// back where it runs short; `None` without such a tensor, or where it takes more than half of
    /// the memory `available`.
    #[must_use]
    pub fn read_ahead(&self, name: &str, available: Bytes) -> Option<JoinHandle<io::Result<()>>> {
        let Placed { file, bytes, .. } = self.tensors.get(name)?;
        if bytes.len() > available.0 / 2 {
            return None;
        }
        let (map, bytes, name) = (
            Arc::clone(&self.files[*file].map),
            bytes.clone(),
            name.to_owned(),
        );
        let read = move || {
            // SAFETY: setpriority only lowers the calling thread's own priority.
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
            let started = Instant::now();
            let mut pieces = bytes.clone().step_by(READ_AHEAD);
            let result = pieces.try_for_each(|at| {
                map.advise_range(Advice::PopulateRead, at, READ_AHEAD.min(bytes.end - at))
            });
            let (mib, seconds) = (bytes.len() >> 20, started.elapsed().as_secs_f64());
            match &result {
                Ok(()) => tracing::info!("read {name}, {mib} MiB, into memory in {seconds:.1} s"),
                Err(err) => tracing::warn!("cannot read {name} into memory ahead: {err}"),
            }
            result
        };
        let thread = thread::Builder::new().name("read-ahead".into());
        thread.spawn(read).ok()
    }

    /// The model's metadata, from its first file.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The tensor called `name`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let placed = self.tensors.get(name)?;
        self.files[placed.file]
            .looked_in
            .store(true, Ordering::Relaxed);
        Some(self.view(placed))
    }

    /// Whether [`Gguf::tensor`] found a tensor in the file at `path`.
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
        let all: usize = self.tensors.values().map(|placed| placed.bytes.len()).sum();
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

    /// Every tensor, by name, in no particular order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, TensorRef<'_>)> {
        self.tensors
            .iter()
            .map(|(name, placed)| (name.as_str(), self.view(placed)))
    }

    fn empty(metadata: Metadata) -> Self {
        Self {
            metadata,
            tensors: HashMap::new(),
            files: Vec::new(),
            absent: None,
            copied: AtomicUsize::new(0),
            progress: Arc::default(),
            #[cfg(feature = "share-weights")]
            share: None,
        }
    }

    fn view<'a>(&'a self, placed: &'a Placed) -> TensorRef<'a> {
        TensorRef {
            kind: placed.kind,
            shape: &placed.shape,
            bytes: &self.files[placed.file].map[placed.bytes.clone()],
        }
    }

    fn place(&mut self, mapped: Mapped, tensors: Vec<Parsed>) -> Result<(), GgufError> {
        let file = self.files.len();
        for tensor in tensors {
            match self.tensors.entry(tensor.name) {
                Entry::Occupied(taken) => {
                    return Err(GgufError::Duplicate {
                        name: taken.key().clone(),
                        first: self.files[taken.get().file].path.clone(),
                        second: mapped.path,
                    });
                }
                Entry::Vacant(slot) => {
                    slot.insert(Placed {
                        kind: tensor.kind,
                        shape: tensor.shape,
                        file,
                        bytes: tensor.bytes,
                    });
                }
            }
        }
        self.files.push(mapped);
        Ok(())
    }
}

impl Mapped {
    fn open(path: &Path) -> Result<Self, GgufError> {
        let io = |source| GgufError::Io {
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

    fn parse(&self) -> Result<Header, GgufError> {
        parse(&self.map).map_err(|problem| self.invalid(problem))
    }

    fn invalid(&self, problem: Problem) -> GgufError {
        GgufError::Invalid {
            path: self.path.clone(),
            problem,
        }
    }

    fn expect(
        &self,
        metadata: &Metadata,
        key: &'static str,
        expected: u64,
    ) -> Result<(), GgufError> {
        match metadata.split_value(key) {
            Some(found) if found == expected => Ok(()),
            found => Err(self.invalid(Problem::Split {
                key,
                expected,
                found: found.unwrap_or(0),
            })),
        }
    }
}

/// The paths of all `count` shards of the split `path` belongs to, named `<stem>-NNNNN-of-MMMMM.gguf`.
fn shard_paths(path: &Path, count: u64) -> Option<Vec<PathBuf>> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (rest, of) = stem.rsplit_once("-of-")?;
    let (prefix, no) = rest.rsplit_once('-')?;
    if of.parse::<u64>().ok()? != count || no.parse::<u64>().ok()? == 0 {
        return None;
    }
    Some(
        (1..=count)
            .map(|no| path.with_file_name(format!("{prefix}-{no:05}-of-{count:05}.gguf")))
            .collect(),
    )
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

impl fmt::Display for Absent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.paths.len();
        let verb = if count == 1 { "is" } else { "are" };
        write!(f, "{count} of {} shards {verb} not on disk", self.shards)?;
        if let Some(total) = self.total {
            let held = total - self.present;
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
pub enum GgufError {
    #[error("cannot read {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{}: {problem}", path.display())]
    Invalid { path: PathBuf, problem: Problem },
    #[error("tensor `{name}` is in both {} and {}", first.display(), second.display())]
    Duplicate {
        name: String,
        first: PathBuf,
        second: PathBuf,
    },
}

/// What is wrong with a GGUF file.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Problem {
    #[error("not a GGUF file")]
    Magic,
    #[error("GGUF version {0} is unsupported")]
    Version(u32),
    #[error("the file ends inside its header")]
    Truncated,
    #[error("metadata value type {0} is unknown")]
    ValueType(u32),
    #[error("a string is not UTF-8")]
    Utf8,
    #[error("metadata arrays nest too deep")]
    Nesting,
    #[error("`general.alignment` must be a power of two, got {0}")]
    Alignment(u64),
    #[error("tensor `{tensor}` has {count} dimensions, at most 4 are allowed")]
    Dims { tensor: String, count: u32 },
    #[error("tensor `{tensor}` has type id {}, whose layout is unknown", kind.0)]
    UnknownType { tensor: String, kind: GgmlType },
    #[error("tensor `{tensor}` does not divide into whole blocks of its type")]
    Shape { tensor: String },
    #[error("tensor `{tensor}` starts off the file's alignment")]
    Misaligned { tensor: String },
    #[error("tensor `{tensor}` reaches past the end of the file")]
    Bounds { tensor: String },
    #[error("tensor `{tensor}` appears twice")]
    Repeated { tensor: String },
    #[error("no tensor's name starts with `{0}`")]
    Without(String),
    #[error("the file name does not follow `<name>-NNNNN-of-MMMMM.gguf` for a split")]
    SplitName,
    #[error("`{key}` is {found}, expected {expected}")]
    Split {
        key: &'static str,
        expected: u64,
        found: u64,
    },
}

/// A ggml tensor type id, as stored in GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GgmlType(pub u32);

/// How a tensor type packs its elements: `block` elements in `bytes` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub block: usize,
    pub bytes: usize,
}

/// Name, elements per block and bytes per block of the types this reader knows.
const LAYOUTS: [(GgmlType, &str, usize, usize); 32] = [
    (GgmlType::F32, "F32", 1, 4),
    (GgmlType::F16, "F16", 1, 2),
    (GgmlType::Q4_0, "Q4_0", 32, 18),
    (GgmlType::Q4_1, "Q4_1", 32, 20),
    (GgmlType::Q5_0, "Q5_0", 32, 22),
    (GgmlType::Q5_1, "Q5_1", 32, 24),
    (GgmlType::Q8_0, "Q8_0", 32, 34),
    (GgmlType::Q8_1, "Q8_1", 32, 36),
    (GgmlType::Q2_K, "Q2_K", 256, 84),
    (GgmlType::Q3_K, "Q3_K", 256, 110),
    (GgmlType::Q4_K, "Q4_K", 256, 144),
    (GgmlType::Q5_K, "Q5_K", 256, 176),
    (GgmlType::Q6_K, "Q6_K", 256, 210),
    (GgmlType::Q8_K, "Q8_K", 256, 292),
    (GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66),
    (GgmlType::IQ2_XS, "IQ2_XS", 256, 74),
    (GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98),
    (GgmlType::IQ1_S, "IQ1_S", 256, 50),
    (GgmlType::IQ4_NL, "IQ4_NL", 32, 18),
    (GgmlType::IQ3_S, "IQ3_S", 256, 110),
    (GgmlType::IQ2_S, "IQ2_S", 256, 82),
    (GgmlType::IQ4_XS, "IQ4_XS", 256, 136),
    (GgmlType::I8, "I8", 1, 1),
    (GgmlType::I16, "I16", 1, 2),
    (GgmlType::I32, "I32", 1, 4),
    (GgmlType::I64, "I64", 1, 8),
    (GgmlType::F64, "F64", 1, 8),
    (GgmlType::IQ1_M, "IQ1_M", 256, 56),
    (GgmlType::BF16, "BF16", 1, 2),
    (GgmlType::MXFP4, "MXFP4", 32, 17),
    (GgmlType::Q2_0, "Q2_0", 64, 18),
    (GgmlType::F8_E4M3, "F8_E4M3", 1, 1),
];

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q4_1: Self = Self(3);
    pub const Q5_0: Self = Self(6);
    pub const Q5_1: Self = Self(7);
    pub const Q8_0: Self = Self(8);
    pub const Q8_1: Self = Self(9);
    pub const Q2_K: Self = Self(10);
    pub const Q3_K: Self = Self(11);
    pub const Q4_K: Self = Self(12);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const Q8_K: Self = Self(15);
    pub const IQ2_XXS: Self = Self(16);
    pub const IQ2_XS: Self = Self(17);
    pub const IQ3_XXS: Self = Self(18);
    pub const IQ1_S: Self = Self(19);
    pub const IQ4_NL: Self = Self(20);
    pub const IQ3_S: Self = Self(21);
    pub const IQ2_S: Self = Self(22);
    pub const IQ4_XS: Self = Self(23);
    pub const I8: Self = Self(24);
    pub const I16: Self = Self(25);
    pub const I32: Self = Self(26);
    pub const I64: Self = Self(27);
    pub const F64: Self = Self(28);
    pub const IQ1_M: Self = Self(29);
    pub const BF16: Self = Self(30);
    pub const MXFP4: Self = Self(39);
    pub const Q2_0: Self = Self(42);
    pub const F8_E4M3: Self = Self(43);

    /// The block layout, for types this reader knows.
    #[must_use]
    pub fn layout(self) -> Option<Layout> {
        LAYOUTS
            .iter()
            .find(|(kind, ..)| *kind == self)
            .map(|&(_, _, block, bytes)| Layout { block, bytes })
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match LAYOUTS.iter().find(|(kind, ..)| kind == self) {
            Some((_, name, ..)) => f.write_str(name),
            None => write!(f, "type {}", self.0),
        }
    }
}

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

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

/// The key-value metadata of a model, which keeps what was read of it.
#[derive(Debug, Default)]
pub struct Metadata(HashMap<String, Stated>);

/// A value that metadata states, and whether anything read it.
#[derive(Debug)]
struct Stated {
    value: Value,
    read: AtomicBool,
}

/// Why a metadata value could not be read.
#[derive(Debug, thiserror::Error)]
pub enum MetadataError {
    #[error("metadata `{key}` is missing")]
    Missing { key: String },
    #[error("metadata `{key}` is not {expected}")]
    Type { key: String, expected: &'static str },
}

impl FromIterator<(String, Value)> for Metadata {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(pairs: I) -> Self {
        let stated = |(key, value)| {
            let read = AtomicBool::new(false);
            (key, Stated { value, read })
        };
        Self(pairs.into_iter().map(stated).collect())
    }
}

impl Metadata {
    /// The value at `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        let stated = self.0.get(key)?;
        stated.read.store(true, Ordering::Relaxed);
        Some(&stated.value)
    }

    /// The same metadata, unread, with `value` at `key`.
    #[cfg(test)]
    pub(crate) fn with(&self, key: &str, value: Value) -> Self {
        let stated = self.0.iter().map(|(key, s)| (key.clone(), s.value.clone()));
        stated.chain([(key.to_owned(), value)]).collect()
    }

    /// The keys that start with `prefix` and were never read, in order.
    #[must_use]
    pub fn unread(&self, prefix: &str) -> Vec<&str> {
        let unread = self
            .0
            .iter()
            .filter(|(_, stated)| !stated.read.load(Ordering::Relaxed));
        let mut keys: Vec<&str> = unread
            .map(|(key, _)| key.as_str())
            .filter(|key| key.starts_with(prefix))
            .collect();
        keys.sort_unstable();
        keys
    }

    /// An integer of any width or sign, when it is not negative.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn u64(&self, key: &str) -> Result<u64, MetadataError> {
        let value = self.require(key)?;
        integer(value)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| wrong(key, "a non-negative integer"))
    }

    /// An integer of any width or sign.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else, or one past an `i64`.
    pub fn i64(&self, key: &str) -> Result<i64, MetadataError> {
        let value = integer(self.require(key)?).and_then(|n| i64::try_from(n).ok());
        value.ok_or_else(|| wrong(key, "an integer"))
    }

    /// A float of either width.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn f32(&self, key: &str) -> Result<f32, MetadataError> {
        float(self.require(key)?).ok_or_else(|| wrong(key, "a float"))
    }

    /// A boolean.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn bool(&self, key: &str) -> Result<bool, MetadataError> {
        match self.require(key)? {
            Value::Bool(v) => Ok(*v),
            _ => Err(wrong(key, "a boolean")),
        }
    }

    /// A string.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn str(&self, key: &str) -> Result<&str, MetadataError> {
        match self.require(key)? {
            Value::String(v) => Ok(v),
            _ => Err(wrong(key, "a string")),
        }
    }

    /// An array.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn array(&self, key: &str) -> Result<&[Value], MetadataError> {
        match self.require(key)? {
            Value::Array(v) => Ok(v),
            _ => Err(wrong(key, "an array")),
        }
    }

    /// An array of integers of any width or sign, when none is negative.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn u64s(&self, key: &str) -> Result<Vec<u64>, MetadataError> {
        self.array(key)?
            .iter()
            .map(|value| integer(value).and_then(|n| u64::try_from(n).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| wrong(key, "an array of non-negative integers"))
    }

    /// An array of floats of either width.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn f32s(&self, key: &str) -> Result<Vec<f32>, MetadataError> {
        self.array(key)?
            .iter()
            .map(float)
            .collect::<Option<_>>()
            .ok_or_else(|| wrong(key, "an array of floats"))
    }

    fn require(&self, key: &str) -> Result<&Value, MetadataError> {
        self.get(key)
            .ok_or_else(|| MetadataError::Missing { key: key.into() })
    }

    /// A split setting; files outside a split have none.
    fn split_value(&self, key: &str) -> Option<u64> {
        self.get(key)
            .and_then(integer)
            .and_then(|n| u64::try_from(n).ok())
    }
}

fn integer(value: &Value) -> Option<i128> {
    match *value {
        Value::U8(v) => Some(v.into()),
        Value::I8(v) => Some(v.into()),
        Value::U16(v) => Some(v.into()),
        Value::I16(v) => Some(v.into()),
        Value::U32(v) => Some(v.into()),
        Value::I32(v) => Some(v.into()),
        Value::U64(v) => Some(v.into()),
        Value::I64(v) => Some(v.into()),
        _ => None,
    }
}

fn float(value: &Value) -> Option<f32> {
    match *value {
        Value::F32(v) => Some(v),
        #[expect(clippy::cast_possible_truncation, reason = "model settings fit f32")]
        Value::F64(v) => Some(v as f32),
        _ => None,
    }
}

fn wrong(key: &str, expected: &'static str) -> MetadataError {
    MetadataError::Type {
        key: key.into(),
        expected,
    }
}

/// What a file's header says.
struct Header {
    metadata: Metadata,
    tensors: Vec<Parsed>,
}

struct Parsed {
    name: String,
    kind: GgmlType,
    shape: Shape,
    bytes: Range<usize>,
}

/// How deep metadata arrays may nest; real files nest at most once.
const MAX_NESTING: usize = 8;

fn parse(file: &[u8]) -> Result<Header, Problem> {
    let mut at = Cursor { file, at: 0 };
    if at.take(4).map_err(|_| Problem::Magic)? != b"GGUF" {
        return Err(Problem::Magic);
    }
    let version = at.u32()?;
    if !(2..=3).contains(&version) {
        return Err(Problem::Version(version));
    }
    let tensor_count = at.u64()?;
    let value_count = at.u64()?;
    let mut metadata = Vec::new();
    for _ in 0..value_count {
        let key = at.string()?;
        let kind = at.u32()?;
        metadata.push((key, at.value(kind, 0)?));
    }
    let metadata: Metadata = metadata.into_iter().collect();
    let alignment = match metadata.get("general.alignment") {
        Some(value) => integer(value)
            .and_then(|n| u64::try_from(n).ok())
            .filter(|n| n.is_power_of_two())
            .ok_or_else(|| {
                Problem::Alignment(
                    integer(value)
                        .and_then(|n| u64::try_from(n).ok())
                        .unwrap_or(0),
                )
            })?,
        None => 32,
    };
    let alignment = usize::try_from(alignment).map_err(|_| Problem::Alignment(alignment))?;

    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = at.string()?;
        let count = at.u32()?;
        if count > 4 {
            return Err(Problem::Dims {
                tensor: name,
                count,
            });
        }
        let dims = (0..count)
            .map(|_| at.u64())
            .collect::<Result<Vec<_>, _>>()?;
        let kind = GgmlType(at.u32()?);
        let offset = at.u64()?;
        infos.push((name, Shape::from(dims), kind, offset));
    }

    let data = at.at.next_multiple_of(alignment);
    let mut names = std::collections::HashSet::new();
    let mut tensors = Vec::with_capacity(infos.len());
    for (name, shape, kind, offset) in infos {
        let bytes = tensor_bytes(&shape, kind, &name)?;
        if offset % alignment as u64 != 0 {
            return Err(Problem::Misaligned { tensor: name });
        }
        let start = usize::try_from(offset)
            .ok()
            .and_then(|offset| data.checked_add(offset));
        let range = start
            .and_then(|start| Some(start..start.checked_add(bytes)?))
            .filter(|range| range.end <= file.len())
            .ok_or_else(|| Problem::Bounds {
                tensor: name.clone(),
            })?;
        if !names.insert(name.clone()) {
            return Err(Problem::Repeated { tensor: name });
        }
        tensors.push(Parsed {
            name,
            kind,
            shape,
            bytes: range,
        });
    }
    Ok(Header { metadata, tensors })
}

/// The size in bytes of a tensor of `kind` and `shape`.
fn tensor_bytes(shape: &Shape, kind: GgmlType, name: &str) -> Result<usize, Problem> {
    let layout = kind.layout().ok_or_else(|| Problem::UnknownType {
        tensor: name.into(),
        kind,
    })?;
    let shape_error = || Problem::Shape {
        tensor: name.into(),
    };
    let block = u64::try_from(layout.block).map_err(|_| shape_error())?;
    let inner = shape.0.first().copied().unwrap_or(1);
    if inner % block != 0 {
        return Err(shape_error());
    }
    let elements = shape
        .0
        .iter()
        .try_fold(1_u64, |product, dim| product.checked_mul(*dim))
        .ok_or_else(shape_error)?;
    (elements / block)
        .checked_mul(u64::try_from(layout.bytes).map_err(|_| shape_error())?)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| Problem::Bounds {
            tensor: name.into(),
        })
}

/// Reads a GGUF header front to back.
struct Cursor<'a> {
    file: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Problem> {
        let end = self.at.checked_add(n).ok_or(Problem::Truncated)?;
        let bytes = self.file.get(self.at..end).ok_or(Problem::Truncated)?;
        self.at = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Problem> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    fn u32(&mut self) -> Result<u32, Problem> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Problem> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize, Problem> {
        usize::try_from(self.u64()?).map_err(|_| Problem::Truncated)
    }

    fn string(&mut self) -> Result<String, Problem> {
        let len = self.len()?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| Problem::Utf8)
    }

    fn value(&mut self, kind: u32, depth: usize) -> Result<Value, Problem> {
        Ok(match kind {
            0 => Value::U8(u8::from_le_bytes(self.array()?)),
            1 => Value::I8(i8::from_le_bytes(self.array()?)),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(u32::from_le_bytes(self.array()?)),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                if depth >= MAX_NESTING {
                    return Err(Problem::Nesting);
                }
                let inner = self.u32()?;
                let count = self.len()?;
                // Every element takes at least one byte, which bounds what a damaged count can claim.
                if count > self.file.len() - self.at {
                    return Err(Problem::Truncated);
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.value(inner, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            other => return Err(Problem::ValueType(other)),
        })
    }
}

#[cfg(test)]
pub(crate) mod fixture;
mod rounded;
#[cfg(feature = "share-weights")]
mod shared;
#[cfg(test)]
mod tests;
