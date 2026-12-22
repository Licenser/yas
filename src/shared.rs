//! A model's weights in memory that a running `share-weights` holds: they stay there from one run to the
//! next, so that only the first run, or the first after a change, reads them from disk.

#[cfg(test)]
pub(crate) mod tests;

use crate::gguf::Location;
use crate::gpu::Bytes;
use crate::host;
use memmap2::{MmapMut, MmapOptions, MmapRaw};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::ops::Range;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// The shared memory this process uses.
static USED: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// The first word of shared memory, which names the layout of its table.
const MAGIC: u64 = u64::from_ne_bytes(*b"yasshar1");

/// The bytes that shared memory spans, of which only those written take memory.
const SPAN: usize = 1 << 40;

/// Where the weights start, after the table of what they are.
const WEIGHTS: usize = 1 << 30;

/// The words of the table that count its files and its extents.
const FILES: usize = 1;
const EXTENTS: usize = 2;

/// The table's files, each the words of its [`Identity`].
const FIRST_FILE: usize = 8;
const FILE_WORDS: usize = 7;
const MOST_FILES: usize = 1 << 10;

/// The table's extents: the words of its parts, where it starts, and whether it is filled.
const FIRST_EXTENT: usize = FIRST_FILE + MOST_FILES * FILE_WORDS;
const EXTENT_WORDS: usize = 3 * PARTS + 2;
const MOST_EXTENTS: usize = (WEIGHTS / size_of::<u64>() - FIRST_EXTENT) / EXTENT_WORDS;
const START: usize = 3 * PARTS;
const FILLED: usize = START + 1;

/// The most matrices that lie back to back in an extent: an expert's.
const PARTS: usize = 3;

/// What tells a file, and its content, from another.
type Identity = [u64; FILE_WORDS];

/// The number of a file in the table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct FileNumber(u64);

/// Bytes of a file in the table; none where an extent has fewer parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Part {
    file: FileNumber,
    at: u64,
    len: u64,
}

/// Why shared memory cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum SharedError {
    #[error("cannot open the shared weights {}, does share-weights still run? {source}", path.display())]
    Open { path: PathBuf, source: io::Error },
    #[error("{} is not of this version of share-weights", .0.display())]
    Foreign(PathBuf),
    #[error("another yas uses the shared weights {}", .0.display())]
    Taken(PathBuf),
    #[error("cannot tell whether {} changed: {source}", path.display())]
    File { path: PathBuf, source: io::Error },
    #[error(
        "the shared weights need {} MiB more and {} MiB are free: free some, or start share-weights \
         anew if it holds other models",
        .needed.0 >> 20,
        .free.0 >> 20
    )]
    Room { needed: Bytes, free: Bytes },
    #[error("the shared weights have no place for more: start share-weights anew")]
    Full,
}

/// Memory that `share-weights` holds, this process's alone until it drops.
#[derive(Debug)]
pub struct Shared {
    file: File,
    table: MmapRaw,
    known: Mutex<Known>,
    /// The addresses this process mapped the weights at.
    maps: Mutex<Vec<usize>>,
}

/// What the table holds.
#[derive(Debug, Default)]
struct Known {
    files: Vec<Identity>,
    extents: HashMap<[Part; PARTS], Extent>,
    /// The number of the extent that starts at each place, and where it ends.
    starts: BTreeMap<usize, (usize, usize)>,
    /// The bytes that the extents take.
    end: usize,
    /// The files this process reads.
    read: BTreeSet<FileNumber>,
}

/// A stretch of shared memory for matrices back to back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extent {
    number: usize,
    /// Its bytes in [`Share::map`].
    pub at: Range<usize>,
}

/// The shared memory as the place of one model's files.
#[derive(Clone, Debug)]
pub struct Share {
    memory: Arc<Shared>,
    /// The number of each of the model's files.
    files: Vec<FileNumber>,
}

/// Memory to share, which is freed once the file is closed and no process maps it.
///
/// # Errors
///
/// The system's error when it gives none.
pub fn share() -> io::Result<File> {
    // SAFETY: the name ends in a zero byte.
    let fd = unsafe { libc::memfd_create(c"yas-weights".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the system just opened `fd`, which nothing else owns.
    let file = unsafe { File::from_raw_fd(fd) };
    file.set_len(SPAN as u64)?;
    file.write_all_at(&MAGIC.to_ne_bytes(), 0)?;
    Ok(file)
}

/// The shared memory this process uses.
fn used() -> Vec<Arc<Shared>> {
    let used = USED.lock().unwrap_or_else(PoisonError::into_inner);
    used.iter().filter_map(Weak::upgrade).collect()
}

/// Notes that `bytes` are about to change, so that where they are shared weights no later run takes them for
/// those of the files; to call before each write to weights.
pub(crate) fn changes(bytes: &[u8]) {
    for shared in used() {
        shared.changes(bytes);
    }
}

/// The bytes of memory that hold weights this process reads already, for which it needs no other.
pub(crate) fn held() -> Bytes {
    Bytes(used().iter().map(|shared| shared.held().0).sum())
}

impl Shared {
    /// The memory shared at `path`.
    ///
    /// # Errors
    ///
    /// [`SharedError`] when there is none, or another process uses it.
    pub fn open(path: &Path) -> Result<Arc<Self>, SharedError> {
        let failed = |source| SharedError::Open {
            path: path.to_owned(),
            source,
        };
        let file = OpenOptions::new().read(true).write(true).open(path);
        let file = file.map_err(failed)?;
        let mut magic = [0; size_of::<u64>()];
        let len = file.metadata().map_err(failed)?.len();
        if len != SPAN as u64
            || file.read_exact_at(&mut magic, 0).is_err()
            || u64::from_ne_bytes(magic) != MAGIC
        {
            return Err(SharedError::Foreign(path.to_owned()));
        }
        file.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => SharedError::Taken(path.to_owned()),
            TryLockError::Error(source) => failed(source),
        })?;
        let table = MmapOptions::new().len(WEIGHTS).map_raw(&file);
        let shared = Self {
            file,
            table: table.map_err(failed)?,
            known: Mutex::default(),
            maps: Mutex::default(),
        };
        shared.learn();
        let shared = Arc::new(shared);
        let mut used = USED.lock().unwrap_or_else(PoisonError::into_inner);
        used.retain(|shared| shared.strong_count() > 0);
        used.push(Arc::downgrade(&shared));
        drop(used);
        Ok(shared)
    }

    /// Reads what the table holds.
    fn learn(&self) {
        let mut known = self.known();
        known.files = (0..self.count(FILES))
            .map(|file| self.words(FIRST_FILE + file * FILE_WORDS))
            .collect();
        for number in 0..self.count(EXTENTS) {
            let words: [u64; EXTENT_WORDS] = self.words(FIRST_EXTENT + number * EXTENT_WORDS);
            let mut parts = [Part::default(); PARTS];
            for (part, words) in parts.iter_mut().zip(words.as_chunks::<3>().0) {
                let [file, at, len] = *words;
                *part = Part {
                    file: FileNumber(file),
                    at,
                    len,
                };
            }
            known.add(parts, number, length(words[START]));
        }
    }

    fn known(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[expect(clippy::cast_ptr_alignment, reason = "the table starts at a page")]
    fn word(&self, at: usize) -> &AtomicU64 {
        assert!(at < WEIGHTS / size_of::<u64>(), "a word of the table");
        // SAFETY: the word lies in the table, mapped as long as `self`, and is only used atomically.
        unsafe { AtomicU64::from_ptr(self.table.as_mut_ptr().cast::<u64>().add(at)) }
    }

    fn words<const N: usize>(&self, at: usize) -> [u64; N] {
        std::array::from_fn(|i| self.word(at + i).load(Ordering::Acquire))
    }

    fn count(&self, at: usize) -> usize {
        length(self.word(at).load(Ordering::Acquire))
    }

    /// Writes `words` as entry `number` of those from `first` on, then counts it at `count`, so that
    /// a process killed meanwhile leaves whole entries alone.
    fn enter(&self, words: &[u64], (count, first, number): (usize, usize, usize)) {
        for (i, &word) in words.iter().enumerate() {
            let at = first + number * words.len() + i;
            self.word(at).store(word, Ordering::Release);
        }
        self.word(count).store(number as u64 + 1, Ordering::Release);
    }

    /// The number of the file of `identity`.
    fn number(&self, identity: Identity) -> Result<FileNumber, SharedError> {
        let mut known = self.known();
        let number = known.files.iter().position(|file| *file == identity);
        let number = match number {
            Some(number) => number,
            None if known.files.len() == MOST_FILES => return Err(SharedError::Full),
            None => {
                let number = known.files.len();
                self.enter(&identity, (FILES, FIRST_FILE, number));
                known.files.push(identity);
                number
            }
        };
        let number = FileNumber(number as u64);
        known.read.insert(number);
        Ok(number)
    }

    /// The bytes that the memory takes by now.
    fn taken(&self) -> usize {
        // The system counts blocks of 512 bytes.
        let taken = self.file.metadata().map(|told| told.blocks() * 512);
        taken.map_or(0, length)
    }

    /// The bytes it holds of the files that this process reads, for which the weights need no other.
    fn held(&self) -> Bytes {
        let known = self.known();
        let read = known.extents.iter();
        let read = read.filter(|(parts, _)| known.read.contains(&parts[0].file));
        let held: usize = read.map(|(_, extent)| room(extent.at.len())).sum();
        Bytes(held.min(self.taken()))
    }

    fn filled(&self, number: usize) -> &AtomicU64 {
        self.word(FIRST_EXTENT + number * EXTENT_WORDS + FILLED)
    }

    /// Notes that the extents `bytes` lie in are about to change, if any are of this memory.
    fn changes(&self, bytes: &[u8]) {
        let known = self.known();
        let maps = self.maps.lock().unwrap_or_else(PoisonError::into_inner);
        for map in maps.iter() {
            let Some(at) = bytes.as_ptr().addr().checked_sub(*map) else {
                continue;
            };
            let before = known.starts.range(..at + bytes.len()).rev();
            for (_, &(number, _)) in before.take_while(|(_, (_, end))| *end > at) {
                self.filled(number).store(0, Ordering::SeqCst);
            }
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // A child that the process is just starting may hold the file, and with it the lock, for longer.
        self.file.unlock().ok();
    }
}

impl Known {
    fn add(&mut self, parts: [Part; PARTS], number: usize, start: usize) -> Extent {
        let len: u64 = parts.iter().map(|part| part.len).sum();
        let at = start..start + length(len);
        self.end = self.end.max(start + room(at.len()));
        self.starts.insert(start, (number, at.end));
        let extent = Extent { number, at };
        self.extents.insert(parts, extent.clone());
        extent
    }
}

impl Share {
    /// `memory` as the place of the files at `paths`.
    ///
    /// # Errors
    ///
    /// [`SharedError::File`] when the system tells nothing of a file.
    pub fn new<'p>(
        memory: &Arc<Shared>,
        paths: impl IntoIterator<Item = &'p Path>,
    ) -> Result<Self, SharedError> {
        let files = paths.into_iter().map(|path| {
            let identity = identity(path).map_err(|source| SharedError::File {
                path: path.to_owned(),
                source,
            })?;
            memory.number(identity)
        });
        Ok(Self {
            files: files.collect::<Result<_, _>>()?,
            memory: Arc::clone(memory),
        })
    }

    /// The extents of `groups`, each up to [`PARTS`] stretches of the model's files that lie back to
    /// back there, whose new ones fit in what is `free`.
    ///
    /// # Errors
    ///
    /// [`SharedError`] when there is no room for them.
    ///
    /// # Panics
    ///
    /// When a group has more stretches.
    pub fn extents(
        &self,
        groups: impl IntoIterator<Item = Vec<(Location, usize)>>,
        free: Option<Bytes>,
    ) -> Result<Vec<Extent>, SharedError> {
        let groups: Vec<[Part; PARTS]> = (groups.into_iter())
            .map(|group| {
                let mut parts = [Part::default(); PARTS];
                assert!(group.len() <= PARTS, "at most an expert's matrices");
                for (part, (from, len)) in parts.iter_mut().zip(group) {
                    *part = Part {
                        file: self.files[from.file],
                        at: from.at,
                        len: len as u64,
                    };
                }
                parts
            })
            .collect();
        let mut known = self.memory.known();
        let mut new = Vec::new();
        let (mut seen, mut end) = (HashSet::new(), known.end);
        for parts in groups.iter().filter(|p| !known.extents.contains_key(*p)) {
            if seen.insert(*parts) {
                new.push((*parts, end));
                end += room(length(parts.iter().map(|part| part.len).sum()));
            }
        }
        if known.extents.len() + new.len() > MOST_EXTENTS || end > SPAN - WEIGHTS {
            return Err(SharedError::Full);
        }
        let needed = Bytes(end.saturating_sub(self.memory.taken()));
        if let Some(free) = free.filter(|free| needed > *free) {
            return Err(SharedError::Room { needed, free });
        }
        for (parts, start) in new {
            let number = known.extents.len();
            let mut words = [0; EXTENT_WORDS];
            for (words, part) in words.as_chunks_mut::<3>().0.iter_mut().zip(parts) {
                *words = [part.file.0, part.at, part.len];
            }
            words[START] = start as u64;
            self.memory.enter(&words, (EXTENTS, FIRST_EXTENT, number));
            known.add(parts, number, start);
        }
        Ok(groups.iter().map(|p| known.extents[p].clone()).collect())
    }

    /// Whether `extent` holds the bytes of the files.
    #[must_use]
    pub fn is_filled(&self, extent: &Extent) -> bool {
        self.memory.filled(extent.number).load(Ordering::Acquire) == 1
    }

    /// Notes that `extent` holds the bytes of the files by now.
    pub fn fill(&self, extent: &Extent) {
        let filled = self.memory.filled(extent.number);
        filled.store(1, Ordering::Release);
    }

    /// The memory of all extents.
    ///
    /// # Errors
    ///
    /// The system's error when it cannot map it.
    pub fn map(&self) -> io::Result<MmapMut> {
        let mut options = MmapOptions::new();
        options.offset(WEIGHTS as u64).len(SPAN - WEIGHTS);
        // SAFETY: the memory keeps its length, and is this process's alone while it is locked.
        let map = unsafe { options.map_mut(&self.memory.file) }?;
        let maps = self.memory.maps.lock();
        maps.unwrap_or_else(PoisonError::into_inner)
            .push(map.as_ptr().addr());
        Ok(map)
    }

    /// The memory as a file to read.
    #[must_use]
    pub fn path(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.memory.file.as_raw_fd()))
    }

    /// Where byte `at` of [`Share::map`] lies in the file at [`Share::path`].
    #[must_use]
    pub fn locate(at: usize) -> Location {
        Location {
            file: 0,
            at: (WEIGHTS + at) as u64,
        }
    }
}

/// What the file at `path` is by now.
fn identity(path: &Path) -> io::Result<Identity> {
    let told = fs::metadata(path)?;
    let times = [
        told.mtime(),
        told.mtime_nsec(),
        told.ctime(),
        told.ctime_nsec(),
    ];
    let [mtime, mtime_ns, ctime, ctime_ns] = times.map(i64::cast_unsigned);
    let (device, inode, size) = (told.dev(), told.ino(), told.size());
    Ok([device, inode, size, mtime, mtime_ns, ctime, ctime_ns])
}

/// The bytes that `len` bytes take of the memory, in whole pages.
fn room(len: usize) -> usize {
    len.next_multiple_of(host::page())
}

fn length(bytes: u64) -> usize {
    usize::try_from(bytes).expect("a 64-bit host")
}
