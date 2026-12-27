//! Reads the pieces of a model's files a plan places in one pass: file after file, front to back,
//! in large unbuffered reads, as many at once as suit the disk. What a read brought goes to its
//! places while others read on, so a slow place keeps only the buffers whose bytes go there.

#[cfg(test)]
mod tests;

use super::cursor::{Chunk, Cursor, Piece, Sizes};
use super::pace::{Pace, Took};
use super::{CopyTime, ReadError};
use crate::gpu::{Bytes, Gpu, GpuError, GpuMatrix, Lane, Ordinal, Pinned, TimedWork};
use crate::host;
use crate::model_files::{Location, Order};
use crate::progress::{LoadProgress, ReadSpeed};
use crate::threads::crew;
use memmap2::MmapMut;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fs::{File, OpenOptions};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Scope};
use std::time::Instant;
use std::{io, mem, ptr};

/// How many reads of the model's files are made at once when a load starts; it finds how many suit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readers(pub NonZeroUsize);

impl Readers {
    /// One, as a load tries more as it goes.
    pub const FIRST: Self = Self(NonZeroUsize::MIN);
}

/// Where the bytes of a piece go.
pub enum Place<'s> {
    Memory(&'s mut [u8]),
    /// A matrix on a GPU, from its byte of this number on.
    Gpu(&'s Gpu, &'s Mutex<GpuMatrix>, usize),
    /// Host memory where bytes gather that hold blocks in another [`Order`], until they are whole.
    Gathered(Arc<Gathered<'s>>),
}

/// Bytes on their way to the places of the pieces that they are.
pub struct Gathered<'s>(Mutex<Gathering<'s>>);

/// What was read of them, how many are yet to come, and the pieces' orders and places.
struct Gathering<'s> {
    bytes: Vec<u8>,
    left: usize,
    to: Vec<(Order, Place<'s>)>,
}

/// Whole bytes, and the pieces' orders and places.
type Whole<'s> = (Vec<u8>, Vec<(Order, Place<'s>)>);

/// Blocks beside the place that they go to.
type Beside<'s> = (Vec<u8>, Place<'s>);

impl<'s> Gathered<'s> {
    /// `len` bytes that go nowhere yet.
    fn new(len: usize) -> Self {
        Self(Mutex::new(Gathering {
            bytes: Vec::new(),
            left: len,
            to: Vec::new(),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Gathering<'s>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes `bytes` of them, from the byte `at` on; gives all with the last.
    fn take(&self, bytes: &[u8], at: usize) -> Option<Whole<'s>> {
        let mut gathering = self.lock();
        if gathering.bytes.is_empty() {
            gathering.bytes = vec![0; gathering.left];
        }
        gathering.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        gathering.left -= bytes.len();
        (gathering.left == 0).then(|| {
            (
                mem::take(&mut gathering.bytes),
                mem::take(&mut gathering.to),
            )
        })
    }
}

/// `places` with those of `pieces` that are not in blocks gathered; of pieces that are the same bytes, the first alone
/// keeps its length and is read.
fn gathering<'s>(pieces: &mut [Piece], places: Vec<Place<'s>>) -> Vec<Place<'s>> {
    let mut gathered: BTreeMap<(Location, usize), Arc<Gathered>> = BTreeMap::new();
    let gather = |(piece, place): (&mut Piece, Place<'s>)| {
        if piece.order == Order::Blocks {
            return place;
        }
        let all = match gathered.entry((piece.from, piece.len)) {
            Entry::Occupied(known) => {
                piece.len = 0;
                Arc::clone(known.get())
            }
            Entry::Vacant(new) => Arc::clone(new.insert(Arc::new(Gathered::new(piece.len)))),
        };
        all.lock().to.push((piece.order, place));
        Place::Gathered(all)
    };
    pieces.iter_mut().zip(places).map(gather).collect()
}

/// Lays the blocks that `whole` bytes hold: straight in their places where these are in memory, of which it gives the
/// bytes; the others beside their places.
fn laid(whole: Vec<Whole<'_>>) -> io::Result<(usize, Vec<Beside<'_>>)> {
    let (bytes, places): (Vec<_>, Vec<_>) = whole.into_iter().unzip();
    let pieces = bytes.iter().zip(places).flat_map(|(bytes, places)| {
        let of_piece = |(order, place)| (&bytes[..], order, place);
        places.into_iter().map(of_piece)
    });
    let laid = crew().map(pieces.collect(), |(bytes, order, place)| match place {
        Place::Memory(to) => order.lay(bytes, to).map(|()| (to.len(), None)),
        place => {
            let mut blocks = vec![0; order.placed(bytes.len())];
            let laid = order.lay(bytes, &mut blocks);
            laid.map(|()| (0, Some((blocks, place))))
        }
    });
    let (mut in_memory, mut others) = (0, Vec::new());
    for one in laid {
        let (there, other) = one?;
        in_memory += there;
        others.extend(other);
    }
    Ok((in_memory, others))
}

impl Place<'_> {
    /// The place of the piece's next `len` bytes.
    fn next(&mut self, len: usize) -> Self {
        match self {
            Self::Memory(rest) => {
                let (next, left) = mem::take(rest).split_at_mut(len);
                *rest = left;
                Self::Memory(next)
            }
            Self::Gpu(gpu, copy, start) => Self::Gpu(gpu, copy, *start),
            Self::Gathered(gathered) => Self::Gathered(Arc::clone(gathered)),
        }
    }
}

/// The pass that brings the pieces of a model's files to their places.
pub struct Stream<'s> {
    paths: Vec<&'s Path>,
    /// What unbuffered reads align their offsets, lengths and memory to.
    align: usize,
    /// The GPU whose driver pins the buffers, which every GPU copies straight out of.
    pinning: Option<&'s Gpu>,
    progress: &'s LoadProgress,
    /// Whether the files are the model's own, whose reads the progress counts.
    own: bool,
    since: Instant,
    state: Mutex<State<'s>>,
    /// Told when a thread without a read may find one, or find that none is left.
    changed: Condvar,
    /// Held while a copy to a GPU is queued, so that no other comes into the time of one that is timed.
    queueing: Mutex<()>,
}

/// What the threads share.
struct State<'s> {
    cursor: Cursor,
    /// What is yet to fill of each piece's place.
    places: Vec<Place<'s>>,
    pace: Pace,
    /// Reads being made.
    reading: usize,
    /// Threads without a read.
    free: usize,
    /// Buffers without a read, and the bytes of all there are.
    idle: Vec<Buffer>,
    held: usize,
    /// What the copies to GPUs that were timed took.
    copies: Vec<CopyTime>,
    failed: Option<ReadError>,
}

/// A read for a thread to make, with the place of each of its parts.
struct Claim<'s, 'a> {
    chunk: Chunk,
    places: Vec<Place<'s>>,
    buffer: Lent<'s, 'a>,
    reading: Reading<'s, 'a>,
}

impl<'s> Stream<'s> {
    /// The pass that reads `pieces` of the files at `paths` to their `places`, the first reads in
    /// `sizes` and by `readers` at once, with buffers of up to `most` bytes together, and tells
    /// `progress` the bytes placed.
    pub fn new(
        paths: Vec<&'s Path>,
        mut pieces: Vec<Piece>,
        places: Vec<Place<'s>>,
        (sizes, readers, most): (Sizes, Readers, Bytes),
        progress: &'s LoadProgress,
    ) -> Self {
        let pinning = places.iter().find_map(|place| match place {
            Place::Gpu(gpu, ..) => Some(*gpu),
            Place::Memory(_) | Place::Gathered(_) => None,
        });
        let places = gathering(&mut pieces, places);
        let align = paths.iter().map(|path| host::block(path)).max();
        let align = align.unwrap_or_else(host::page);
        Self {
            paths,
            align,
            pinning,
            progress,
            own: true,
            since: Instant::now(),
            state: Mutex::new(State {
                cursor: Cursor::new(pieces, align),
                places,
                pace: Pace::new(sizes, readers.0.get(), most.0, align),
                reading: 0,
                free: 1,
                idle: Vec::new(),
                held: 0,
                copies: Vec::new(),
                failed: None,
            }),
            changed: Condvar::new(),
            queueing: Mutex::new(()),
        }
    }

    /// The same pass over files that hold weights read before.
    #[cfg(feature = "share-weights")]
    pub fn kept_in_memory(self) -> Self {
        Self { own: false, ..self }
    }

    /// Reads every piece to its place; gives what the copies to GPUs that were timed took, and how fast each
    /// number of readers read.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when a file cannot be read or a GPU cannot take its bytes.
    pub fn run(self) -> Result<(Vec<CopyTime>, Vec<ReadSpeed>), ReadError> {
        thread::scope(|scope| self.read(scope));
        let state = self.state.into_inner();
        let state = state.unwrap_or_else(PoisonError::into_inner);
        let speeds = state.pace.speeds();
        state.failed.map_or(Ok((state.copies, speeds)), Err)
    }

    /// A thread's part: one read after another to its places, until none is left or one fails.
    fn read<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        let mut files: Vec<_> = self.paths.iter().map(|_| None).collect();
        while let Some(claim) = self.claim(scope) {
            let carried = self.carry(claim, &mut files, scope);
            let mut state = self.state();
            state.free += 1;
            if let Err(error) = carried {
                state.failed.get_or_insert(error);
                self.changed.notify_all();
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State<'s>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next read, once another may be made and there is a buffer for it.
    fn claim<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) -> Option<Claim<'s, 'scope>> {
        let mut state = self.state();
        loop {
            if state.failed.is_some() || state.cursor.left() == 0 {
                return None;
            }
            if let Some((chunk, buffer)) = state.next() {
                state.free -= 1;
                state.reading += 1;
                state.cursor.take(&chunk);
                let places = (chunk.parts.iter())
                    .map(|part| state.places[part.piece].next(part.len))
                    .collect();
                if state.cursor.left() == 0 {
                    self.changed.notify_all();
                }
                self.enlist(&mut state, scope);
                return Some(Claim {
                    chunk,
                    places,
                    buffer: Lent(self, buffer),
                    reading: Reading(self),
                });
            }
            state = (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Starts another thread where one more read may be made and no thread is free to make it.
    fn enlist<'scope>(&'scope self, state: &mut State<'s>, scope: &'scope Scope<'scope, '_>) {
        if state.free == 0 && state.cursor.left() > 0 && state.may_read() {
            let thread = thread::Builder::new().name("weights reader".to_owned());
            // Without it, those there are read on.
            if (thread.spawn_scoped(scope, || self.read(scope))).is_ok() {
                state.free += 1;
            }
        }
    }

    /// Makes the read of `claim` and brings its bytes to their places.
    fn carry<'scope>(
        &'scope self,
        claim: Claim<'s, 'scope>,
        files: &mut [Option<File>],
        scope: &'scope Scope<'scope, '_>,
    ) -> Result<(), ReadError> {
        let Claim {
            chunk,
            places,
            mut buffer,
            reading,
        } = claim;
        let path = self.paths[chunk.file];
        let failed = |source| ReadError::File {
            path: path.to_owned(),
            source,
        };
        let buffer = buffer.bytes()?;
        let skip = buffer.as_ptr().align_offset(self.align);
        let buffer = &mut buffer[skip..skip + chunk.len];
        let started = Instant::now();
        let file = match &mut files[chunk.file] {
            Some(file) => file,
            empty => empty.insert(unbuffered(path).map_err(failed)?),
        };
        let read = read_at(file, buffer, chunk.at).map_err(failed)?;
        let took = Took {
            len: chunk.len,
            brought: chunk.bytes(),
            read: started.elapsed().as_secs_f64(),
        };
        let now = self.since.elapsed().as_secs_f64();
        self.state().pace.learn(took, now);
        if self.own {
            self.progress.read(Bytes(chunk.distinct()));
        }
        drop(reading);
        self.enlist(&mut self.state(), scope);
        self.bring(&chunk, places, &buffer[..read], failed)
    }

    /// Brings the parts of `chunk`, read into `bytes`, to their `places`; what is wrong with the file, `failed` tells.
    fn bring(
        &self,
        chunk: &Chunk,
        places: Vec<Place<'_>>,
        bytes: &[u8],
        failed: impl Fn(io::Error) -> ReadError,
    ) -> Result<(), ReadError> {
        let mut brought = Vec::with_capacity(places.len());
        let mut whole = Vec::new();
        for (part, place) in chunk.parts.iter().zip(places) {
            let bytes = bytes.get(part.from..part.from + part.len);
            let bytes = bytes.ok_or_else(|| failed(io::ErrorKind::UnexpectedEof.into()))?;
            match place {
                Place::Gathered(gathered) => whole.extend(gathered.take(bytes, part.at)),
                place => brought.push((part.at, bytes, place)),
            }
        }
        let (mut in_memory, laid) = laid(whole).map_err(failed)?;
        let (blocks, places): (Vec<_>, Vec<_>) = laid.into_iter().unzip();
        let laid = (blocks.iter().zip(places)).map(|(blocks, place)| (0, &blocks[..], place));
        let (mut copying, mut copies) = (Copying::default(), Vec::new());
        let mut on_gpus = Vec::new();
        for (at, bytes, place) in brought.into_iter().chain(laid) {
            match place {
                Place::Memory(to) => {
                    copies.push((to, bytes));
                    in_memory += bytes.len();
                }
                Place::Gpu(gpu, copy, start) => {
                    let queued = copying.queue(gpu, copy, bytes, start + at, &self.queueing);
                    queued.map_err(ReadError::Gpu)?;
                    on_gpus.push((gpu.ordinal(), Bytes(bytes.len())));
                }
                Place::Gathered(_) => unreachable!("pieces gather once"),
            }
        }
        crew().copy(copies);
        self.progress.in_memory(Bytes(in_memory));
        let copies = copying.finish().map_err(ReadError::Gpu)?;
        self.progress.on_gpus(on_gpus);
        if !copies.is_empty() {
            self.state().copies.extend(copies);
        }
        Ok(())
    }
}

impl State<'_> {
    /// Whether one more read may be made: fewer are than suit the disk, and a buffer is there or
    /// may be.
    fn may_read(&self) -> bool {
        let more = self.held == 0 || self.held + self.pace.chunk() <= self.pace.most();
        self.reading < self.pace.readers() && (more || !self.idle.is_empty())
    }

    /// The next read and a buffer for it, if it may be made now.
    fn next(&mut self) -> Option<(Chunk, Buffer)> {
        if !self.may_read() {
            return None;
        }
        let chunk = self.cursor.next(self.pace.next())?;
        // As long as the reads to come.
        let len = chunk.len.max(self.cursor.left().min(self.pace.chunk()));
        // Those too short by now make room for longer ones.
        self.held -= (self.idle.extract_if(.., |buffer| buffer.len < len))
            .map(|buffer| buffer.len)
            .sum::<usize>();
        if let Some(buffer) = self.idle.pop() {
            return Some((chunk, buffer));
        }
        let fits = self.held == 0 || self.held + len <= self.pace.most();
        fits.then(|| {
            self.held += len;
            (chunk, Buffer { len, memory: None })
        })
    }
}

/// A read being made, until dropped.
struct Reading<'s, 'a>(&'a Stream<'s>);

impl Drop for Reading<'_, '_> {
    fn drop(&mut self) {
        self.0.state().reading -= 1;
        self.0.changed.notify_all();
    }
}

/// A buffer lent for a read, given back when dropped.
struct Lent<'s, 'a>(&'a Stream<'s>, Buffer);

impl Lent<'_, '_> {
    /// Its bytes, and as many more as aligning them takes.
    fn bytes(&mut self) -> Result<&mut [u8], ReadError> {
        let Self(Stream { align, pinning, .. }, buffer) = self;
        let memory = match &mut buffer.memory {
            Some(memory) => memory,
            empty => empty.insert(Memory::new(buffer.len + align, *pinning)?),
        };
        match memory {
            Memory::Pinned(pinned) => pinned.bytes().map_err(ReadError::Gpu),
            Memory::Plain(memory) => Ok(memory),
        }
    }
}

impl Drop for Lent<'_, '_> {
    fn drop(&mut self) {
        self.0.state().idle.push(mem::take(&mut self.1));
        self.0.changed.notify_all();
    }
}

/// Room for a read of `len` bytes, its memory taken at its first.
#[derive(Default)]
struct Buffer {
    len: usize,
    memory: Option<Memory>,
}

/// Memory the files are read into: pinned when the plan has GPUs, which copy straight out of it.
enum Memory {
    Pinned(Pinned),
    Plain(MmapMut),
}

impl Memory {
    /// `len` bytes, pinned with `gpu`'s driver when there is one.
    fn new(len: usize, gpu: Option<&Gpu>) -> Result<Self, ReadError> {
        match gpu {
            Some(gpu) => gpu.pinned(len).map(Self::Pinned).map_err(ReadError::Gpu),
            None => (MmapMut::map_anon(len).map(Self::Plain)).map_err(ReadError::Memory),
        }
    }
}

/// Copies that GPUs make out of bytes of the host, all done once this is dropped.
#[derive(Default)]
struct Copying<'b> {
    gpus: Vec<&'b Gpu>,
    /// The first copy of most of a matrix to each of them.
    timed: Vec<Timed>,
    bytes: PhantomData<&'b [u8]>,
}

/// A copy of `bytes` to GPU `gpu` that is timed there.
struct Timed {
    gpu: Ordinal,
    bytes: Bytes,
    work: TimedWork,
}

impl<'b> Copying<'b> {
    /// Queues a copy of `bytes` into `copy`, from its byte `at` on, while it holds `queueing`.
    fn queue(
        &mut self,
        gpu: &'b Gpu,
        copy: &Mutex<GpuMatrix>,
        bytes: &'b [u8],
        at: usize,
        queueing: &Mutex<()>,
    ) -> Result<(), GpuError> {
        if !self.gpus.iter().any(|known| ptr::eq(*known, gpu)) {
            self.gpus.push(gpu);
        }
        let mut copy = copy.lock().unwrap_or_else(PoisonError::into_inner);
        let (ordinal, most) = (gpu.ordinal(), 2 * bytes.len() > copy.bytes().len());
        let timed = most && self.timed.iter().all(|timed| timed.gpu != ordinal);
        let _alone = queueing.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the bytes stay as they are while this borrows them, and it drops only once the
        // GPU is past their copies.
        let mut queue = || unsafe { gpu.copy_part(bytes, &mut copy, at) };
        if !timed {
            return queue();
        }
        let ((), work) = gpu.time(Lane::Work, queue)?;
        self.timed.push(Timed {
            gpu: ordinal,
            bytes: Bytes(bytes.len()),
            work,
        });
        Ok(())
    }

    /// Waits for the copies, and for nothing that others queue meanwhile; gives what those timed took.
    fn finish(mut self) -> Result<Vec<CopyTime>, GpuError> {
        let marks = (self.gpus.iter())
            .map(|gpu| gpu.mark())
            .collect::<Result<Vec<_>, _>>()?;
        for mark in marks {
            mark.wait()?;
        }
        self.gpus.clear();
        let took = |Timed { gpu, bytes, work }: Timed| {
            let took = work.took().transpose()?;
            Some(took.map(|took| CopyTime { gpu, bytes, took }))
        };
        mem::take(&mut self.timed)
            .into_iter()
            .filter_map(took)
            .collect()
    }
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        for gpu in &self.gpus {
            // A GPU that fails makes no further copies.
            gpu.synchronize().ok();
        }
    }
}

/// The file at `path`, opened for reads that bypass the page cache where its file system
/// allows them.
fn unbuffered(path: &Path) -> io::Result<File> {
    let direct = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path);
    match direct {
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => File::open(path),
        opened => opened,
    }
}

/// Fills `into` from `file` at `at`, short only where the file ends; how many bytes it read.
fn read_at(file: &File, into: &mut [u8], at: u64) -> io::Result<usize> {
    let mut read = 0;
    while read < into.len() {
        match file.read_at(&mut into[read..], at + read as u64) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(read)
}
