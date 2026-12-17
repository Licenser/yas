//! Reads the pieces of a model's files a plan places in one pass: file after file, front to back,
//! in large unbuffered reads shared among readers. Each reader brings what it read to its places
//! before it reads on, so a slow place keeps only the readers whose bytes go there.

#[cfg(test)]
mod tests;

use super::ReadError;
use super::cursor::{Chunk, Cursor, Piece, Sizes};
use crate::gpu::{Bytes, Gpu, GpuError, GpuMatrix, Pinned};
use crate::host;
use crate::progress::LoadProgress;
use crate::threads::crew;
use memmap2::MmapMut;
use std::fs::{File, OpenOptions};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{self, Scope};
use std::{io, mem, ptr};

/// How many threads read the model's files at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readers(pub NonZeroUsize);

impl Default for Readers {
    fn default() -> Self {
        Self(const { NonZeroUsize::new(4).unwrap() })
    }
}

/// Where the bytes of a piece go.
pub enum Place<'s> {
    Memory(&'s mut [u8]),
    Gpu(&'s Gpu, &'s Mutex<GpuMatrix>),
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
            Self::Gpu(gpu, copy) => Self::Gpu(gpu, copy),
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
    state: Mutex<State<'s>>,
}

/// What the readers share.
struct State<'s> {
    cursor: Cursor,
    /// What is yet to fill of each piece's place.
    places: Vec<Place<'s>>,
    sizes: Sizes,
    readers: usize,
    started: usize,
    failed: Option<ReadError>,
}

/// A read for a reader, with the place of each of its parts.
struct Claim<'s> {
    chunk: Chunk,
    places: Vec<Place<'s>>,
    /// Bytes that its buffer holds, so that it fits the reads to come.
    room: usize,
}

impl<'s> Stream<'s> {
    /// The pass that reads `pieces` of the files at `paths` to their `places`, in `sizes` with
    /// `readers` at once, and tells `progress` the bytes placed.
    pub fn new(
        paths: Vec<&'s Path>,
        pieces: Vec<Piece>,
        places: Vec<Place<'s>>,
        (sizes, readers): (Sizes, Readers),
        progress: &'s LoadProgress,
    ) -> Self {
        let pinning = places.iter().find_map(|place| match place {
            Place::Gpu(gpu, _) => Some(*gpu),
            Place::Memory(_) => None,
        });
        let align = paths.iter().map(|path| host::block(path)).max();
        let align = align.unwrap_or_else(host::page);
        Self {
            paths,
            align,
            pinning,
            progress,
            state: Mutex::new(State {
                cursor: Cursor::new(pieces, align),
                places,
                sizes,
                readers: readers.0.get(),
                started: 1,
                failed: None,
            }),
        }
    }

    /// Reads every piece to its place.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when a file cannot be read or a GPU cannot take its bytes.
    pub fn run(self) -> Result<(), ReadError> {
        thread::scope(|scope| self.read(scope));
        let state = self.state.into_inner();
        let failed = state.unwrap_or_else(PoisonError::into_inner).failed;
        failed.map_or(Ok(()), Err)
    }

    /// A reader's part: one read after another to its places, until none is left or one fails.
    fn read<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) {
        let mut reader = Reader {
            files: self.paths.iter().map(|_| None).collect(),
            buffer: None,
        };
        while let Some(claim) = self.claim(scope) {
            if let Err(error) = self.carry(claim, &mut reader) {
                self.state().failed.get_or_insert(error);
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State<'s>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next read, once another reader has started where more may read at once.
    fn claim<'scope>(&'scope self, scope: &'scope Scope<'scope, '_>) -> Option<Claim<'s>> {
        let mut state = self.state();
        if state.failed.is_some() {
            return None;
        }
        let claim = state.claim()?;
        if state.started < state.readers && state.cursor.left() > 0 {
            let reader = thread::Builder::new().name("weights reader".to_owned());
            match reader.spawn_scoped(scope, || self.read(scope)) {
                Ok(_) => state.started += 1,
                // Those that run read on.
                Err(_) => state.readers = state.started,
            }
        }
        Some(claim)
    }

    /// Reads the bytes of `claim` and brings them to their places.
    fn carry(&self, claim: Claim<'_>, reader: &mut Reader) -> Result<(), ReadError> {
        let Claim {
            chunk,
            places,
            room,
        } = claim;
        let path = self.paths[chunk.file];
        let failed = |source| ReadError::File {
            path: path.to_owned(),
            source,
        };
        let Reader { files, buffer } = reader;
        let file = match &mut files[chunk.file] {
            Some(file) => file,
            empty => empty.insert(unbuffered(path).map_err(failed)?),
        };
        let buffer = Buffer::of(buffer, room + self.align, self.pinning)?.bytes()?;
        let skip = buffer.as_ptr().align_offset(self.align);
        let buffer = &mut buffer[skip..skip + chunk.len];
        let read = read_at(file, buffer, chunk.at).map_err(failed)?;
        let bytes = &buffer[..read];
        let (mut copying, mut copies) = (Copying::default(), Vec::new());
        let (mut in_memory, mut on_gpus) = (0, 0);
        for (part, place) in chunk.parts.iter().zip(places) {
            let bytes = bytes.get(part.from..part.from + part.len);
            let bytes = bytes.ok_or_else(|| failed(io::ErrorKind::UnexpectedEof.into()))?;
            match place {
                Place::Memory(to) => {
                    copies.push((to, bytes));
                    in_memory += part.len;
                }
                Place::Gpu(gpu, copy) => {
                    (copying.queue(gpu, copy, bytes, part.at)).map_err(ReadError::Gpu)?;
                    on_gpus += part.len;
                }
            }
        }
        crew().copy(copies);
        self.progress.in_memory(Bytes(in_memory));
        copying.finish().map_err(ReadError::Gpu)?;
        self.progress.on_gpus(Bytes(on_gpus));
        Ok(())
    }
}

impl<'s> State<'s> {
    /// The next read and the places of its parts.
    fn claim(&mut self) -> Option<Claim<'s>> {
        let left = self.cursor.left();
        let chunk = self.cursor.next(self.sizes)?;
        let places = (chunk.parts.iter())
            .map(|part| self.places[part.piece].next(part.len))
            .collect();
        Some(Claim {
            room: chunk.len.max(left.min(self.sizes.chunk)),
            chunk,
            places,
        })
    }
}

/// What a reader keeps between its reads.
struct Reader {
    files: Vec<Option<File>>,
    buffer: Option<Buffer>,
}

/// Memory the files are read into: pinned when the plan has GPUs, which copy straight out of it.
enum Buffer {
    Pinned(Pinned),
    Plain(MmapMut),
}

impl Buffer {
    /// `held`, or one in its place when it holds less than `len` bytes: pinned with `gpu`'s driver
    /// when there is one.
    fn of<'b>(
        held: &'b mut Option<Self>,
        len: usize,
        gpu: Option<&Gpu>,
    ) -> Result<&'b mut Self, ReadError> {
        let fits = held.as_mut().map(Self::bytes).transpose()?;
        if fits.is_none_or(|bytes| bytes.len() < len) {
            // The memory of the one before is free for this.
            *held = None;
        }
        match held {
            Some(buffer) => Ok(buffer),
            empty => Ok(empty.insert(match gpu {
                Some(gpu) => Self::Pinned(gpu.pinned(len).map_err(ReadError::Gpu)?),
                None => Self::Plain(MmapMut::map_anon(len).map_err(ReadError::Memory)?),
            })),
        }
    }

    fn bytes(&mut self) -> Result<&mut [u8], ReadError> {
        match self {
            Self::Pinned(pinned) => pinned.bytes().map_err(ReadError::Gpu),
            Self::Plain(memory) => Ok(memory),
        }
    }
}

/// Copies that GPUs make out of bytes of the host, all done once this is dropped.
#[derive(Default)]
struct Copying<'b> {
    gpus: Vec<&'b Gpu>,
    bytes: PhantomData<&'b [u8]>,
}

impl<'b> Copying<'b> {
    /// Queues a copy of `bytes` into `copy`, from its byte `at` on.
    fn queue(
        &mut self,
        gpu: &'b Gpu,
        copy: &Mutex<GpuMatrix>,
        bytes: &'b [u8],
        at: usize,
    ) -> Result<(), GpuError> {
        if !self.gpus.iter().any(|known| ptr::eq(*known, gpu)) {
            self.gpus.push(gpu);
        }
        let mut copy = copy.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the bytes stay as they are while this borrows them, and it drops only once the
        // GPU is past their copies.
        unsafe { gpu.copy_part(bytes, &mut copy, at) }
    }

    /// Waits for the copies, and for nothing that others queue meanwhile.
    fn finish(mut self) -> Result<(), GpuError> {
        let marks = (self.gpus.iter())
            .map(|gpu| gpu.mark())
            .collect::<Result<Vec<_>, _>>()?;
        for mark in marks {
            mark.wait()?;
        }
        self.gpus.clear();
        Ok(())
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
