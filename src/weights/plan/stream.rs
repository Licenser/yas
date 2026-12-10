//! Reads the pieces of a model's files a plan places in one pass: file after file, front to back,
//! in large unbuffered reads shared among readers, while the pieces read before go to their places.

#[cfg(test)]
mod tests;

use super::ReadError;
use crate::gguf::Location;
use std::fs::{File, OpenOptions};
use std::io;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, mpsc};
use std::thread;

/// What unbuffered reads align their offsets, lengths and memory to.
pub const ALIGN: usize = 4096;

/// How the files are read: in reads of up to `chunk` bytes, through gaps of up to `gap` bytes
/// between pieces.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub chunk: usize,
    pub gap: usize,
}

impl Sizes {
    /// The sizes a model loads with.
    pub const LOAD: Self = Self {
        chunk: 128 << 20,
        gap: 16 << 20,
    };
}

/// How many threads read the model's files at once, each its own run of the reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readers(pub NonZeroUsize);

impl Default for Readers {
    fn default() -> Self {
        Self(const { NonZeroUsize::new(4).unwrap() })
    }
}

/// The reads that bring pieces of the model's files in, in one pass.
pub struct Reads<'p> {
    pieces: &'p [Piece],
    order: Vec<usize>,
    chunks: Vec<Chunk>,
}

/// Bytes of one of the model's files that go to one place.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub from: Location,
    pub len: usize,
}

/// Bytes of piece `piece`, from its byte `at` on.
#[derive(Debug)]
pub struct Part<'b> {
    pub piece: usize,
    pub at: usize,
    pub bytes: &'b [u8],
}

/// One read: `len` bytes of file `file` from `at` on, which holds parts of the pieces at
/// `pieces` in their order in the files.
#[derive(Clone, Debug, PartialEq)]
struct Chunk {
    file: usize,
    at: u64,
    len: usize,
    pieces: Range<usize>,
}

impl<'p> Reads<'p> {
    /// The reads of `pieces`, in `sizes`.
    ///
    /// # Panics
    ///
    /// When `sizes.chunk` is not whole [`ALIGN`]s.
    #[must_use]
    pub fn new(pieces: &'p [Piece], sizes: Sizes) -> Self {
        assert!(
            sizes.chunk > 0 && sizes.chunk.is_multiple_of(ALIGN),
            "whole aligned chunks"
        );
        let order = order(pieces);
        let chunks = chunks(pieces, &order, sizes);
        Self {
            pieces,
            order,
            chunks,
        }
    }

    /// How long each buffer the reads go into must be: the longest read, and room to align it.
    #[must_use]
    pub fn buffer(&self) -> usize {
        self.longest() + ALIGN
    }

    fn longest(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.len).max().unwrap_or(0)
    }

    /// Reads the pieces from the files at `paths`, split among `readers`, each read into one of
    /// `buffers` while `deliver` is given the reads before; `deliver` gets each read's parts of
    /// the pieces, and keeps their bytes until it returns.
    ///
    /// # Errors
    ///
    /// [`ReadError::File`] when a file cannot be read, and what `deliver` fails with.
    ///
    /// # Panics
    ///
    /// When there is no buffer, or a buffer is shorter than [`Reads::buffer`].
    pub fn stream(
        &self,
        paths: &[&Path],
        readers: Readers,
        buffers: Vec<&mut [u8]>,
        mut deliver: impl FnMut(&[Part<'_>]) -> Result<(), ReadError>,
    ) -> Result<(), ReadError> {
        assert!(!buffers.is_empty(), "a buffer to read into");
        let longest = self.longest();
        let (free, freed) = mpsc::channel::<&mut [u8]>();
        let (full, filled) = mpsc::sync_channel(buffers.len());
        for buffer in buffers {
            assert!(buffer.len() >= self.buffer(), "a buffer holds a read");
            let skip = buffer.as_ptr().align_offset(ALIGN);
            free.send(&mut buffer[skip..skip + longest])
                .expect("the channel is open");
        }
        let (chunks, freed) = (&self.chunks, &Mutex::new(freed));
        thread::scope(|scope| {
            let readers: Vec<_> = (spans(chunks, readers.0.get()).into_iter())
                .map(|span| {
                    let full = full.clone();
                    thread::Builder::new()
                        .name("weights reader".to_owned())
                        .spawn_scoped(scope, move || read(paths, chunks, span, freed, &full))
                        .expect("a thread for a reader")
                })
                .collect();
            drop(full);
            let mut delivered = Ok(());
            for (chunk, buffer, read) in filled {
                let chunk = &chunks[chunk];
                delivered = match parts(self.pieces, &self.order, chunk, &buffer[..read]) {
                    Some(parts) => deliver(&parts),
                    None => Err(ReadError::File {
                        path: paths[chunk.file].to_owned(),
                        source: io::ErrorKind::UnexpectedEof.into(),
                    }),
                };
                if delivered.is_err() {
                    break;
                }
                // The readers take no more buffers once they have read their last chunks.
                free.send(buffer).ok();
            }
            drop(free);
            let read = (readers.into_iter())
                .map(|reader| reader.join().expect("a reader returns"))
                .fold(Ok(()), Result::and);
            read.and(delivered)
        })
    }
}

/// The runs of `chunks` each of `readers` reads: one after the other, in order, of about equal
/// bytes.
fn spans(chunks: &[Chunk], readers: usize) -> Vec<Range<usize>> {
    let total: usize = chunks.iter().map(|chunk| chunk.len).sum();
    let mut before = 0;
    let reader: Vec<usize> = (chunks.iter())
        .map(|chunk| {
            let reader = before * readers / total;
            before += chunk.len;
            reader
        })
        .collect();
    (0..readers)
        .map(|r| reader.partition_point(|&of| of < r)..reader.partition_point(|&of| of <= r))
        .collect()
}

/// Reads each chunk of `span` into a buffer from `freed`, then hands it on through `full` with the
/// chunk's index and how many bytes it holds; until the span ends or nobody takes them.
fn read<'b>(
    paths: &[&Path],
    chunks: &[Chunk],
    span: Range<usize>,
    freed: &Mutex<mpsc::Receiver<&'b mut [u8]>>,
    full: &mpsc::SyncSender<(usize, &'b mut [u8], usize)>,
) -> Result<(), ReadError> {
    let mut files: Vec<Option<File>> = paths.iter().map(|_| None).collect();
    for (index, chunk) in chunks[span.clone()].iter().enumerate() {
        let index = span.start + index;
        let Ok(buffer) = freed.lock().expect("no reader panics").recv() else {
            return Ok(());
        };
        let path = paths[chunk.file];
        let failed = |source| ReadError::File {
            path: path.to_owned(),
            source,
        };
        let file = match &mut files[chunk.file] {
            Some(file) => file,
            empty => empty.insert(unbuffered(path).map_err(failed)?),
        };
        let read = read_at(file, &mut buffer[..chunk.len], chunk.at).map_err(failed)?;
        if full.send((index, buffer, read)).is_err() {
            return Ok(());
        }
    }
    Ok(())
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

/// The pieces that hold bytes, by where they lie in the files.
fn order(pieces: &[Piece]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pieces.len()).filter(|&p| pieces[p].len > 0).collect();
    order.sort_unstable_by_key(|&piece| pieces[piece].from);
    order
}

/// The reads that cover the pieces `order` lists by where they lie: each run of pieces of a
/// file no further than `sizes.gap` apart or sharing an aligned block, aligned and cut into reads
/// of up to `sizes.chunk`.
fn chunks(pieces: &[Piece], order: &[usize], sizes: Sizes) -> Vec<Chunk> {
    let end = |piece: usize| pieces[piece].from.at + pieces[piece].len as u64;
    let mut chunks = Vec::new();
    let mut first = 0;
    while first < order.len() {
        let file = pieces[order[first]].from.file;
        let mut stop = end(order[first]);
        let mut next = first + 1;
        while let Some(&piece) = order.get(next) {
            let from = pieces[piece].from;
            let near = from.at <= stop + sizes.gap as u64;
            let sharing = down(from.at) < up(stop);
            if from.file != file || !(near || sharing) {
                break;
            }
            stop = stop.max(end(piece));
            next += 1;
        }
        let run = &order[first..next];
        let (start, stop) = (down(pieces[run[0]].from.at), up(stop));
        let mut done = 0;
        for at in (start..stop).step_by(sizes.chunk) {
            let len = (stop - at).min(sizes.chunk as u64);
            while done < run.len() && end(run[done]) <= at {
                done += 1;
            }
            let reached = run[done..].partition_point(|&piece| pieces[piece].from.at < at + len);
            chunks.push(Chunk {
                file,
                at,
                len: usize::try_from(len).expect("a chunk fits in memory"),
                pieces: first + done..first + done + reached,
            });
        }
        first = next;
    }
    chunks
}

/// `at` rounded down to an aligned offset.
fn down(at: u64) -> u64 {
    at - at % ALIGN as u64
}

/// `at` rounded up to an aligned offset.
fn up(at: u64) -> u64 {
    at.next_multiple_of(ALIGN as u64)
}

/// The parts of the pieces in `chunk` that `bytes`, read for it, holds; none when the file ended
/// before one of them.
fn parts<'b>(
    pieces: &[Piece],
    order: &[usize],
    chunk: &Chunk,
    bytes: &'b [u8],
) -> Option<Vec<Part<'b>>> {
    let chunk_end = chunk.at + chunk.len as u64;
    let mut parts = Vec::with_capacity(chunk.pieces.len());
    for &piece in &order[chunk.pieces.clone()] {
        let Piece { from, len } = pieces[piece];
        let start = from.at.max(chunk.at);
        let end = (from.at + len as u64).min(chunk_end);
        if start >= end {
            continue;
        }
        let at = usize::try_from(start - chunk.at).expect("inside the chunk");
        let len = usize::try_from(end - start).expect("inside the chunk");
        let bytes = bytes.get(at..at + len)?;
        let at = usize::try_from(start - from.at).expect("inside the piece");
        parts.push(Part { piece, at, bytes });
    }
    Some(parts)
}
