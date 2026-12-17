//! Where each of a model's matrices goes, decided before any is read: memory or GPU memory is
//! taken for every matrix, then the model's files are read once, each matrix to its place.

mod stream;
#[cfg(test)]
mod tests;

use crate::gguf::Gguf;
use crate::gpu::{self, Bytes, Gpu, GpuError, GpuMatrix, Pinned};
use crate::matrix::{Matrix, Region};
use crate::progress::{LoadProgress, Phase};
use crate::weights::Weights;
use memmap2::MmapMut;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::{io, mem, ptr};
use stream::{Part, Piece, Reads, Sizes};

pub use stream::Readers;

/// Bytes a worker copies into memory at a time.
const PIECE: usize = 2 << 20;

/// The places of a model's matrices, each taken before any is read.
pub struct Plan<'a> {
    gguf: &'a Gguf,
    slots: Vec<Slot<'a>>,
}

/// A matrix of the model's files and the place it is read to.
enum Slot<'a> {
    Memory(Matrix<'a>),
    Gpu(&'a Gpu, Matrix<'a>, GpuMatrix),
}

/// A matrix's place in a [`Plan`], which gives its weights once they are read.
#[derive(Clone, Copy, Debug)]
pub struct Planned(usize);

/// The weights a [`Plan`] read, each taken once by its [`Planned`].
pub struct Placed<'a> {
    weights: Vec<Option<Weights<'a>>>,
}

/// Why the weights a plan placed cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("cannot read {path}: {source}")]
    File {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("a matrix lies outside the model's files")]
    Outside,
    #[error("cannot map memory for the weights: {0}")]
    Memory(#[source] io::Error),
    #[error("cannot copy the weights onto the GPU: {0}")]
    Gpu(#[source] GpuError),
}

/// Where the parts of a matrix go as they are read.
enum Target<'s> {
    /// Into the region of matrices in memory, from its byte on.
    Memory(usize),
    Gpu(&'s Gpu, &'s mut GpuMatrix),
}

/// How a plan reads the model's files: with how many readers, telling whom how far it has come.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading<'p> {
    pub readers: Readers,
    pub progress: Option<&'p LoadProgress>,
}

impl From<Readers> for Reading<'_> {
    fn from(readers: Readers) -> Self {
        Self {
            readers,
            progress: None,
        }
    }
}

/// Memory the files are read into: pinned when the plan has GPUs, which copy straight out of it.
enum Buffer {
    Pinned(Pinned),
    Plain(MmapMut),
}

impl<'a> Plan<'a> {
    /// A plan for matrices of `gguf`'s files.
    #[must_use]
    pub fn new(gguf: &'a Gguf) -> Self {
        Self {
            gguf,
            slots: Vec::new(),
        }
    }

    /// Places `matrix` in memory.
    pub fn memory(&mut self, matrix: Matrix<'a>) -> Planned {
        self.slot(Slot::Memory(matrix))
    }

    /// Places `matrix` on `gpu`, whose memory it takes now.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub fn gpu(&mut self, gpu: &'a Gpu, matrix: Matrix<'a>) -> Result<Planned, GpuError> {
        let copy = gpu.reserve(&matrix)?;
        Ok(self.gpu_in(gpu, matrix, copy))
    }

    /// Places `matrix` on `gpu` in `copy`, GPU memory taken for it.
    pub fn gpu_in(&mut self, gpu: &'a Gpu, matrix: Matrix<'a>, copy: GpuMatrix) -> Planned {
        self.slot(Slot::Gpu(gpu, matrix, copy))
    }

    /// Bytes of the matrices placed in memory, which [`Plan::read`] locks for the GPUs.
    #[must_use]
    pub fn in_memory(&self) -> Bytes {
        let bytes = |slot: &Slot| match slot {
            Slot::Memory(matrix) => matrix.bytes().len(),
            Slot::Gpu(..) => 0,
        };
        Bytes(self.slots.iter().map(bytes).sum())
    }

    fn slot(&mut self, slot: Slot<'a>) -> Planned {
        self.slots.push(slot);
        Planned(self.slots.len() - 1)
    }

    /// Reads the model's files once, front to back, as `reading` says, each matrix to its place;
    /// those in memory into one region.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when a matrix cannot be read from the model's files to its place.
    pub fn read<'p>(self, reading: impl Into<Reading<'p>>) -> Result<Placed<'a>, ReadError> {
        gpu::tell_general(self.slots.iter().filter_map(|slot| match slot {
            Slot::Gpu(gpu, _, copy) => gpu.general_products(copy),
            Slot::Memory(_) => None,
        }));
        self.read_with(Sizes::LOAD, reading.into())
    }

    fn read_with(self, sizes: Sizes, reading: Reading) -> Result<Placed<'a>, ReadError> {
        let Reading { readers, progress } = reading;
        let to_memory = self.in_memory();
        let Self { gguf, mut slots } = self;
        let pieces = (slots.iter())
            .map(|slot| {
                let bytes = slot.matrix().bytes();
                let from = gguf.locate(bytes).ok_or(ReadError::Outside)?;
                Ok(Piece {
                    from,
                    len: bytes.len(),
                })
            })
            .collect::<Result<Vec<_>, ReadError>>()?;
        let mut gpus: Vec<&Gpu> = Vec::new();
        for slot in &slots {
            if let Slot::Gpu(gpu, ..) = slot
                && !gpus.iter().any(|known| ptr::eq(*known, *gpu))
            {
                gpus.push(gpu);
            }
        }
        let in_memory: Vec<Matrix<'a>> = slots.iter().filter_map(Slot::in_memory).collect();
        let mut region = Region::new(&in_memory).map_err(ReadError::Memory)?;
        let pinning = gpus.first().copied();
        let reads = Reads::new(&pieces, sizes);
        // A buffer a reader, and one more whose parts go to their places meanwhile.
        let mut buffers = (0..=readers.0.get())
            .map(|_| Buffer::new(pinning, reads.buffer()))
            .collect::<Result<Vec<_>, _>>()?;
        let bytes = (buffers.iter_mut())
            .map(Buffer::bytes)
            .collect::<Result<Vec<_>, _>>()?;
        let mut in_memory = 0;
        let mut targets: Vec<Target> = (slots.iter_mut())
            .map(|slot| match slot {
                Slot::Memory(_) => {
                    in_memory += 1;
                    Target::Memory(region.start(in_memory - 1))
                }
                Slot::Gpu(gpu, _, copy) => Target::Gpu(gpu, copy),
            })
            .collect();
        let paths: Vec<&Path> = gguf.paths().collect();
        if let Some(progress) = progress {
            let to_gpus = pieces.iter().map(|piece| piece.len).sum::<usize>() - to_memory.0;
            progress.expect(to_memory, Bytes(to_gpus));
            progress.enter(Phase::Reading);
        }
        reads.stream(&paths, readers, bytes, |parts| {
            deliver(parts, region.bytes_mut(), &mut targets, &gpus, progress)
        })?;
        drop(targets);
        let bytes = region.bytes_mut();
        let locked = (pinning.filter(|_| !bytes.is_empty()))
            .map(|gpu| {
                if let Some(progress) = progress {
                    progress.enter(Phase::Locking);
                }
                gpu.lock(bytes)
            })
            .transpose()
            .map_err(ReadError::Gpu)?;
        let mut residents = (region.seal(locked).map_err(ReadError::Memory)?).into_iter();
        let weights = (slots.into_iter())
            .map(|slot| match slot {
                Slot::Memory(_) => residents.next().map(Weights::Host),
                Slot::Gpu(gpu, _, copy) => Some(Weights::Gpu(gpu, copy)),
            })
            .collect();
        Ok(Placed { weights })
    }
}

impl<'a> Slot<'a> {
    fn matrix(&self) -> &Matrix<'a> {
        match self {
            Self::Memory(matrix) | Self::Gpu(_, matrix, _) => matrix,
        }
    }

    fn in_memory(&self) -> Option<Matrix<'a>> {
        match self {
            Self::Memory(matrix) => Some(*matrix),
            Self::Gpu(..) => None,
        }
    }
}

impl Buffer {
    /// `len` bytes, pinned with `gpu`'s driver when there is one.
    fn new(gpu: Option<&Gpu>, len: usize) -> Result<Self, ReadError> {
        match gpu {
            Some(gpu) => gpu.pinned(len).map(Self::Pinned).map_err(ReadError::Gpu),
            None => MmapMut::map_anon(len)
                .map(Self::Plain)
                .map_err(ReadError::Memory),
        }
    }

    fn bytes(&mut self) -> Result<&mut [u8], ReadError> {
        match self {
            Self::Pinned(pinned) => pinned.bytes().map_err(ReadError::Gpu),
            Self::Plain(memory) => Ok(memory),
        }
    }
}

/// Copies `parts` to their `targets`: into `region` for matrices in memory, by the workers of the
/// global pool; onto the GPUs for the rest, all of whose copies it waits for before it returns;
/// tells `progress` the bytes placed.
fn deliver(
    parts: &[Part<'_>],
    region: &mut [u8],
    targets: &mut [Target<'_>],
    gpus: &[&Gpu],
    progress: Option<&LoadProgress>,
) -> Result<(), ReadError> {
    let mut queued = Ok(());
    let mut copies = Vec::with_capacity(parts.len());
    let mut on_gpus = 0;
    for part in parts {
        match &mut targets[part.piece] {
            Target::Memory(start) => copies.push((*start + part.at, part.bytes)),
            Target::Gpu(gpu, copy) if queued.is_ok() => {
                // SAFETY: the stream keeps the part's bytes until this returns, after every GPU
                // has synchronized.
                queued = unsafe { gpu.copy_part(part.bytes, copy, part.at) };
                on_gpus += part.bytes.len();
            }
            Target::Gpu(..) => {}
        }
    }
    let in_memory: usize = copies.iter().map(|(_, bytes)| bytes.len()).sum();
    copy_into(region, copies);
    if let Some(progress) = progress {
        progress.in_memory(Bytes(in_memory));
    }
    let mut synchronized = Ok(());
    for gpu in gpus {
        let done = gpu.synchronize();
        if synchronized.is_ok() {
            synchronized = done;
        }
    }
    let placed = queued.and(synchronized).map_err(ReadError::Gpu);
    if let (Ok(()), Some(progress)) = (&placed, progress) {
        progress.on_gpus(Bytes(on_gpus));
    }
    placed
}

/// Copies the bytes of each of `copies` into `region` from the byte it gives on, by the workers of
/// the global pool.
fn copy_into(region: &mut [u8], mut copies: Vec<(usize, &[u8])>) {
    copies.sort_unstable_by_key(|&(at, _)| at);
    let (mut rest, mut done) = (region, 0);
    let mut pairs = Vec::with_capacity(copies.len());
    for (at, bytes) in copies {
        let (_, tail) = mem::take(&mut rest).split_at_mut(at - done);
        let (to, tail) = tail.split_at_mut(bytes.len());
        pairs.push((to, bytes));
        (rest, done) = (tail, at + bytes.len());
    }
    pairs.into_par_iter().for_each(|(to, from)| {
        let pieces = to.par_chunks_mut(PIECE).zip(from.par_chunks(PIECE));
        pieces.for_each(|(to, from)| to.copy_from_slice(from));
    });
}

impl<'a> Placed<'a> {
    /// The weights read to the place `planned` took.
    ///
    /// # Panics
    ///
    /// When they were taken before.
    pub fn take(&mut self, planned: Planned) -> Weights<'a> {
        self.weights[planned.0]
            .take()
            .expect("planned weights are taken once")
    }
}
