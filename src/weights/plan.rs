//! Where each of a model's matrices goes, decided before any is read: memory or GPU memory is
//! taken for every matrix, then the model's files are read once, each matrix to its place.

mod cursor;
mod pace;
mod stream;
#[cfg(test)]
mod tests;

use crate::gguf::Gguf;
use crate::gpu::{self, Bytes, Gpu, GpuError, GpuMatrix};
use crate::host;
use crate::matrix::{Matrix, Region};
use crate::progress::Phase;
use crate::timings::count;
use crate::weights::Weights;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::{io, mem};

use cursor::{Piece, Sizes};
use stream::{Place, Readers, Stream};

/// The places of a model's matrices, each taken before any is read.
pub struct Plan<'a> {
    gguf: &'a Gguf,
    slots: Vec<Slot<'a>>,
    /// A GPU the memory is locked for, besides those that matrices are placed on.
    locks: Option<&'a Gpu>,
    /// The most bytes the matrices in memory may take.
    most: Option<Bytes>,
}

/// A matrix of the model's files and the place it is read to.
enum Slot<'a> {
    Memory(Matrix<'a>),
    Gpu(&'a Gpu, Matrix<'a>, Mutex<GpuMatrix>),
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
    #[error(
        "the weights to keep in memory take {:.1} GiB and {:.1} GiB are free: free some, place more \
         on GPUs, or leave experts on disk with --memory-limit",
        gibibytes(*.needed),
        gibibytes(*.free)
    )]
    Room { needed: Bytes, free: Bytes },
    #[error(
        "the weights to keep in memory take {:.1} GiB and --memory-limit leaves them {:.1} GiB: allow \
         more, or place more on GPUs",
        gibibytes(*.needed),
        gibibytes(*.most)
    )]
    Most { needed: Bytes, most: Bytes },
    #[error("cannot map memory for the weights: {0}")]
    Memory(#[source] io::Error),
    #[error("cannot copy the weights onto the GPU: {0}")]
    Gpu(#[source] GpuError),
}

impl<'a> Plan<'a> {
    /// A plan for matrices of `gguf`'s files.
    #[must_use]
    pub fn new(gguf: &'a Gguf) -> Self {
        Self {
            gguf,
            slots: Vec::new(),
            locks: None,
            most: None,
        }
    }

    /// Has the memory locked for `gpu`, which is to copy matrices from it and to it.
    pub fn lock_for(&mut self, gpu: &'a Gpu) {
        self.locks = Some(gpu);
    }

    /// Has the matrices in memory take at most `most` bytes.
    pub fn keep_within(&mut self, most: Bytes) {
        self.most = Some(most);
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
        self.slot(Slot::Gpu(gpu, matrix, Mutex::new(copy)))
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

    /// Reads the model's files once, front to back, each matrix to its place, those in memory into
    /// one region, and tells the files' progress how far it has come.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when the matrices for memory do not fit in what is free or may be taken, or one
    /// cannot be read from the model's files to its place.
    pub fn read(self) -> Result<Placed<'a>, ReadError> {
        gpu::tell_general(self.slots.iter().filter_map(|slot| match slot {
            Slot::Gpu(gpu, _, copy) => {
                gpu.general_products(&copy.lock().unwrap_or_else(PoisonError::into_inner))
            }
            Slot::Memory(_) => None,
        }));
        self.read_with(Sizes::FIRST, Readers::FIRST)
    }

    fn read_with(self, sizes: Sizes, readers: Readers) -> Result<Placed<'a>, ReadError> {
        let to_memory = self.in_memory();
        let Self {
            gguf,
            slots,
            locks,
            most,
        } = self;
        let pieces = (slots.iter())
            .map(|slot| {
                let bytes = slot.matrix().bytes();
                let from = gguf.locate(bytes).ok_or(ReadError::Outside)?;
                let len = bytes.len();
                Ok(Piece { from, len })
            })
            .collect::<Result<Vec<_>, ReadError>>()?;
        let free = host::available();
        fits(to_memory, free, most)?;
        let in_memory: Vec<Matrix<'a>> = slots.iter().filter_map(Slot::in_memory).collect();
        let mut region = Region::new(&in_memory).map_err(ReadError::Memory)?;
        let mut rest = region.bytes_mut();
        let places = (slots.iter())
            .map(|slot| match slot {
                Slot::Memory(matrix) => {
                    let (place, after) = mem::take(&mut rest).split_at_mut(matrix.bytes().len());
                    rest = after;
                    Place::Memory(place)
                }
                Slot::Gpu(gpu, _, copy) => Place::Gpu(gpu, copy),
            })
            .collect();
        let progress = gguf.progress();
        let to_gpus = pieces.iter().map(|piece| piece.len).sum::<usize>() - to_memory.0;
        progress.expect(to_memory, Bytes(to_gpus));
        progress.enter(Phase::Reading);
        let paths = gguf.paths().collect();
        let how = (
            sizes,
            readers,
            buffers(Bytes(to_memory.0 + to_gpus), to_memory, free),
        );
        // A matrix that goes to two places is one of the files.
        let copied: BTreeMap<_, _> = (pieces.iter())
            .map(|piece| (piece.from, piece.len))
            .collect();
        Stream::new(paths, pieces, places, how, progress).run()?;
        gguf.copied(Bytes(copied.values().sum()));
        let pinning = locks.or_else(|| slots.iter().find_map(Slot::on_gpu));
        let bytes = region.bytes_mut();
        let locked = (pinning.filter(|_| !bytes.is_empty()))
            .map(|gpu| {
                progress.enter(Phase::Locking);
                gpu.lock(bytes)
            })
            .transpose()
            .map_err(ReadError::Gpu)?;
        let mut residents = (region.seal(locked).map_err(ReadError::Memory)?).into_iter();
        let weights = (slots.into_iter())
            .map(|slot| match slot {
                Slot::Memory(_) => residents.next().map(Weights::Host),
                Slot::Gpu(gpu, _, copy) => {
                    let copy = copy.into_inner().unwrap_or_else(PoisonError::into_inner);
                    Some(Weights::Gpu(gpu, copy))
                }
            })
            .collect();
        Ok(Placed { weights })
    }
}

/// Whether the weights for memory, which are not to be swapped out, fit in the `most` they may take
/// and in what is `free`, where the system tells it.
fn fits(needed: Bytes, free: Option<Bytes>, most: Option<Bytes>) -> Result<(), ReadError> {
    if let Some(most) = most.filter(|most| needed > *most) {
        return Err(ReadError::Most { needed, most });
    }
    match free {
        Some(free) if needed > free => Err(ReadError::Room { needed, free }),
        _ => Ok(()),
    }
}

/// Bytes that the buffers may take together: a share of what is read, as taking them costs time
/// too, and of the memory that the weights for it leave `free`.
fn buffers(reads: Bytes, to_memory: Bytes, free: Option<Bytes>) -> Bytes {
    let spare = free.map_or(0, |free| free.0.saturating_sub(to_memory.0));
    Bytes((reads.0 / 32).min(spare / 8))
}

/// `bytes` in GiB, to tell them.
fn gibibytes(bytes: Bytes) -> f64 {
    count(bytes.0) / f64::from(1 << 30)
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

    fn on_gpu(&self) -> Option<&'a Gpu> {
        match self {
            Self::Memory(_) => None,
            Self::Gpu(gpu, ..) => Some(gpu),
        }
    }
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
