//! Where each of a model's matrices goes, decided before any is read: memory or GPU memory is
//! taken for every matrix, then the model's files are read once, each matrix to its place.

mod cursor;
mod pace;
#[cfg(feature = "share-weights")]
mod shared;
mod stream;
#[cfg(test)]
mod tests;

use crate::gpu::{self, Bytes, Gpu, GpuError, GpuMatrix, Ordinal};
use crate::host;
use crate::matrix::{Matrix, Region, Resident};
use crate::model_files::ModelFiles;
use crate::progress::{LoadProgress, Phase};
use crate::timings::count;
use crate::weights::Weights;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use std::{io, mem};

use cursor::{Piece, Sizes};
use stream::{Place, Readers, Stream};

/// The places of a model's matrices, each taken before any is read.
pub struct Plan<'a> {
    files: &'a ModelFiles,
    slots: Vec<Slot<'a>>,
    /// The experts whose matrices lie back to back in shared memory.
    #[cfg(feature = "share-weights")]
    joined: shared::Joined,
    /// A GPU the memory is locked for, besides those that matrices are placed on.
    locks: Option<&'a Gpu>,
    /// What counts the read in place of the load's progress, where that is not to.
    apart: Option<LoadProgress>,
    /// Whether the progress was told what the read brings.
    expected: bool,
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
    copies: Vec<CopyTime>,
}

/// What GPU `gpu` took to copy a matrix of `bytes` from memory, beside the reads of the files.
#[derive(Clone, Copy, Debug)]
pub struct CopyTime {
    pub gpu: Ordinal,
    pub bytes: Bytes,
    pub took: Duration,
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
        "the weights to keep in memory take {:.1} GiB and {:.1} GiB are free: free some, or place \
         more on GPUs",
        gibibytes(*.needed),
        gibibytes(*.free)
    )]
    Room { needed: Bytes, free: Bytes },
    #[error("cannot map memory for the weights: {0}")]
    Memory(#[source] io::Error),
    #[cfg(feature = "share-weights")]
    #[error(transparent)]
    Shared(#[from] crate::shared::SharedError),
    #[error("cannot copy the weights onto the GPU: {0}")]
    Gpu(#[source] GpuError),
}

impl<'a> Plan<'a> {
    /// A plan for matrices of `files`.
    #[must_use]
    pub fn new(files: &'a ModelFiles) -> Self {
        Self {
            files,
            slots: Vec::new(),
            #[cfg(feature = "share-weights")]
            joined: shared::Joined::default(),
            locks: None,
            apart: None,
            expected: false,
        }
    }

    /// Has the read stay out of the load's progress, as one of weights that go elsewhere from their places.
    pub fn apart(&mut self) {
        self.apart = Some(LoadProgress::default());
    }

    /// Has the memory locked for `gpu`, which is to copy matrices from it and to it.
    pub fn lock_for(&mut self, gpu: &'a Gpu) {
        self.locks = Some(gpu);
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
            Slot::Memory(matrix) => matrix.size().0,
            Slot::Gpu(..) => 0,
        };
        Bytes(self.slots.iter().map(bytes).sum())
    }

    fn slot(&mut self, slot: Slot<'a>) -> Planned {
        self.slots.push(slot);
        Planned(self.slots.len() - 1)
    }

    /// Reads the model's files once, front to back, each matrix to its place, those in memory into
    /// one region, and tells the files' progress how far it has come. Files whose weights
    /// [stay unread](ModelFiles::leave_unread) leave zeros in each place.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when the matrices for memory do not fit in what is free, or one cannot be read
    /// from the model's files to its place.
    pub fn read(self) -> Result<Placed<'a>, ReadError> {
        gpu::tell_general(self.slots.iter().filter_map(|slot| match slot {
            Slot::Gpu(gpu, _, copy) => {
                gpu.general_products(&copy.lock().unwrap_or_else(PoisonError::into_inner))
            }
            Slot::Memory(_) => None,
        }));
        self.read_with(Sizes::FIRST, Readers::FIRST)
    }

    /// Tells the files' progress what the read is to bring, for one that others come before. A read that is to fail for
    /// what it brings tells so itself.
    pub fn expect(&mut self) {
        // By way of shared memory, only the read finds what that lacks.
        #[cfg(feature = "share-weights")]
        if self.files.share().is_some() {
            return;
        }
        if let (false, Ok(pieces)) = (self.expected, self.pieces()) {
            self.expected = true;
            let to_gpus = self.slots.iter().filter_map(Slot::to_gpu);
            let read = distinct(&pieces);
            self.progress().expect(read, self.in_memory(), to_gpus);
        }
    }

    fn progress(&self) -> &LoadProgress {
        self.apart.as_ref().unwrap_or(self.files.progress())
    }

    /// Where the parts of each slot's matrix lie in the model's files, a slot's after another's.
    fn pieces(&self) -> Result<Vec<Piece>, ReadError> {
        let matrices = self.slots.iter().map(Slot::matrix);
        let parts = matrices.flat_map(|matrix| matrix.parts().map(|part| (part, matrix.order())));
        let pieces = parts.map(|(part, order)| {
            let from = self.files.locate(part).ok_or(ReadError::Outside)?;
            let len = part.len();
            Ok(Piece { from, len, order })
        });
        pieces.collect()
    }

    /// The places of the matrices, all of them zeros.
    fn blank(self) -> Result<Placed<'a>, ReadError> {
        let in_memory: Vec<Matrix<'a>> = self.slots.iter().filter_map(Slot::in_memory).collect();
        let region = Region::new(&in_memory).map_err(ReadError::Memory)?;
        let residents = region.seal(None).map_err(ReadError::Memory)?;
        Ok(Placed::of(self.slots, residents, Vec::new()))
    }

    fn read_with(mut self, sizes: Sizes, readers: Readers) -> Result<Placed<'a>, ReadError> {
        if self.files.stays_unread() {
            return self.blank();
        }
        #[cfg(feature = "share-weights")]
        if let Some(share) = self.files.share() {
            return self.read_shared(share, sizes, readers);
        }
        self.expect();
        let to_memory = self.in_memory();
        let pieces = self.pieces()?;
        let Self {
            files,
            slots,
            locks,
            apart,
            ..
        } = self;
        let free = host::lockable();
        fits(to_memory, free)?;
        let in_memory: Vec<Matrix<'a>> = slots.iter().filter_map(Slot::in_memory).collect();
        let mut region = Region::new(&in_memory).map_err(ReadError::Memory)?;
        let mut rest = region.bytes_mut();
        let mut places = Vec::with_capacity(pieces.len());
        let mut next = pieces.iter();
        for slot in &slots {
            let own = next.by_ref().take(slot.matrix().parts().count());
            match slot {
                Slot::Memory(_) => places.extend(own.map(|piece| {
                    let (place, after) = mem::take(&mut rest).split_at_mut(piece.placed());
                    rest = after;
                    Place::Memory(place)
                })),
                Slot::Gpu(gpu, _, copy) => places.extend(own.scan(0, |end, piece| {
                    let start = mem::replace(end, *end + piece.placed());
                    Some(Place::Gpu(gpu, copy, start))
                })),
            }
        }
        let progress = apart.as_ref().unwrap_or(files.progress());
        let all = pieces.iter().map(|piece| piece.len).sum();
        let copied = distinct(&pieces);
        progress.enter(Phase::Reading);
        let paths = files.paths().collect();
        let how = (sizes, readers, buffers(Bytes(all), to_memory, free));
        let (timed, speeds) = Stream::new(paths, pieces, places, how, progress).run()?;
        progress.read_at(speeds);
        files.copied(copied);
        let pinning = locks.or_else(|| slots.iter().find_map(Slot::on_gpu));
        let bytes = region.bytes_mut();
        let locked = (pinning.filter(|_| !bytes.is_empty()))
            .map(|gpu| {
                progress.enter(Phase::Locking);
                gpu.lock(bytes)
            })
            .transpose()
            .map_err(ReadError::Gpu)?;
        let residents = region.seal(locked).map_err(ReadError::Memory)?;
        Ok(Placed::of(slots, residents, timed))
    }
}

/// The bytes of the files that `pieces` hold, one that goes to two places counted once.
fn distinct<'p>(pieces: impl IntoIterator<Item = &'p Piece>) -> Bytes {
    let once: BTreeMap<_, _> = pieces
        .into_iter()
        .map(|piece| (piece.from, piece.len))
        .collect();
    Bytes(once.values().sum())
}

/// Whether the weights for memory, which are not to be swapped out, fit in what is `free`, where the
/// system tells it.
fn fits(needed: Bytes, free: Option<Bytes>) -> Result<(), ReadError> {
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

    /// The GPU that the matrix goes to, and its bytes.
    fn to_gpu(&self) -> Option<(Ordinal, Bytes)> {
        let bytes = self.matrix().size();
        self.on_gpu().map(|gpu| (gpu.ordinal(), bytes))
    }

    fn on_gpu(&self) -> Option<&'a Gpu> {
        match self {
            Self::Memory(_) => None,
            Self::Gpu(gpu, ..) => Some(gpu),
        }
    }
}

impl<'a> Placed<'a> {
    /// The weights read to `slots`, those in memory being `residents` in turn, and what `copies` took.
    fn of(slots: Vec<Slot<'a>>, residents: Vec<Resident>, copies: Vec<CopyTime>) -> Self {
        let mut residents = residents.into_iter();
        let weights = (slots.into_iter())
            .map(|slot| match slot {
                Slot::Memory(_) => residents.next().map(Weights::Host),
                Slot::Gpu(gpu, _, copy) => {
                    let copy = copy.into_inner().unwrap_or_else(PoisonError::into_inner);
                    Some(Weights::Gpu(gpu, copy))
                }
            })
            .collect();
        Self { weights, copies }
    }

    /// What some of the matrices' copies to GPUs took, one of each read at most, in their order.
    #[must_use]
    pub fn copies(&self) -> &[CopyTime] {
        &self.copies
    }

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
