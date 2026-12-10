//! Where each of a model's matrices goes, decided before any is read: memory or GPU memory is
//! taken for every matrix, then each is read from the model's files to its place.

#[cfg(test)]
mod tests;

use crate::gguf::Gguf;
use crate::gpu::{Gpu, GpuError, GpuMatrix};
use crate::matrix::{self, Matrix};
use crate::weights::Weights;
use std::io;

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
    #[error("cannot read the weights into memory: {0}")]
    Memory(#[source] io::Error),
    #[error("cannot read the weights onto the GPU: {0}")]
    Gpu(#[source] GpuError),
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
        Ok(self.slot(Slot::Gpu(gpu, matrix, copy)))
    }

    fn slot(&mut self, slot: Slot<'a>) -> Planned {
        self.slots.push(slot);
        Planned(self.slots.len() - 1)
    }

    /// Reads every matrix to its place, those in memory into one region.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when a matrix cannot be read from the model's files to its place.
    pub fn read(self) -> Result<Placed<'a>, ReadError> {
        let gguf = self.gguf;
        let in_memory: Vec<Matrix<'a>> = (self.slots.iter())
            .filter_map(|slot| match slot {
                Slot::Memory(matrix) => Some(*matrix),
                Slot::Gpu(..) => None,
            })
            .collect();
        let mut residents = matrix::read_in(gguf, &in_memory)
            .map_err(ReadError::Memory)?
            .into_iter();
        let weights = self.slots.into_iter().map(|slot| match slot {
            Slot::Memory(_) => Ok(residents.next().map(Weights::Host)),
            Slot::Gpu(gpu, matrix, mut copy) => {
                gpu.read_into(gguf, &matrix, &mut copy)
                    .map_err(ReadError::Gpu)?;
                Ok(Some(Weights::Gpu(gpu, copy)))
            }
        });
        Ok(Placed {
            weights: weights.collect::<Result<_, _>>()?,
        })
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
