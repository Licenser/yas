//! Matrices read into memory the process owns: read from the disk once, multiplied from memory.

#[cfg(test)]
mod tests;

use super::{Layout, Matrix};
use crate::gpu::Locked;
use crate::host;
use crate::probes;
use crate::quant::WeightType;
use memmap2::{Mmap, MmapMut};
use std::sync::{Arc, Once};
use std::{fmt, io};

/// A matrix whose rows are in memory the process owns, in a region it shares with the matrices
/// read in with it.
#[derive(Clone)]
pub struct Resident {
    layout: Layout,
    memory: Arc<Memory>,
    at: usize,
}

/// A region's bytes, page-locked for the GPUs while `_locked` holds; it drops first.
struct Memory {
    _locked: Option<Locked>,
    bytes: Mmap,
}

impl Resident {
    /// `matrix` copied into a region of its own.
    #[cfg(test)]
    #[must_use]
    pub fn copy(matrix: Matrix<'_>) -> Self {
        copied(&[matrix]).remove(0)
    }

    /// The bytes of the region it shares with the matrices read in with it, and where its own
    /// start there.
    #[must_use]
    pub fn in_region(&self) -> (&[u8], usize) {
        (&self.memory.bytes, self.at)
    }

    /// The matrix, its rows read from memory.
    #[must_use]
    pub fn matrix(&self) -> Matrix<'_> {
        let end = self.at + self.layout.rows * self.layout.row_bytes;
        Matrix {
            layout: self.layout,
            bytes: &self.memory.bytes[self.at..end],
        }
    }
}

impl fmt::Debug for Resident {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Resident").field(&self.matrix()).finish()
    }
}

/// Anonymous memory for matrices, one after another, which the caller fills before the matrices
/// are read from it.
pub struct Region {
    memory: MmapMut,
    layouts: Vec<Layout>,
    starts: Vec<usize>,
    total: usize,
}

impl Region {
    /// Room for `matrices`, one after another.
    ///
    /// # Errors
    ///
    /// [`io::Error`] when the memory cannot be mapped.
    pub fn new(matrices: &[Matrix<'_>]) -> io::Result<Self> {
        let mut total = 0;
        let starts = (matrices.iter())
            .map(|matrix| {
                let start = total;
                total += matrix.bytes.len();
                start
            })
            .collect();
        probes::read_in_start(matrices.len(), total);
        let memory = blank(total)?;
        Ok(Self {
            memory,
            layouts: matrices.iter().map(|matrix| matrix.layout).collect(),
            starts,
            total,
        })
    }

    /// Room for zeroed matrices of `shapes`, each a type with its rows and columns, one after
    /// another, for the GPU to copy matrices of those shapes into.
    ///
    /// # Errors
    ///
    /// [`io::Error`] when the memory cannot be mapped.
    ///
    /// # Panics
    ///
    /// When a shape is not one a matrix of its type can take.
    pub fn blank(shapes: &[(WeightType, usize, usize)]) -> io::Result<Self> {
        let length = |&(kind, rows, cols): &(WeightType, usize, usize)| {
            let layout = kind.ggml().layout().expect("a type of known layout");
            rows * cols / layout.block * layout.bytes
        };
        let lengths: Vec<usize> = shapes.iter().map(length).collect();
        let total = lengths.iter().sum();
        probes::read_in_start(shapes.len(), total);
        let memory = MmapMut::map_anon(total.max(1))?;
        let (mut layouts, mut starts, mut at) = (Vec::new(), Vec::new(), 0);
        for (&(kind, rows, cols), length) in shapes.iter().zip(lengths) {
            let dims = [cols as u64, rows as u64];
            let matrix = Matrix::new(kind.ggml(), &dims, &memory[at..at + length]);
            layouts.push(matrix.expect("a shape of its type").layout);
            starts.push(at);
            at += length;
        }
        Ok(Self {
            memory,
            layouts,
            starts,
            total,
        })
    }

    /// Where the bytes of matrix `index` start in the region.
    #[cfg(test)]
    fn start(&self, index: usize) -> usize {
        self.starts[index]
    }

    /// The region's bytes, those of one matrix after another, for the caller to fill.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.memory[..self.total]
    }

    /// The matrices, their bytes read-only from here on and locked in memory: by `locked`, which
    /// the region keeps, or else where the process's limit allows.
    ///
    /// # Errors
    ///
    /// [`io::Error`] when the memory cannot be made read-only.
    pub fn seal(self, locked: Option<Locked>) -> io::Result<Vec<Resident>> {
        let memory = self.memory.make_read_only()?;
        if locked.is_none()
            && let Err(error) = memory.lock()
        {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    %error,
                    "weights cannot be locked in memory, so the kernel may swap them out; \
                     RLIMIT_MEMLOCK must hold the weights the CPU multiplies"
                );
            });
        }
        let memory = Arc::new(Memory {
            _locked: locked,
            bytes: memory,
        });
        probes::read_in_done(self.total);
        let residents = self.layouts.into_iter().zip(self.starts);
        Ok(residents
            .map(|(layout, at)| Resident {
                layout,
                memory: Arc::clone(&memory),
                at,
            })
            .collect())
    }
}

/// `total` bytes of zeroed memory for weights, spread over the machine's memory nodes.
fn blank(total: usize) -> io::Result<MmapMut> {
    // A mapping holds at least a byte.
    let mut memory = MmapMut::map_anon(total.max(1))?;
    host::spread(&mut memory);
    Ok(memory)
}

/// `matrices` copied into one region.
#[cfg(test)]
fn copied(matrices: &[Matrix<'_>]) -> Vec<Resident> {
    let mut region = Region::new(matrices).unwrap();
    for (index, matrix) in matrices.iter().enumerate() {
        let start = region.start(index);
        region.bytes_mut()[start..start + matrix.bytes.len()].copy_from_slice(matrix.bytes);
    }
    region.seal(None).unwrap()
}
