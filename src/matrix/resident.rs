//! Matrices read into memory the process owns: read from the disk once, multiplied from memory.

#[cfg(feature = "share-weights")]
mod shared;
#[cfg(test)]
mod tests;

use super::{Layout, Matrix};
use crate::gpu::{Bytes, Locked};
use crate::host;
use crate::model_files::Order;
use crate::probes;
use memmap2::{Mmap, MmapMut};
use std::ops::Range;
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
    ///
    /// # Panics
    ///
    /// When there is no memory for it.
    #[must_use]
    pub fn copy(matrix: Matrix<'_>) -> Self {
        copied(&[matrix]).remove(0)
    }

    /// The matrix, its rows read from memory.
    #[must_use]
    pub fn matrix(&self) -> Matrix<'_> {
        Matrix {
            layout: self.layout,
            bytes: &self.memory.bytes[self.at()],
            order: Order::Blocks,
        }
    }

    /// Where its bytes lie in the region.
    fn at(&self) -> Range<usize> {
        self.at..self.at + self.layout.rows * self.layout.row_bytes
    }
}

impl fmt::Debug for Resident {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Resident").field(&self.matrix()).finish()
    }
}

/// A range of the memory of matrices read in, for matrices back to back, which others may take over.
#[derive(Clone)]
pub struct Space {
    memory: Arc<Memory>,
    at: Range<usize>,
}

impl Space {
    /// The space `matrices` fill, which lie back to back in one region.
    ///
    /// # Panics
    ///
    /// When they lie apart.
    #[must_use]
    pub fn of<'m>(matrices: impl IntoIterator<Item = &'m Resident>) -> Self {
        let mut matrices = matrices.into_iter().peekable();
        let first = *matrices.peek().expect("a matrix");
        let (memory, start) = (&first.memory, first.at);
        let end = matrices.fold(start, |end, matrix| {
            let follows = Arc::ptr_eq(&matrix.memory, memory) && matrix.at == end;
            assert!(follows, "matrices back to back");
            matrix.at().end
        });
        Self {
            memory: Arc::clone(memory),
            at: start..end,
        }
    }

    /// The bytes matrices in it may take.
    #[must_use]
    pub fn size(&self) -> Bytes {
        Bytes(self.at.len())
    }

    /// Matrices like those of `like` in it, back to back from its start, of the bytes that lie there.
    ///
    /// # Panics
    ///
    /// When they take more bytes than it has.
    pub fn matrices<'s, 'm, 'b: 'm>(
        &'s self,
        like: impl IntoIterator<Item = &'m Matrix<'b>>,
    ) -> impl Iterator<Item = Matrix<'s>> {
        let mut rest = &self.memory.bytes[self.at.clone()];
        like.into_iter().map(move |matrix| {
            let (bytes, after) = rest
                .split_at_checked(matrix.bytes.len())
                .expect("matrices the space holds");
            rest = after;
            Matrix {
                layout: matrix.layout,
                bytes,
                order: Order::Blocks,
            }
        })
    }

    /// The bytes of the region it is part of, and where it starts there.
    #[must_use]
    pub fn in_region(&self) -> (&[u8], usize) {
        (&self.memory.bytes, self.at.start)
    }
}

impl fmt::Debug for Space {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (f.debug_struct("Space").field("at", &self.at)).finish_non_exhaustive()
    }
}

/// Anonymous memory for matrices, one after another, which the caller fills before the matrices
/// are read from it.
pub struct Region {
    memory: MmapMut,
    /// Why its pages are not locked as they are written, if they are not.
    unlocked: Option<io::Error>,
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
        let mut memory = blank(total)?;
        let unlocked = host::lock_as_written(&mut memory).err();
        Ok(Self {
            memory,
            unlocked,
            layouts: matrices.iter().map(|matrix| matrix.layout).collect(),
            starts,
            total,
        })
    }

    /// Where the bytes of matrix `index` start in the region.
    fn start(&self, index: usize) -> usize {
        self.starts[index]
    }

    /// The region's bytes, those of one matrix after another, for the caller to fill.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.memory[..self.total]
    }

    /// The matrices, their bytes read-only from here on. The region keeps `locked`, and warns where the
    /// kernel may look through them for pages to swap out.
    ///
    /// # Errors
    ///
    /// [`io::Error`] when the memory cannot be made read-only.
    pub fn seal(self, locked: Option<Locked>) -> io::Result<Vec<Resident>> {
        let memory = self.memory.make_read_only()?;
        if let Some(error) = self.unlocked.filter(|_| host::swaps()) {
            static WARNED: Once = Once::new();
            let harm = if locked.as_ref().is_some_and(Locked::pins) {
                "search them for pages to swap out, which can stall the machine once memory runs short"
            } else {
                "swap them out"
            };
            WARNED.call_once(|| {
                tracing::warn!(
                    %error,
                    "the weights in memory cannot be locked, so the kernel may {harm}: turn swap off, \
                     or raise the limit on locked memory (RLIMIT_MEMLOCK) above their size"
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
fn copied(matrices: &[Matrix<'_>]) -> Vec<Resident> {
    let mut region = Region::new(matrices).expect("memory for matrices");
    for (index, matrix) in matrices.iter().enumerate() {
        let start = region.start(index);
        matrix.write_blocks(&mut region.bytes_mut()[start..start + matrix.bytes.len()]);
    }
    region.seal(None).expect("memory for matrices")
}
