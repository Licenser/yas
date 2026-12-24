//! Room in GPU memory for the matrices of one expert, which another expert's may take over.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, CopyMemory, Gpu, GpuError, GpuMatrix, MATRIX_ALIGN, Slice, timed_on};
use crate::matrix::Matrix;

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// A range of an allocation of GPU memory, for matrices back to back, each at a multiple of
/// [`MATRIX_ALIGN`], as copies of neighbours in memory lie.
#[derive(Clone)]
pub struct Slot {
    memory: Arc<Slice<u8>>,
    at: Range<usize>,
}

impl Slot {
    /// The bytes matrices of `sizes` take of a slot.
    #[must_use]
    pub fn span(sizes: impl IntoIterator<Item = Bytes>) -> Bytes {
        Bytes(
            (sizes.into_iter())
                .map(|size| size.0.next_multiple_of(MATRIX_ALIGN))
                .sum(),
        )
    }

    /// The slot `matrices` fill, which lie back to back in one allocation.
    ///
    /// # Panics
    ///
    /// When there are none or they lie apart.
    #[must_use]
    pub fn of<'m>(matrices: impl IntoIterator<Item = &'m GpuMatrix>) -> Self {
        let mut matrices = matrices.into_iter().peekable();
        let first = *matrices.peek().expect("a matrix");
        let (memory, start) = (&first.memory, first.at.start);
        let end = matrices.fold(start, |end, matrix| {
            let follows = Arc::ptr_eq(&matrix.memory, memory) && matrix.at.start == end;
            assert!(follows, "matrices back to back");
            matrix.at.end.next_multiple_of(MATRIX_ALIGN)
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

    /// Whether it is a part of `memory`.
    #[must_use]
    pub fn lies_in(&self, memory: &CopyMemory) -> bool {
        (memory.0.as_ref()).is_some_and(|memory| Arc::ptr_eq(memory, &self.memory))
    }

    /// `matrices` in it, on `gpu`, as they will be once their bytes are written there.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`], but for memory.
    ///
    /// # Panics
    ///
    /// When the matrices take more bytes than it has.
    pub fn reserve<'m, 'b: 'm>(
        &self,
        gpu: &Gpu,
        matrices: impl IntoIterator<Item = &'m Matrix<'b>>,
    ) -> Result<Vec<GpuMatrix>, GpuError> {
        let mut end = self.at.start;
        let place = |matrix: &Matrix| {
            let (kind, rows, cols) = gpu.shape(matrix)?;
            let at = end..end + matrix.size().0;
            end = at.end.next_multiple_of(MATRIX_ALIGN);
            Ok(GpuMatrix {
                kind,
                rows,
                cols,
                memory: Arc::clone(&self.memory),
                at,
                column_parts: 1,
            })
        };
        let matrices = (matrices.into_iter().map(place)).collect::<Result<_, GpuError>>()?;
        assert!(end <= self.at.end, "matrices the slot holds");
        Ok(matrices)
    }

    /// Copies of `matrices` in it, queued on `gpu`'s stream of copies once the work queued so far is
    /// done; work reads them once a [`Marker`](crate::gpu::Marker) after them is reached.
    ///
    /// # Safety
    ///
    /// The matrices' bytes stay as they are until the GPU has done the copies, and no work queued
    /// from now on reads what the slot held.
    ///
    /// # Errors
    ///
    /// As [`Slot::reserve`], and [`GpuError::Driver`] when the GPU cannot queue the copies.
    ///
    /// # Panics
    ///
    /// When the matrices take more bytes than it has.
    pub unsafe fn fill<'m, 'b: 'm>(
        &self,
        gpu: &Gpu,
        matrices: impl IntoIterator<Item = &'m Matrix<'b>> + Clone,
    ) -> Result<Vec<GpuMatrix>, GpuError> {
        let copies = self.reserve(gpu, matrices.clone())?;
        gpu.copies.join(&gpu.stream)?;
        let (memory, _read) = self.memory.device_ptr(&gpu.copies);
        for (matrix, copy) in matrices.into_iter().zip(&copies) {
            let (bytes, to) = (matrix.placed_bytes(), memory + copy.at.start as u64);
            timed_on(
                &gpu.copy_timing,
                &gpu.copies,
                c"upload",
                bytes.len(),
                || {
                    // SAFETY: the slot holds the bytes from `to` on, which no work reads meanwhile.
                    unsafe { gpu.copies.upload_raw(to, bytes) }
                },
            )?;
        }
        Ok(copies)
    }
}

/// `sizes` in as few runs as can lie in an allocation of `most` bytes each, but for a slot that is
/// larger alone.
fn allocations(sizes: &[Bytes], most: Bytes) -> Vec<&[Bytes]> {
    let mut held = 0_usize;
    let mut starts = vec![0];
    for (i, size) in sizes.iter().enumerate() {
        let size = size.0.next_multiple_of(MATRIX_ALIGN);
        if held > 0 && size > most.0.saturating_sub(held) {
            starts.push(i);
            held = 0;
        }
        held += size;
    }
    let ends = starts.iter().skip(1).copied().chain([sizes.len()]);
    starts
        .iter()
        .zip(ends)
        .map(|(&start, end)| &sizes[start..end])
        .collect()
}

impl Gpu {
    /// Slots of `sizes` in fresh memory, in as few allocations as the GPU can hold them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn slots(&self, sizes: &[Bytes]) -> Result<Vec<Slot>, GpuError> {
        let mut slots = Vec::with_capacity(sizes.len());
        for sizes in allocations(sizes, self.largest_allocation()) {
            let spans = sizes
                .iter()
                .map(|size| size.0.next_multiple_of(MATRIX_ALIGN));
            let memory = CopyMemory::whole(self, spans.sum())?;
            slots.extend(memory.slots(sizes.iter().copied()));
        }
        Ok(slots)
    }
}

impl CopyMemory {
    /// Slots of `sizes` in its memory, one after another from its start on.
    ///
    /// # Panics
    ///
    /// When it holds fewer bytes than they take.
    pub fn slots(&self, sizes: impl IntoIterator<Item = Bytes>) -> Vec<Slot> {
        let mut end = 0;
        let slot = |size: Bytes| {
            let memory = self.0.as_ref().expect("memory for the slots");
            let at = end..end + size.0.next_multiple_of(MATRIX_ALIGN);
            end = at.end;
            assert!(end <= memory.len(), "slots the memory holds");
            Slot {
                memory: Arc::clone(memory),
                at,
            }
        };
        sizes.into_iter().map(slot).collect()
    }
}

impl fmt::Debug for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (f.debug_struct("Slot").field("at", &self.at)).finish_non_exhaustive()
    }
}
