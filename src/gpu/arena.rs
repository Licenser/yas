//! Room in one GPU allocation for experts' matrices, taken and given back in ranges.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, Gpu, GpuError, GpuMatrix, SPAN_ALIGN};
use crate::matrix::Matrix;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, result};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// One allocation of GPU memory that holds experts' matrices, each expert in one range of it: its
/// three matrices back to back, each at a multiple of [`SPAN_ALIGN`] as its own memory would be.
pub struct Arena {
    memory: Arc<CudaSlice<u8>>,
    len: usize,
    holes: Holes,
}

/// The free ranges of an arena of bytes, taken at multiples of [`SPAN_ALIGN`].
#[derive(Clone, Debug)]
pub struct Holes {
    /// Each hole's end by its start; no two touch.
    ends: BTreeMap<usize, usize>,
    /// Each hole's length and start, shortest first.
    lengths: BTreeSet<(usize, usize)>,
}

impl Holes {
    /// The holes of an arena of `len` bytes with nothing in it.
    #[must_use]
    pub fn new(len: Bytes) -> Self {
        let mut holes = Self {
            ends: BTreeMap::new(),
            lengths: BTreeSet::new(),
        };
        holes.open(0..len.0);
        holes
    }

    /// The start of the shortest hole that holds `len` bytes rounded up to [`SPAN_ALIGN`], and
    /// that many bytes from it, taken.
    pub fn take(&mut self, len: Bytes) -> Option<Range<usize>> {
        let len = len.0.next_multiple_of(SPAN_ALIGN);
        let &(_, start) = self.lengths.range((len, 0)..).next()?;
        let hole = self.close(start);
        self.open(start + len..hole.end);
        Some(start..start + len)
    }

    /// Gives back `range`, merged with the holes beside it.
    ///
    /// # Panics
    ///
    /// When `range` overlaps a hole.
    pub fn give(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let mut merged = range.clone();
        if let Some((&start, &end)) = self.ends.range(..range.start).next_back() {
            assert!(end <= range.start, "a range given back outside the holes");
            if end == range.start {
                merged.start = self.close(start).start;
            }
        }
        if let Some((&start, &end)) = self.ends.range(range.start..).next() {
            assert!(start >= range.end, "a range given back outside the holes");
            if start == range.end {
                self.close(start);
                merged.end = end;
            }
        }
        self.open(merged);
    }

    /// Takes `range`, which lies within a hole, out of it.
    ///
    /// # Panics
    ///
    /// When `range` lies outside every hole.
    pub fn cut(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let (&start, &end) = (self.ends.range(..=range.start).next_back())
            .filter(|(_, end)| **end >= range.end)
            .expect("a range within a hole");
        self.close(start);
        self.open(start..range.start);
        self.open(range.end..end);
    }

    /// The length of the longest hole.
    #[must_use]
    pub fn largest(&self) -> Bytes {
        Bytes(self.lengths.last().map_or(0, |&(len, _)| len))
    }

    /// The bytes in holes.
    #[must_use]
    pub fn free(&self) -> Bytes {
        Bytes(self.lengths.iter().map(|&(len, _)| len).sum())
    }

    /// Makes `range` a hole, when it holds any bytes.
    fn open(&mut self, range: Range<usize>) {
        if !range.is_empty() {
            self.ends.insert(range.start, range.end);
            self.lengths.insert((range.len(), range.start));
        }
    }

    /// Ends the hole that starts at `start`; gives its range.
    fn close(&mut self, start: usize) -> Range<usize> {
        let end = self.ends.remove(&start).expect("a hole that starts there");
        self.lengths.remove(&(end - start, start));
        start..end
    }
}

impl Gpu {
    /// An arena of `bytes` of the GPU's memory, zeroed.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn arena(&self, bytes: Bytes) -> Result<Arena, GpuError> {
        Ok(Arena {
            memory: Arc::new(self.stream.alloc_zeros(bytes.0.max(1))?),
            len: bytes.0,
            holes: Holes::new(bytes),
        })
    }
}

impl Arena {
    /// The bytes an expert whose matrices hold `sizes` takes in an arena.
    #[must_use]
    pub fn span(sizes: [Bytes; 3]) -> Bytes {
        Bytes(
            sizes
                .iter()
                .map(|size| size.0.next_multiple_of(SPAN_ALIGN))
                .sum(),
        )
    }

    /// Places in it for the matrices of an expert, in the shortest hole that holds them, or none
    /// when no hole does; they hold what the hole held until filled.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub fn place(
        &mut self,
        gpu: &Gpu,
        matrices: &[Matrix; 3],
    ) -> Result<Option<[GpuMatrix; 3]>, GpuError> {
        let [gate, up, down] = matrices.each_ref().map(|matrix| gpu.shape(matrix));
        let shapes = [gate?, up?, down?];
        let sizes = matrices
            .each_ref()
            .map(|matrix| Bytes(matrix.bytes().len()));
        let Some(range) = self.holes.take(Self::span(sizes)) else {
            return Ok(None);
        };
        let mut at = range.start;
        Ok(Some(std::array::from_fn(|m| {
            let (len, (rows, cols)) = (sizes[m].0, shapes[m]);
            let place = at..at + len;
            at += len.next_multiple_of(SPAN_ALIGN);
            GpuMatrix {
                kind: matrices[m].kind(),
                rows,
                cols,
                memory: Arc::clone(&self.memory),
                at: place,
            }
        })))
    }

    /// Copies of the matrices of an expert, placed in it as [`Arena::place`] places them, queued on
    /// `gpu`'s stream after the work queued so far.
    ///
    /// # Safety
    ///
    /// The matrices' bytes stay as they are until [`Gpu::synchronize`] returns.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`], and [`GpuError::Driver`] when the copies cannot be queued, which leaves
    /// the place free.
    pub unsafe fn copy_in(
        &mut self,
        gpu: &Gpu,
        matrices: &[Matrix; 3],
    ) -> Result<Option<[GpuMatrix; 3]>, GpuError> {
        let Some(mut copies) = self.place(gpu, matrices)? else {
            return Ok(None);
        };
        let queued = (copies.iter_mut().zip(matrices)).try_for_each(|(copy, matrix)| {
            // SAFETY: the caller keeps the bytes until the GPU has done the copy.
            unsafe { gpu.copy_part(matrix.bytes(), copy, 0) }
        });
        if let Err(err) = queued {
            self.free(copies);
            return Err(err);
        }
        Ok(Some(copies))
    }

    /// Gives back the range the matrices of an expert take in it.
    ///
    /// # Panics
    ///
    /// When they take no range in it.
    pub fn free(&mut self, matrices: [GpuMatrix; 3]) {
        let [gate, up, down] = matrices;
        let range = (self.range([&gate, &up, &down])).expect("an expert in the arena");
        self.holes.give(range);
    }

    /// The range the matrices of an expert take in it, when they lie in it back to back.
    #[must_use]
    pub fn range(&self, matrices: [&GpuMatrix; 3]) -> Option<Range<usize>> {
        let start = matrices[0].at.start;
        let mut end = start;
        for matrix in matrices {
            if !Arc::ptr_eq(&matrix.memory, &self.memory) || matrix.at.start != end {
                return None;
            }
            end += matrix.at.len().next_multiple_of(SPAN_ALIGN);
        }
        Some(start..end)
    }

    /// Slides `experts`, every expert in it, toward its start in the order they lie, by copies on
    /// `gpu` once all its work is done, which are done when this returns, so that its free bytes
    /// form one hole at its end; gives the bytes of the experts that moved.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy.
    ///
    /// # Panics
    ///
    /// When an expert lies outside it, or `experts` leave out one that lies in it.
    pub fn compact<'m>(
        &mut self,
        gpu: &Gpu,
        experts: impl IntoIterator<Item = [&'m mut GpuMatrix; 3]>,
    ) -> Result<Bytes, GpuError> {
        let mut experts: Vec<(Range<usize>, [&mut GpuMatrix; 3])> = (experts.into_iter())
            .map(|matrices| {
                let range = self.range(matrices.each_ref().map(|matrix| &**matrix));
                (range.expect("an expert in the arena"), matrices)
            })
            .collect();
        let held: usize = experts.iter().map(|(range, _)| range.len()).sum();
        assert_eq!(
            held + self.holes.free().0,
            self.len,
            "every expert in the arena"
        );
        experts.sort_unstable_by_key(|(range, _)| range.start);
        let largest = (experts.iter()).map(|(range, _)| range.len()).max();
        // Copies must not overlap, so an expert that slides less than its span goes through this.
        let mut staging = gpu.stream.alloc_zeros::<u8>(largest.unwrap_or(0).max(1))?;
        gpu.stream.context().synchronize()?;
        let (base, _read) = self.memory.device_ptr(&gpu.stream);
        let (via, _written) = staging.device_ptr_mut(&gpu.stream);
        let copy = |to: u64, from: u64, len: usize| {
            gpu.timed(c"copy", len, || {
                let stream = gpu.stream.cu_stream();
                // SAFETY: `len` bytes from `from` and from `to` lie in GPU memory, apart, and no work
                // reads them meanwhile.
                Ok(unsafe { result::memcpy_dtod_async(to, from, len, stream) }?)
            })
        };
        let place = |offset: usize| base + offset as u64;
        let (mut at, mut moved) = (0, 0);
        for (range, matrices) in &mut experts {
            let (len, shift) = (range.len(), range.start - at);
            if shift >= len {
                copy(place(at), place(range.start), len)?;
            } else if shift > 0 {
                copy(via, place(range.start), len)?;
                copy(place(at), via, len)?;
            }
            if shift > 0 {
                for matrix in matrices.iter_mut() {
                    matrix.at = matrix.at.start - shift..matrix.at.end - shift;
                }
                moved += len;
            }
            at += len;
        }
        gpu.synchronize()?;
        self.holes = Holes::new(Bytes(0));
        self.holes.open(at..self.len);
        Ok(Bytes(moved))
    }

    /// Its free ranges.
    #[must_use]
    pub fn holes(&self) -> &Holes {
        &self.holes
    }
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("holes", &self.holes)
            .finish_non_exhaustive()
    }
}
