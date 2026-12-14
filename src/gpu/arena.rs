//! Room in GPU allocations for matrices, taken and given back in ranges.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, Gpu, GpuError, GpuMatrix, SPAN_ALIGN};
use crate::matrix::Matrix;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, result};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// GPU memory that holds matrices in extents, each one allocation. Its bytes count through the
/// extents in turn, and matrices placed together, as an expert's three are, take one range of them
/// within an extent: back to back, each at a multiple of [`SPAN_ALIGN`] as its own memory would be.
pub struct Arena {
    /// Its extents, in the order of their bytes.
    extents: Vec<Extent>,
    /// The free ranges of its open extents.
    holes: Holes,
}

/// One allocation of an arena.
struct Extent {
    memory: Arc<CudaSlice<u8>>,
    /// Its bytes among the arena's, a gap from the next extent's, which keeps a hole within one.
    at: Range<usize>,
    /// The bytes matrices take in it.
    taken: usize,
    /// Whether matrices get new places in it.
    open: bool,
}

impl Extent {
    /// Whether its bytes lie in `at`.
    fn within(&self, at: &Range<usize>) -> bool {
        at.start <= self.at.start && self.at.end <= at.end
    }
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

    /// Ends the holes that start in `range`.
    fn close_in(&mut self, range: Range<usize>) {
        let starts: Vec<usize> = self.ends.range(range).map(|(&start, _)| start).collect();
        for start in starts {
            self.close(start);
        }
    }
}

impl Gpu {
    /// An arena of one extent: `bytes` of the GPU's memory, zeroed.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn arena(&self, bytes: Bytes) -> Result<Arena, GpuError> {
        Ok(Arena {
            extents: vec![Extent {
                memory: Arc::new(self.stream.alloc_zeros(bytes.0.max(1))?),
                at: 0..bytes.0,
                taken: 0,
                open: true,
            }],
            holes: Holes::new(bytes),
        })
    }
}

impl Arena {
    /// The bytes matrices that hold `sizes` take in an arena, placed together.
    #[must_use]
    pub fn span<const N: usize>(sizes: [Bytes; N]) -> Bytes {
        Bytes(
            sizes
                .iter()
                .map(|size| size.0.next_multiple_of(SPAN_ALIGN))
                .sum(),
        )
    }

    /// Places in it for `matrices` together, in the shortest hole that holds them, or none when no
    /// hole does; they hold what the hole held until filled.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub fn place<const N: usize>(
        &mut self,
        gpu: &Gpu,
        matrices: &[Matrix; N],
    ) -> Result<Option<[GpuMatrix; N]>, GpuError> {
        let mut shapes = [(0, 0); N];
        for (shape, matrix) in shapes.iter_mut().zip(matrices) {
            *shape = gpu.shape(matrix)?;
        }
        let sizes = matrices
            .each_ref()
            .map(|matrix| Bytes(matrix.bytes().len()));
        let Some(range) = self.holes.take(Self::span(sizes)) else {
            return Ok(None);
        };
        // The hole's extent is the first that ends past the hole's start.
        let index = (self.extents).partition_point(|extent| extent.at.end <= range.start);
        let extent = &mut self.extents[index];
        extent.taken += range.len();
        let mut at = range.start - extent.at.start;
        Ok(Some(std::array::from_fn(|m| {
            let (len, (rows, cols)) = (sizes[m].0, shapes[m]);
            let place = at..at + len;
            at += len.next_multiple_of(SPAN_ALIGN);
            GpuMatrix {
                kind: matrices[m].kind(),
                rows,
                cols,
                memory: Arc::clone(&extent.memory),
                at: place,
                column_parts: 1,
            }
        })))
    }

    /// Copies of `matrices`, placed in it as [`Arena::place`] places them, queued on `gpu`'s stream
    /// after the work queued so far.
    ///
    /// # Safety
    ///
    /// The matrices' bytes stay as they are until [`Gpu::synchronize`] returns.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`], and [`GpuError::Driver`] when the copies cannot be queued, which leaves
    /// the place free.
    pub unsafe fn copy_in<const N: usize>(
        &mut self,
        gpu: &Gpu,
        matrices: &[Matrix; N],
    ) -> Result<Option<[GpuMatrix; N]>, GpuError> {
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

    /// Gives back the range `matrices`, placed together, take in it: to its holes when the range's
    /// extent is open.
    ///
    /// # Panics
    ///
    /// When they take no range in it.
    pub fn free<const N: usize>(&mut self, matrices: [GpuMatrix; N]) {
        let found = self.find(&matrices.each_ref());
        let (extent, range) = found.expect("matrices placed in the arena");
        // Their handles end with the range they lie in.
        drop(matrices);
        let extent = &mut self.extents[extent];
        extent.taken -= range.len();
        if extent.open {
            self.holes.give(range);
        }
    }

    /// The range `matrices` take in it, when they lie in one of its extents back to back.
    #[must_use]
    pub fn range<const N: usize>(&self, matrices: [&GpuMatrix; N]) -> Option<Range<usize>> {
        self.find(&matrices).map(|(_, range)| range)
    }

    /// The index of the extent `matrices` lie in back to back, and their range.
    fn find(&self, matrices: &[&GpuMatrix]) -> Option<(usize, Range<usize>)> {
        let first = matrices.first()?;
        let memory = &first.memory;
        let (index, extent) = (self.extents.iter().enumerate())
            .find(|(_, extent)| Arc::ptr_eq(&extent.memory, memory))?;
        let start = extent.at.start + first.at.start;
        let mut end = start;
        for matrix in matrices {
            if !Arc::ptr_eq(&matrix.memory, memory) || extent.at.start + matrix.at.start != end {
                return None;
            }
            end += matrix.at.len().next_multiple_of(SPAN_ALIGN);
        }
        Some((index, start..end))
    }

    /// Takes `other`'s extents as its own, after those it holds, with the experts that lie in
    /// them; gives the bytes of it they take.
    pub fn join(&mut self, other: Arena) -> Range<usize> {
        let Arena { extents, holes } = other;
        // A gap after its last extent keeps the holes of two extents from merging.
        let base =
            (self.extents.last()).map_or(0, |last| (last.at.end + 1).next_multiple_of(SPAN_ALIGN));
        for (&start, &end) in &holes.ends {
            self.holes.open(base + start..base + end);
        }
        let joined = base..base + extents.last().map_or(0, |last| last.at.end);
        self.extents
            .extend(extents.into_iter().map(|extent| Extent {
                at: base + extent.at.start..base + extent.at.end,
                ..extent
            }));
        joined
    }

    /// Closes its extents in `at`, bytes [`Arena::join`] gave, to experts: none gets a new place
    /// in them, and the ranges those in them leave stay out of its holes.
    pub fn close(&mut self, at: &Range<usize>) {
        for extent in &mut self.extents {
            if extent.open && extent.within(at) {
                extent.open = false;
                self.holes.close_in(extent.at.clone());
            }
        }
    }

    /// Takes its extents in `at`, bytes [`Arena::join`] gave, out of it as an arena of their own
    /// with nothing in it.
    ///
    /// # Panics
    ///
    /// When an expert lies in them.
    #[must_use]
    pub fn part(&mut self, at: &Range<usize>) -> Arena {
        let inside = self.extents.iter().filter(|extent| extent.within(at));
        let taken: usize = inside.map(|extent| extent.taken).sum();
        assert_eq!(taken, 0, "extents no expert lies in");
        let leaving: Vec<Extent> = (self.extents)
            .extract_if(.., |extent| extent.within(at))
            .collect();
        let base = leaving.first().map_or(0, |first| first.at.start);
        let mut holes = Holes::new(Bytes(0));
        let extents = (leaving.into_iter())
            .map(|extent| {
                self.holes.close_in(extent.at.clone());
                let at = extent.at.start - base..extent.at.end - base;
                holes.open(at.clone());
                Extent {
                    at,
                    open: true,
                    ..extent
                }
            })
            .collect();
        Arena { extents, holes }
    }

    /// Slides `experts`, every expert in it, toward the start of the extent each lies in, in the
    /// order they lie, by copies on `gpu` once all its work is done, which are done when this
    /// returns, so that an open extent's free bytes form one hole at its end; those in a closed
    /// extent stay. Gives the bytes of the experts that moved.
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
        let mut experts: Vec<(usize, Range<usize>, [&mut GpuMatrix; 3])> = (experts.into_iter())
            .map(|matrices| {
                let found = self.find(&matrices.each_ref().map(|matrix| &**matrix));
                let (extent, range) = found.expect("an expert in the arena");
                (extent, range, matrices)
            })
            .collect();
        let held: usize = experts.iter().map(|(_, range, _)| range.len()).sum();
        let taken: usize = self.extents.iter().map(|extent| extent.taken).sum();
        assert_eq!(held, taken, "every expert in the arena");
        experts.sort_unstable_by_key(|(_, range, _)| range.start);
        let largest = (experts.iter()).map(|(_, range, _)| range.len()).max();
        // Copies must not overlap, so an expert that slides less than its span goes through this.
        let mut staging = gpu.stream.alloc_zeros::<u8>(largest.unwrap_or(0).max(1))?;
        gpu.wait_for_streams()?;
        let bases: Vec<_> = (self.extents.iter())
            .map(|extent| extent.memory.device_ptr(&gpu.stream))
            .collect();
        let (via, _written) = staging.device_ptr_mut(&gpu.stream);
        let copy = |to: u64, from: u64, len: usize| {
            gpu.timed(c"copy", len, || {
                let stream = gpu.stream.cu_stream();
                // SAFETY: `len` bytes from `from` and from `to` lie in GPU memory, apart, and no work
                // reads them meanwhile.
                Ok(unsafe { result::memcpy_dtod_async(to, from, len, stream) }?)
            })
        };
        // Where the next expert of each extent comes to lie.
        let mut ends: Vec<usize> = (self.extents.iter())
            .map(|extent| extent.at.start)
            .collect();
        let mut moved = 0;
        for (index, range, matrices) in &mut experts {
            let extent = &self.extents[*index];
            if !extent.open {
                continue;
            }
            let (at, base) = (&mut ends[*index], bases[*index].0);
            let place = |offset: usize| base + (offset - extent.at.start) as u64;
            let (len, shift) = (range.len(), range.start - *at);
            if shift >= len {
                copy(place(*at), place(range.start), len)?;
            } else if shift > 0 {
                copy(via, place(range.start), len)?;
                copy(place(*at), via, len)?;
            }
            if shift > 0 {
                for matrix in matrices.iter_mut() {
                    matrix.at = matrix.at.start - shift..matrix.at.end - shift;
                }
                moved += len;
            }
            *at += len;
        }
        gpu.synchronize()?;
        self.holes = Holes::new(Bytes(0));
        for (extent, end) in self.extents.iter().zip(ends) {
            if extent.open {
                self.holes.open(end..extent.at.end);
            }
        }
        Ok(Bytes(moved))
    }

    /// The free ranges of its open extents.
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
