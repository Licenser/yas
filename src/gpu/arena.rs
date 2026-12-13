//! Room in one GPU allocation for experts' matrices, taken and given back in ranges.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, SPAN_ALIGN};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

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
