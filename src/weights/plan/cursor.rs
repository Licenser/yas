//! Cuts the pieces of a model's files into reads, front to back, each as long as suits by then.

#[cfg(test)]
pub mod tests;

use crate::model_files::{Location, Order};

/// Bytes of one of the model's files that go to one place.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub from: Location,
    pub len: usize,
    pub order: Order,
}

impl Piece {
    /// How many bytes it takes in its place.
    pub fn placed(&self) -> usize {
        self.order.placed(self.len)
    }
}

/// How the files are read: in reads of up to `chunk` bytes, through gaps of up to `gap` bytes
/// between pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub chunk: usize,
    pub gap: usize,
}

impl Sizes {
    /// The sizes a load starts with, long enough that a disk answers about as fast as it can.
    pub const FIRST: Self = Self {
        chunk: 4 << 20,
        gap: 0,
    };
}

/// One read: `len` bytes of file `file` from `at` on, which hold `parts` of the pieces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub file: usize,
    pub at: u64,
    pub len: usize,
    pub parts: Vec<Part>,
}

/// `len` bytes of piece `piece`, from its byte `at` on, that a read holds from its byte `from` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub piece: usize,
    pub at: usize,
    pub from: usize,
    pub len: usize,
}

impl Chunk {
    /// The bytes of the pieces it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.parts.iter().map(|part| part.len).sum()
    }

    /// The bytes of the file that it holds pieces of, those of several counted once.
    #[must_use]
    pub fn distinct(&self) -> usize {
        // The parts lie by where they begin.
        let mut to = 0;
        let new = self.parts.iter().map(|part| {
            let (from, end) = (part.from.max(to), part.from + part.len);
            to = to.max(end);
            end.saturating_sub(from)
        });
        new.sum()
    }
}

/// How far the pieces have been read: one pass through each file, every piece front to back.
pub struct Cursor {
    pieces: Vec<Piece>,
    /// The pieces that hold bytes, by where they lie in the files.
    order: Vec<usize>,
    /// What the offsets and lengths of the reads are whole multiples of.
    align: u64,
    /// The first of `order` with bytes yet to read, and up to where its file is read.
    first: usize,
    at: u64,
    left: usize,
}

impl Cursor {
    /// A pass through `pieces` in reads aligned to `align` bytes.
    #[must_use]
    pub fn new(pieces: Vec<Piece>, align: usize) -> Self {
        let mut order: Vec<usize> = (0..pieces.len()).filter(|&p| pieces[p].len > 0).collect();
        order.sort_unstable_by_key(|&piece| pieces[piece].from);
        let left = pieces.iter().map(|piece| piece.len).sum();
        Self {
            pieces,
            order,
            align: align as u64,
            first: 0,
            at: 0,
            left,
        }
    }

    /// Bytes of the pieces yet to read.
    #[must_use]
    pub fn left(&self) -> usize {
        self.left
    }

    /// The next read, in `sizes`, from the first byte yet to read on; `None` once all are read.
    /// [`Cursor::take`] goes on after it.
    ///
    /// # Panics
    ///
    /// When `sizes.chunk` is not a whole multiple of the reads' alignment.
    pub fn next(&self, sizes: Sizes) -> Option<Chunk> {
        let file = self.pieces[*self.order.get(self.first)?].from.file;
        let most = sizes.chunk as u64;
        assert!(most > 0 && most.is_multiple_of(self.align), "aligned reads");
        let head = self.pieces[self.order[self.first]].from.at;
        let start = (head - head % self.align).max(self.at);
        let most = start + most;
        let (mut stop, mut reached) = (start, self.first);
        while let Some(&piece) = self.order.get(reached) {
            let from = self.pieces[piece].from;
            let near = from.at <= (stop + sizes.gap as u64).max(stop.next_multiple_of(self.align));
            let first = reached == self.first;
            if from.file != file || from.at >= most || !(near || first) {
                break;
            }
            stop = stop.max(self.end(piece)).min(most);
            reached += 1;
        }
        let stop = stop.next_multiple_of(self.align);
        let parts = (self.order[self.first..reached].iter())
            .filter_map(|&piece| self.part(piece, start, stop))
            .collect();
        Some(Chunk {
            file,
            at: start,
            len: length(stop - start),
            parts,
        })
    }

    /// Goes on after `chunk`, the next read: to the first piece it leaves bytes of.
    pub fn take(&mut self, chunk: &Chunk) {
        self.left -= chunk.bytes();
        self.at = chunk.at + chunk.len as u64;
        while let Some(&piece) = self.order.get(self.first) {
            if self.pieces[piece].from.file != chunk.file {
                self.at = 0;
                return;
            }
            if self.end(piece) > self.at {
                return;
            }
            self.first += 1;
        }
    }

    /// Where in its file `piece` ends.
    fn end(&self, piece: usize) -> u64 {
        self.pieces[piece].from.at + self.pieces[piece].len as u64
    }

    /// What a read of its file from `start` to `stop` holds of `piece`.
    fn part(&self, piece: usize, start: u64, stop: u64) -> Option<Part> {
        let at = self.pieces[piece].from.at;
        let (first, last) = (at.max(start), self.end(piece).min(stop));
        (first < last).then(|| Part {
            piece,
            at: length(first - at),
            from: length(first - start),
            len: length(last - first),
        })
    }
}

/// The bytes of a read, which fits in memory.
fn length(bytes: u64) -> usize {
    usize::try_from(bytes).expect("a read fits in memory")
}
