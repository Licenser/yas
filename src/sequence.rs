//! What a conversation holds between its passes, whatever model it is of: a model names the parts,
//! and how they grow, are marked, go back, leave for host memory and return is written here once.

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
pub(crate) mod tests;

use crate::gpu::{Buffer, Bytes, DeviceRepr, Gpu, GpuError, Slice, ValidAsZeroBits, View, ViewMut};
use crate::host;
use crate::lookup::given::{Entering, Given};
use crate::probes;
use crate::tokens::{Position, TokenCount, TokenId};
use half::f16;
use std::mem;
use std::ops::Range;

/// How many places a sequence keeps to go back to, its latest: the three a prompt leaves, and as
/// many of earlier prompts or in front of earlier user turns, where an edited prompt parts.
pub const MARKS: usize = 6;

/// The most tokens of a pass that any model takes back inside: a step's token and its drafts.
pub const STEP: usize = 16;

/// The slots of a window that reaches `reach` positions back: those a pass of [`STEP`] tokens takes
/// held positions that none of its own reach.
#[must_use]
pub const fn window_slots(reach: usize) -> usize {
    reach + STEP
}

/// The positions a sequence's rows get room for beyond those they must hold, at the least.
const LEAST_GROWTH: usize = 1024;

/// The positions the rows of an unfinished group have room for past the group: so many tokens pass
/// before its rows are moved back to the first.
const GROUP_ROOM: usize = 4 * STEP;

/// The positions rows get room for when they must hold `positions` of at most `most`: a quarter
/// more, as growing copies them all.
#[must_use]
pub fn room_for(positions: usize, most: usize) -> usize {
    let room = positions + (positions / 4).max(LEAST_GROWTH);
    room.min(most).max(positions)
}

/// How rows that outgrow their memory get more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Growth {
    /// In other memory beside it, which they are all copied to.
    Copied,
    /// Where they lie, in whole pages of so many bytes.
    InPlace { page: usize },
}

impl Growth {
    /// The positions rows get room for when they must hold `positions` of at most `most`.
    fn room(self, positions: usize, most: usize) -> usize {
        match self {
            Self::Copied => room_for(positions, most),
            Self::InPlace { .. } => (positions + LEAST_GROWTH).min(most).max(positions),
        }
    }

    /// The memory that rows of `bytes` take.
    fn takes(self, bytes: usize) -> usize {
        match self {
            Self::Copied => bytes,
            Self::InPlace { page } => bytes.next_multiple_of(page),
        }
    }
}

/// What a model's sequences hold.
pub trait Parts {
    /// The most tokens of a pass it can be taken back inside, at most [`STEP`].
    const BACK: usize;

    /// What lies in host memory alone, little enough to be copied with each step that reads drafts.
    type Notes: Clone;

    fn notes(&self) -> &Self::Notes;

    fn notes_mut(&mut self) -> &mut Self::Notes;

    /// Shows each part to `walk`, in the same order each time, with the positions it holds after
    /// the `next` the sequence read and as its notes say.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError>;

    /// The bytes it holds beside its parts, which no mark and no copy keeps.
    fn beside(&self) -> Bytes {
        Bytes(0)
    }
}

/// Nothing at all, as a drafter keeps whose model's own sequence holds what it reads.
impl Parts for () {
    type Notes = ();

    const BACK: usize = 1;

    fn notes(&self) -> &() {
        self
    }

    fn notes_mut(&mut self) -> &mut () {
        self
    }

    fn walk(&mut self, _: usize, _: &mut Walk) -> Result<(), GpuError> {
        Ok(())
    }
}

/// Numbers a part holds.
///
/// # Safety
///
/// Every pattern of bits is a value.
pub unsafe trait Number: DeviceRepr + ValidAsZeroBits + Copy + Default {}

// SAFETY: floats and integers are values with any bits.
unsafe impl Number for f32 {}
// SAFETY: as above.
unsafe impl Number for f16 {}
// SAFETY: as above.
unsafe impl Number for u16 {}
// SAFETY: as above.
unsafe impl Number for u8 {}

/// Numbers in host memory, or on the GPU that runs the layers.
#[derive(Debug)]
enum Values<T> {
    Host(Vec<T>),
    Gpu(Buffer<T>),
}

impl<T> Default for Values<T> {
    fn default() -> Self {
        Self::Host(Vec::new())
    }
}

impl<T: Number> Values<T> {
    /// `len` zeros on `gpu`, else in host memory.
    fn zeros(gpu: Option<&Gpu>, len: usize) -> Result<Self, GpuError> {
        Ok(match gpu {
            Some(gpu) => Self::Gpu(gpu.lasting_zeros(len)?),
            None => Self::Host(vec![T::default(); len]),
        })
    }

    fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Gpu(values) => values.len(),
        }
    }

    /// The bytes it takes.
    fn bytes(&self) -> usize {
        match self {
            Self::Host(values) => size_of_val(&values[..]),
            Self::Gpu(values) => values.takes().0,
        }
    }

    /// `len` zeros as [`Values::zeros`] gives them, which up to `most` can [`Values::grow`] to.
    fn growing(gpu: Option<&Gpu>, len: usize, most: usize) -> Result<Self, GpuError> {
        match gpu {
            Some(gpu) => Ok(Self::Gpu(gpu.growing_zeros(len, most)?)),
            None => Self::zeros(None, len),
        }
    }

    /// Has it hold `len` values, those beyond what it holds zeros.
    fn grow(&mut self, gpu: Option<&Gpu>, len: usize) -> Result<(), GpuError> {
        match (self, gpu) {
            (Self::Host(values), _) => {
                values.reserve_exact(len.saturating_sub(values.len()));
                values.resize(len, T::default());
                Ok(())
            }
            (Self::Gpu(values), Some(gpu)) => gpu.grow(values, len),
            (Self::Gpu(_), None) => panic!("the GPU of the part"),
        }
    }

    /// Copies its values at `span` to the bytes of `to` from `at` on.
    fn copy_out(
        &self,
        gpu: Option<&Gpu>,
        span: Range<usize>,
        to: &mut Values<u8>,
        at: usize,
    ) -> Result<(), GpuError> {
        let end = at + span.len() * size_of::<T>();
        match (self, to, gpu) {
            (Self::Host(from), Values::Host(to), _) => {
                to[at..end].copy_from_slice(bytes_of(&from[span]));
                Ok(())
            }
            (Self::Gpu(from), Values::Gpu(to), Some(gpu)) => {
                gpu.copy_into(&viewed(&from.slice(span)), &mut to.slice_mut(at..end))
            }
            _ => panic!("a part and its copy in one place"),
        }
    }

    /// Copies the bytes of `from` from `at` on to its values at `span`.
    fn copy_in(
        &mut self,
        gpu: Option<&Gpu>,
        span: Range<usize>,
        from: &Values<u8>,
        at: usize,
    ) -> Result<(), GpuError> {
        let end = at + span.len() * size_of::<T>();
        match (self, from, gpu) {
            (Self::Host(to), Values::Host(from), _) => {
                bytes_of_mut(&mut to[span]).copy_from_slice(&from[at..end]);
                Ok(())
            }
            (Self::Gpu(to), Values::Gpu(from), Some(gpu)) => gpu.copy_into(
                &from.slice(at..end),
                &mut viewed_mut(&mut to.slice_mut(span)),
            ),
            _ => panic!("a part and its copy in one place"),
        }
    }

    /// Goes on with `saved`, the first bytes of its values at `span`, by those of whole values, as much as `step`
    /// says but at least one value's; gives how many bytes it added.
    fn save(
        &self,
        gpu: Option<&Gpu>,
        span: Range<usize>,
        step: Step,
        saved: &mut Vec<u8>,
    ) -> Result<Bytes, GpuError> {
        let size = size_of::<T>();
        let start = span.start + saved.len() / size;
        let lacks = (span.len() * size).saturating_sub(saved.len());
        let grows = lacks > saved.capacity() - saved.len();
        let end = match step {
            Step::Piece(most) => {
                let most = if grows { most.min(NEW) } else { most };
                start.saturating_add((most.0 / size).max(1)).min(span.end)
            }
            Step::Whole => span.end,
        };
        if start >= end {
            return Ok(Bytes(0));
        }
        #[cfg(test)]
        tests::count(step);
        // TODO: keep rows in blocks that stay where they are: growing may copy all that is held inside this piece.
        saved.reserve(lacks);
        match (self, gpu) {
            (Self::Host(values), _) => saved.extend_from_slice(bytes_of(&values[start..end])),
            (Self::Gpu(values), Some(gpu)) => {
                let rest = values.slice(start..end);
                host::in_free_pages(saved, |saved| gpu.download_onto(&viewed(&rest), saved))?;
            }
            (Self::Gpu(_), None) => panic!("the GPU of the part"),
        }
        Ok(Bytes((end - start) * size))
    }

    /// Takes `saved`, the bytes of its first values.
    fn load(&mut self, gpu: Option<&Gpu>, saved: &[u8]) -> Result<(), GpuError> {
        let len = saved.len() / size_of::<T>();
        match (self, gpu) {
            (_, _) if saved.is_empty() => Ok(()),
            (Self::Host(values), _) => {
                bytes_of_mut(&mut values[..len]).copy_from_slice(saved);
                Ok(())
            }
            (Self::Gpu(values), Some(gpu)) => {
                gpu.upload_into(saved, &mut viewed_mut(&mut values.slice_mut(..len)))
            }
            (Self::Gpu(_), None) => panic!("the GPU of the part"),
        }
    }
}

/// The bytes of `values`.
fn bytes_of<T: Number>(values: &[T]) -> &[u8] {
    // SAFETY: numbers have no padding, and bytes lie at any address.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

/// The bytes of `values`, to be written.
fn bytes_of_mut<T: Number>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: as `bytes_of`, and any bytes are numbers.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}

/// The bytes of `values` on a GPU.
fn viewed<'v, T: Number>(values: &View<'v, T>) -> View<'v, u8> {
    // SAFETY: as `bytes_of`.
    unsafe { values.transmute(values.num_bytes()) }.expect("as many bytes as the values have")
}

/// The bytes of `values` on a GPU, to be written.
fn viewed_mut<'v, T: Number>(values: &'v mut ViewMut<'_, T>) -> ViewMut<'v, u8> {
    let bytes = values.num_bytes();
    // SAFETY: as `bytes_of_mut`.
    unsafe { values.transmute_mut(bytes) }.expect("as many bytes as the values have")
}

/// How a part's rows follow the positions a sequence read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// A row for each whole group of `per` positions.
    Rows { per: usize },
    /// The last `reach` positions' rows and, so that a pass that is taken back leaves them all, room
    /// for [`STEP`] more, each in the slot of its position modulo [`window_slots`].
    Window { reach: usize },
    /// A row for each position of the unfinished group of `ratio`, and for those before it from
    /// `first` on, whose row is the first.
    Group { ratio: usize, first: usize },
    /// One row that each pass replaces, of zeros before the first; where `again`, going back inside
    /// a pass leaves it as before the pass, for the model to read the tokens kept once more.
    State { again: bool },
}

/// A part of what a sequence holds: rows of as many numbers each, in memory from the first pass on.
#[derive(Debug)]
pub struct Part<T> {
    values: Values<T>,
    width: usize,
    shape: Shape,
}

impl<T: Number> Part<T> {
    fn new(width: usize, shape: Shape) -> Self {
        Self {
            values: Values::default(),
            width,
            shape,
        }
    }

    /// A row of `width` for each whole group of `per` positions.
    #[must_use]
    pub fn rows(width: usize, per: usize) -> Self {
        Self::new(width, Shape::Rows { per })
    }

    /// A row of `width` for each of the last `reach` positions, in the slot of its position modulo
    /// [`Part::slots`].
    #[must_use]
    pub fn window(width: usize, reach: usize) -> Self {
        Self::new(width, Shape::Window { reach })
    }

    /// A row of `width` for each position of the unfinished group of `ratio` positions.
    #[must_use]
    pub fn group(width: usize, ratio: usize) -> Self {
        Self::new(width, Shape::Group { ratio, first: 0 })
    }

    /// `len` numbers that each pass replaces, zeros before the first.
    #[must_use]
    pub fn state(len: usize) -> Self {
        Self::new(len, Shape::State { again: false })
    }

    /// A state that going back inside a pass leaves as it was before the pass, for the model to
    /// have it take in the tokens kept once more.
    #[must_use]
    pub fn state_read_again(len: usize) -> Self {
        Self::new(len, Shape::State { again: true })
    }

    /// Its numbers on the GPU that runs the layers.
    ///
    /// # Panics
    ///
    /// When they lie in host memory.
    #[must_use]
    pub fn on_gpu(&self) -> &Buffer<T> {
        match &self.values {
            Values::Gpu(values) => values,
            Values::Host(_) => panic!("a part on the GPU from the pass's begin on"),
        }
    }

    /// Its numbers on the GPU that runs the layers, to be written.
    ///
    /// # Panics
    ///
    /// As [`Part::on_gpu`].
    pub fn on_gpu_mut(&mut self) -> &mut Buffer<T> {
        match &mut self.values {
            Values::Gpu(values) => values,
            Values::Host(_) => panic!("a part on the GPU from the pass's begin on"),
        }
    }

    /// Its numbers in host memory.
    ///
    /// # Panics
    ///
    /// When they lie on a GPU.
    #[must_use]
    pub fn on_host(&self) -> &[T] {
        match &self.values {
            Values::Host(values) => values,
            Values::Gpu(_) => panic!("a part of a model on the host"),
        }
    }

    /// Its numbers in host memory, to be written.
    ///
    /// # Panics
    ///
    /// As [`Part::on_host`].
    pub fn on_host_mut(&mut self) -> &mut Vec<T> {
        match &mut self.values {
            Values::Host(values) => values,
            Values::Gpu(_) => panic!("a part of a model on the host"),
        }
    }

    /// The `len` numbers from row `first` on.
    #[must_use]
    pub fn span(&self, first: usize, len: usize) -> Range<usize> {
        first * self.width..first * self.width + len
    }

    /// Its first `rows` rows in host memory.
    ///
    /// # Panics
    ///
    /// As [`Part::on_host`].
    #[must_use]
    pub fn first_rows(&self, rows: usize) -> &[T] {
        &self.on_host()[..rows * self.width]
    }

    /// Writes `new` from row `first` on, in host memory.
    ///
    /// # Panics
    ///
    /// As [`Part::on_host`], and when a pass has outgrown its room.
    pub fn put_on_host(&mut self, first: usize, new: &[T]) {
        let span = self.span(first, new.len());
        self.on_host_mut()[span].copy_from_slice(new);
    }

    /// Writes `new` from row `first` on, on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// As [`Part::on_gpu`], and when a pass has outgrown its room.
    pub fn put(&mut self, gpu: &Gpu, first: usize, new: &Slice<T>) -> Result<(), GpuError> {
        let span = self.span(first, new.len());
        gpu.copy_into(&new.slice(..), &mut self.on_gpu_mut().slice_mut(span))
    }

    /// The slots of a window.
    ///
    /// # Panics
    ///
    /// When it is no window.
    #[must_use]
    pub fn slots(&self) -> usize {
        window_slots(self.reach())
    }

    /// The positions a window reaches back.
    fn reach(&self) -> usize {
        let Shape::Window { reach } = self.shape else {
            panic!("a window")
        };
        reach
    }

    /// The numbers of the slot of `position` in a window.
    ///
    /// # Panics
    ///
    /// When it is no window.
    #[must_use]
    pub fn slot(&self, position: usize) -> Range<usize> {
        let slot = position % self.slots();
        slot * self.width..(slot + 1) * self.width
    }

    /// The numbers of each slot of a window that `last` reaches, the earliest position's first.
    ///
    /// # Panics
    ///
    /// When it is no window.
    pub fn held_slots(&self, last: usize) -> impl Iterator<Item = Range<usize>> {
        (last + 1 - self.reach().min(last + 1)..=last).map(|position| self.slot(position))
    }

    /// The numbers a copy of what it holds after `at` positions takes: all of them, or without the
    /// rows that no later pass writes over.
    fn held(&self, at: usize, all: bool) -> Range<usize> {
        let rows = match self.shape {
            Shape::Rows { per } if all => 0..at / per,
            Shape::Rows { .. } => 0..0,
            Shape::Window { reach } => 0..at.min(window_slots(reach)),
            Shape::Group { ratio, first } => at - at % ratio - first..at - first,
            Shape::State { .. } => 0..usize::from(at > 0),
        };
        rows.start * self.width..rows.end * self.width
    }

    /// What a pass that can be taken back writes over and going back inside it needs: the numbers
    /// of a state that is read again.
    fn written_over(&self) -> Option<Range<usize>> {
        (self.shape == Shape::State { again: true }).then_some(0..self.width)
    }

    /// Cuts `saved`, the first bytes of what it held before, to those it holds after `at` positions too: of rows
    /// that grow the first, as those for the positions before `same` are the same. Gives the bytes of memory that
    /// the copy takes until all it holds is copied again.
    fn keep(&self, at: usize, same: usize, saved: &mut Vec<u8>) -> Bytes {
        let held = self.held(at, true).len() * size_of::<T>();
        let Shape::Rows { per } = self.shape else {
            // Memory that would stay unwritten in part is given back.
            if held < saved.len() {
                *saved = Vec::new();
            }
            saved.clear();
            return Bytes(held);
        };
        let took = saved.len();
        saved.truncate((same.min(at) / per) * self.width * size_of::<T>());
        Bytes(held.max(took))
    }

    /// The rows an unfinished group of `ratio` has room for.
    const fn group_rows(ratio: usize) -> usize {
        ratio + GROUP_ROOM
    }

    /// The rows it has room for to hold `positions`.
    const fn rows_for(&self, positions: usize) -> usize {
        match self.shape {
            Shape::Rows { per } => positions.div_ceil(per),
            Shape::Window { reach } => window_slots(reach),
            Shape::Group { ratio, .. } => Self::group_rows(ratio),
            Shape::State { .. } => 1,
        }
    }

    /// Gives it room on `gpu`, else in host memory, for a pass that ends before position `to`; it
    /// holds `at` positions, and rows that grow by `growth` get room for `room`, of `most` at the most.
    fn make_room(
        &mut self,
        gpu: Option<&Gpu>,
        at: usize,
        to: usize,
        (growth, [room, most]): (Growth, [usize; 2]),
    ) -> Result<(), GpuError> {
        let len = |positions: usize| self.rows_for(at.max(positions)) * self.width;
        let [least, len, most] = [to, room, most].map(len);
        if self.values.len() == 0 {
            self.begin_group(at);
            self.values = match (self.shape, growth) {
                (Shape::Rows { .. }, Growth::InPlace { .. }) => Values::growing(gpu, len, most)?,
                _ => Values::zeros(gpu, len)?,
            };
        } else if self.values.len() < least {
            self.values.grow(gpu, len)?;
        }
        self.slide(gpu, at, to)
    }

    /// Has the first row be that of the group unfinished after `at` positions, in a part that holds
    /// one.
    fn begin_group(&mut self, at: usize) {
        if let Shape::Group { ratio, first } = &mut self.shape {
            *first = at - at % *ratio;
        }
    }

    /// Moves the rows of an unfinished group to the first, where those up to position `to` have
    /// room there alone.
    fn slide(&mut self, gpu: Option<&Gpu>, at: usize, to: usize) -> Result<(), GpuError> {
        let Shape::Group { ratio, first } = &mut self.shape else {
            return Ok(());
        };
        let (from, room) = (at - at % *ratio, Self::group_rows(*ratio));
        if to.saturating_sub(*first) <= room || to.saturating_sub(from) > room || from == *first {
            return Ok(());
        }
        let (moved, held) = ((from - *first) * self.width, (at - from) * self.width);
        match (&mut self.values, gpu) {
            (Values::Host(values), _) => values.copy_within(moved..moved + held, 0),
            (Values::Gpu(values), Some(gpu)) if held > 0 => {
                // Whole groups lie between the two, so they do not overlap.
                let (mut to, rows) = values.split_at_mut(moved);
                gpu.copy_into(&rows.slice(..held), &mut to.slice_mut(..held))?;
            }
            _ => {}
        }
        *first = from;
        Ok(())
    }
}

/// The rows of an unfinished group and of the pass after them on a GPU, one after another.
#[derive(Debug)]
pub struct Joined<'p, T> {
    part: &'p mut Part<T>,
    /// The rows from the group's first on, where the part has no room for the pass.
    apart: Option<Buffer<T>>,
    /// The group's first position.
    from: usize,
    /// The pass's first position and the one after its last.
    start: usize,
    end: usize,
}

impl<T: Number> Part<T> {
    /// The unfinished group's ratio, its first position after `at` positions and the row of that.
    fn group_at(&self, at: usize) -> (usize, usize, usize) {
        let Shape::Group { ratio, first } = self.shape else {
            panic!("an unfinished group")
        };
        let from = at - at % ratio;
        (ratio, from, from - first)
    }

    /// The rows of its unfinished group with room after them for those of a pass of `tokens` from
    /// position `start` on, which the pass writes before any work reads them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    ///
    /// # Panics
    ///
    /// When it holds no unfinished group, or lies in host memory.
    pub fn joined(
        &mut self,
        gpu: &Gpu,
        start: Position,
        tokens: usize,
    ) -> Result<Joined<'_, T>, GpuError> {
        let start = start.0 as usize;
        let (ratio, from, row) = self.group_at(start);
        let (end, width) = (start + tokens, self.width);
        let apart = if row + end - from > Self::group_rows(ratio) {
            // SAFETY: the copy writes the group's rows, and the pass the others.
            let mut rows = unsafe { gpu.unwritten((end - from) * width) }?;
            if start > from {
                let held = row * width..(row + start - from) * width;
                let mut to = rows.slice_mut(..held.len());
                gpu.copy_into(&self.on_gpu().slice(held), &mut to)?;
            }
            Some(rows)
        } else {
            None
        };
        Ok(Joined {
            part: self,
            apart,
            from,
            start,
            end,
        })
    }

    /// The rows of its unfinished group with `new`, the pass's rows from position `start` on, after
    /// them.
    ///
    /// # Errors
    ///
    /// As [`Part::joined`].
    ///
    /// # Panics
    ///
    /// As [`Part::joined`], and when `new` is not whole rows.
    pub fn joined_with(
        &mut self,
        gpu: &Gpu,
        start: Position,
        new: Buffer<T>,
    ) -> Result<Joined<'_, T>, GpuError> {
        let tokens = new.len() / self.width;
        assert_eq!(new.len(), tokens * self.width, "whole rows");
        let at = start.0 as usize;
        let (ratio, from, _) = self.group_at(at);
        if at == from && tokens > Self::group_rows(ratio) {
            return Ok(Joined {
                part: self,
                apart: Some(new),
                from,
                start: at,
                end: at + tokens,
            });
        }
        let mut joined = self.joined(gpu, start, tokens)?;
        let (rows, first) = joined.pass();
        let mut to = rows.slice_mut(first..first + new.len());
        gpu.copy_into(&new.slice(..), &mut to)?;
        Ok(joined)
    }

    /// [`Part::joined`] in host memory: the rows from the group's first position on.
    ///
    /// # Panics
    ///
    /// When it holds no unfinished group, or lies on a GPU.
    pub fn joined_on_host(&mut self, start: Position, tokens: usize) -> &mut [T] {
        let start = start.0 as usize;
        let (ratio, from, mut row) = self.group_at(start);
        let (rows, width) = (start + tokens - from, self.width);
        if row + rows > Self::group_rows(ratio) {
            let values = self.on_host_mut();
            values.drain(..row * width);
            values.resize(rows.max(Self::group_rows(ratio)) * width, T::default());
            self.shape = Shape::Group { ratio, first: from };
            row = 0;
        }
        &mut self.on_host_mut()[row * width..(row + rows) * width]
    }

    /// Lets go of the rows in host memory that a pass up to position `end` took past the part's
    /// room, but for the unfinished group's.
    ///
    /// # Panics
    ///
    /// As [`Part::joined_on_host`].
    pub fn leave_on_host(&mut self, end: Position) {
        let (ratio, from, row) = self.group_at(end.0 as usize);
        let (held, width) = (end.0 as usize - from, self.width);
        let values = self.on_host_mut();
        if values.len() > Self::group_rows(ratio) * width {
            values.copy_within(row * width..(row + held) * width, 0);
            values.truncate(Self::group_rows(ratio) * width);
            values.shrink_to_fit();
            self.shape = Shape::Group { ratio, first: from };
        }
    }
}

impl<T: Number> Joined<'_, T> {
    /// The memory the rows lie in, and where in it the pass's own begin.
    pub fn pass(&mut self) -> (&mut Buffer<T>, usize) {
        let row = self.row(self.start) * self.part.width;
        let rows = match &mut self.apart {
            Some(rows) => rows,
            None => self.part.on_gpu_mut(),
        };
        (rows, row)
    }

    /// The rows of `positions`, from the group's first on.
    #[must_use]
    pub fn rows(&self, positions: Range<usize>) -> View<'_, T> {
        let width = self.part.width;
        let span = self.row(positions.start) * width..self.row(positions.end) * width;
        match &self.apart {
            Some(rows) => rows.slice(span),
            None => self.part.on_gpu().slice(span),
        }
    }

    /// The positions of the whole groups among the rows.
    #[must_use]
    pub fn whole(&self) -> Range<usize> {
        let (_, end, _) = self.part.group_at(self.end);
        self.from..end
    }

    /// The row of `position`.
    fn row(&self, position: usize) -> usize {
        match &self.apart {
            Some(_) => position - self.from,
            None => position - self.from + self.part.group_at(self.from).2,
        }
    }

    /// Leaves the part the unfinished group's rows, which the pass has written.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn keep(self, gpu: &Gpu) -> Result<(), GpuError> {
        let Some(rows) = &self.apart else {
            return Ok(());
        };
        let (ratio, from, _) = self.part.group_at(self.end);
        let width = self.part.width;
        self.part.shape = Shape::Group { ratio, first: from };
        let left = (from - self.from) * width..(self.end - self.from) * width;
        if left.is_empty() {
            return Ok(());
        }
        let mut to = self.part.on_gpu_mut().slice_mut(..left.len());
        gpu.copy_into(&rows.slice(left), &mut to)
    }
}

/// What is done to every part of a sequence in turn.
#[derive(Debug)]
pub struct Walk<'w> {
    gpu: Option<&'w Gpu>,
    doing: Doing<'w>,
}

#[derive(Debug)]
enum Doing<'w> {
    /// Gives each room for a pass up to position `to`, rows that grow so for `room` of at most `most`,
    /// and counts the bytes they all take.
    Room {
        to: usize,
        growth: Growth,
        room: usize,
        most: usize,
        bytes: usize,
    },
    /// Counts the bytes that the rows that grow so take with room for `room` positions.
    Grown {
        growth: Growth,
        room: usize,
        bytes: usize,
    },
    /// Counts the bytes of a copy of what a mark holds, or of all the parts hold.
    Count { all: bool, bytes: usize },
    /// Copies what a mark holds to the bytes of `to` from `end` on.
    Mark { to: &'w mut Values<u8>, end: usize },
    /// Takes what a mark holds from the bytes of `from` from `end` on.
    Back { from: &'w Values<u8>, end: usize },
    /// Copies what a pass writes over to the bytes of `to` from `end` on, or only counts it.
    Over {
        to: Option<&'w mut Values<u8>>,
        end: usize,
    },
    /// Takes what `pass` wrote over from the bytes of `from` from `end` on, to go on from `cut`
    /// inside it.
    Cut {
        pass: Range<usize>,
        cut: usize,
        from: &'w Values<u8>,
        end: usize,
    },
    /// Cuts the copy of each part in host memory, the first bytes of what it held, to those that it holds still,
    /// its rows of the positions before `same` among them, and counts the memory that the copies take.
    Keep {
        same: usize,
        seen: usize,
        saved: &'w mut Vec<Vec<u8>>,
        takes: Bytes,
    },
    /// Goes on with the copy of the first part that lacks bytes, by a `step`, and counts them: of those whose rows
    /// stay as later passes add more, where `stays`, else of those that each pass replaces.
    Save {
        stays: bool,
        step: Step,
        seen: usize,
        saved: &'w mut Vec<Vec<u8>>,
        copied: Bytes,
    },
    /// Takes what each part held from host memory.
    Load {
        saved: std::slice::Iter<'w, Vec<u8>>,
    },
}

impl Walk<'_> {
    /// Whether it copies what states hold.
    #[must_use]
    pub const fn copies_states(&self) -> bool {
        matches!(self.doing, Doing::Mark { .. } | Doing::Save { .. })
    }

    /// Whether it gives states what they held elsewhere.
    #[must_use]
    pub const fn replaces_states(&self) -> bool {
        matches!(self.doing, Doing::Back { .. } | Doing::Load { .. })
    }

    /// Does it to `part`, which holds what the first `at` positions leave.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy it.
    ///
    /// # Panics
    ///
    /// When it loads a sequence of another model.
    pub fn part<T: Number>(&mut self, part: &mut Part<T>, at: usize) -> Result<(), GpuError> {
        let gpu = self.gpu;
        let bytes = |span: &Range<usize>| span.len() * size_of::<T>();
        match &mut self.doing {
            Doing::Room {
                to,
                growth,
                room,
                most,
                bytes,
            } => {
                part.make_room(gpu, at, *to, (*growth, [*room, *most]))?;
                *bytes += part.values.bytes();
            }
            Doing::Grown {
                growth,
                room,
                bytes,
            } => {
                if matches!(part.shape, Shape::Rows { .. }) {
                    *bytes += growth.takes(part.rows_for(*room) * part.width * size_of::<T>());
                }
            }
            Doing::Count { all, bytes: count } => *count += bytes(&part.held(at, *all)),
            Doing::Mark { to, end } => {
                let span = part.held(at, false);
                if !span.is_empty() {
                    let len = bytes(&span);
                    part.values.copy_out(gpu, span, to, *end)?;
                    *end += len;
                }
            }
            Doing::Back { from, end } => {
                part.begin_group(at);
                let span = part.held(at, false);
                if !span.is_empty() {
                    let len = bytes(&span);
                    part.values.copy_in(gpu, span, from, *end)?;
                    *end += len;
                }
            }
            Doing::Over { to, end } => {
                if let Some(span) = part.written_over() {
                    let len = bytes(&span);
                    if let Some(to) = to {
                        part.values.copy_out(gpu, span, to, *end)?;
                    }
                    *end += len;
                }
            }
            Doing::Cut {
                pass,
                cut,
                from,
                end,
            } => {
                // A window's slots of the positions from `cut` on hold none that `cut` reaches.
                assert!(pass.end - *cut < STEP, "a pass inside a window's room");
                if let Some(span) = part.written_over() {
                    let len = bytes(&span);
                    part.values.copy_in(gpu, span, from, *end)?;
                    *end += len;
                }
            }
            Doing::Keep {
                same,
                seen,
                saved,
                takes,
            } => {
                if saved.len() == *seen {
                    saved.push(Vec::new());
                }
                takes.0 += part.keep(at, *same, &mut saved[*seen]).0;
                *seen += 1;
            }
            Doing::Save {
                stays,
                step,
                seen,
                saved,
                copied,
            } => {
                if *copied == Bytes(0) && matches!(part.shape, Shape::Rows { .. }) == *stays {
                    let to = &mut saved[*seen];
                    *copied = part.values.save(gpu, part.held(at, true), *step, to)?;
                }
                *seen += 1;
            }
            Doing::Load { saved } => {
                let saved = saved.next().expect("a sequence of this model");
                part.values.load(gpu, saved)?;
            }
        }
        Ok(())
    }
}

/// A place a sequence can go back to.
#[derive(Debug)]
struct Mark<N> {
    /// The position of its next token there.
    at: usize,
    notes: N,
    /// What each part held that a later pass writes over, one after another.
    held: Values<u8>,
}

/// What a pass that can be taken back wrote over.
#[derive(Debug)]
struct Undo<N> {
    start: usize,
    tokens: Vec<TokenId>,
    notes: N,
    /// What it wrote over that going back inside it needs.
    slots: Values<u8>,
}

/// A conversation's tokens as a model keeps them, and the places it can go back to.
#[derive(Debug)]
pub struct Sequence<P: Parts> {
    parts: P,
    /// The position of its next token.
    next: usize,
    /// The rows that some of its tokens enter as.
    given: Given,
    /// The most positions it holds.
    most: usize,
    growth: Growth,
    /// The positions its rows have room for.
    room: usize,
    /// The bytes its parts take.
    bytes: usize,
    /// Earliest first.
    marks: Vec<Mark<P::Notes>>,
    undo: Option<Box<Undo<P::Notes>>>,
    /// The memory of an undo, for the next.
    spare: Values<u8>,
    copy: Option<Box<Copied<P::Notes>>>,
}

/// The most bytes of the first piece into new memory, whose time tells how many the next may have: new memory takes
/// several times as long to write.
const NEW: Bytes = Bytes::mib(1);

/// How much of a part or a mark is copied to host memory at a time.
#[derive(Clone, Copy, Debug)]
enum Step {
    /// At most so many bytes, as a request that comes meanwhile waits for them.
    Piece(Bytes),
    /// All that the copy lacks, as a prompt waits for the whole copy.
    Whole,
}

/// A sequence's copy in host memory: as it was when last copied, or on the way to what it is, each part and mark
/// then the first bytes of the sequence's.
#[derive(Debug)]
struct Copied<N> {
    saved: Saved<N>,
    /// The positions whose rows the sequence has kept since the copy began or last went on.
    same: usize,
    /// Whether the sequence is as it was when the copy began or last went on.
    current: bool,
    /// The memory of the marks that the sequence has let go, for those that the copy lacks: new memory is cleared
    /// page by page as a copy first writes it.
    spare: Vec<Vec<u8>>,
    /// The memory it takes until it is up to date, though it may hold fewer bytes meanwhile; none from then on.
    takes: Bytes,
}

/// A sequence in host memory, with the places it can go back to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Saved<N> {
    next: usize,
    notes: N,
    /// What each part holds.
    parts: Vec<Vec<u8>>,
    /// Earliest first.
    marks: Vec<SavedMark<N>>,
}

/// A mark in host memory.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SavedMark<N> {
    at: usize,
    notes: N,
    held: Vec<u8>,
}

impl<N> Saved<N> {
    /// The position of its next token.
    #[must_use]
    pub fn next(&self) -> Position {
        Position::after(self.next)
    }

    /// Where the sequence can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        self.marks
            .iter()
            .map(|mark| Position::after(mark.at))
            .collect()
    }

    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        let marks = self.marks.iter().map(|mark| &mark.held);
        Bytes(self.parts.iter().chain(marks).map(Vec::len).sum())
    }
}

impl<P: Parts> Sequence<P> {
    /// A sequence of at most `most` tokens that holds none yet, in `parts`.
    #[must_use]
    pub fn new(parts: P, most: TokenCount) -> Self {
        Self {
            parts,
            next: 0,
            given: Given::default(),
            most: most.0 as usize,
            growth: Growth::Copied,
            room: 0,
            bytes: 0,
            marks: Vec::new(),
            undo: None,
            spare: Values::default(),
            copy: None,
        }
    }

    /// The sequence, whose rows grow as they can on `gpu`, or in host memory without one.
    #[must_use]
    pub fn on(mut self, gpu: Option<&Gpu>) -> Self {
        let page = gpu.and_then(Gpu::page);
        self.growth = page.map_or(Growth::Copied, |page| Growth::InPlace { page: page.0 });
        self
    }

    /// The position of its next token.
    #[must_use]
    pub fn next(&self) -> Position {
        Position::after(self.next)
    }

    /// Has the tokens of later passes enter as the rows of `given` at its positions, and as their embeddings at
    /// all others.
    pub fn give(&mut self, given: Given) {
        self.given = given;
    }

    /// The rows that some of its tokens enter as.
    #[must_use]
    pub const fn given(&self) -> &Given {
        &self.given
    }

    /// How `tokens`, its next, enter.
    #[must_use]
    pub fn entering<'t>(&'t self, tokens: &'t [TokenId]) -> Entering<'t> {
        self.given.over(self.next(), tokens)
    }

    /// What it holds.
    #[must_use]
    pub const fn parts(&self) -> &P {
        &self.parts
    }

    /// What it holds, for a pass to write.
    pub const fn parts_mut(&mut self) -> &mut P {
        &mut self.parts
    }

    /// Where it can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        self.marks
            .iter()
            .map(|mark| Position::after(mark.at))
            .collect()
    }

    /// The most tokens of a pass that [`Sequence::cut`] takes it back inside.
    #[must_use]
    pub fn back(&self) -> usize {
        P::BACK.min(STEP)
    }

    /// The positions its rows have room for.
    #[must_use]
    pub const fn room(&self) -> usize {
        self.room
    }

    /// The positions its rows have room for once it reads those before `end` and a step after them.
    #[must_use]
    pub fn room_to(&self, end: Position) -> usize {
        let to = self.reach(end);
        if to > self.room {
            self.growth.room(to, self.most)
        } else {
            self.room
        }
    }

    /// The positions that reading those before `end` and a step after them takes.
    fn reach(&self, end: Position) -> usize {
        let end = end.0 as usize;
        (end + STEP).min(self.most.max(end))
    }

    /// The positions its rows have room for, unless a pass of `tokens` or the step after it has them
    /// grow.
    #[must_use]
    pub fn stays(&self, tokens: usize) -> Option<usize> {
        let end = Position::after(self.next + tokens);
        Some(self.room).filter(|&room| room == self.room_to(end))
    }

    /// The bytes it takes, its marks' among them.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        let marks = self.marks.iter().map(|mark| mark.held.bytes());
        let undo = self.undo.as_ref().map_or(0, |undo| undo.slots.bytes());
        let undo = undo + self.spare.bytes();
        Bytes(self.bytes + marks.sum::<usize>() + undo + self.parts.beside().0)
    }

    /// The bytes its rows that grow take with room for `room` positions.
    fn grown(&mut self, room: usize) -> usize {
        let growth = self.growth;
        let doing = Doing::Grown {
            growth,
            room,
            bytes: 0,
        };
        match self.walk(None, doing) {
            Ok(Doing::Grown { bytes, .. }) => bytes,
            _ => unreachable!("counting copies nothing"),
        }
    }

    /// The memory it needs beyond what it holds, to read the positions `reads` and a step's drafts
    /// after them, where a pass, its states and its marks take `pass`; with more than one pass its
    /// rows may grow `again`. A step that it has room for runs in what the passes before left.
    pub fn needs(&mut self, reads: &Range<Position>, pass: Bytes, again: bool) -> Bytes {
        let tokens = (reads.end.0 - reads.start.0) as usize;
        if tokens <= STEP && self.room_to(reads.end) == self.room {
            return Bytes(0);
        }
        self.takes(reads.end, pass, again)
    }

    /// The memory it takes beyond what it holds, to read the positions before `end` and a step's drafts
    /// after them, where a pass, its states and its marks take `pass`; with more than one pass its rows
    /// may grow `again`.
    pub fn takes(&mut self, end: Position, pass: Bytes, again: bool) -> Bytes {
        let room = self.room_to(end);
        let held = self.grown(self.room);
        let rows = match self.growth {
            _ if room == self.room => 0,
            Growth::InPlace { .. } => self.grown(room) - held,
            // Rows lie beside those they grow from.
            Growth::Copied if again => self.grown(room) + self.grown(self.reach(end)),
            Growth::Copied => self.grown(room),
        };
        let beside = self.bytes().0.saturating_sub(held);
        Bytes(rows + pass.0.saturating_sub(beside))
    }

    /// The bytes of a copy of it in host memory, its marks' among them.
    pub fn copy_bytes(&mut self) -> Bytes {
        let marks: usize = self.marks.iter().map(|mark| mark.held.bytes()).sum();
        Bytes(self.count(true) + marks)
    }

    /// The bytes of a copy of what a mark holds, or of `all` its parts hold.
    fn count(&mut self, all: bool) -> usize {
        match self.walk(None, Doing::Count { all, bytes: 0 }) {
            Ok(Doing::Count { bytes, .. }) => bytes,
            _ => unreachable!("counting copies nothing"),
        }
    }

    /// Does `doing` to each part in turn, and gives it back.
    fn walk<'w>(&mut self, gpu: Option<&'w Gpu>, doing: Doing<'w>) -> Result<Doing<'w>, GpuError> {
        let mut walk = Walk { gpu, doing };
        self.parts.walk(self.next, &mut walk)?;
        Ok(walk.doing)
    }

    /// Gives its parts room for the positions before `to`, on `gpu`, else in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn make_room(&mut self, gpu: Option<&Gpu>, to: Position) -> Result<(), GpuError> {
        let to = to.0 as usize;
        let room = if to > self.room {
            self.growth.room(to, self.most)
        } else {
            self.room
        };
        let doing = Doing::Room {
            to,
            growth: self.growth,
            room,
            most: self.most,
            bytes: 0,
        };
        if let Doing::Room { bytes, .. } = self.walk(gpu, doing)? {
            (self.room, self.bytes) = (room, bytes);
        }
        Ok(())
    }

    /// Readies it for a pass of `tokens`, which [`Sequence::cut`] can take back inside where `back`
    /// and it has at most [`Sequence::back`] tokens: what it writes over is kept. The pass before
    /// can be taken back no more.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn begin(
        &mut self,
        gpu: Option<&Gpu>,
        tokens: &[TokenId],
        back: bool,
    ) -> Result<(), GpuError> {
        self.settle();
        self.make_room(gpu, Position::after(self.next + tokens.len()))?;
        if !back || !(2..=self.back()).contains(&tokens.len()) {
            return Ok(());
        }
        let count = Doing::Over { to: None, end: 0 };
        let Doing::Over { end: bytes, .. } = self.walk(gpu, count)? else {
            unreachable!("a walk does what it was given");
        };
        let mut slots = roomy(gpu, mem::take(&mut self.spare), bytes)?;
        let copy = Doing::Over {
            to: Some(&mut slots),
            end: 0,
        };
        self.walk(gpu, copy)?;
        self.undo = Some(Box::new(Undo {
            start: self.next,
            tokens: tokens.to_vec(),
            notes: self.parts.notes().clone(),
            slots,
        }));
        Ok(())
    }

    /// Lets go of what taking back the last pass needs: it stays read. What it holds may then change.
    pub fn settle(&mut self) {
        if let Some(undo) = self.undo.take() {
            self.spare = undo.slots;
        }
        self.copy_to(self.next);
    }

    /// Notes that its copy in host memory is out of date, with the rows before `to` the same.
    fn copy_to(&mut self, to: usize) {
        if let Some(copy) = &mut self.copy {
            copy.same = copy.same.min(to);
            copy.current = false;
        }
    }

    /// Goes on to `to`, the position after the last token a pass has read.
    pub const fn read_to(&mut self, to: Position) {
        self.next = to.0 as usize;
    }

    /// Takes it back to `to` inside its last pass, after one of its tokens: the parts hold what the
    /// pass left before `to`, but for states, which are the model's to take back; the notes are as
    /// before the pass. Gives the pass's tokens before `to`, or `None`, the sequence as it is, where
    /// the pass cannot be taken back there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them back; the sequence is then of no use.
    pub fn cut(
        &mut self,
        gpu: Option<&Gpu>,
        to: Position,
    ) -> Result<Option<Vec<TokenId>>, GpuError> {
        let (to, end) = (to.0 as usize, self.next);
        let inside = |undo: &mut Box<Undo<P::Notes>>| (undo.start + 1..end).contains(&to);
        let Some(mut undo) = self.undo.take_if(inside) else {
            return Ok(None);
        };
        probes::go_back_start(self.next());
        let back = Doing::Cut {
            pass: undo.start..end,
            cut: to,
            from: &undo.slots,
            end: 0,
        };
        self.walk(gpu, back)?;
        self.spare = undo.slots;
        *self.parts.notes_mut() = undo.notes;
        self.copy_to(to);
        self.next = to;
        undo.tokens.truncate(to - undo.start);
        probes::go_back_done(self.next());
        Ok(Some(undo.tokens))
    }

    /// Marks where it stands between two passes, to go back to, the earliest of [`MARKS`] leaving
    /// for it; gives whether it made a mark there, as it keeps one a position and none before its
    /// first token.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy it; the sequence goes on without it.
    pub fn mark(&mut self, gpu: Option<&Gpu>) -> Result<bool, GpuError> {
        let latest = self.marks.last().map_or(0, |mark| mark.at);
        if latest == self.next {
            return Ok(false);
        }
        probes::mark_start(self.next());
        let bytes = self.count(false);
        let memory = if self.marks.len() == MARKS {
            self.marks.remove(0).held
        } else {
            Values::default()
        };
        let mut held = roomy(gpu, memory, bytes)?;
        let to = &mut held;
        self.walk(gpu, Doing::Mark { to, end: 0 })?;
        self.marks.push(Mark {
            at: self.next,
            notes: self.parts.notes().clone(),
            held,
        });
        self.copy_to(self.next);
        probes::mark_done(Bytes(bytes));
        Ok(true)
    }

    /// Takes it back to its last mark at or before `to`, without what it read since and its later
    /// marks, and gives the mark's position; `None`, the sequence as it is, when it has no such
    /// mark.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the mark back; the sequence is then of no use.
    pub fn rewind(
        &mut self,
        gpu: Option<&Gpu>,
        to: Position,
    ) -> Result<Option<Position>, GpuError> {
        let found = (self.marks.iter()).rposition(|mark| mark.at <= to.0 as usize);
        let Some(mark) = found.and_then(|last| {
            self.marks.truncate(last + 1);
            self.marks.pop()
        }) else {
            return Ok(None);
        };
        probes::go_back_start(self.next());
        self.settle();
        self.copy_to(mark.at);
        self.next = mark.at;
        self.parts.notes_mut().clone_from(&mark.notes);
        let from = &mark.held;
        self.walk(gpu, Doing::Back { from, end: 0 })?;
        self.marks.push(mark);
        probes::go_back_done(self.next());
        Ok(Some(self.next()))
    }

    /// Whether its copy in host memory is under way or done: it has not changed since
    /// [`Sequence::save_piece`] began it.
    #[must_use]
    pub fn saving(&self) -> bool {
        self.copy.as_ref().is_some_and(|copy| copy.current)
    }

    /// Adds at most `most` bytes, but at least one number, of a part or a mark to its copy in host memory, and gives
    /// how many; `None` where the copy is up to date. The marks and the rows that the copy holds from before are not
    /// copied again, whether it was brought to its end or not.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn save_piece(
        &mut self,
        gpu: Option<&Gpu>,
        most: Bytes,
    ) -> Result<Option<Bytes>, GpuError> {
        probes::save_start(self.next());
        let mut copy = self.take_copy();
        let copied = self.save_next(gpu, &mut copy, Step::Piece(most));
        self.copy = Some(copy);
        probes::save_done();
        copied
    }

    /// Brings `copy` a `step` nearer to what it holds, as [`Sequence::save_piece`] says.
    fn save_next(
        &mut self,
        gpu: Option<&Gpu>,
        copy: &mut Copied<P::Notes>,
        step: Step,
    ) -> Result<Option<Bytes>, GpuError> {
        if !copy.current {
            self.keep_same(copy)?;
        }
        // What later passes leave as it is comes first, so that it is copied however often they break the copy off.
        if let Some(copied) = self.save_part(gpu, &mut copy.saved, true, step)? {
            return Ok(Some(copied));
        }
        if let Some(copied) = self.save_mark(gpu, copy, step)? {
            return Ok(Some(copied));
        }
        if let Some(copied) = self.save_part(gpu, &mut copy.saved, false, step)? {
            return Ok(Some(copied));
        }
        // TODO: give a mark's memory back in pieces too: in small pages, Flash-Next's 122 MB take about 11 ms.
        if copy.spare.pop().is_some() {
            return Ok(Some(Bytes(0)));
        }
        copy.takes = Bytes(0);
        Ok(None)
    }

    /// Brings `saved` a `step` nearer to what the first part holds that it lacks bytes of: one whose rows stay as
    /// later passes add more, where `stays`, else one that each pass replaces.
    fn save_part(
        &mut self,
        gpu: Option<&Gpu>,
        saved: &mut Saved<P::Notes>,
        stays: bool,
        step: Step,
    ) -> Result<Option<Bytes>, GpuError> {
        let save = Doing::Save {
            stays,
            step,
            seen: 0,
            saved: &mut saved.parts,
            copied: Bytes(0),
        };
        match self.walk(gpu, save)? {
            Doing::Save { copied, .. } if copied > Bytes(0) => Ok(Some(copied)),
            _ => Ok(None),
        }
    }

    /// Brings `copy` a `step` nearer to the first mark that it lacks bytes of.
    fn save_mark(
        &self,
        gpu: Option<&Gpu>,
        copy: &mut Copied<P::Notes>,
        step: Step,
    ) -> Result<Option<Bytes>, GpuError> {
        let Copied { saved, spare, .. } = copy;
        let there =
            |n: usize, mark: &Mark<_>| saved.marks.get(n).filter(|saved| saved.at == mark.at);
        let lacks = |(n, mark): &(usize, &Mark<_>)| {
            there(*n, mark).is_none_or(|saved| saved.held.len() < mark.held.len())
        };
        let Some((n, mark)) = self.marks.iter().enumerate().find(lacks) else {
            return Ok(None);
        };
        if there(n, mark).is_none() {
            let mut held = spare.pop().unwrap_or_default();
            held.clear();
            let (at, notes) = (mark.at, mark.notes.clone());
            saved.marks.insert(n, SavedMark { at, notes, held });
        }
        let held = &mut saved.marks[n].held;
        (mark.held.save(gpu, 0..mark.held.len(), step, held)).map(Some)
    }

    /// Cuts `copy` to what the sequence, which has changed, still holds of it.
    fn keep_same(&mut self, copy: &mut Copied<P::Notes>) -> Result<(), GpuError> {
        let Copied {
            saved,
            same,
            current,
            spare,
            takes,
        } = copy;
        saved.next = self.next;
        saved.notes.clone_from(self.parts.notes());
        let copies = (saved.marks.iter().map(|mark| &mark.held)).chain(&*spare);
        let marks: [usize; 2] = [
            copies.map(Vec::len).sum(),
            self.marks.iter().map(|mark| mark.held.bytes()).sum(),
        ];
        let held = |at: usize| self.marks.iter().any(|mark| mark.at == at);
        let gone = (saved.marks).extract_if(.., |mark| mark.at > *same || !held(mark.at));
        spare.extend(gone.map(|mark| mark.held));
        let keep = Doing::Keep {
            same: *same,
            seen: 0,
            saved: &mut saved.parts,
            takes: Bytes(0),
        };
        if let Doing::Keep { takes: parts, .. } = self.walk(None, keep)? {
            *takes = Bytes(parts.0 + marks[0].max(marks[1]));
        }
        *same = usize::MAX;
        *current = true;
        Ok(())
    }

    /// Its copy in host memory, with its marks; the sequence keeps none. For a prompt that waits: what the copy lacks
    /// of each part and mark is copied at once.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn save(&mut self, gpu: Option<&Gpu>) -> Result<Saved<P::Notes>, GpuError> {
        probes::save_start(self.next());
        let mut copy = self.take_copy();
        while (self.save_next(gpu, &mut copy, Step::Whole)?).is_some() {}
        probes::save_done();
        Ok(copy.saved)
    }

    /// The copy it has in host memory, or the empty beginning of one.
    fn take_copy(&mut self) -> Box<Copied<P::Notes>> {
        self.copy.take().unwrap_or_else(|| {
            Box::new(Copied {
                saved: Saved {
                    next: self.next,
                    notes: self.parts.notes().clone(),
                    parts: Vec::new(),
                    marks: Vec::new(),
                },
                same: 0,
                current: false,
                spare: Vec::new(),
                takes: Bytes(0),
            })
        })
    }

    /// Host memory that its copy takes.
    #[must_use]
    pub fn copied(&self) -> Bytes {
        (self.copy.as_ref()).map_or(Bytes(0), |copy| {
            let spare: usize = copy.spare.iter().map(Vec::len).sum();
            Bytes(copy.saved.bytes().0 + spare).max(copy.takes)
        })
    }

    /// Lets go of its copy in host memory.
    pub fn drop_copy(&mut self) {
        self.copy = None;
    }

    /// Takes what `saved` holds, on `gpu`, else in host memory, and keeps `saved` as its copy; the
    /// sequence has read nothing yet.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    ///
    /// # Panics
    ///
    /// When `saved` is of a sequence of another model.
    pub fn load(&mut self, gpu: Option<&Gpu>, saved: Saved<P::Notes>) -> Result<(), GpuError> {
        probes::restore_start(saved.bytes());
        self.next = saved.next;
        self.parts.notes_mut().clone_from(&saved.notes);
        if self.next > 0 {
            self.make_room(gpu, self.next())?;
            let parts = saved.parts.iter();
            self.walk(gpu, Doing::Load { saved: parts })?;
        }
        let mark = |mark: &SavedMark<P::Notes>| {
            let mut held = roomy(gpu, Values::default(), mark.held.len())?;
            held.load(gpu, &mark.held)?;
            Ok(Mark {
                at: mark.at,
                notes: mark.notes.clone(),
                held,
            })
        };
        self.marks = saved
            .marks
            .iter()
            .map(mark)
            .collect::<Result<_, GpuError>>()?;
        self.copy = Some(Box::new(Copied {
            saved,
            same: usize::MAX,
            current: false,
            spare: Vec::new(),
            takes: Bytes(0),
        }));
        probes::restore_done(self.next());
        Ok(())
    }
}

/// `memory` where it has room for `bytes`, else as many zeros in its place.
fn roomy(gpu: Option<&Gpu>, memory: Values<u8>, bytes: usize) -> Result<Values<u8>, GpuError> {
    if memory.len() >= bytes {
        return Ok(memory);
    }
    drop(memory);
    Values::zeros(gpu, bytes)
}
