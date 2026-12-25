//! A sequence for the tests of one part of a model's memory.

use super::{Parts, STEP, Saved, Sequence, Walk};
use crate::gpu::GpuError;
use crate::tokens::TokenCount;

/// The most tokens such a sequence holds.
pub(crate) const MOST: TokenCount = TokenCount(1 << 16);

/// How a test's sequence shows what it holds to a walk.
type Show<M> = fn(&mut M, usize, &mut Walk) -> Result<(), GpuError>;

/// What a test's sequence holds, without notes.
pub(crate) struct Only<M> {
    pub held: M,
    show: Show<M>,
    notes: (),
}

/// A sequence that holds `held`, shown to a walk by `show`.
pub(crate) fn only<M>(held: M, show: Show<M>) -> Sequence<Only<M>> {
    let only = Only {
        held,
        show,
        notes: (),
    };
    Sequence::new(only, MOST)
}

/// The bytes of each part that `saved` holds, in the order a walk shows them.
pub(crate) fn parts<N>(saved: &Saved<N>) -> &[Vec<u8>] {
    &saved.parts
}

impl<M> Parts for Only<M> {
    type Notes = ();

    const BACK: usize = STEP;

    fn notes(&self) -> &() {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut () {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        (self.show)(&mut self.held, next, walk)
    }
}
