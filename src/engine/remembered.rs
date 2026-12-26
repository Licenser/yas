//! Brings the rows of the n-grams that text read most before this start into memory.

use super::Desk;
use super::between::Work;
use crate::lookup::remembered::Remembered;

impl Work<Desk<'_, '_, '_, '_>> for Remembered {
    /// Reads the rows of a few, which takes a disk about a millisecond.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        (desk.model.lookups()).is_some_and(|lookups| self.recall(&lookups))
    }

    /// Drops nothing: the rows that are left come after the answer.
    fn give_way(&mut self) {}
}
