//! Scores the read that ended last, a slice at a time between answers.

use super::Desk;
use super::between::Work;

/// The scoring of the last read, which the places hold.
pub(super) struct Scores;

impl Work<Desk<'_, '_, '_, '_>> for Scores {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        desk.model.places().score_slice()
    }

    /// The places keep the scoring, and a read that begins scores what is left first.
    fn give_way(&mut self) {}
}
