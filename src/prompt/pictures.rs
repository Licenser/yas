//! The pictures in a prompt: every picture's tokens have the same id, so those alone do not tell which it is.

#[cfg(test)]
mod tests;

use crate::tokens::Position;
use std::ops::Range;

/// Tells a picture from others: the SHA-256 of what an image encoder makes its rows from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureId(pub [u8; 32]);

/// The pictures in a prompt, earliest first, each by the positions of its tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pictures(Vec<(Range<Position>, PictureId)>);

impl Pictures {
    /// Has the tokens at the positions `at` stand for `picture`.
    ///
    /// # Panics
    ///
    /// When there are no positions, or they do not follow those of the pictures before.
    pub fn put(&mut self, at: Range<Position>, picture: PictureId) {
        assert!(!at.is_empty(), "a picture of a token or more");
        let last = self.0.last().map_or(Position(0), |(before, _)| before.end);
        assert!(last <= at.start, "pictures in the order of their positions");
        self.0.push((at, picture));
    }

    /// How many of the first `tokens` tokens, alike in a prompt with these pictures and one with those of
    /// `other`, stand for the same in both.
    #[must_use]
    pub fn shared(&self, other: &Self, tokens: usize) -> usize {
        let alike = (self.0.iter().zip(&other.0))
            .take_while(|(one, other)| one == other)
            .count();
        let parting = [self, other].map(|pictures| pictures.0.get(alike));
        (parting.into_iter().flatten())
            .map(|(at, _)| at.start.0 as usize)
            .fold(tokens, usize::min)
    }
}
