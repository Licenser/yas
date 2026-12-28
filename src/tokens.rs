//! Token-level units shared by the API and the engine.

use serde::{Deserialize, Serialize};
use std::ops::Add;

/// A number of tokens.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
#[repr(transparent)]
pub struct TokenCount(pub u32);

impl TokenCount {
    /// `tokens` tokens, or the most it counts where they are more.
    #[must_use]
    pub fn of(tokens: usize) -> Self {
        Self(u32::try_from(tokens).unwrap_or(u32::MAX))
    }
}

impl Add for TokenCount {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

/// A token's index in the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TokenId(pub u32);

/// The tokens that a prompt has for a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureTokens {
    /// Stands for each row that an encoder gives for it.
    pub row: TokenId,
    /// What follows each line of those, where something does.
    pub ends: Option<LineEnds>,
}

/// The tokens after the lines of a picture, which enter a model as their embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineEnds {
    /// After each line but the last.
    pub line: TokenId,
    /// After the last.
    pub picture: TokenId,
}

/// A token's index in its sequence, counted from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position(pub u32);

impl Position {
    /// That of the token after `tokens` tokens.
    ///
    /// # Panics
    ///
    /// When the tokens are more than positions count.
    #[must_use]
    pub fn after(tokens: usize) -> Self {
        Self(u32::try_from(tokens).expect("positions fit in u32"))
    }
}
