//! The logits after a token, as far as what reads them needs them.

use crate::sampler;
use crate::tokens::TokenId;

/// What a reader needs of the logits after a token; it may be given more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Needs {
    #[default]
    All,
    /// That of the token a greedy pick takes: the likeliest, the lowest id among equals.
    Greedy,
    /// Those of this many of the likeliest tokens, 1 or more, the lowest ids among equals.
    Likeliest(usize),
}

/// The logits after a token.
#[derive(Clone, Debug, PartialEq)]
pub enum Logits {
    /// One for each token of the vocabulary.
    All(Vec<f32>),
    /// Those of the likeliest tokens, one at least, in the order of their ids.
    Likeliest { ids: Vec<TokenId>, logits: Vec<f32> },
}

impl Default for Logits {
    fn default() -> Self {
        Self::All(Vec::new())
    }
}

impl Logits {
    /// One for each token of the vocabulary, for a reader that needs them all.
    ///
    /// # Panics
    ///
    /// When it holds only those of the likeliest tokens.
    #[must_use]
    pub fn into_all(self) -> Vec<f32> {
        match self {
            Self::All(logits) => logits,
            Self::Likeliest { .. } => panic!("all logits, as the reader needs them"),
        }
    }

    /// [`Logits::into_all`] of logits that stay.
    ///
    /// # Panics
    ///
    /// As [`Logits::into_all`].
    #[must_use]
    pub fn all(&self) -> &[f32] {
        match self {
            Self::All(logits) => logits,
            Self::Likeliest { .. } => panic!("all logits, as the reader needs them"),
        }
    }

    /// [`Logits::all`], to weigh in place.
    ///
    /// # Panics
    ///
    /// As [`Logits::into_all`].
    #[must_use]
    pub fn all_mut(&mut self) -> &mut [f32] {
        match self {
            Self::All(logits) => logits,
            Self::Likeliest { .. } => panic!("all logits, as the reader needs them"),
        }
    }

    /// The likeliest token, the lowest id among equals.
    #[must_use]
    pub fn greedy(&self) -> TokenId {
        match self {
            Self::All(logits) => sampler::greedy(logits),
            Self::Likeliest { ids, logits } => ids[sampler::greedy(logits).0 as usize],
        }
    }
}
