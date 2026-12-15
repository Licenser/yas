//! The ids a draft's head reads: the vocabulary's first, whose merges are the most frequent, and
//! those its sequence has read past them.

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;
use std::collections::HashSet;

/// The ids of a draft head's rows: the first `first` ids, then each id past them that a sequence
/// has read, once, in the order first read.
#[derive(Clone, Debug)]
pub struct HeadIds {
    first: usize,
    later: Vec<TokenId>,
    held: HashSet<TokenId>,
}

impl HeadIds {
    /// The first `first` ids, none read past them yet.
    #[must_use]
    pub fn new(first: usize) -> Self {
        Self {
            first,
            later: Vec::new(),
            held: HashSet::new(),
        }
    }

    /// Notes `tokens` read; whether that added a row.
    pub fn read(&mut self, tokens: &[TokenId]) -> bool {
        let before = self.later.len();
        for &token in tokens {
            if token.0 as usize >= self.first && self.held.insert(token) {
                self.later.push(token);
            }
        }
        self.later.len() > before
    }

    /// The ids read past the first ones, in the order first read.
    #[must_use]
    pub fn later(&self) -> &[TokenId] {
        &self.later
    }

    /// How many rows the head has.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.first + self.later.len()
    }

    /// The id of the head's row `row`.
    ///
    /// # Panics
    ///
    /// When the head has no such row.
    #[must_use]
    pub fn id(&self, row: usize) -> TokenId {
        match row.checked_sub(self.first) {
            Some(later) => self.later[later],
            None => TokenId(u32::try_from(row).expect("ids fit in u32")),
        }
    }
}
