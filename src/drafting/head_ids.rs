//! The ids a draft's head reads: the vocabulary's first, whose merges are the most frequent, and
//! those its sequence has read past them.

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;
use std::collections::HashSet;
use std::sync::Arc;

/// The ids of a draft head's rows: the first `first` ids, then each id past them that a sequence
/// has read, once, in the order first read. Copies share the latter until one reads another.
#[derive(Clone, Debug)]
pub struct HeadIds {
    first: usize,
    later: Arc<Later>,
}

#[derive(Clone, Debug, Default)]
struct Later {
    ids: Vec<TokenId>,
    held: HashSet<TokenId>,
}

impl HeadIds {
    /// The first `first` ids, none read past them yet.
    #[must_use]
    pub fn new(first: usize) -> Self {
        Self {
            first,
            later: Arc::default(),
        }
    }

    /// How many of the vocabulary's first ids it has.
    #[must_use]
    pub const fn first(&self) -> usize {
        self.first
    }

    /// Notes `tokens` read.
    pub fn read(&mut self, tokens: &[TokenId]) {
        for &token in tokens {
            if token.0 as usize >= self.first && !self.later.held.contains(&token) {
                let later = Arc::make_mut(&mut self.later);
                later.held.insert(token);
                later.ids.push(token);
            }
        }
    }

    /// Whether the two are copies of one another, with the same rows.
    #[must_use]
    pub fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.later, &other.later)
    }

    /// The ids read past the first ones, in the order first read.
    #[must_use]
    pub fn later(&self) -> &[TokenId] {
        &self.later.ids
    }

    /// How many rows the head has.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.first + self.later.ids.len()
    }

    /// The id of the head's row `row`.
    ///
    /// # Panics
    ///
    /// When the head has no such row.
    #[must_use]
    pub fn id(&self, row: usize) -> TokenId {
        match row.checked_sub(self.first) {
            Some(later) => self.later.ids[later],
            None => TokenId(u32::try_from(row).expect("ids fit in u32")),
        }
    }
}
