//! The ids a draft's head reads: the vocabulary's first, whose merges are the most frequent, and
//! those its sequence has read past them.

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;
use std::collections::HashSet;
use std::sync::Arc;

/// The ids of a draft head's rows: the first `first` ids, then each id past them that a sequence
/// has read, once, in the order first read, with the others of its run. Copies share the latter until one reads another.
#[derive(Clone, Debug)]
pub struct HeadIds {
    first: usize,
    /// How many of the output's rows lie together, which the head takes at once.
    run: u32,
    later: Arc<Later>,
}

#[derive(Clone, Debug, Default)]
struct Later {
    /// The first of each run.
    ids: Vec<TokenId>,
    held: HashSet<TokenId>,
}

impl HeadIds {
    /// The first `first` ids, none read past them yet.
    #[must_use]
    pub fn new(first: usize) -> Self {
        Self::in_runs(first, 1)
    }

    /// The first `first` ids, for an output whose rows come in runs of `run`.
    ///
    /// # Panics
    ///
    /// When `first` is not whole runs, or a run's ids do not fit in u32.
    #[must_use]
    pub fn in_runs(first: usize, run: usize) -> Self {
        assert!(first.is_multiple_of(run), "whole runs of {run}");
        let run = u32::try_from(run).expect("a run's ids fit in u32");
        Self {
            first,
            run,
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
            let start = TokenId(token.0 / self.run * self.run);
            if token.0 as usize >= self.first && !self.later.held.contains(&start) {
                let later = Arc::make_mut(&mut self.later);
                later.held.insert(start);
                later.ids.push(start);
            }
        }
    }

    /// Whether the two are copies of one another, with the same rows.
    #[must_use]
    pub fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.later, &other.later)
    }

    /// The first id of each run read past the first ones, in the order first read.
    #[must_use]
    pub fn later(&self) -> &[TokenId] {
        &self.later.ids
    }

    /// How many ids a run has.
    #[must_use]
    pub const fn run(&self) -> u32 {
        self.run
    }

    /// How many rows the head has.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.first + self.later.ids.len() * self.run as usize
    }

    /// The id of the head's row `row`.
    ///
    /// # Panics
    ///
    /// When the head has no such row.
    #[must_use]
    pub fn id(&self, row: usize) -> TokenId {
        let run = self.run as usize;
        let id = match row.checked_sub(self.first) {
            Some(later) => self.later.ids[later / run].0 as usize + later % run,
            None => row,
        };
        TokenId(u32::try_from(id).expect("ids fit in u32"))
    }
}
