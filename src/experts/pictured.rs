//! Which of a pass's tokens are a picture's.

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;
use std::mem;
use std::ops::Range;

/// The tokens of a pass that are a picture's: runs of tokens next to each other, by their places in the pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pictured(Vec<Range<usize>>);

impl Pictured {
    /// No tokens, as in a pass over text.
    pub const NONE: Self = Self(Vec::new());

    /// Those of `tokens` that are `picture`.
    #[must_use]
    pub fn among(tokens: &[TokenId], picture: Option<TokenId>) -> Self {
        let Some(picture) = picture else {
            return Self::NONE;
        };
        let mut next = 0;
        let runs = tokens.chunk_by(|a, b| (*a == picture) == (*b == picture));
        let runs = runs.filter_map(|run| {
            let start = next;
            next += run.len();
            (run[0] == picture).then_some(start..next)
        });
        Self(runs.collect())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the token at `place` is one.
    #[must_use]
    pub fn holds(&self, place: usize) -> bool {
        self.0.iter().any(|run| run.contains(&place))
    }

    /// Those from the token at `first` on, by their places counted from it.
    #[must_use]
    pub fn since(&self, first: usize) -> Self {
        let left = self.0.iter().filter(|run| run.end > first);
        let left = left.map(|run| run.start.saturating_sub(first)..run.end - first);
        Self(left.collect())
    }

    /// All `tokens` tokens of the pass in runs, each with whether it is a picture's.
    pub fn runs(&self, tokens: usize) -> impl Iterator<Item = (Range<usize>, bool)> {
        let ends = self
            .0
            .iter()
            .flat_map(|run| [(run.start, false), (run.end, true)]);
        let mut next = 0;
        let runs = ends.chain([(tokens, false)]).map(move |(end, picture)| {
            let start = mem::replace(&mut next, end);
            (start..end, picture)
        });
        runs.filter(|(run, _)| !run.is_empty())
    }
}
