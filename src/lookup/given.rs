//! Rows that enter a model in place of its tokens' embeddings, as those that an image encoder makes of a picture.

use crate::tokens::{Position, TokenId};
use std::iter;
use std::ops::Range;
use std::sync::Arc;

/// The rows that enter a model in place of the embeddings of some of a sequence's tokens.
#[derive(Clone, Debug, Default)]
pub struct Given(Vec<Run>);

/// Rows for the tokens at the positions `at`, one after another.
#[derive(Clone, Debug)]
struct Run {
    at: Range<usize>,
    rows: Arc<[f32]>,
}

impl Given {
    /// Has the tokens at the positions `at` enter as `rows`, one after another.
    ///
    /// # Panics
    ///
    /// When there are no positions, they do not follow those given before, or `rows` are not as many.
    pub fn give(&mut self, at: Range<Position>, rows: Arc<[f32]>) {
        let at = at.start.0 as usize..at.end.0 as usize;
        assert!(!at.is_empty(), "rows of a token or more");
        assert!(rows.len().is_multiple_of(at.len()), "a row for each token");
        let last = self.0.last().map_or(0, |run| run.at.end);
        assert!(last <= at.start, "runs in the order of their positions");
        self.0.push(Run { at, rows });
    }

    /// How `tokens` enter from position `start` on.
    #[must_use]
    pub fn over<'t>(&'t self, start: Position, tokens: &'t [TokenId]) -> Entering<'t> {
        Entering {
            tokens,
            start: start.0 as usize,
            given: &self.0,
        }
    }
}

/// Tokens on their way into a model: each as its embedding, or as the row given for its position.
#[derive(Clone, Copy, Debug)]
pub struct Entering<'t> {
    tokens: &'t [TokenId],
    /// The position of the first.
    start: usize,
    given: &'t [Run],
}

/// Tokens that all enter as their embeddings.
impl<'t> From<&'t [TokenId]> for Entering<'t> {
    fn from(tokens: &'t [TokenId]) -> Self {
        Self {
            tokens,
            start: 0,
            given: &[],
        }
    }
}

/// Tokens next to each other that enter in the same way.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece<'t> {
    pub(super) tokens: &'t [TokenId],
    /// The rows they enter as, where those are given.
    pub(super) rows: Option<&'t [f32]>,
}

impl<'t> Entering<'t> {
    /// How many there are.
    #[must_use]
    pub const fn count(self) -> usize {
        self.tokens.len()
    }

    /// Its tokens in order, in pieces that enter in one way.
    pub(super) fn pieces(self) -> impl Iterator<Item = Piece<'t>> {
        let (start, end) = (self.start, self.start + self.tokens.len());
        let mut runs = (self.given.iter())
            .skip_while(move |run| run.at.end <= start)
            .peekable();
        let mut next = start;
        iter::from_fn(move || {
            let from = next;
            if from == end {
                return None;
            }
            let run = runs.next_if(|run| run.at.start <= from);
            next = match run {
                Some(run) => run.at.end.min(end),
                None => runs.peek().map_or(end, |run| run.at.start.min(end)),
            };
            let rows = run.map(|Run { at, rows }| {
                let width = rows.len() / at.len();
                &rows[(from - at.start) * width..(next - at.start) * width]
            });
            let tokens = &self.tokens[from - start..next - start];
            Some(Piece { tokens, rows })
        })
    }
}
