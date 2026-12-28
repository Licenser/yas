//! Rows that enter a model in place of its tokens' embeddings, as those that an image encoder makes of a picture, and
//! where the tokens then stand.

#[cfg(test)]
mod tests;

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
    /// How they lie in their picture, where they stand by that.
    grid: Option<Grid>,
}

/// The rows and the columns of a picture's tokens, which follow each other row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
}

/// Where tokens stand, by which a model tells how far they are from each other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Places {
    /// As far from each other as in their sequence, the first here.
    Line(usize),
    /// Each at a time, a row and a column of its own.
    Each(Vec<[u32; 3]>),
}

impl Given {
    /// Has the tokens at the positions `at` enter as `rows`, one after another.
    ///
    /// # Panics
    ///
    /// When there are no positions, they do not follow those given before, or `rows` are not as many.
    pub fn give(&mut self, at: Range<Position>, rows: Arc<[f32]>) {
        self.take(at, rows, None);
    }

    /// As [`Self::give`], for the tokens of a picture that stand in `grid`: all at one time, each in its row and
    /// column, and what follows the picture as if it were as long as its longer side.
    ///
    /// # Panics
    ///
    /// Where [`Self::give`] does, or when the grid is not of as many tokens.
    pub fn give_in(&mut self, grid: Grid, at: Range<Position>, rows: Arc<[f32]>) {
        self.take(at, rows, Some(grid));
    }

    fn take(&mut self, at: Range<Position>, rows: Arc<[f32]>, grid: Option<Grid>) {
        let at = at.start.0 as usize..at.end.0 as usize;
        assert!(!at.is_empty(), "rows of a token or more");
        assert!(rows.len().is_multiple_of(at.len()), "a row for each token");
        let last = self.0.last().map_or(0, |run| run.at.end);
        assert!(last <= at.start, "runs in the order of their positions");
        let fills = |grid: Grid| grid.rows * grid.columns == at.len();
        assert!(grid.is_none_or(fills), "a place for each token");
        self.0.push(Run { at, rows, grid });
    }

    /// Where `count` tokens stand, the first at position `start` and each `apart` positions after the one before.
    ///
    /// # Panics
    ///
    /// When a place among a picture's exceeds what positions count.
    #[must_use]
    pub fn places(&self, start: usize, count: usize, apart: usize) -> Places {
        let Some(last) = count.checked_sub(1).map(|more| start + more * apart) else {
            return Places::Line(start);
        };
        let mut among = self
            .pictures()
            .filter(|(at, _)| at.end > start && at.start <= last);
        if among.next().is_none() {
            return Places::Line(start - self.gained(start));
        }
        let place = |position| {
            let gained = self.gained(position);
            let mut around = self.pictures().filter(|(at, _)| at.contains(&position));
            let place = around.next().map_or([position - gained; 3], |(at, grid)| {
                let (first, nth) = (at.start - gained, position - at.start);
                [
                    first,
                    first + nth / grid.columns,
                    first + nth % grid.columns,
                ]
            });
            place.map(|place| u32::try_from(place).expect("places fit in u32"))
        };
        let positions = (start..=last).step_by(apart.max(1));
        Places::Each(positions.map(place).collect())
    }

    /// The pictures whose tokens stand in a grid, by their positions.
    fn pictures(&self) -> impl Iterator<Item = (&Range<usize>, Grid)> {
        (self.0.iter()).filter_map(|run| run.grid.map(|grid| (&run.at, grid)))
    }

    /// How many positions more than places the pictures before `position` take.
    fn gained(&self, position: usize) -> usize {
        self.pictures()
            .take_while(|(at, _)| at.end <= position)
            .map(|(at, grid)| at.len() - grid.rows.max(grid.columns))
            .sum()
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
            let rows = run.map(|Run { at, rows, .. }| {
                let width = rows.len() / at.len();
                &rows[(from - at.start) * width..(next - at.start) * width]
            });
            let tokens = &self.tokens[from - start..next - start];
            Some(Piece { tokens, rows })
        })
    }
}
