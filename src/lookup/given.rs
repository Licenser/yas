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
    /// The one of `rows` that the first token enters as.
    first: usize,
    /// How wide a row is.
    width: usize,
    /// How they lie in their picture, where they stand by that.
    grid: Option<Grid>,
}

/// The rows and the columns of a picture's tokens, which follow each other row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
    pub breaks: Breaks,
}

/// The tokens that a picture has beside those of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Breaks {
    None,
    /// One after each row, which enters as its embedding.
    Embedded,
    /// One before the first row, one after each and one after the last, which enter as rows given with the picture's.
    Given,
}

impl Grid {
    /// How many tokens the picture takes.
    #[must_use]
    pub const fn tokens(self) -> usize {
        match self.breaks {
            Breaks::None => self.rows * self.columns,
            Breaks::Embedded => self.rows * (self.columns + 1),
            Breaks::Given => self.rows * (self.columns + 1) + 2,
        }
    }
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
        let at = at.start.0 as usize..at.end.0 as usize;
        assert!(!at.is_empty(), "rows of a token or more");
        self.put(Run {
            width: width(&rows, at.len()),
            at,
            rows,
            first: 0,
            grid: None,
        });
    }

    /// As [`Self::give`], for the tokens of a picture that lie in `grid`. Where it has no others, all stand at one
    /// time, each in its row and column, and what follows the picture as if it were as long as its longer side; else
    /// they stand one after another.
    ///
    /// # Panics
    ///
    /// Where [`Self::give`] does, or when the grid is not of as many tokens.
    pub fn give_in(&mut self, grid: Grid, at: Range<Position>, rows: Arc<[f32]>) {
        let at = at.start.0 as usize..at.end.0 as usize;
        assert!(!at.is_empty(), "rows of a token or more");
        assert_eq!(grid.tokens(), at.len(), "a place for each token");
        if grid.breaks == Breaks::Embedded {
            let width = width(&rows, grid.rows * grid.columns);
            for row in 0..grid.rows {
                let start = at.start + row * (grid.columns + 1);
                self.put(Run {
                    at: start..start + grid.columns,
                    rows: Arc::clone(&rows),
                    first: row * grid.columns,
                    width,
                    grid: None,
                });
            }
            return;
        }
        self.put(Run {
            width: width(&rows, at.len()),
            at,
            rows,
            first: 0,
            grid: (grid.breaks == Breaks::None).then_some(grid),
        });
    }

    fn put(&mut self, run: Run) {
        let last = self.0.last().map_or(0, |run| run.at.end);
        assert!(last <= run.at.start, "runs in the order of their positions");
        self.0.push(run);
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

/// How wide each of `count` rows is.
fn width(rows: &[f32], count: usize) -> usize {
    assert!(rows.len().is_multiple_of(count), "a row for each token");
    rows.len() / count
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
            let rows = run.map(|run| {
                let [from, next] =
                    [from, next].map(|at| (run.first + at - run.at.start) * run.width);
                &run.rows[from..next]
            });
            let tokens = &self.tokens[from - start..next - start];
            Some(Piece { tokens, rows })
        })
    }
}
