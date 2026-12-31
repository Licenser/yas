//! Drafts copied from the text so far: the tokens that followed its last ones where those stood before.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::grammar::Grammar;
use crate::payoff::Copies;
use crate::tokens::{Position, TokenCount, TokenId};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::iter;
use yas_plan::units::Tokens;

/// The fewest tokens that have to stand before a place as they do at the text's end.
const RUN: usize = 4;

/// The most tokens compared before a place.
const LONGEST: usize = 32;

/// The latest places that are compared.
const LATEST: usize = 4;

/// The tokens of a conversation, and where each run of [`RUN`] of them stood.
#[derive(Debug, Default)]
pub struct Text {
    tokens: Vec<TokenId>,
    /// The position after each run's latest place.
    latest: HashMap<[TokenId; RUN], Position>,
    /// For the run that ends in front of each position from [`RUN`] on, the position after its place before.
    before: Vec<Option<Position>>,
}

/// Tokens copied as drafts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copied {
    /// How many tokens before them stood there before too, of the [`LONGEST`] compared.
    pub matched: TokenCount,
    pub tokens: Vec<TokenId>,
}

impl Copied {
    /// All of them, as a rule weighs them.
    #[must_use]
    pub fn all(&self) -> Copies {
        self.first(self.tokens.len())
    }

    /// Those of them that `grammar`, where there is one, lets follow after `read`; none where it lets none.
    #[must_use]
    pub fn within(mut self, grammar: &mut Option<&mut Grammar>, read: &[TokenId]) -> Option<Self> {
        if let Some(grammar) = grammar {
            let fit = grammar.follows(&[read, &self.tokens].concat());
            self.tokens.truncate(fit.saturating_sub(read.len()));
        }
        (!self.tokens.is_empty()).then_some(self)
    }

    /// The first `drafts` of them.
    #[must_use]
    pub fn first(&self, drafts: usize) -> Copies {
        Copies {
            matched: Tokens(self.matched.0),
            drafts,
        }
    }
}

impl Text {
    /// Adds `tokens`, which are found once the text is asked again.
    pub fn read(&mut self, tokens: &[TokenId]) {
        self.tokens.extend_from_slice(tokens);
    }

    /// Goes back to the tokens in front of `to`.
    pub fn go_back(&mut self, to: Position) {
        let to = to.0 as usize;
        while let Some(end) = self.last_found().filter(|end| *end > to) {
            let run = self.run(end);
            match self.before.pop().flatten() {
                Some(before) => self.latest.insert(run, before),
                None => self.latest.remove(&run),
            };
        }
        self.tokens.truncate(to);
    }

    /// The `most` tokens that followed the longest match of the text's end and `chain` after it, of the latest
    /// places where their last [`RUN`] tokens stood; the later of two as long.
    pub fn after(&mut self, chain: &[TokenId], most: usize) -> Option<Copied> {
        self.find_all();
        let (read, end) = (self.tokens.len(), self.tokens.len() + chain.len());
        if most == 0 || end < RUN {
            return None;
        }
        self.tokens.extend_from_slice(chain);
        let before = |at: &Position| self.before[at.0 as usize - RUN];
        let places = iter::successors(self.latest.get(&self.run(end)).copied(), before);
        let places = places.map(|at| at.0 as usize).filter(|at| *at < end);
        let matched = |at: usize| {
            let pairs = iter::zip(self.tokens[..at].iter().rev(), self.tokens.iter().rev());
            pairs.take(LONGEST).take_while(|(a, b)| a == b).count()
        };
        let longest = (places.take(LATEST).map(|at| (matched(at), at)))
            .min_by_key(|(matched, _)| Reverse(*matched));
        let copied = longest.map(|(matched, at)| {
            for from in at..at + most {
                self.tokens.push(self.tokens[from]);
            }
            Copied {
                matched: TokenCount::of(matched),
                tokens: self.tokens.split_off(end),
            }
        });
        self.tokens.truncate(read);
        copied
    }

    /// Its tokens alone, which are found again once it is asked.
    #[must_use]
    pub fn bare(&self) -> Self {
        Self {
            tokens: self.tokens.clone(),
            ..Self::default()
        }
    }

    /// The host memory of its tokens.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        Bytes(size_of_val(self.tokens.as_slice()))
    }

    /// Notes where the runs of the tokens read since the text was last asked stand.
    fn find_all(&mut self) {
        let first = self.last_found().map_or(RUN, |end| end + 1);
        for end in first..=self.tokens.len() {
            let before = self.latest.insert(self.run(end), Position::after(end));
            self.before.push(before);
        }
    }

    /// The end of the last run found.
    fn last_found(&self) -> Option<usize> {
        (!self.before.is_empty()).then(|| self.before.len() + RUN - 1)
    }

    /// The run in front of `end`.
    fn run(&self, end: usize) -> [TokenId; RUN] {
        *(self.tokens[..end].last_chunk()).expect("a run of tokens in front of its end")
    }
}
