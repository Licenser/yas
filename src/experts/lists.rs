//! The lists of a pass's picks that the host makes once its routes are back.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Pick};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::thread::LocalKey;

/// Lists' memory that a thread keeps for its next ones.
type Spares<T> = RefCell<Vec<Vec<T>>>;

thread_local! {
    static PICKS: Spares<Pick> = const { RefCell::new(Vec::new()) };
    static WORDS: Spares<u32> = const { RefCell::new(Vec::new()) };
    static FLOATS: Spares<f32> = const { RefCell::new(Vec::new()) };
}

/// Most lists of a type that a thread keeps the memory of, about as many as a layer has at once.
const SPARES: usize = 6;

/// A list in memory that its thread keeps, as mapping fresh pages for a long pass's lists takes
/// longer than writing them.
pub(super) struct List<T: 'static> {
    values: Vec<T>,
    spares: &'static LocalKey<Spares<T>>,
}

impl<T> List<T> {
    /// A list as the last one of its memory left it.
    fn left(spares: &'static LocalKey<Spares<T>>) -> Self {
        let values = spares.with_borrow_mut(Vec::pop).unwrap_or_default();
        Self { values, spares }
    }

    fn empty(spares: &'static LocalKey<Spares<T>>) -> Self {
        let mut list = Self::left(spares);
        list.clear();
        list
    }
}

impl List<Pick> {
    pub(super) fn of_picks() -> Self {
        Self::empty(&PICKS)
    }

    /// `count` picks for the caller to write, each any pick until then.
    fn to_write(count: usize) -> Self {
        let mut list = Self::left(&PICKS);
        list.resize(count, (ExpertId(0), 0, 0.0));
        list
    }
}

impl List<u32> {
    pub(super) fn of_words() -> Self {
        Self::empty(&WORDS)
    }
}

impl List<f32> {
    pub(super) fn of_floats() -> Self {
        Self::empty(&FLOATS)
    }
}

impl<T> Drop for List<T> {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.values);
        // A thread that ends has no next list.
        let _ = self.spares.try_with(|spares| {
            let mut spares = spares.borrow_mut();
            if spares.len() < SPARES {
                spares.push(values);
            }
        });
    }
}

impl<T> Deref for List<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.values
    }
}

impl<T> DerefMut for List<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.values
    }
}

/// The picks `chosen`, in the order of their tokens, of experts with ids below `experts`, by expert
/// and then by token.
pub(super) fn by_expert(chosen: impl Iterator<Item = Pick> + Clone, experts: usize) -> List<Pick> {
    // Each expert runs once on all its tokens; adding in expert order matches the reference.
    let mut starts = vec![0; experts + 1];
    // A nested iterator runs its loops in place only inside `for_each`.
    chosen
        .clone()
        .for_each(|(expert, ..)| starts[expert.0 + 1] += 1);
    for e in 1..=experts {
        starts[e] += starts[e - 1];
    }
    let mut picks = List::to_write(starts[experts]);
    chosen.for_each(|pick| {
        let at = &mut starts[pick.0.0];
        picks[*at] = pick;
        *at += 1;
    });
    picks
}

/// The picks of a pass's experts, one expert's after another's.
pub(super) struct PicksByExpert {
    /// Each expert's first pick and how many it has.
    pub(super) spans: Vec<(usize, usize)>,
    /// The token of each pick.
    pub(super) rows: List<u32>,
    /// The weight of each pick.
    pub(super) weights: List<f32>,
}

impl PicksByExpert {
    /// Those of `groups`, each an expert's picks.
    pub(super) fn of(groups: &[&[Pick]]) -> Self {
        let mut spans = Vec::with_capacity(groups.len());
        let (mut rows, mut weights) = (List::of_words(), List::of_floats());
        for group in groups {
            spans.push((rows.len(), group.len()));
            rows.extend(group.iter().map(|&(_, token, _)| as_u32(token)));
            weights.extend(group.iter().map(|&(.., weight)| weight));
        }
        Self {
            spans,
            rows,
            weights,
        }
    }

    /// The picks of each of `tokens` tokens in the order they add up, as many entries for each as this
    /// gives beside them, [`u32::MAX`] past a token's last.
    pub(super) fn by_token(&self, tokens: usize) -> (List<u32>, usize) {
        let mut counts = List::of_words();
        counts.resize(tokens, 0);
        for &token in self.rows.iter() {
            counts[token as usize] += 1;
        }
        let each = counts.iter().max().map_or(1, |&most| most.max(1) as usize);
        let mut order = List::of_words();
        order.resize(tokens * each, u32::MAX);
        // Where each token's next pick goes.
        let mut next = counts;
        for (token, next) in next.iter_mut().enumerate() {
            *next = as_u32(token * each);
        }
        for (pick, &token) in (0_u32..).zip(self.rows.iter()) {
            let next = &mut next[token as usize];
            order[*next as usize] = pick;
            *next += 1;
        }
        (order, each)
    }
}

/// The tokens of a pass that pick some of its experts, in order, each with a row of its own.
pub(super) struct PickedTokens {
    pub(super) tokens: List<u32>,
    /// The row of each token of the pass, [`u32::MAX`] for one without.
    rows: List<u32>,
}

impl PickedTokens {
    /// Those of a pass of `tokens` tokens that `groups` are the picks of.
    pub(super) fn of(groups: &[&[Pick]], tokens: usize) -> Self {
        let mut rows = List::of_words();
        rows.resize(tokens, u32::MAX);
        for (_, token, _) in groups.iter().copied().flatten() {
            rows[*token] = 0;
        }
        let mut picked = List::of_words();
        for (token, row) in rows.iter_mut().enumerate() {
            if *row == 0 {
                *row = as_u32(picked.len());
                picked.push(as_u32(token));
            }
        }
        Self {
            tokens: picked,
            rows,
        }
    }

    /// The row of `token`, one of them.
    pub(super) fn row(&self, token: usize) -> usize {
        let row = self.rows[token];
        assert!(row != u32::MAX, "a row for each token");
        row as usize
    }
}

/// A token or a pick as the kernels count them.
fn as_u32(at: usize) -> u32 {
    u32::try_from(at).expect("tokens and picks fit in u32")
}
