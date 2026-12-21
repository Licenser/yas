//! The executor's own places in memory while a plan runs, for the experts that steps pick from disk alone; the
//! planner counts them as disk.

#[cfg(test)]
mod tests;

use crate::experts::Owner;
use crate::experts::routed::Home;

/// Places in memory that hold the experts that steps read from disk alone, the coldest of memory when the plan
/// began, or none, so that where the plan's experts lie is what it says.
#[derive(Debug)]
pub(super) struct Pool {
    /// The experts its places hold.
    held: Vec<Owner>,
    /// Its places that hold none.
    empty: Vec<Home>,
}

/// The place that the read of an expert a step picked from disk alone goes to.
#[derive(Debug)]
pub(super) enum Taken {
    /// One that held no expert.
    Empty(Home),
    /// That of the expert, which leaves it.
    Over(Owner),
}

impl Pool {
    /// One whose places hold `held`, and `empty` that hold none.
    pub(super) fn new(held: Vec<Owner>, empty: Vec<Home>) -> Self {
        Self { held, empty }
    }

    /// Whether one of its places holds `expert`.
    pub(super) fn holds(&self, expert: Owner) -> bool {
        self.held.contains(&expert)
    }

    /// The place for an expert that a step picked from disk alone: one that holds none, else that of the coldest
    /// by `heat` that the running layer `uses` not.
    pub(super) fn take<K: Ord>(
        &mut self,
        uses: impl Fn(Owner) -> bool,
        heat: impl Fn(Owner) -> K,
    ) -> Option<Taken> {
        if let Some(home) = self.empty.pop() {
            return Some(Taken::Empty(home));
        }
        let spare = (self.held.iter().enumerate()).filter(|&(_, &expert)| !uses(expert));
        let (at, _) = spare.min_by_key(|&(_, &expert)| heat(expert))?;
        Some(Taken::Over(self.held.swap_remove(at)))
    }

    /// Has the place taken hold `expert`, which was read there.
    pub(super) fn keep(&mut self, expert: Owner) {
        self.held.push(expert);
    }

    /// Takes back a place taken that holds no expert, as the read into it failed.
    pub(super) fn give(&mut self, home: Home) {
        self.empty.push(home);
    }

    /// Has `expert` leave for a place of the plan's, its own `home` holding none from now on.
    pub(super) fn rehomed(&mut self, expert: Owner, home: Home) {
        self.held.retain(|&one| one != expert);
        self.empty.push(home);
    }

    /// Ends it as the plan ends: its experts stay in memory; gives the places that hold none.
    pub(super) fn end(self) -> Vec<Home> {
        self.empty
    }

    /// How many places it has.
    #[cfg(test)]
    pub(super) fn places(&self) -> usize {
        self.held.len() + self.empty.len()
    }

    /// How many of its places hold no expert.
    #[cfg(test)]
    pub(super) fn vacant(&self) -> usize {
        self.empty.len()
    }
}
