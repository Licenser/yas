//! The layouts a readying's planner was asked from, which tell when its plans go round.

#[cfg(test)]
mod tests;

use super::shown::PlanCount;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::iter;
use yas_plan::executor::Holdings;
use yas_plan::live::{HOST, pool_of};
use yas_plan::units::{ExpertId, Experts, Layers, PoolId};

/// Where the experts lay each time a readying's planner was asked: each layout's hash, with the plans before it.
#[derive(Debug)]
pub(super) struct Layouts {
    layers: Layers,
    experts: Experts,
    /// Memory and the cards.
    pools: Vec<PoolId>,
    asked: HashMap<u64, PlanCount>,
}

impl Layouts {
    /// Those of a planner first asked from `held`, of `layers` layers of `experts` experts, on `cards` cards.
    pub(super) fn new(held: &Holdings, layers: Layers, experts: Experts, cards: usize) -> Self {
        let pools = iter::once(HOST).chain((0..cards).map(pool_of));
        let mut layouts = Self {
            layers,
            experts,
            pools: pools.collect(),
            asked: HashMap::new(),
        };
        layouts.again(held, PlanCount::default());
        layouts
    }

    /// Notes that the planner is asked from `held` after `plans` plans; gives after how many it was before, if so.
    pub(super) fn again(&mut self, held: &Holdings, plans: PlanCount) -> Option<PlanCount> {
        let mut hasher = DefaultHasher::new();
        for layer in self.layers.each() {
            for index in 0..self.experts.0 {
                let expert = ExpertId::new(layer.0, index);
                for &pool in &self.pools {
                    held.place(pool, expert).hash(&mut hasher);
                }
            }
        }
        match self.asked.entry(hasher.finish()) {
            Entry::Occupied(before) => Some(*before.get()),
            Entry::Vacant(new) => {
                new.insert(plans);
                None
            }
        }
    }
}
