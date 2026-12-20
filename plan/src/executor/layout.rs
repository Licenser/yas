//! Where the experts lie: the base, which has all of them as they lie before the first layer of every
//! cycle, and over it the few that move.

use crate::machine::Machine;
use crate::model::Model;
use crate::units::{ExpertId, Experts, Layer, PoolId};
use std::ops::{Index, IndexMut};

/// A set of pools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pools(u32);

impl Pools {
    fn one(pool: PoolId) -> Self {
        Self(1u32.checked_shl(pool.0.into()).unwrap_or(0))
    }

    pub(super) fn of(pools: impl IntoIterator<Item = PoolId>) -> Self {
        let pools = pools.into_iter().map(Self::one);
        Self(pools.fold(0, |all, pool| all | pool.0))
    }

    pub(super) fn has(self, pool: PoolId) -> bool {
        self.0 & Self::one(pool).0 != 0
    }

    pub(super) fn set(&mut self, pool: PoolId, has: bool) {
        let Self(pool) = Self::one(pool);
        self.0 = if has { self.0 | pool } else { self.0 & !pool };
    }

    /// Those of this set that `other` has too.
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// Which pools hold which experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Holdings {
    experts: Experts,
    /// The pools that hold each expert, by `ExpertId::flat`.
    held: Vec<Pools>,
}

impl Holdings {
    /// What a machine holds before anything is copied: the disks hold every expert, and the other
    /// pools none.
    pub fn cold(machine: &Machine, model: &Model) -> Self {
        let disks = machine.pool_ids().map(|(id, _)| id);
        let disks = Pools::of(disks.filter(|id| machine.is_disk(*id)));
        Self {
            experts: model.experts,
            held: vec![disks; model.count()],
        }
    }

    /// Whether `pool` holds `expert`.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.of(expert).has(pool)
    }

    /// Makes `pool` hold `expert`, or not.
    pub fn set(&mut self, pool: PoolId, expert: ExpertId, held: bool) {
        self.held[expert.flat(self.experts)].set(pool, held);
    }

    /// Whether these are of `model`, and of `machine`'s pools alone.
    pub(super) fn fit(&self, machine: &Machine, model: &Model) -> bool {
        let pools = Pools::of(machine.pool_ids().map(|(id, _)| id));
        self.experts == model.experts
            && self.held.len() == model.count()
            && self.held.iter().all(|held| held.and(pools) == *held)
    }

    fn of(&self, expert: ExpertId) -> Pools {
        self.held[expert.flat(self.experts)]
    }
}

/// An expert that moves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Moving {
    expert: ExpertId,
    /// Whether the plan moves it, and not the transition alone.
    planned: bool,
    /// The pools that hold it now.
    pub(super) held: Pools,
    /// The pools whose rows have it, as of their latest updates.
    pub(super) listed: Pools,
}

/// The place of an expert among those that move.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Spot(usize);

/// Where the experts lie.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// Where each lies before the first layer of every cycle, as far as the transition got: only that
    /// changes it.
    pub(super) base: Holdings,
    /// Those that move, by their ids.
    moving: Vec<Moving>,
    /// The pools that devices pick from by rows.
    rows: Pools,
}

impl Layout {
    /// All experts as in `base`, of which those of `once` move now and those of `planned` in every cycle;
    /// the `rows` have what their pools hold.
    pub(super) fn new(
        base: Holdings,
        once: impl Iterator<Item = ExpertId>,
        planned: impl Iterator<Item = ExpertId>,
        rows: Pools,
    ) -> Self {
        let each = |expert, planned| Moving {
            expert,
            planned,
            held: base.of(expert),
            listed: base.of(expert),
        };
        let planned = planned.map(|expert| each(expert, true));
        let mut moving: Vec<_> = planned
            .chain(once.map(|expert| each(expert, false)))
            .collect();
        // The sort is stable, so that of two the planned one stays.
        moving.sort_by_key(|moving| moving.expert);
        moving.dedup_by_key(|moving| moving.expert);
        Self { base, moving, rows }
    }

    /// Where `expert` is among those that move.
    pub(super) fn find(&self, expert: ExpertId) -> Option<Spot> {
        let found = (self.moving).binary_search_by_key(&expert, |moving| moving.expert);
        found.ok().map(Spot)
    }

    /// Whether `pool` holds `expert`.
    pub(super) fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        let moving = self.find(expert).map(|spot| self[spot].held);
        moving.unwrap_or_else(|| self.base.of(expert)).has(pool)
    }

    /// Whether a device that picks from `pool` finds `expert` there: it lies there, and the row has it
    /// where there is one.
    pub(super) fn found(&self, pool: PoolId, expert: ExpertId) -> bool {
        let listed = || {
            let spot = self.find(expert);
            !self.rows.has(pool) || spot.is_none_or(|spot| self[spot].listed.has(pool))
        };
        self.holds(pool, expert) && listed()
    }

    /// Drops `expert`, one that moves, from `pool`; gives whether the row there still has it.
    pub(super) fn leave(&mut self, pool: PoolId, expert: ExpertId) -> bool {
        let spot = self.find(expert).expect("an expert that moves");
        self[spot].held.set(pool, false);
        self.rows.has(pool) && self[spot].listed.has(pool)
    }

    /// Has the row of `layer` for `pool` have what lies there now.
    pub(super) fn list(&mut self, pool: PoolId, layer: Layer) {
        let first = (self.moving).partition_point(|moving| moving.expert.layer < layer);
        let its = self.moving[first..].iter_mut();
        for moving in its.take_while(|moving| moving.expert.layer == layer) {
            moving.listed.set(pool, moving.held.has(pool));
        }
    }

    /// Whether the experts that the transition alone moves lie where the base has them, and the rows
    /// have them there.
    pub(super) fn settled(&self) -> bool {
        let mut once = self.moving.iter().filter(|moving| !moving.planned);
        once.all(|moving| {
            let listed = moving.listed.and(self.rows) == moving.held.and(self.rows);
            listed && moving.held == self.base.of(moving.expert)
        })
    }

    /// Lets go of the experts that the transition alone moved, so that each other one's spot changes.
    pub(super) fn forget(&mut self) {
        self.moving.retain(|moving| moving.planned);
        self.moving.shrink_to_fit();
    }

    /// How many experts move.
    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.moving.len()
    }
}

impl Index<Spot> for Layout {
    type Output = Moving;

    fn index(&self, Spot(at): Spot) -> &Moving {
        &self.moving[at]
    }
}

impl IndexMut<Spot> for Layout {
    fn index_mut(&mut self, Spot(at): Spot) -> &mut Moving {
        &mut self.moving[at]
    }
}
