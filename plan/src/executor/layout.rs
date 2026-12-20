//! Where the experts lie: the base, which has all of them as they lie before the first layer of every
//! cycle, and over it the few that move.

use crate::machine::Machine;
use crate::model::{Model, Shape};
use crate::plan::{Entry, Target};
use crate::units::{ExpertId, Layer, PoolId};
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
    shape: Shape,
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
            shape: model.shape(),
            held: vec![disks; model.count()],
        }
    }

    /// Whether `pool` holds `expert`.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.of(expert).has(pool)
    }

    /// Makes `pool` hold `expert`, or not.
    pub fn set(&mut self, pool: PoolId, expert: ExpertId, held: bool) {
        self.held[expert.flat(self.shape.experts)].set(pool, held);
    }

    /// Whether these are of `model`, and of `machine`'s pools alone.
    pub(super) fn fit(&self, machine: &Machine, model: &Model) -> bool {
        let pools = Pools::of(machine.pool_ids().map(|(id, _)| id));
        self.shape == model.shape() && self.held.iter().all(|held| held.and(pools) == *held)
    }

    /// The shape of the model whose experts these tell of.
    pub(super) fn shape(&self) -> Shape {
        self.shape
    }

    /// Whether the steps of `entry` leave its expert where they found it.
    pub(super) fn comes_back(&self, entry: &Entry) -> bool {
        let mut held = self.of(entry.expert);
        for step in &entry.steps {
            let dropped = matches!(step.target, Target::Dropped { .. });
            held.set(step.target.pool(), !dropped);
        }
        held == self.of(entry.expert)
    }

    fn of(&self, expert: ExpertId) -> Pools {
        self.held[expert.flat(self.shape.experts)]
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
    /// All experts as in `base`, none of which moves; the `rows` have what their pools hold.
    pub(super) fn new(base: Holdings, rows: Pools) -> Self {
        let moving = Vec::new();
        Self { base, moving, rows }
    }

    /// Has the experts of `once` move now and those of `planned` in every cycle, and no others, from where
    /// the base has them.
    pub(super) fn track(&mut self, once: &[Entry], planned: &[Entry]) {
        let each = |entry: &Entry, planned| {
            let (expert, held) = (entry.expert, self.base.of(entry.expert));
            // The row of one that moved before may still lack its latest move.
            let listed = self.find(expert).map_or(held, |spot| self[spot].listed);
            Moving {
                expert,
                planned,
                held,
                listed,
            }
        };
        let planned = planned.iter().map(|entry| each(entry, true));
        let once = once.iter().map(|entry| each(entry, false));
        let mut moving: Vec<_> = planned.chain(once).collect();
        // The sort is stable, so that of two the planned one stays.
        moving.sort_by_key(|moving| moving.expert);
        moving.dedup_by_key(|moving| moving.expert);
        self.moving = moving;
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
