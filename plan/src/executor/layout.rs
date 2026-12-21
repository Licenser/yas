//! Where the experts lie: the base, which has all of them as they lie before the first layer of every
//! cycle, and over it the few that move.

use crate::machine::{Alike, MOST_POOLS, Machine};
use crate::model::{Model, Shape};
use crate::plan::{Entry, Target};
use crate::units::{Bytes, ExpertId, Layer, PoolId};
use std::num::NonZeroU8;
use std::ops::{Index, IndexMut};

/// A set of pools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pools(u16);

impl Pools {
    fn one(pool: PoolId) -> Self {
        Self(1u16.checked_shl(pool.0.into()).unwrap_or(0))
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

/// The size of a place of a pool, by its number among the pool's sizes; a disk has only the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kind(NonZeroU8);

impl Kind {
    const FIRST: Self = Self(NonZeroU8::MIN);

    /// That of a place of `bytes` among `sizes`, if any is.
    fn find(sizes: &[Bytes], bytes: Bytes) -> Option<Self> {
        let at = sizes.binary_search(&bytes).ok()?;
        let number = u8::try_from(at + 1).ok()?;
        NonZeroU8::new(number).map(Self)
    }

    /// Where it is among the pool's sizes.
    pub(super) fn index(self) -> usize {
        usize::from(self.0.get() - 1)
    }
}

/// The places an expert lies in, at most one a pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Lies([Option<Kind>; MOST_POOLS]);

impl Lies {
    pub(super) fn has(&self, pool: PoolId) -> bool {
        self.kind(pool).is_some()
    }

    pub(super) fn kind(&self, pool: PoolId) -> Option<Kind> {
        *self.0.get(usize::from(pool.0))?
    }

    pub(super) fn put(&mut self, pool: PoolId, kind: Option<Kind>) {
        self.0[usize::from(pool.0)] = kind;
    }

    fn pools(&self) -> Pools {
        let all = (0u16..).map(PoolId).zip(&self.0);
        Pools::of(all.filter(|(_, kind)| kind.is_some()).map(|(pool, _)| pool))
    }
}

/// Which places of which pools hold which experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Holdings {
    shape: Shape,
    /// The sizes of each pool's places, the smallest first.
    sizes: Vec<Vec<Bytes>>,
    /// The places of each expert, by `ExpertId::flat`.
    held: Vec<Lies>,
}

impl Holdings {
    /// What a machine holds before anything is copied: the disks hold every expert, and the other
    /// pools none.
    pub fn cold(machine: &Machine, model: &Model) -> Self {
        let mut disks = Lies::default();
        for (pool, _) in machine.pool_ids().filter(|(id, _)| machine.is_disk(*id)) {
            disks.put(pool, Some(Kind::FIRST));
        }
        let sizes = |places: &[Alike]| places.iter().map(|alike| alike.bytes).collect();
        let pools = machine.pools.iter();
        Self {
            shape: model.shape(),
            sizes: pools.map(|pool| sizes(pool.places())).collect(),
            held: vec![disks; model.count()],
        }
    }

    /// Whether `pool` holds `expert`.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.of(expert).has(pool)
    }

    /// The size of the place in `pool` that holds `expert`, if one does.
    pub fn place(&self, pool: PoolId, expert: ExpertId) -> Option<Bytes> {
        let kind = self.held(pool, expert)?;
        self.sizes[usize::from(pool.0)].get(kind.index()).copied()
    }

    /// The kind of the place in `pool` that holds `expert`, if one does.
    pub(super) fn held(&self, pool: PoolId, expert: ExpertId) -> Option<Kind> {
        self.of(expert).kind(pool)
    }

    /// Puts `expert` into a place of `place` bytes in `pool`.
    ///
    /// # Panics
    ///
    /// When the pool has no such places.
    pub fn put(&mut self, pool: PoolId, expert: ExpertId, place: Bytes) {
        let kind = self.kind(pool, place).expect("a place of the pool");
        self.set(pool, expert, Some(kind));
    }

    /// Has `expert` lie in no place of `pool`.
    pub fn clear(&mut self, pool: PoolId, expert: ExpertId) {
        self.set(pool, expert, None);
    }

    /// Has `expert` lie in a place of `kind` in `pool`, or in none.
    fn set(&mut self, pool: PoolId, expert: ExpertId, kind: Option<Kind>) {
        self.held[expert.flat(self.shape.experts)].put(pool, kind);
    }

    /// The kind of the places of `place` bytes in `pool`, if it has any.
    pub(super) fn kind(&self, pool: PoolId, place: Bytes) -> Option<Kind> {
        Kind::find(self.sizes.get(usize::from(pool.0))?, place)
    }

    /// Whether these are of `model` and of `machine`'s places, each of which holds its expert.
    pub(super) fn fit(&self, machine: &Machine, model: &Model) -> bool {
        let Self { shape, sizes, .. } = Self::cold(machine, model);
        let holds = |(pool, _): (PoolId, _), expert| {
            let place = self.place(pool, expert);
            place.is_none_or(|place| place >= model.bytes(expert))
        };
        let all = |expert| machine.pool_ids().all(|pool| holds(pool, expert));
        (shape, sizes) == (self.shape, self.sizes.clone()) && model.every().all(all)
    }

    /// The shape of the model whose experts these tell of.
    pub(super) fn shape(&self) -> Shape {
        self.shape
    }

    /// Whether the steps of `entry` leave its expert where they found it.
    pub(super) fn comes_back(&self, entry: &Entry) -> bool {
        self.moved(entry) == self.of(entry.expert)
    }

    /// These once the steps of `entries` are done.
    pub(super) fn after(&self, entries: &[Entry]) -> Self {
        let mut after = self.clone();
        for entry in entries {
            let moved = after.moved(entry);
            after.held[entry.expert.flat(self.shape.experts)] = moved;
        }
        after
    }

    /// The places of the expert of `entry` once its steps are done.
    fn moved(&self, entry: &Entry) -> Lies {
        let mut held = self.of(entry.expert);
        for step in &entry.steps {
            match step.target {
                Target::Dropped { pool } => held.put(pool, None),
                Target::Held { pool, place, .. } | Target::Brought { pool, place, .. } => {
                    let there = held.kind(pool);
                    held.put(pool, there.or_else(|| self.kind(pool, place)));
                }
            }
        }
        held
    }

    fn of(&self, expert: ExpertId) -> Lies {
        self.held[expert.flat(self.shape.experts)]
    }
}

/// An expert that moves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Moving {
    expert: ExpertId,
    /// Whether the plan moves it, and not the transition alone.
    planned: bool,
    /// The places that hold it now.
    pub(super) held: Lies,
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
            let before = self.find(expert).map(|spot| self[spot].listed);
            let listed = before.unwrap_or_else(|| held.pools());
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

    /// Drops `expert`, one that moves, from `pool`, which holds it; gives the kind of its place there and
    /// whether the row there still has it.
    pub(super) fn leave(&mut self, pool: PoolId, expert: ExpertId) -> (Kind, bool) {
        let spot = self.find(expert).expect("an expert that moves");
        let held = &mut self[spot].held;
        let kind = held.kind(pool).expect("an expert that the pool holds");
        held.put(pool, None);
        (kind, self.rows.has(pool) && self[spot].listed.has(pool))
    }

    /// Has the base have the expert of `spot` in `pool` as it lies there now.
    pub(super) fn keep(&mut self, spot: Spot, pool: PoolId) {
        let Moving { expert, held, .. } = self[spot];
        self.base.set(pool, expert, held.kind(pool));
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
            let listed = moving.listed.and(self.rows) == moving.held.pools().and(self.rows);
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
