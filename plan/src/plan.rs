//! Plans: what each cycle computes, and what each expert that moves should do in it, step by step; and
//! transitions, the moves made once that take the experts to where a plan starts from.
//!
//! A plan runs once for each token. Its items are what the cycle computes, in order: each reads what
//! the one before it gives, and the first reads the token that the last one gave, so the plan goes round
//! by itself. Its entries are the experts that move in every cycle, and are back before the first layer
//! where they were before it. An expert that neither has stays where it lies.
//!
//! Entries are in the planner's order, which decides between ready actions that want the same space or
//! lane, those of a transition first; each entry is one expert's actions in the order
//! they run, so an expert's next step is simply its next action. An action is a target, so it is
//! done at once where its target already holds.

#[cfg(test)]
mod tests;

use crate::machine::Machine;
use crate::model::{Model, Sizes};
use crate::units::{Bytes, Cycle, Cycles, ExpertId, LaneId, Layer, Layers, PoolId, Rank, Step};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::iter;
use thiserror::Error;

/// What a cycle computes, and the moves around it: lives for as long as its cycles go round.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// What is computed, in order.
    pub items: Vec<Item>,
    /// The experts that move in every cycle, in the planner's order: the index is an expert's `Rank`,
    /// not its id, so the plan holds only the experts that move.
    pub entries: Vec<Entry>,
}

/// The moves that take the experts from where they lie to where a plan starts from, as the planner
/// worked them out: made once, from the plan's first cycle on, and then gone.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    /// The experts that move, in the planner's order. Their gates are events of the first cycle.
    pub moves: Vec<Entry>,
}

/// Something a cycle computes, done once what it gives is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Item {
    /// Makes the first layer's input of the token.
    Begin,
    /// Runs a layer, whose experts are picked as it runs.
    Layer(Layer),
    /// Makes the scores of the last layer's output.
    Head,
    /// Samples the next token by the scores.
    Sampling,
}

/// What an item reads and what it gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Token,
    /// What a layer reads: the output of so many layers.
    Through(Layers),
    Scores,
}

impl Item {
    /// What computes a token on a model of `layers` layers.
    pub fn cycle(layers: Layers) -> Vec<Self> {
        let all = (0..layers.0).map(|layer| Self::Layer(Layer(layer)));
        let items = [Self::Begin].into_iter().chain(all);
        items.chain([Self::Head, Self::Sampling]).collect()
    }

    /// What it reads, of a model of `layers` layers.
    pub fn reads(self, layers: Layers) -> Value {
        match self {
            Self::Begin => Value::Token,
            Self::Layer(layer) => Value::Through(Layers(layer.0)),
            Self::Head => Value::Through(layers),
            Self::Sampling => Value::Scores,
        }
    }

    /// What it gives.
    pub fn gives(self) -> Value {
        match self {
            Self::Begin => Value::Through(Layers(0)),
            Self::Layer(layer) => Value::Through(Layers(layer.0 + 1)),
            Self::Head => Value::Scores,
            Self::Sampling => Value::Token,
        }
    }
}

/// One expert's actions, in the order they run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub expert: ExpertId,
    pub steps: Vec<Action>,
}

/// What should be true of the entry's expert, from when on, and by when.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub target: Target,
    /// The event of the cycle after which it may start.
    pub gate: Moment,
    /// The event it is due by, which waits until it is done.
    pub expiry: Expiry,
}

/// What an action makes true.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    /// The expert is held in `pool`, copied over `lane` into one of its places of `place` bytes where it
    /// is not; the lane copies into it.
    Held {
        pool: PoolId,
        lane: LaneId,
        place: Bytes,
    },
    /// As `Held`, where `by` copies the expert to what the lane copies from if that lacks it, into a place
    /// of `via` bytes; the copy there leaves again once `pool` holds the expert.
    Brought {
        pool: PoolId,
        by: LaneId,
        via: Bytes,
        lane: LaneId,
        place: Bytes,
    },
    /// The expert is not held in `pool`, which frees its space there.
    Dropped { pool: PoolId },
}

impl Target {
    /// The pool the target is about.
    pub fn pool(self) -> PoolId {
        match self {
            Self::Held { pool, .. } | Self::Brought { pool, .. } | Self::Dropped { pool } => pool,
        }
    }

    /// The size of the place that a copy for it takes in `pool`, if one goes there.
    pub fn place_in(self, pool: PoolId) -> Option<Bytes> {
        match self {
            Self::Held { place, .. } => (pool == self.pool()).then_some(place),
            Self::Brought { via, place, .. } => Some(if pool == self.pool() { place } else { via }),
            Self::Dropped { .. } => None,
        }
    }
}

/// An event within a cycle: an item starts or ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Moment {
    pub item: Item,
    pub edge: Edge,
}

/// Which end of an item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Start,
    End,
}

impl Moment {
    /// The first of each cycle.
    pub const FIRST: Self = Self {
        item: Item::Begin,
        edge: Edge::Start,
    };

    /// Where `layer` starts.
    pub const fn start(layer: Layer) -> Self {
        Self {
            item: Item::Layer(layer),
            edge: Edge::Start,
        }
    }

    /// Where `layer` ends.
    pub const fn end(layer: Layer) -> Self {
        Self {
            item: Item::Layer(layer),
            edge: Edge::End,
        }
    }
}

/// When an action is due: a moment so many cycles after the one it runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Expiry {
    pub cycles: Cycles,
    pub moment: Moment,
}

impl Expiry {
    /// `moment` of the same cycle.
    pub const fn within(moment: Moment) -> Self {
        Self {
            cycles: Cycles(0),
            moment,
        }
    }

    /// `moment` of the next cycle.
    pub const fn next(moment: Moment) -> Self {
        Self {
            cycles: Cycles(1),
            moment,
        }
    }
}

/// A moment of one cycle. Events come in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Event {
    pub cycle: Cycle,
    pub moment: Moment,
}

impl Event {
    /// The event an action of `cycle` expires at.
    pub fn expiry(cycle: Cycle, expiry: Expiry) -> Self {
        Self {
            cycle: cycle + expiry.cycles,
            moment: expiry.moment,
        }
    }
}

/// Where a plan does not hang together.
#[derive(Debug, Error, PartialEq)]
pub enum PlanError {
    #[error("the plan computes nothing")]
    NoItems,
    #[error("item {0} reads what the one before it does not give")]
    Unread(usize),
    #[error("item {0} is there before")]
    Twice(usize),
    #[error("entry {0:?} has no steps")]
    NoSteps(Rank),
    #[error("entry {0:?} names an expert the model does not have")]
    Expert(Rank),
    #[error("entry {0:?} repeats an expert an earlier entry has")]
    Repeated(Rank),
    #[error("step {1:?} of entry {0:?} names a pool or lane that does not exist")]
    Missing(Rank, Step),
    #[error("step {1:?} of entry {0:?} copies over a lane into another pool")]
    LaneElsewhere(Rank, Step),
    #[error("step {1:?} of entry {0:?} names a place the pool does not have or that is too small")]
    Place(Rank, Step),
    #[error("step {1:?} of entry {0:?} drops from the disk")]
    DropsDisk(Rank, Step),
    #[error("step {1:?} of entry {0:?} names an item the plan does not have")]
    Item(Rank, Step),
    #[error("step {1:?} of entry {0:?} has a gate before the one of the step before")]
    GateBack(Rank, Step),
    #[error("step {1:?} of entry {0:?} expires no later than its gate")]
    ExpiresFirst(Rank, Step),
    #[error("step {1:?} of entry {0:?} may drop its expert while a layer runs it")]
    DropsWhileRunning(Rank, Step),
    #[error("entry {0:?} of the transition may still move its expert when the plan first does")]
    Late(Rank),
}

/// `entries` with their ranks.
pub fn ranked(entries: &[Entry]) -> impl Iterator<Item = (Rank, &Entry)> {
    (0u32..).map(Rank).zip(entries)
}

impl Plan {
    /// The plan that computes a token on a model of `layers` layers while `entries` move.
    pub fn new(layers: Layers, entries: Vec<Entry>) -> Self {
        Self {
            items: Item::cycle(layers),
            entries,
        }
    }

    /// Fails unless each item reads what the one before it gives, the first what the last one gives,
    /// and none is there twice; and unless every entry names an expert of `model` once, its steps name
    /// pools and lanes of `machine` that fit, their gates do not go back within a cycle, each expires
    /// after its gate, and no expert may be dropped while a layer runs it.
    ///
    /// This does not check that space is freed before it is wanted; see the crate's notes on why.
    pub fn check(&self, machine: &Machine, model: &Model) -> Result<(), PlanError> {
        self.check_for(machine, &model.sizes())
    }

    /// As [`Plan::check`], for a model whose experts are of `sizes`.
    pub(crate) fn check_for(&self, machine: &Machine, sizes: &Sizes) -> Result<(), PlanError> {
        let mut before = *self.items.last().ok_or(PlanError::NoItems)?;
        let mut items = HashSet::with_capacity(self.items.len());
        for (nth, &item) in self.items.iter().enumerate() {
            if item.reads(sizes.shape().layers) != before.gives() {
                return Err(PlanError::Unread(nth));
            }
            if !items.insert(item) {
                return Err(PlanError::Twice(nth));
            }
            before = item;
        }
        check_entries(&self.entries, &items, machine, sizes)
    }
}

impl Transition {
    /// Fails unless the entries hang together as those of a plan do, and each is done with its expert
    /// before `plan` first moves that.
    pub fn check(&self, plan: &Plan, machine: &Machine, model: &Model) -> Result<(), PlanError> {
        self.check_for(plan, machine, &model.sizes())
    }

    /// As [`Transition::check`], for a model whose experts are of `sizes`.
    pub(crate) fn check_for(
        &self,
        plan: &Plan,
        machine: &Machine,
        sizes: &Sizes,
    ) -> Result<(), PlanError> {
        let items = plan.items.iter().copied().collect();
        check_entries(&self.moves, &items, machine, sizes)?;
        let first = |entry: &Entry| Some((entry.expert, entry.steps.first()?.gate));
        let first: HashMap<_, _> = plan.entries.iter().filter_map(first).collect();
        for (rank, entry) in ranked(&self.moves) {
            let due = entry.steps.iter().map(|action| action.expiry).max();
            let gate = first.get(&entry.expert).copied().map(Expiry::within);
            if gate.is_some_and(|gate| due > Some(gate)) {
                return Err(PlanError::Late(rank));
            }
        }
        Ok(())
    }
}

/// Fails unless each of `entries` names an expert of a model once, whose experts are of `sizes`, and its steps fit `machine`, name only `items` and follow one another.
fn check_entries(
    entries: &[Entry],
    items: &HashSet<Item>,
    machine: &Machine,
    sizes: &Sizes,
) -> Result<(), PlanError> {
    let mut seen = HashSet::with_capacity(entries.len());
    for (rank, entry) in ranked(entries) {
        if entry.steps.is_empty() {
            return Err(PlanError::NoSteps(rank));
        }
        if !sizes.shape().has(entry.expert) {
            return Err(PlanError::Expert(rank));
        }
        if !seen.insert(entry.expert) {
            return Err(PlanError::Repeated(rank));
        }
        let mut gate = Moment::FIRST;
        for (step, action) in (0u32..).map(Step).zip(&entry.steps) {
            let bytes = sizes.of(entry.expert);
            let runs = sizes.runs(entry.expert.layer);
            check_action(machine, items, runs, bytes, action).map_err(|error| error(rank, step))?;
            if action.gate < gate {
                return Err(PlanError::GateBack(rank, step));
            }
            gate = action.gate;
        }
    }
    Ok(())
}

/// Fails unless `action` of an expert of `bytes` that the layers `runs` run, in a cycle's order, fits `machine` and
/// names only `items`; the error wants the rank and step.
fn check_action(
    machine: &Machine,
    items: &HashSet<Item>,
    runs: &[Layer],
    bytes: Bytes,
    action: &Action,
) -> Result<(), fn(Rank, Step) -> PlanError> {
    let pools = machine.pools.len();
    let pool = action.target.pool();
    if usize::from(pool.0) >= pools {
        return Err(PlanError::Missing);
    }
    let holds = |pool: PoolId, place: Bytes| {
        let mut places = machine.pool(pool).places().iter();
        place >= bytes && places.any(|alike| alike.bytes == place && alike.count.0 > 0)
    };
    match action.target {
        Target::Held { pool, lane, place } => {
            if usize::from(lane.0) >= machine.lanes.len() {
                return Err(PlanError::Missing);
            }
            if machine.lane(lane).to != pool {
                return Err(PlanError::LaneElsewhere);
            }
            if !holds(pool, place) {
                return Err(PlanError::Place);
            }
        }
        Target::Brought {
            pool,
            by,
            via,
            lane,
            place,
        } => {
            if usize::from(by.0.max(lane.0)) >= machine.lanes.len() {
                return Err(PlanError::Missing);
            }
            let (by, lane) = (machine.lane(by), machine.lane(lane));
            if lane.to != pool || by.to != lane.from {
                return Err(PlanError::LaneElsewhere);
            }
            if !holds(pool, place) || !holds(by.to, via) {
                return Err(PlanError::Place);
            }
        }
        Target::Dropped { pool } => {
            if machine.is_disk(pool) {
                return Err(PlanError::DropsDisk);
            }
        }
    }
    let named = [action.gate, action.expiry.moment];
    if !named.iter().all(|moment| items.contains(&moment.item)) {
        return Err(PlanError::Item);
    }
    let gate = Expiry::within(action.gate);
    if action.expiry <= gate {
        return Err(PlanError::ExpiresFirst);
    }
    let dropped = matches!(action.target, Target::Dropped { .. });
    if dropped && !Gap::all(runs).any(|gap| gap.holds(action)) {
        return Err(PlanError::DropsWhileRunning);
    }
    Ok(())
}

/// A part of a cycle in which no layer runs a certain expert: from the end of one of its runs to the start of the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gap {
    /// The run before, unless the cycle starts with it.
    pub after: Option<Layer>,
    /// The start of the run after it, in the next cycle after the last run.
    pub until: Expiry,
}

impl Gap {
    /// Those of an expert that the layers `runs` run, in a cycle's order.
    pub fn all(runs: &[Layer]) -> impl Iterator<Item = Self> {
        let starts = runs.iter().map(|&run| Expiry::within(Moment::start(run)));
        let next = runs.first().map(|&run| Expiry::next(Moment::start(run)));
        let ends = iter::once(None).chain(runs.iter().copied().map(Some));
        let gaps = ends.zip(starts.chain(next));
        gaps.map(|(after, until)| Self { after, until })
    }

    /// The moment it begins.
    pub fn begins(self) -> Moment {
        self.after.map_or(Moment::FIRST, Moment::end)
    }

    /// Whether `action` starts and is due within it.
    fn holds(self, action: &Action) -> bool {
        action.gate >= self.begins() && action.expiry <= self.until
    }
}
