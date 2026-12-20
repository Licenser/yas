//! The executor: events go in, actions to start come out. It is pure: it neither waits, copies nor
//! computes, and there is only one, whether the simulator or the engine feeds it.
//!
//! It goes round the plan's items: each starts once the one before it is done and every step due by its
//! start is, the first of a cycle once the token is there that it reads. While none is there, the moves
//! go on.
//!
//! Each entry of the plan has a cursor: a cycle and a step. A step's gate is that event of the
//! cursor's cycle. Once an entry's last step of cycle `c` is done, its cursor moves to step 0 of
//! cycle `c + 1`; an entry that runs late simply runs late, and skips nothing.
//!
//! On every event and every finished copy the executor walks the entries in plan order and moves
//! each on as far as it goes:
//!
//! - A step whose target already holds is done at once.
//! - A drop happens once its gate is open; it only frees space, as weights never change.
//! - A copy starts once its gate is open, its source holds the expert, its destination's allocator
//!   gives it space, and its lane has a free slot.
//! - An expert brought to a pool by way of another takes space in both before its first copy starts,
//!   so that the second never waits for space. The copy on the way leaves once the second is done, or
//!   once the expert's own layer ends where that runs then.
//!
//! Each pool has an allocator that hands out space in plan order: a copy that waits for space
//! blocks every later copy into the same pool, and a copy that has space but waits for its lane
//! keeps that space from later ones. Pools are independent, and lanes only cap how many copies run
//! at once. A walk that drops from a pool an earlier copy waits for is walked again, so that space
//! freed later in plan order is handed out at once rather than at the next event.
//!
//! A device may pick a layer's experts by a row, its list of those in its pool, and run only those the
//! row has. A layer's row is brought up to date once the last move of its experts is done that is due
//! before the layer runs, and the layer waits for it. What arrives for a later run gets into the row
//! once the layer ran; an expert that left has to be out of it before the layer runs.
//!
//! Every copy started runs to its end, and an event, an item's start or end, happens once every step due
//! by it is done: a layer waits for its copies. The steps an event had to wait for are counted.

#[cfg(test)]
mod tests;

use crate::machine::{Capacity, Machine, MachineError, Run};
use crate::model::{Model, ModelError};
use crate::plan::{Edge, Entry, Event, Item, Moment, Plan, PlanError, Target};
use crate::units::{
    Bytes, Cycle, Cycles, ExpertId, Experts, LaneId, Layer, Places, PoolId, Rank, Slot, Step,
};
use serde::{Deserialize, Serialize};
use std::mem;
use thiserror::Error;

/// Runs a plan by the events it is told of.
#[derive(Clone, Debug)]
pub struct Executor {
    plan: Plan,
    machine: Machine,
    /// The bytes of an expert of each layer.
    bytes: Vec<Bytes>,
    state: State,
    rows: Rows,
    cursors: Vec<Cursor>,
    place: Place,
    /// The latest event that happened, if any.
    seen: Option<Event>,
    /// The event that waits for the steps due by it, if any.
    due: Option<Event>,
    counts: Counts,
}

/// Where the round of the items is.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    cycle: Cycle,
    /// The item that is next, or that is computed.
    at: usize,
    /// Whether the cycle's token is there.
    token: bool,
    computing: bool,
}

/// An item of one cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Computing {
    pub cycle: Cycle,
    pub item: Item,
}

/// A layer's row for a pool, as it is to be for the layer's run in a cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Updating {
    pub cycle: Cycle,
    pub layer: Layer,
    pub pool: PoolId,
}

/// What the executor is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    /// The token that the cycle reads is there: a prompt's last at first, then the one sampled.
    Token(Cycle),
    /// The item the executor started is done, so what it gives is there.
    Computed(Computing),
    /// A copy the executor started is done.
    Copied(Instance),
    /// A row the executor had brought up to date is so.
    Updated(Updating),
}

/// One step of one entry in one cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instance {
    pub rank: Rank,
    pub cycle: Cycle,
    pub step: Step,
}

/// What the executor asks for, and notes on what it does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Output {
    /// Compute this item, and tell the executor once it is done.
    Compute(Computing),
    /// Start this copy, and tell the executor once it is done.
    Copy(Copying),
    /// The expert is dropped from the pool: free its space now.
    Drop(Dropping),
    /// Bring this row up to date with what its pool holds now, and tell the executor once it is.
    Update(Updating),
    /// What a step waits for changed; `None` once it waits no more.
    Wait(Waiting),
    /// A step was not done when an event was due, which waits for it.
    WouldExpire(Expired),
}

/// A copy to start.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Copying {
    pub instance: Instance,
    pub expert: ExpertId,
    pub lane: LaneId,
    /// The lane's slot it runs in.
    pub slot: Slot,
    pub from: PoolId,
    pub to: PoolId,
    pub bytes: Bytes,
}

/// A drop that happened.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dropping {
    pub instance: Instance,
    pub expert: ExpertId,
    pub pool: PoolId,
    pub bytes: Bytes,
}

/// What a step waits for, from now on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Waiting {
    pub instance: Instance,
    pub expert: ExpertId,
    pub wait: Option<Wait>,
}

/// Why a step does not start yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "for", rename_all = "snake_case")]
pub enum Wait {
    /// Its gate is not open yet.
    Gate,
    /// The lane's source does not hold the expert.
    Source { pool: PoolId },
    /// The destination's allocator has no space for it yet.
    Space { pool: PoolId },
    /// Every slot of its lane is busy.
    Lane { lane: LaneId },
}

/// A step not done by its expiry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Expired {
    pub instance: Instance,
    pub expert: ExpertId,
    pub expiry: Event,
}

/// How often the executor did what.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub copies: u64,
    pub drops: u64,
    /// Steps whose target already held.
    pub done_at_once: u64,
    pub would_expire: u64,
    /// Rows brought up to date.
    pub rows: u64,
    /// Picked experts run.
    pub runs: u64,
    /// Picked experts that lay in two or more pools besides the disk.
    pub two_places: u64,
}

/// What the executor refuses.
#[derive(Debug, Error, PartialEq)]
pub enum ExecutorError {
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error("the experts held at first do not fit pool {0:?}")]
    Overfull(PoolId),
    #[error("the holdings are not of this machine and model")]
    Holdings,
    #[error("the token of {0:?} is there already or comes before its turn")]
    TokenOutOfTurn(Cycle),
    #[error("{0:?} is not being computed")]
    NotComputing(Computing),
    #[error("no copy of {0:?} is running")]
    UnknownCopy(Instance),
    #[error("{0:?} is not being brought up to date")]
    UnknownRow(Updating),
    #[error("{0} lies nowhere a device can run it from")]
    NowhereToRun(ExpertId),
}

/// Which pools hold which experts.
#[derive(Clone, Debug, PartialEq)]
pub struct Holdings {
    experts: Experts,
    /// For each pool, whether it holds each expert, by `ExpertId::flat`.
    held: Vec<Vec<bool>>,
}

impl Holdings {
    /// What a machine holds before anything is copied: the disks hold every expert, and the other
    /// pools none.
    pub fn cold(machine: &Machine, model: &Model) -> Self {
        let pool = |(id, _)| vec![machine.is_disk(id); model.count()];
        let held = machine.pool_ids().map(pool).collect();
        Self {
            experts: model.experts,
            held,
        }
    }

    /// Whether `pool` holds `expert`.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.held[usize::from(pool.0)][expert.flat(self.experts)]
    }

    /// Makes `pool` hold `expert`, or not.
    pub fn set(&mut self, pool: PoolId, expert: ExpertId, held: bool) {
        self.held[usize::from(pool.0)][expert.flat(self.experts)] = held;
    }

    /// Makes `pool` hold those experts of `layer` that it holds in `other`.
    fn copy_layer(&mut self, pool: PoolId, layer: Layer, other: &Self) {
        let first = ExpertId::new(layer.0, 0).flat(self.experts);
        let its = first..first + self.experts.0 as usize;
        let pool = usize::from(pool.0);
        self.held[pool][its.clone()].copy_from_slice(&other.held[pool][its]);
    }
}

/// The rows by which devices pick.
#[derive(Clone, Debug)]
struct Rows {
    /// What each row has, by pool, as of its latest update.
    listed: Holdings,
    /// The rows of each pool that has some, by layer; none for other pools.
    rows: Vec<Vec<Row>>,
    /// The ranks of each layer's experts, by layer.
    ranks: Vec<Vec<Rank>>,
}

/// How a layer's row for a pool stands.
#[derive(Clone, Copy, Debug, Default)]
struct Row {
    /// Whether it has to change before the layer runs, whatever is due.
    wanted: bool,
    /// When the first is due of the experts that arrived and that it lacks.
    due: Option<Event>,
    updating: bool,
}

impl Row {
    /// Whether it has to change before the layer's `run`.
    fn wanted(self, run: Event) -> bool {
        self.wanted || self.due.is_some_and(|due| due <= run)
    }
}

impl Rows {
    /// Those for `plan` on `machine`, which have what `held` holds.
    fn new(machine: &Machine, model: &Model, plan: &Plan, held: &Holdings) -> Self {
        let layers = model.layers.0 as usize;
        let rows = machine.pool_ids().map(|(id, _)| {
            let rows = machine.row(id).map(|_| vec![Row::default(); layers]);
            rows.unwrap_or_default()
        });
        let mut ranks = vec![Vec::new(); layers];
        for (rank, entry) in plan.ranked() {
            ranks[entry.expert.layer.0 as usize].push(rank);
        }
        Self {
            listed: held.clone(),
            rows: rows.collect(),
            ranks,
        }
    }

    fn of(&mut self, pool: PoolId, layer: Layer) -> Option<&mut Row> {
        self.rows[usize::from(pool.0)].get_mut(layer.0 as usize)
    }

    /// Takes in that `pool` holds `expert`, as the plan has it `due`.
    fn arrived(&mut self, pool: PoolId, expert: ExpertId, due: Event) {
        if self.listed.holds(pool, expert) {
            return;
        }
        if let Some(row) = self.of(pool, expert.layer) {
            row.due = Some(row.due.map_or(due, |other| other.min(due)));
        }
    }

    /// Takes in that `expert` left `pool`.
    fn left(&mut self, pool: PoolId, expert: ExpertId) {
        let listed = self.listed.holds(pool, expert);
        if let Some(row) = self.of(pool, expert.layer) {
            row.wanted |= listed;
        }
    }

    /// Takes in that `layer` ran: its next run is to have all that arrived since the row changed.
    fn ran(&mut self, layer: Layer) {
        for rows in &mut self.rows {
            if let Some(row) = rows.get_mut(layer.0 as usize) {
                row.wanted |= row.due.take().is_some();
            }
        }
    }

    /// Whether `layer` can go on to `run` by its rows.
    fn ready(&self, layer: Layer, run: Event) -> bool {
        let mut rows = self
            .rows
            .iter()
            .filter_map(|rows| rows.get(layer.0 as usize));
        rows.all(|row| !row.updating && !row.wanted(run))
    }
}

/// What lies where and what is busy.
#[derive(Clone, Debug)]
struct State {
    held: Holdings,
    /// The bytes held in each pool or being copied into it.
    used: Vec<Bytes>,
    /// What each pool holds at most; `None` for the disks.
    capacity: Vec<Option<Bytes>>,
    /// Each lane's slots, and whether each runs a copy, of the lane or of one over its queue.
    busy: Vec<Vec<bool>>,
    /// The space the walk so far set aside in each pool for copies that wait only for a lane.
    claimed: Vec<Bytes>,
    /// Whether a copy earlier in the walk waits for space in each pool.
    blocked: Vec<bool>,
    /// The copies on the way to where their experts are by now, which leave.
    leaving: Vec<(Instance, ExpertId, PoolId)>,
}

impl State {
    /// Whether the allocator of `pool` gives `bytes` to the copy the walk is at.
    fn room(&self, pool: PoolId, bytes: Bytes) -> bool {
        let at = usize::from(pool.0);
        if self.blocked[at] {
            return false;
        }
        let Some(capacity) = self.capacity[at] else {
            return true;
        };
        self.used[at] + self.claimed[at] + bytes <= capacity
    }

    /// Keeps `bytes` in each of `pools` from the copies later in the walk.
    fn claim(&mut self, pools: &[PoolId], bytes: Bytes) {
        for pool in pools {
            self.claimed[usize::from(pool.0)] += bytes;
        }
    }

    /// A slot of `lane`, one with a queue of its own, that runs no copy.
    fn free_slot(&self, lane: LaneId) -> Option<Slot> {
        let busy = &self.busy[usize::from(lane.0)];
        let free = busy.iter().position(|busy| !busy)?;
        Some(Slot(free as u32))
    }
}

/// Where an entry is.
#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    cycle: Cycle,
    step: Step,
    /// The slot its step's copy runs in, while it runs.
    copying: Option<(LaneId, Slot)>,
    /// The pool its step brought the expert to, on the way to the step's own.
    on_the_way: Option<PoolId>,
    wait: Option<Wait>,
}

impl Executor {
    /// One that runs `plan` on `machine` for `model`, from what `held` holds.
    pub fn new(
        machine: Machine,
        model: &Model,
        plan: Plan,
        held: Holdings,
    ) -> Result<Self, ExecutorError> {
        machine.check()?;
        model.check()?;
        plan.check(&machine, model)?;
        let shaped = held.experts == model.experts
            && held.held.len() == machine.pools.len()
            && held.held.iter().all(|pool| pool.len() == model.count());
        if !shaped {
            return Err(ExecutorError::Holdings);
        }
        let mut used = Vec::with_capacity(machine.pools.len());
        let mut capacity = Vec::with_capacity(machine.pools.len());
        for (id, pool) in machine.pool_ids() {
            let cap = match pool.capacity {
                Capacity::Bytes(cap) => Some(cap),
                Capacity::Everything => None,
            };
            let taken = if cap.is_some() {
                let experts = model.every().filter(|expert| held.holds(id, *expert));
                Bytes(experts.map(|expert| model.bytes(expert).0).sum())
            } else {
                Bytes(0)
            };
            if cap.is_some_and(|cap| taken > cap) {
                return Err(ExecutorError::Overfull(id));
            }
            used.push(taken);
            capacity.push(cap);
        }
        let slots = |lane: &crate::machine::Lane| vec![false; lane.slots.0 as usize];
        let busy = machine.lanes.iter().map(slots).collect();
        let pools = machine.pools.len();
        let rows = Rows::new(&machine, model, &plan, &held);
        let state = State {
            held,
            used,
            capacity,
            busy,
            claimed: vec![Bytes(0); pools],
            blocked: vec![false; pools],
            leaving: Vec::new(),
        };
        let cursors = vec![Cursor::default(); plan.entries.len()];
        Ok(Self {
            plan,
            machine,
            bytes: model.expert_bytes.clone(),
            state,
            rows,
            cursors,
            place: Place::default(),
            seen: None,
            due: None,
            counts: Counts::default(),
        })
    }

    /// Takes in `input` and pushes what to start, and notes on what happened, to `out`.
    pub fn handle(&mut self, input: Input, out: &mut Vec<Output>) -> Result<(), ExecutorError> {
        match input {
            Input::Token(cycle) => {
                if self.place.token || cycle != self.place.cycle {
                    return Err(ExecutorError::TokenOutOfTurn(cycle));
                }
                self.place.token = true;
                self.fall_due(Edge::Start, out);
            }
            Input::Computed(computed) => {
                if self.computing() != Some(computed) {
                    return Err(ExecutorError::NotComputing(computed));
                }
                self.place.computing = false;
                self.fall_due(Edge::End, out);
            }
            Input::Copied(instance) => {
                self.copied(instance, out)?;
                self.leave(out);
                self.walk(out);
            }
            Input::Updated(updated) => {
                let row = self.rows.of(updated.pool, updated.layer);
                let row = row.filter(|row| row.updating);
                row.ok_or(ExecutorError::UnknownRow(updated))?.updating = false;
            }
        }
        self.update(out);
        while let Some(event) = self.due
            && self.missing().is_none()
            && self.by_rows(event)
        {
            self.due = None;
            self.happen(event, out);
            self.update(out);
        }
        Ok(())
    }

    /// Whether the rows are ready for `event`.
    fn by_rows(&self, event: Event) -> bool {
        match event.moment {
            Moment {
                item: Item::Layer(layer),
                edge: Edge::Start,
            } => self.rows.ready(layer, event),
            _ => true,
        }
    }

    /// The start of the next run of `layer`, of the one under way until it ends.
    fn next_run(&self, layer: Layer) -> Event {
        let ended = self.seen.is_some_and(|seen| {
            seen.cycle == self.place.cycle && seen.moment >= Moment::end(layer)
        });
        Event {
            cycle: self.place.cycle + Cycles(u32::from(ended)),
            moment: Moment::start(layer),
        }
    }

    /// Has each row brought up to date that has to change before its layer runs, once no move of the
    /// layer's experts is due before that any more.
    fn update(&mut self, out: &mut Vec<Output>) {
        let layers = self.bytes.len() as u32;
        for (pool, _) in self.machine.pool_ids() {
            for layer in (0..layers).map(Layer) {
                let run = self.next_run(layer);
                let running = self.seen == Some(run);
                let row = self.rows.of(pool, layer).copied();
                let wanted = row.is_some_and(|row| !row.updating && row.wanted(run));
                if !wanted || running || !self.moved(layer, run) {
                    continue;
                }
                if let Some(row) = self.rows.of(pool, layer) {
                    *row = Row {
                        updating: true,
                        ..Row::default()
                    };
                }
                self.rows.listed.copy_layer(pool, layer, &self.state.held);
                self.counts.rows += 1;
                let cycle = run.cycle;
                out.push(Output::Update(Updating { cycle, layer, pool }));
            }
        }
    }

    /// The item being computed, if any.
    pub fn computing(&self) -> Option<Computing> {
        let Place { cycle, at, .. } = self.place;
        let item = self.plan.items[at];
        self.place.computing.then_some(Computing { cycle, item })
    }

    /// Makes the `edge` of the item the round is at due, and counts the steps it has to wait for.
    fn fall_due(&mut self, edge: Edge, out: &mut Vec<Output>) {
        let item = self.plan.items[self.place.at];
        let event = Event {
            cycle: self.place.cycle,
            moment: Moment { item, edge },
        };
        self.due = Some(event);
        let before = out.len();
        out.extend(self.undone(event).map(Output::WouldExpire));
        self.counts.would_expire += (out.len() - before) as u64;
    }

    /// Takes in that `event` happens: an item that starts is computed, and one that ends makes way for
    /// the next of its cycle.
    fn happen(&mut self, event: Event, out: &mut Vec<Output>) {
        self.seen = Some(event);
        if event.moment.edge == Edge::Start {
            self.place.computing = true;
            out.extend(self.computing().map(Output::Compute));
        }
        if let Moment {
            item: Item::Layer(layer),
            edge: Edge::End,
        } = event.moment
        {
            self.rows.ran(layer);
        }
        self.leave(out);
        self.walk(out);
        if event.moment.edge == Edge::End {
            self.place.at += 1;
            if self.place.at < self.plan.items.len() {
                self.fall_due(Edge::Start, out);
            } else {
                let cycle = self.place.cycle + Cycles(1);
                self.place = Place {
                    cycle,
                    ..Place::default()
                };
            }
        }
    }

    /// The first step in plan order that the event now due still waits for.
    pub fn missing(&self) -> Option<Expired> {
        self.undone(self.due?).next()
    }

    /// Whether no move of the experts of `layer` is due by `run` any more.
    fn moved(&self, layer: Layer, run: Event) -> bool {
        let mut ranks = self.rows.ranks[layer.0 as usize].iter();
        ranks.all(|rank| self.undone_of(*rank, run).next().is_none())
    }

    /// The steps due by `event` that are not done, in plan order.
    fn undone(&self, event: Event) -> impl Iterator<Item = Expired> {
        let ranks = self.plan.ranked().map(|(rank, _)| rank);
        ranks.flat_map(move |rank| self.undone_of(rank, event))
    }

    /// The steps of the entry of `rank` due by `event` that are not done.
    fn undone_of(&self, rank: Rank, event: Event) -> impl Iterator<Item = Expired> {
        let (entry, cursor) = (self.plan.entry(rank), &self.cursors[rank.0 as usize]);
        let cycles = (cursor.cycle.0..=event.cycle.0).map(Cycle);
        let steps = cycles.flat_map(move |cycle| {
            let ahead = cycle > cursor.cycle;
            let done = if ahead { 0 } else { cursor.step.0 as usize };
            let steps = (0u32..).map(Step).zip(&entry.steps).skip(done);
            steps.map(move |(step, action)| Expired {
                instance: Instance { rank, cycle, step },
                expert: entry.expert,
                expiry: Event::expiry(cycle, action.expiry),
            })
        });
        steps.filter(move |step| step.expiry <= event)
    }

    /// Where picked `expert` runs: where it already lies, on the device that runs it soonest. Counts
    /// how often it lay in two places or more.
    pub fn run(&mut self, expert: ExpertId) -> Result<(Run, Places), ExecutorError> {
        let held = self.machine.pool_ids();
        let held = held.filter(|(id, _)| !self.machine.is_disk(*id) && self.holds(*id, expert));
        let places = Places(held.count() as u32);
        self.counts.runs += 1;
        if places.0 >= 2 {
            self.counts.two_places += 1;
        }
        let by_row = |pool| self.machine.row(pool).is_some();
        let listed = |pool| !by_row(pool) || self.rows.listed.holds(pool, expert);
        let holds = |pool| self.state.held.holds(pool, expert) && listed(pool);
        let run = self
            .machine
            .fastest(self.bytes[expert.layer.0 as usize], holds);
        let run = run.ok_or(ExecutorError::NowhereToRun(expert))?;
        Ok((run, places))
    }

    /// Whether `pool` holds `expert`, copied in full.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.state.held.holds(pool, expert)
    }

    /// The bytes held in `pool` or being copied into it.
    pub fn used(&self, pool: PoolId) -> Bytes {
        self.state.used[usize::from(pool.0)]
    }

    /// How many copies `lane` and those over the same queue run.
    pub fn running(&self, lane: LaneId) -> u32 {
        let queue = self.machine.queue(lane);
        let busy = self.state.busy[usize::from(queue.0)].iter();
        busy.filter(|busy| **busy).count() as u32
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    /// Takes in that the copy of `instance` is done.
    fn copied(&mut self, instance: Instance, out: &mut Vec<Output>) -> Result<(), ExecutorError> {
        let cursor = self.cursors.get_mut(instance.rank.0 as usize);
        let running = cursor
            .filter(|cursor| (cursor.cycle, cursor.step) == (instance.cycle, instance.step))
            .and_then(|cursor| Some((cursor.copying?, cursor)));
        let ((lane, slot), cursor) = running.ok_or(ExecutorError::UnknownCopy(instance))?;
        let entry = self.plan.entry(instance.rank);
        let pool = self.machine.lane(lane).to;
        self.state.held.set(pool, entry.expert, true);
        let queue = self.machine.queue(lane);
        self.state.busy[usize::from(queue.0)][slot.0 as usize] = false;
        if pool != entry.steps[instance.step.0 as usize].target.pool() {
            (cursor.copying, cursor.on_the_way) = (None, Some(pool));
            return Ok(());
        }
        if let Some(way) = cursor.on_the_way.take() {
            self.state.leaving.push((instance, entry.expert, way));
        }
        let expiry = entry.steps[instance.step.0 as usize].expiry;
        let due = Event::expiry(instance.cycle, expiry);
        self.rows.arrived(pool, entry.expert, due);
        next(instance, entry, cursor, out);
        Ok(())
    }

    /// Drops the copies that were only on the way, but for those of the layer that runs.
    fn leave(&mut self, out: &mut Vec<Output>) {
        let Some(Event { moment, .. }) = self.seen else {
            return;
        };
        let runs = |expert: ExpertId| moment == Moment::start(expert.layer);
        let leaving = mem::take(&mut self.state.leaving);
        for (instance, expert, pool) in leaving {
            if runs(expert) {
                self.state.leaving.push((instance, expert, pool));
                continue;
            }
            let bytes = self.bytes[expert.layer.0 as usize];
            self.state.held.set(pool, expert, false);
            self.rows.left(pool, expert);
            self.state.used[usize::from(pool.0)] -= bytes;
            self.counts.drops += 1;
            out.push(Output::Drop(Dropping {
                instance,
                expert,
                pool,
                bytes,
            }));
        }
    }

    /// Moves every entry on as far as it goes, in plan order.
    fn walk(&mut self, out: &mut Vec<Output>) {
        let Some(seen) = self.seen else {
            return;
        };
        loop {
            self.state.claimed.fill(Bytes(0));
            self.state.blocked.fill(false);
            let mut walk = Walk {
                machine: &self.machine,
                bytes: &self.bytes,
                seen,
                state: &mut self.state,
                rows: &mut self.rows,
                counts: &mut self.counts,
                out,
            };
            let mut again = false;
            for ((rank, entry), cursor) in self.plan.ranked().zip(&mut self.cursors) {
                again |= walk.advance(rank, entry, cursor);
            }
            if !again {
                return;
            }
        }
    }
}

/// One walk over the entries.
struct Walk<'a> {
    machine: &'a Machine,
    /// The bytes of an expert of each layer.
    bytes: &'a [Bytes],
    seen: Event,
    state: &'a mut State,
    rows: &'a mut Rows,
    counts: &'a mut Counts,
    out: &'a mut Vec<Output>,
}

impl Walk<'_> {
    /// Moves `entry` on as far as it goes. True where it dropped from a pool that an earlier copy of
    /// this walk waits for space in.
    fn advance(&mut self, rank: Rank, entry: &Entry, cursor: &mut Cursor) -> bool {
        let mut again = false;
        let expert = entry.expert;
        let bytes = self.bytes[expert.layer.0 as usize];
        loop {
            let instance = Instance {
                rank,
                cycle: cursor.cycle,
                step: cursor.step,
            };
            let action = &entry.steps[cursor.step.0 as usize];
            if cursor.copying.is_some() {
                return again;
            }
            let gate = Event {
                cycle: cursor.cycle,
                moment: action.gate,
            };
            if gate > self.seen {
                wait(instance, expert, cursor, Some(Wait::Gate), self.out);
                return again;
            }
            match action.target {
                Target::Held { pool, lane } | Target::Brought { pool, lane, .. } => {
                    if self.state.held.holds(pool, expert) {
                        // A copy that a plan asks for stays, though it was only on the way before.
                        let stays = |&(_, other, at): &(_, _, _)| (other, at) != (expert, pool);
                        self.state.leaving.retain(stays);
                        let due = Event::expiry(cursor.cycle, action.expiry);
                        self.rows.arrived(pool, expert, due);
                        self.counts.done_at_once += 1;
                        next(instance, entry, cursor, self.out);
                        continue;
                    }
                    let source = self.machine.lane(lane).from;
                    let by = match action.target {
                        Target::Brought { by, .. } => Some(by),
                        _ => None,
                    };
                    let by = by.filter(|_| !self.state.held.holds(source, expert));
                    let lane = by.unwrap_or(lane);
                    let from = self.machine.lane(lane).from;
                    if !self.state.held.holds(from, expert) {
                        let source = Some(Wait::Source { pool: from });
                        wait(instance, expert, cursor, source, self.out);
                        return again;
                    }
                    let both = [pool, source];
                    let needs = match (by, cursor.on_the_way) {
                        (Some(_), _) => &both[..],
                        // The first copy took the space for the second.
                        (None, Some(_)) => &[],
                        (None, None) => &both[..1],
                    };
                    for (i, &full) in needs.iter().enumerate() {
                        if !self.state.room(full, bytes) {
                            self.state.claim(&needs[..i], bytes);
                            self.state.blocked[usize::from(full.0)] = true;
                            let space = Some(Wait::Space { pool: full });
                            wait(instance, expert, cursor, space, self.out);
                            return again;
                        }
                    }
                    let queue = self.machine.queue(lane);
                    let Some(slot) = self.state.free_slot(queue) else {
                        self.state.claim(needs, bytes);
                        let busy = Some(Wait::Lane { lane });
                        wait(instance, expert, cursor, busy, self.out);
                        return again;
                    };
                    for pool in needs {
                        self.state.used[usize::from(pool.0)] += bytes;
                    }
                    self.state.busy[usize::from(queue.0)][slot.0 as usize] = true;
                    cursor.copying = Some((lane, slot));
                    wait(instance, expert, cursor, None, self.out);
                    self.counts.copies += 1;
                    self.out.push(Output::Copy(Copying {
                        instance,
                        expert,
                        lane,
                        slot,
                        from,
                        to: self.machine.lane(lane).to,
                        bytes,
                    }));
                    return again;
                }
                Target::Dropped { pool } => {
                    if !self.state.held.holds(pool, expert) {
                        self.counts.done_at_once += 1;
                        next(instance, entry, cursor, self.out);
                        continue;
                    }
                    let at = usize::from(pool.0);
                    self.state.held.set(pool, expert, false);
                    self.rows.left(pool, expert);
                    self.state.used[at] -= bytes;
                    again |= self.state.blocked[at];
                    self.counts.drops += 1;
                    self.out.push(Output::Drop(Dropping {
                        instance,
                        expert,
                        pool,
                        bytes,
                    }));
                    next(instance, entry, cursor, self.out);
                }
            }
        }
    }
}

/// Notes what the step of `instance` waits for, where that changed.
fn wait(
    instance: Instance,
    expert: ExpertId,
    cursor: &mut Cursor,
    wait: Option<Wait>,
    out: &mut Vec<Output>,
) {
    if cursor.wait == wait {
        return;
    }
    cursor.wait = wait;
    let waiting = Waiting {
        instance,
        expert,
        wait,
    };
    out.push(Output::Wait(waiting));
}

/// Moves the cursor past the step of `instance`, which is done, onto the next cycle after the last.
fn next(instance: Instance, entry: &Entry, cursor: &mut Cursor, out: &mut Vec<Output>) {
    wait(instance, entry.expert, cursor, None, out);
    cursor.copying = None;
    cursor.step.0 += 1;
    if cursor.step.0 as usize == entry.steps.len() {
        cursor.step = Step(0);
        cursor.cycle.0 += 1;
    }
}
