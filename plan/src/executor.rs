//! The executor: events go in, actions to start come out. It is pure: it neither waits, copies nor
//! computes, and there is only one, whether the simulator or the engine feeds it.
//!
//! It goes round the plan's items: each starts once the one before it is done and every step due by its
//! start is, the first of a cycle once the token is there that it reads. While none is there, the moves
//! go on.
//!
//! Each entry has a cursor: a cycle and a step. A step's gate is that event of the
//! cursor's cycle. Once the last step of a plan's entry is done in cycle `c`, its cursor moves to step 0
//! of cycle `c + 1`; an entry that runs late simply runs late, and skips nothing. An entry of the
//! transition is done with its last step; once all are and the rows have them, the transition is let go,
//! and only the plan's experts are still tracked: the others lie where the base has them.
//!
//! A next plan, with its transition, takes over between two cycles: before the first event of one, once
//! every copy of the cycles before is done, so that all experts lie where the base has them.
//!
//! On every event and every finished copy the executor walks the entries, the transition's and then the
//! plan's, each in the planner's order, and moves each on as far as it goes:
//!
//! - A step whose target already holds is done at once.
//! - A drop happens once its gate is open and its expert's layer does not run; it only frees space, as weights never
//!   change.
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
//! by it is done. A step of the transition that is late falls due a cycle later instead where a device can run
//! its expert from where that lies: a layer waits only for experts it could not run otherwise. The steps an
//! event had to wait for are counted.
//!
//! An expert that more than one layer runs stays in its places while any of them does, and its owner's rows are ready
//! before each.
//!
//! A looped layer runs once more as often as it is asked to, beside the item computed. Such a run starts once
//! its rows name no expert that left, and its experts leave no pool and its rows stay as they are until it
//! ends.

mod layout;
mod step;
#[cfg(test)]
mod tests;
mod waits;

pub use layout::Holdings;

use crate::machine::{Alike, Lane, Machine, MachineError, Run};
use crate::model::{LayerType, Model, ModelError, Sizes};
use crate::plan::{
    Action, Edge, Entry, Event, Item, Moment, Plan, PlanError, Target, Transition, ranked,
};
use crate::units::{
    Bytes, Cycle, Cycles, ExpertId, LaneId, Layer, Layers, PlaceCount, Places, PoolId, Rank, Slot,
    Step,
};
use layout::{Kind, Layout, Pools, Spot};
use serde::{Deserialize, Serialize};
use std::mem;
use step::{Asks, At, Due, Next, Rooms, Took};
use thiserror::Error;
use waits::{Board, Move};

/// Runs a plan by the events it is told of.
#[derive(Clone, Debug)]
pub struct Executor {
    plan: Plan,
    machine: Machine,
    /// The bytes of each expert.
    sizes: Sizes,
    /// How each layer runs.
    types: Vec<LayerType>,
    /// The run of a looped layer once more that was asked for, if any.
    again: Option<Again>,
    state: State,
    rows: Rows,
    /// The moves made once and where they are, until all are done and the rows have them.
    transition: Option<(Transition, Progress)>,
    /// Where the plan's entries are.
    progress: Progress,
    /// The plan that takes over before the next cycle, if any.
    next: Option<(Transition, Plan)>,
    place: Place,
    /// The latest event that happened, if any.
    seen: Option<Event>,
    /// The event that waits for the steps due by it, if any.
    due: Option<Event>,
    /// Whether a drop waits for the layer computed.
    kept: bool,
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

/// A run of a looped layer once more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Again {
    layer: Layer,
    /// The cycle it runs in, once it started.
    runs: Option<Cycle>,
}

impl Again {
    /// It, once it started.
    fn computing(self) -> Option<Computing> {
        Some(Computing {
            cycle: self.runs?,
            item: Item::Layer(self.layer),
        })
    }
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
    /// The looped layer is to run once more; the executor has it computed once it can be, and is told when
    /// it is done.
    Again(Layer),
}

/// The list an entry is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum List {
    Transition,
    Plan,
}

/// One step of one entry in one cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instance {
    pub list: List,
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
    /// From this cycle on the plan is the one given last.
    Swapped(Cycle),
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
    /// The size of the place it goes to there.
    pub place: Bytes,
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
    Space { pool: PoolId, place: Bytes },
    /// Every slot of its lane is busy.
    Lane { lane: LaneId },
    /// The expert's layer runs.
    Running,
}

/// A step not done by its expiry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Expired {
    pub instance: Instance,
    pub expert: ExpertId,
    pub expiry: Event,
}

/// A step of an entry that is still to be done.
#[cfg(feature = "program")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Left {
    pub instance: Instance,
    pub expert: ExpertId,
    pub bytes: Bytes,
    pub target: Target,
    pub gate: Event,
    /// The event that waits for it.
    pub due: Event,
    /// Whether its copy is on the way.
    pub copying: bool,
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
    #[error("the transition: {0}")]
    Transition(PlanError),
    #[error("the transition or the swap before is not done yet")]
    Swapping,
    #[error("entry {0:?} of the plan does not bring its expert back to where each cycle starts")]
    Astray(Rank),
    #[error("the experts held at first do not fit pool {0:?}")]
    Overfull(PoolId),
    #[error("a layer could wait for ever for entry {0:?} of the transition")]
    HoldsUp(Rank),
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
    #[error("{0:?} runs once a cycle")]
    NotLooped(Layer),
    #[error("{0:?} runs or is to run already")]
    AgainOutOfTurn(Layer),
}

/// The rows by which devices pick.
#[derive(Clone, Debug)]
struct Rows {
    /// The rows of each pool that has some, by layer; none for other pools.
    rows: Vec<Vec<Row>>,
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
    /// Whether it has all experts that its pool holds, and no others.
    fn is_settled(self) -> bool {
        !self.wanted && self.due.is_none() && !self.updating
    }

    /// Whether it is to change before some run of its layer, and is not changing yet.
    fn pending(self) -> bool {
        !self.updating && (self.wanted || self.due.is_some())
    }

    /// Whether it has to change before the layer's `run`.
    fn wanted(self, run: Event) -> bool {
        self.wanted || self.due.is_some_and(|due| due <= run)
    }
}

impl Rows {
    /// Those for `model` on `machine`, up to date.
    fn new(machine: &Machine, model: &Model) -> Self {
        let layers = model.layers.0 as usize;
        let rows = machine.pool_ids().map(|(id, _)| {
            let rows = machine.row(id).map(|_| vec![Row::default(); layers]);
            rows.unwrap_or_default()
        });
        Self {
            rows: rows.collect(),
        }
    }

    fn of(&mut self, pool: PoolId, layer: Layer) -> Option<&mut Row> {
        self.rows[usize::from(pool.0)].get_mut(layer.0 as usize)
    }

    /// Takes in that `pool` holds an expert of `layer` that the row lacks, as the plan has it `due`.
    fn arrived(&mut self, pool: PoolId, layer: Layer, due: Event) {
        if let Some(row) = self.of(pool, layer) {
            row.due = Some(row.due.map_or(due, |other| other.min(due)));
        }
    }

    /// Takes in that an expert of `layer` left `pool` that the row has.
    fn left(&mut self, pool: PoolId, layer: Layer) {
        if let Some(row) = self.of(pool, layer) {
            row.wanted = true;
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
    layout: Layout,
    rooms: Rooms,
    /// Each lane's slots, and whether each runs a copy, of the lane or of one over its queue.
    busy: Vec<Vec<bool>>,
    /// The copies on the way to where their experts are by now, which leave.
    leaving: Vec<(Instance, ExpertId, PoolId)>,
}

impl State {
    /// Frees the place of `expert`, one that moves, in `pool`; gives whether the row there still has the
    /// expert, and whether a copy of the walk waits for such a place.
    fn leave(&mut self, pool: PoolId, expert: ExpertId) -> [bool; 2] {
        let (kind, listed) = self.layout.leave(pool, expert);
        [listed, self.rooms.leave(at(pool, kind))]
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
    /// Its expert among those that move.
    spot: Spot,
    cycle: Cycle,
    step: Step,
    /// The slot its step's copy runs in, while it runs.
    copying: Option<(LaneId, Slot)>,
    /// The pool its step brought the expert to, on the way to the step's own.
    on_the_way: Option<PoolId>,
    wait: Option<Wait>,
    /// How many cycles later than planned its steps are due, as layers went on without them.
    later: Cycles,
}

impl Cursor {
    /// When `action`, a step in `cycle`, is due.
    fn due(&self, cycle: Cycle, action: &Action) -> Event {
        Event::expiry(cycle + self.later, action.expiry)
    }
}

/// Where the entries of a list are.
#[derive(Clone, Debug)]
struct Progress {
    /// Each entry's cursor, by its rank.
    cursors: Vec<Cursor>,
    /// The ranks of each layer's experts, by layer.
    ranks: Vec<Vec<Rank>>,
    /// An event no later than any step not done expires at, as cursors only move on; none only where all are done.
    soonest: Option<Event>,
}

impl Progress {
    /// `entries` of a model of `layers` layers before their first step in `cycle`, their experts among
    /// those that move in `layout`.
    fn new(entries: &[Entry], layers: Layers, layout: &Layout, cycle: Cycle) -> Self {
        let mut ranks = vec![Vec::new(); layers.0 as usize];
        for (rank, entry) in ranked(entries) {
            ranks[entry.expert.layer.0 as usize].push(rank);
        }
        let first = Cursor {
            cycle,
            ..Cursor::default()
        };
        // Every cursor is at its first step, so either list's bound takes in every step.
        let soonest = entries
            .iter()
            .filter_map(|entry| soonest(List::Plan, entry, &first))
            .min();
        let mut progress = Self {
            cursors: vec![first; entries.len()],
            ranks,
            soonest,
        };
        progress.find(entries, layout);
        progress
    }

    /// Whether a step not done may be due by `event`.
    fn due_by(&self, event: Event) -> bool {
        self.soonest.is_some_and(|soonest| soonest <= event)
    }

    /// Finds the experts of `entries` among those that move in `layout`.
    fn find(&mut self, entries: &[Entry], layout: &Layout) {
        for (entry, cursor) in entries.iter().zip(&mut self.cursors) {
            let spot = layout.find(entry.expert);
            cursor.spot = spot.expect("an entry's expert among those that move");
        }
    }
}

/// The soonest that a step of `entry`, one of `list`, expires in its cursor's cycle, from the cursor's step on
/// where the steps are made once: no step of it that is not done expires before.
fn soonest(list: List, entry: &Entry, cursor: &Cursor) -> Option<Event> {
    let from = match list {
        List::Transition => cursor.step.0 as usize,
        List::Plan => 0,
    };
    let steps = entry.steps.get(from..).unwrap_or_default();
    let expiries = steps.iter().map(|action| cursor.due(cursor.cycle, action));
    expiries.min()
}

/// The sooner of `one` and `other`, where either may be none.
fn sooner(one: Option<Event>, other: Option<Event>) -> Option<Event> {
    one.into_iter().chain(other).min()
}

/// Whether the steps of `entry`, one of a transition, are done.
fn done(entry: &Entry, cursor: &Cursor) -> bool {
    cursor.step.0 as usize == entry.steps.len()
}

/// The steps of `entry` due by `event` that are not done.
fn undone(
    (list, rank): (List, Rank),
    entry: &Entry,
    cursor: &Cursor,
    event: Event,
) -> impl Iterator<Item = Expired> {
    let last = match list {
        List::Transition => cursor.cycle,
        List::Plan => event.cycle,
    };
    let cycles = (cursor.cycle.0..=last.0).map(Cycle);
    let steps = cycles.flat_map(move |cycle| {
        let ahead = cycle > cursor.cycle;
        let done = if ahead { 0 } else { cursor.step.0 as usize };
        let steps = (0u32..).map(Step).zip(&entry.steps).skip(done);
        steps.map(move |(step, action)| Expired {
            instance: Instance {
                list,
                rank,
                cycle,
                step,
            },
            expert: entry.expert,
            expiry: cursor.due(cycle, action),
        })
    });
    steps.filter(move |step| step.expiry <= event)
}

impl Executor {
    /// One that takes `machine` from what `held` holds by `transition` to where `plan` starts from, and
    /// runs that for `model`.
    pub fn new(
        machine: Machine,
        model: &Model,
        transition: Transition,
        plan: Plan,
        held: Holdings,
    ) -> Result<Self, ExecutorError> {
        machine.check()?;
        model.check()?;
        plan.check(&machine, model)?;
        let checked = transition.check(&plan, &machine, model);
        checked.map_err(ExecutorError::Transition)?;
        if !held.fit(&machine, model) {
            return Err(ExecutorError::Holdings);
        }
        let places = machine.pools.iter().map(|pool| pool.places());
        let counts = places.map(|places| places.iter().map(|alike| alike.count.0).collect());
        let counts: Vec<Vec<u32>> = counts.collect();
        let mut taken: Vec<Vec<u32>> = counts.iter().map(|counts| vec![0; counts.len()]).collect();
        for ((id, _), taken) in machine.pool_ids().zip(&mut taken) {
            for kind in model.every().filter_map(|expert| held.held(id, expert)) {
                if let Some(taken) = taken.get_mut(kind.index()) {
                    *taken += 1;
                }
            }
        }
        let overfull = |pool| ExecutorError::Overfull(PoolId(pool as u16));
        let rooms = Rooms::new(&counts, &taken).map_err(overfull)?;
        let slots = |lane: &crate::machine::Lane| vec![false; lane.slots.0 as usize];
        let busy = machine.lanes.iter().map(slots).collect();
        let rows = Rows::new(&machine, model);
        let by_row = machine.pool_ids().map(|(id, _)| id);
        let by_row = Pools::of(by_row.filter(|id| machine.row(*id).is_some()));
        let mut layout = Layout::new(held, by_row);
        layout.track(&transition.moves, &plan.entries);
        let first = Cycle::default();
        let once = Progress::new(&transition.moves, model.layers, &layout, first);
        let progress = Progress::new(&plan.entries, model.layers, &layout, first);
        let state = State {
            layout,
            rooms,
            busy,
            leaving: Vec::new(),
        };
        Ok(Self {
            transition: Some((transition, once)),
            progress,
            next: None,
            plan,
            machine,
            sizes: model.sizes(),
            types: model
                .layers
                .each()
                .map(|layer| model.layer_type(layer))
                .collect(),
            again: None,
            state,
            rows,
            place: Place::default(),
            seen: None,
            due: None,
            kept: false,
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
            Input::Computed(computed)
                if self.again.and_then(Again::computing) == Some(computed) =>
            {
                self.again = None;
                self.leave(out);
                self.walk(out);
            }
            Input::Computed(computed) => {
                if self.computing() != Some(computed) {
                    return Err(ExecutorError::NotComputing(computed));
                }
                self.place.computing = false;
                self.fall_due(Edge::End, out);
                // The layer's end may wait for a place that such a drop frees.
                if mem::take(&mut self.kept) {
                    self.walk(out);
                }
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
            Input::Again(layer) => {
                let looped = self.types.get(layer.0 as usize) == Some(&LayerType::Looped);
                if !looped {
                    return Err(ExecutorError::NotLooped(layer));
                }
                let runs = self.computing().map(|computing| computing.item);
                if self.again.is_some() || runs == Some(Item::Layer(layer)) {
                    return Err(ExecutorError::AgainOutOfTurn(layer));
                }
                self.again = Some(Again { layer, runs: None });
            }
        }
        self.go_on(out);
        Ok(())
    }

    /// Has `plan` take over before the next cycle, by `transition` from where the base has the experts;
    /// refused while the one before still does, and where a layer could wait for ever for the transition, which is
    /// checked where neither plan moves experts in every cycle.
    pub fn swap(
        &mut self,
        transition: Transition,
        plan: Plan,
        out: &mut Vec<Output>,
    ) -> Result<(), ExecutorError> {
        if !self.settled() {
            return Err(ExecutorError::Swapping);
        }
        let base = self.base();
        plan.check_for(&self.machine, &self.sizes)?;
        let checked = transition.check_for(&plan, &self.machine, &self.sizes);
        checked.map_err(ExecutorError::Transition)?;
        let astray = ranked(&self.plan.entries).find(|(_, entry)| !base.comes_back(entry));
        if let Some((rank, _)) = astray {
            return Err(ExecutorError::Astray(rank));
        }
        if self.plan.entries.is_empty()
            && plan.entries.is_empty()
            && let Some(rank) = self.held_up(&transition)
        {
            return Err(ExecutorError::HoldsUp(rank));
        }
        self.next = Some((transition, plan));
        self.go_on(out);
        Ok(())
    }

    /// An entry of `transition` that a layer could wait for for ever, from where the base has the experts.
    fn held_up(&self, transition: &Transition) -> Option<Rank> {
        let base = self.base();
        // The number of the first size of each pool among those of all.
        let (mut first, mut count, mut held) = (Vec::new(), Vec::new(), Vec::new());
        for (pool, its) in self.machine.pool_ids() {
            first.push(count.len());
            for (size, alike) in its.places().iter().enumerate() {
                let pool = usize::from(pool.0);
                count.push(alike.count.0);
                held.push(self.state.rooms.taken(At { pool, size }));
            }
        }
        let number = |pool: PoolId, kind: Kind| first[usize::from(pool.0)] + kind.index();
        let moments = 2 * (u64::from(self.sizes.shape().layers.0) + 3);
        let at = |cycles: Cycles, moment: Moment| {
            let item = match moment.item {
                Item::Begin => 0,
                Item::Layer(layer) => 1 + u64::from(layer.0),
                Item::Head => moments / 2 - 2,
                Item::Sampling => moments / 2 - 1,
            };
            u64::from(cycles.0) * moments + 2 * item + u64::from(moment.edge == Edge::End)
        };
        let steps = |entry: &Entry| {
            let mut lies = base.of(entry.expert);
            let mut alone = false;
            let moves = entry.steps.iter().map(|action| {
                let mut pools = self.machine.pool_ids().map(|(id, _)| id);
                alone |= !pools.any(|pool| !self.machine.is_disk(pool) && lies.has(pool));
                let pool = action.target.pool();
                let there = lies.kind(pool);
                let kind = (action.target.place_in(pool)).and_then(|place| base.kind(pool, place));
                let (takes, frees, ready) = match (action.target, there) {
                    (Target::Dropped { .. }, _) => (None, there, true),
                    (_, Some(_)) => (None, None, true),
                    (Target::Held { lane, .. }, None) => {
                        (kind, None, lies.has(self.machine.lane(lane).from))
                    }
                    // The place it passes through is not reckoned with, so it counts as never done.
                    (Target::Brought { .. }, None) => (kind, None, false),
                };
                lies.put(
                    pool,
                    if frees.is_some() {
                        None
                    } else {
                        there.or(kind)
                    },
                );
                Move {
                    takes: takes.map(|kind| number(pool, kind)),
                    frees: frees.map(|kind| number(pool, kind)),
                    ready,
                    gate: at(Cycles(0), action.gate),
                    // Layers go on without an expert that lies in memory all along.
                    due: alone.then(|| at(action.expiry.cycles, action.expiry.moment)),
                }
            });
            moves.collect()
        };
        let entries = transition.moves.iter().map(steps).collect();
        let board = Board {
            count,
            held,
            entries,
        };
        board.held_up().map(|rank| Rank(rank as u32))
    }

    /// Whether the transition is done and no plan is to take over, so that the next may be given.
    pub fn settled(&self) -> bool {
        self.transition.is_none() && self.next.is_none()
    }

    /// The run of a looped layer once more that is under way, if one is.
    pub fn again(&self) -> Option<Computing> {
        self.again.and_then(Again::computing)
    }

    /// The cycle whose token is the next to come, while it is not there.
    pub fn awaits(&self) -> Option<Cycle> {
        (!self.place.token).then_some(self.place.cycle)
    }

    /// Whether the experts of `layer` stay where they are: neither the transition nor the plan has any of
    /// them to move, and the rows have them all.
    pub fn still(&self, layer: Layer) -> bool {
        let at = layer.0 as usize;
        let moved = self.transition.as_ref().is_none_or(|(once, progress)| {
            let mut ranks = progress.ranks[at].iter().map(|rank| rank.0 as usize);
            ranks.all(|rank| done(&once.moves[rank], &progress.cursors[rank]))
        });
        let rows = self.rows.rows.iter().filter_map(|rows| rows.get(at));
        moved
            && self.progress.ranks[at].is_empty()
            && rows.copied().all(Row::is_settled)
            && !self
                .state
                .leaving
                .iter()
                .any(|(_, one, _)| one.layer == layer)
    }

    /// How many moves of the experts of `layer` the transition and the plan have, those done too.
    pub fn moves_of(&self, layer: Layer) -> usize {
        let at = layer.0 as usize;
        let leaving = self.state.leaving.iter();
        let leaving = leaving.filter(|(_, one, _)| one.layer == layer).count();
        let lists = self.lists();
        leaving
            + lists
                .map(|(.., progress)| progress.ranks[at].len())
                .sum::<usize>()
    }

    /// Has happen whatever waits for nothing more.
    fn go_on(&mut self, out: &mut Vec<Output>) {
        loop {
            self.update(out);
            self.run_again(out);
            self.settle();
            if self.next.is_some() && self.between() {
                if !self.came_back() {
                    return;
                }
                self.take_over(out);
                continue;
            }
            let ready = |event: &Event| {
                self.missing().is_none() && self.by_rows(*event) && !self.held_by_again(*event)
            };
            let Some(event) = self.due.filter(ready) else {
                return;
            };
            self.due = None;
            self.happen(event, out);
        }
    }

    /// Whether no event of the cycle happened yet.
    fn between(&self) -> bool {
        self.seen.is_none_or(|seen| seen.cycle < self.place.cycle)
    }

    /// Whether every step of the cycles before is done, so that the experts lie where the base has them.
    fn came_back(&self) -> bool {
        let fresh = |cursor: &Cursor| {
            let Cursor { cycle, step, .. } = *cursor;
            (cycle, step) == (self.place.cycle, Step(0)) && cursor.copying.is_none()
        };
        self.state.leaving.is_empty() && self.progress.cursors.iter().all(fresh)
    }

    /// Goes over to the next plan.
    fn take_over(&mut self, out: &mut Vec<Output>) {
        let Some((transition, plan)) = self.next.take() else {
            return;
        };
        let cycle = self.place.cycle;
        for ((rank, entry), cursor) in ranked(&self.plan.entries).zip(&mut self.progress.cursors) {
            let instance = Instance {
                list: List::Plan,
                rank,
                cycle,
                step: cursor.step,
            };
            wait(instance, entry.expert, cursor, None, out);
        }
        let layers = self.sizes.shape().layers;
        let layout = &mut self.state.layout;
        layout.track(&transition.moves, &plan.entries);
        let once = Progress::new(&transition.moves, layers, layout, cycle);
        self.progress = Progress::new(&plan.entries, layers, layout, cycle);
        self.transition = Some((transition, once));
        self.plan = plan;
        out.push(Output::Swapped(cycle));
    }

    /// Lets go of the transition, and of the experts that it alone moved, once all of its moves are done
    /// and the rows have them.
    fn settle(&mut self) {
        let layout = &self.state.layout;
        let settled = self.transition.take_if(|(once, progress)| {
            let mut moves = once.moves.iter().zip(&progress.cursors);
            moves.all(|(entry, cursor)| done(entry, cursor)) && layout.settled()
        });
        if settled.is_some() {
            self.state.layout.forget();
            let layout = &self.state.layout;
            self.progress.find(&self.plan.entries, layout);
        }
    }

    /// Whether the rows are ready for `event`.
    fn by_rows(&self, event: Event) -> bool {
        match event.moment {
            Moment {
                item: Item::Layer(layer),
                edge: Edge::Start,
            } => self.rows.ready(self.sizes.owner(layer), event),
            _ => true,
        }
    }

    /// Whether `event` is the start of a layer that is to run once more first, or does.
    fn held_by_again(&self, event: Event) -> bool {
        (self.again).is_some_and(|again| event.moment == Moment::start(again.layer))
    }

    /// The layer whose experts run from `moment` on, where a layer starts then.
    fn owner_at(&self, moment: Moment) -> Option<Layer> {
        match moment {
            Moment {
                item: Item::Layer(layer),
                edge: Edge::Start,
            } => Some(self.sizes.owner(layer)),
            _ => None,
        }
    }

    /// The layer whose experts are computed and the looped one that runs once more, if they do.
    fn runs_now(&self) -> [Option<Layer>; 2] {
        let computed = self.computing().and_then(|computing| match computing.item {
            Item::Layer(layer) => Some(self.sizes.owner(layer)),
            _ => None,
        });
        [computed, self.runs_again()]
    }

    /// Whether the experts of `layer` run now, so that they stay where they are.
    pub fn runs(&self, layer: Layer) -> bool {
        self.runs_now().contains(&Some(layer))
    }

    /// The looped layer that runs once more, if one does.
    fn runs_again(&self) -> Option<Layer> {
        let again = self.again.filter(|again| again.runs.is_some());
        again.map(|again| again.layer)
    }

    /// Has the looped layer that was asked for run once more, once its rows name no expert that left.
    fn run_again(&mut self, out: &mut Vec<Output>) {
        let Some(Again { layer, runs: None }) = self.again else {
            return;
        };
        let rows = self
            .rows
            .rows
            .iter()
            .filter_map(|rows| rows.get(layer.0 as usize));
        if !rows.copied().all(|row| !row.updating && !row.wanted) {
            return;
        }
        let cycle = self.seen.map_or(self.place.cycle, |seen| seen.cycle);
        let again = Again {
            layer,
            runs: Some(cycle),
        };
        self.again = Some(again);
        out.extend(again.computing().map(Output::Compute));
    }

    /// The start of the next run of the experts of `owner`, of the one under way until it ends.
    fn next_run(&self, owner: Layer) -> Event {
        let runs = self.sizes.runs(owner);
        let seen = self.seen.filter(|seen| seen.cycle == self.place.cycle);
        let left = |run: &&Layer| seen.is_none_or(|seen| seen.moment < Moment::end(**run));
        let next = runs.iter().find(left);
        Event {
            cycle: self.place.cycle + Cycles(u32::from(next.is_none())),
            moment: Moment::start(*next.unwrap_or(&runs[0])),
        }
    }

    /// Has each row brought up to date that has to change before its layer runs, once no move of the
    /// layer's experts is due before that any more.
    fn update(&mut self, out: &mut Vec<Output>) {
        for (pool, _) in self.machine.pool_ids() {
            let layers = self.rows.rows[usize::from(pool.0)].len() as u32;
            for layer in Layers(layers).each() {
                if !self.rows.of(pool, layer).is_some_and(|row| row.pending()) {
                    continue;
                }
                let run = self.next_run(layer);
                let running = self.seen == Some(run) || self.runs_again() == Some(layer);
                let row = self.rows.of(pool, layer).copied();
                let wanted = row.is_some_and(|row| !row.updating && row.wanted(run));
                // A run once more cannot wait for moves due by the next run.
                let asked = self.again == Some(Again { layer, runs: None });
                let left = row.is_some_and(|row| !row.updating && row.wanted);
                let due = wanted && !running && self.moved(layer, run);
                if !(due || asked && left) {
                    continue;
                }
                if let Some(row) = self.rows.of(pool, layer) {
                    *row = Row {
                        updating: true,
                        ..Row::default()
                    };
                }
                self.state.layout.list(pool, layer);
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
        self.put_off(event);
        self.due = Some(event);
        let before = out.len();
        out.extend(self.undone(event).map(Output::WouldExpire));
        self.counts.would_expire += (out.len() - before) as u64;
    }

    /// Has the transition's moves that `event` would wait for fall due a cycle later, where a device can run
    /// their experts from where they lie.
    fn put_off(&mut self, event: Event) {
        let Some((once, progress)) = &mut self.transition else {
            return;
        };
        if !progress.due_by(event) {
            return;
        }
        let entries = ranked(&once.moves).zip(&mut progress.cursors);
        for ((rank, entry), cursor) in entries {
            let late = undone((List::Transition, rank), entry, cursor, event).next();
            if late.is_none() {
                continue;
            }
            let expert = entry.expert;
            let layout = &self.state.layout;
            let mut pools = self.machine.pool_ids().map(|(id, _)| id);
            let runs = pools.any(|pool| !self.machine.is_disk(pool) && layout.holds(pool, expert));
            // The plan moves its experts from where the transition took them.
            let planned = self.plan.entries.iter().any(|other| other.expert == expert);
            let left = entry.steps[cursor.step.0 as usize..].iter().map(|action| {
                let due = Event::expiry(cursor.cycle, action.expiry);
                Due {
                    cycle: due.cycle.0,
                    by: due.moment <= event.moment,
                }
            });
            let left: Vec<Due> = left.collect();
            if let Some(later) = step::put_off(&left, cursor.later.0, event.cycle.0, runs, planned)
            {
                cursor.later = Cycles(later);
            }
        }
        let entries = once.moves.iter().zip(&progress.cursors);
        let bounds = entries.filter_map(|(entry, cursor)| soonest(List::Transition, entry, cursor));
        progress.soonest = bounds.min();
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
            self.rows.ran(self.sizes.owner(layer));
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

    /// The transition's entries while there is one, and then the plan's, each with where they are.
    fn lists(&self) -> impl Iterator<Item = (List, &[Entry], &Progress)> {
        let once = self.transition.iter();
        let once = once.map(|(once, progress)| (List::Transition, &once.moves[..], progress));
        once.chain([(List::Plan, &self.plan.entries[..], &self.progress)])
    }

    /// The first step in the planner's order that the event now due still waits for.
    pub fn missing(&self) -> Option<Expired> {
        self.undone(self.due?).next()
    }

    /// The steps still to be done, of a plan's entry those of the cycle it is in, in the planner's order.
    #[cfg(feature = "program")]
    pub fn left(&self) -> impl Iterator<Item = Left> {
        self.lists().flat_map(move |(list, entries, progress)| {
            let entries = ranked(entries).zip(&progress.cursors);
            entries.flat_map(move |((rank, entry), cursor)| {
                let steps = (0u32..).map(Step).zip(&entry.steps);
                let steps = steps.skip(cursor.step.0 as usize);
                steps.map(move |(step, action)| Left {
                    instance: Instance {
                        list,
                        rank,
                        cycle: cursor.cycle,
                        step,
                    },
                    expert: entry.expert,
                    bytes: self.sizes.of(entry.expert),
                    target: action.target,
                    gate: Event {
                        cycle: cursor.cycle,
                        moment: action.gate,
                    },
                    due: Event::expiry(cursor.cycle, action.expiry),
                    copying: step == cursor.step && cursor.copying.is_some(),
                })
            })
        })
    }

    /// Whether no move of the experts of `layer` is due by `run` any more.
    fn moved(&self, layer: Layer, run: Event) -> bool {
        self.lists().all(|(list, entries, progress)| {
            if !progress.due_by(run) {
                return true;
            }
            let mut ranks = progress.ranks[layer.0 as usize].iter();
            ranks.all(|&rank| {
                let at = rank.0 as usize;
                let mut due = undone((list, rank), &entries[at], &progress.cursors[at], run);
                due.next().is_none()
            })
        })
    }

    /// The steps due by `event` that are not done, in the planner's order.
    fn undone(&self, event: Event) -> impl Iterator<Item = Expired> {
        self.lists()
            .filter(move |(.., progress)| progress.due_by(event))
            .flat_map(move |(list, entries, progress)| {
                let entries = ranked(entries).zip(&progress.cursors);
                entries.flat_map(move |((rank, entry), cursor)| {
                    undone((list, rank), entry, cursor, event)
                })
            })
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
        let holds = |pool| self.state.layout.found(pool, expert);
        let run = self.machine.fastest(self.sizes.of(expert), holds);
        let run = run.ok_or(ExecutorError::NowhereToRun(expert))?;
        Ok((run, places))
    }

    /// Whether `pool` holds `expert`, copied in full.
    pub fn holds(&self, pool: PoolId, expert: ExpertId) -> bool {
        self.state.layout.holds(pool, expert)
    }

    /// Where each expert lies before the first layer of every cycle, once the transition is done: what
    /// the next plan starts from.
    pub fn base(&self) -> &Holdings {
        &self.state.layout.base
    }

    /// Where each expert lies before the first layer of every cycle once the transition that runs, or the one
    /// that takes over next, is done: what the plan after that starts from.
    pub fn ahead(&self) -> Holdings {
        let base = self.base();
        let coming = self.coming();
        coming.map_or_else(|| base.clone(), |transition| base.after(&transition.moves))
    }

    /// The experts that the transition that runs, or the one that takes over next, copies into `pool`.
    pub fn copies_to(&self, pool: PoolId) -> impl Iterator<Item = ExpertId> + '_ {
        let moves = self
            .coming()
            .into_iter()
            .flat_map(|transition| &transition.moves);
        let into = move |entry: &&Entry| {
            let into = |step: &Action| match step.target {
                Target::Held { pool: to, .. } | Target::Brought { pool: to, .. } => to == pool,
                Target::Dropped { .. } => false,
            };
            entry.steps.iter().any(into)
        };
        moves.filter(into).map(|entry| entry.expert)
    }

    /// The transition that runs, or the one that takes over next.
    fn coming(&self) -> Option<&Transition> {
        let next = self.next.as_ref().map(|(transition, _)| transition);
        next.or(self.transition())
    }

    /// The bytes of the places in `pool` that hold an expert or have one copied into them.
    pub fn used(&self, pool: PoolId) -> Bytes {
        let bytes = |(places, taken): (Alike, PlaceCount)| places.bytes.0 * u64::from(taken.0);
        Bytes(self.taken(pool).map(bytes).sum())
    }

    /// How many of the places in `pool` hold an expert or have one copied into them, by their size.
    pub fn taken(&self, pool: PoolId) -> impl Iterator<Item = (Alike, PlaceCount)> {
        let places = self.machine.pool(pool).places().iter().enumerate();
        places.map(move |(size, places)| {
            let pool = usize::from(pool.0);
            let taken = self.state.rooms.taken(At { pool, size });
            (*places, PlaceCount(taken))
        })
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

    /// What the step of `instance` makes true, while its list is there.
    pub fn action(&self, instance: Instance) -> Option<&Action> {
        let Instance { rank, step, .. } = instance;
        let entries = match instance.list {
            List::Transition => &self.transition()?.moves,
            List::Plan => &self.plan.entries,
        };
        entries.get(rank.0 as usize)?.steps.get(step.0 as usize)
    }

    /// The moves made once, while any of them is still to be done.
    pub fn transition(&self) -> Option<&Transition> {
        self.transition.as_ref().map(|(transition, _)| transition)
    }

    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    /// Takes in that the copy of `instance` is done.
    fn copied(&mut self, instance: Instance, out: &mut Vec<Output>) -> Result<(), ExecutorError> {
        let list = match instance.list {
            List::Transition => {
                let once = self.transition.as_mut();
                once.map(|(once, progress)| (&once.moves, progress))
            }
            List::Plan => Some((&self.plan.entries, &mut self.progress)),
        };
        let at = instance.rank.0 as usize;
        let found = list.and_then(|(entries, progress)| {
            Some((entries.get(at)?, progress.cursors.get_mut(at)?))
        });
        let running = found
            .filter(|(_, cursor)| (cursor.cycle, cursor.step) == (instance.cycle, instance.step))
            .and_then(|(entry, cursor)| Some((cursor.copying?, entry, cursor)));
        let ((lane, slot), entry, cursor) = running.ok_or(ExecutorError::UnknownCopy(instance))?;
        let pool = self.machine.lane(lane).to;
        let target = entry.steps[instance.step.0 as usize].target;
        let place = target.place_in(pool);
        let kind = place.and_then(|place| self.state.layout.base.kind(pool, place));
        let moving = &mut self.state.layout[cursor.spot];
        moving.held.put(pool, kind);
        let listed = moving.listed.has(pool);
        let queue = self.machine.queue(lane);
        self.state.busy[usize::from(queue.0)][slot.0 as usize] = false;
        if pool != target.pool() {
            (cursor.copying, cursor.on_the_way) = (None, Some(pool));
            return Ok(());
        }
        if let Some(way) = cursor.on_the_way.take() {
            self.state.leaving.push((instance, entry.expert, way));
        }
        let due = cursor.due(instance.cycle, &entry.steps[instance.step.0 as usize]);
        if !listed {
            self.rows.arrived(pool, entry.expert.layer, due);
        }
        next(instance, entry, cursor, &mut self.state.layout, out);
        Ok(())
    }

    /// Drops the copies that were only on the way, but for those of the layer that runs.
    fn leave(&mut self, out: &mut Vec<Output>) {
        let Some(Event { moment, .. }) = self.seen else {
            return;
        };
        let running = [self.owner_at(moment), self.runs_again()];
        let runs = |expert: ExpertId| running.contains(&Some(expert.layer));
        let leaving = mem::take(&mut self.state.leaving);
        for (instance, expert, pool) in leaving {
            if runs(expert) {
                self.state.leaving.push((instance, expert, pool));
                continue;
            }
            let bytes = self.sizes.of(expert);
            let [listed, _] = self.state.leave(pool, expert);
            if listed {
                self.rows.left(pool, expert.layer);
            }
            self.counts.drops += 1;
            out.push(Output::Drop(Dropping {
                instance,
                expert,
                pool,
                bytes,
            }));
        }
    }

    /// Moves every entry on as far as it goes, in the planner's order.
    fn walk(&mut self, out: &mut Vec<Output>) {
        let Some(seen) = self.seen else {
            return;
        };
        let runs = self.runs_now();
        loop {
            self.state.rooms.begin();
            let mut walk = Walk {
                machine: &self.machine,
                sizes: &self.sizes,
                seen,
                runs,
                kept: &mut self.kept,
                state: &mut self.state,
                rows: &mut self.rows,
                counts: &mut self.counts,
                out,
            };
            let mut again = false;
            let once = self.transition.iter_mut().flat_map(|(once, progress)| {
                let moves = ranked(&once.moves).zip(&mut progress.cursors);
                moves.map(|entry| (List::Transition, entry))
            });
            let plan = ranked(&self.plan.entries).zip(&mut self.progress.cursors);
            let plan = plan.map(|entry| (List::Plan, entry));
            let (mut once_soonest, mut plan_soonest) = (None, None);
            for (list, ((rank, entry), cursor)) in once.chain(plan) {
                again |= walk.advance((list, rank), entry, cursor);
                let bound = soonest(list, entry, cursor);
                match list {
                    List::Transition => once_soonest = sooner(once_soonest, bound),
                    List::Plan => plan_soonest = sooner(plan_soonest, bound),
                }
            }
            if let Some((_, progress)) = &mut self.transition {
                progress.soonest = once_soonest;
            }
            self.progress.soonest = plan_soonest;
            if !again {
                return;
            }
        }
    }
}

/// One walk over the entries.
struct Walk<'a> {
    machine: &'a Machine,
    /// The bytes of each expert.
    sizes: &'a Sizes,
    seen: Event,
    /// The layer whose experts are computed and the looped one that runs once more, if they do.
    runs: [Option<Layer>; 2],
    kept: &'a mut bool,
    state: &'a mut State,
    rows: &'a mut Rows,
    counts: &'a mut Counts,
    out: &'a mut Vec<Output>,
}

impl Walk<'_> {
    /// Moves `entry` on as far as it goes. True where it freed a place such as an earlier copy of this
    /// walk waits for.
    fn advance(&mut self, (list, rank): (List, Rank), entry: &Entry, cursor: &mut Cursor) -> bool {
        let mut again = false;
        let expert = entry.expert;
        loop {
            if cursor.copying.is_some() || done(entry, cursor) {
                return again;
            }
            let instance = Instance {
                list,
                rank,
                cycle: cursor.cycle,
                step: cursor.step,
            };
            let action = &entry.steps[cursor.step.0 as usize];
            let gate = Event {
                cycle: cursor.cycle,
                moment: action.gate,
            };
            let open = gate <= self.seen;
            let moving = self.state.layout[cursor.spot];
            let (asks, lane) = match action.target {
                Target::Held { pool, lane, .. } | Target::Brought { pool, lane, .. } => {
                    let by = match action.target {
                        Target::Brought { by, .. } => Some(by),
                        _ => None,
                    };
                    let by = by.filter(|_| !moving.held.has(self.machine.lane(lane).from));
                    let lane = by.unwrap_or(lane);
                    let asks = Asks::Copy {
                        there: moving.held.has(pool),
                        source: moving.held.has(self.machine.lane(lane).from),
                    };
                    (asks, Some(lane))
                }
                Target::Dropped { pool } => {
                    let asks = Asks::Drop {
                        there: moving.held.has(pool),
                        runs: self.runs.contains(&Some(expert.layer)),
                    };
                    (asks, None)
                }
            };
            let pool = action.target.pool();
            match step::next(open, asks) {
                Next::Gate => {
                    wait(instance, expert, cursor, Some(Wait::Gate), self.out);
                    return again;
                }
                Next::Done => {
                    if lane.is_some() {
                        // A copy that a plan asks for stays, though it was only on the way before.
                        let stays = |&(_, other, at): &(_, _, _)| (other, at) != (expert, pool);
                        self.state.leaving.retain(stays);
                        let due = cursor.due(cursor.cycle, action);
                        if !moving.listed.has(pool) {
                            self.rows.arrived(pool, expert.layer, due);
                        }
                    }
                    self.counts.done_at_once += 1;
                }
                Next::Source => {
                    let from = lane.map(|lane| self.machine.lane(lane).from);
                    let source = from.map(|pool| Wait::Source { pool });
                    wait(instance, expert, cursor, source, self.out);
                    return again;
                }
                Next::Copy => {
                    if let Some(lane) = lane {
                        self.copy(instance, expert, lane, action.target, cursor);
                    }
                    return again;
                }
                Next::Running => {
                    *self.kept = true;
                    wait(instance, expert, cursor, Some(Wait::Running), self.out);
                    return again;
                }
                Next::Drop => {
                    let [listed, awaited] = self.state.leave(pool, expert);
                    if listed {
                        self.rows.left(pool, expert.layer);
                    }
                    again |= awaited;
                    self.counts.drops += 1;
                    self.out.push(Output::Drop(Dropping {
                        instance,
                        expert,
                        pool,
                        bytes: self.sizes.of(expert),
                    }));
                }
            }
            next(instance, entry, cursor, &mut self.state.layout, self.out);
        }
    }

    /// Has `lane` copy `expert` for the step of `instance`, whose `target` that makes true or helps to, once the
    /// places for it and a slot of the lane are free.
    fn copy(
        &mut self,
        instance: Instance,
        expert: ExpertId,
        lane: LaneId,
        target: Target,
        cursor: &mut Cursor,
    ) {
        let pool = target.pool();
        let Lane { from, to, .. } = *self.machine.lane(lane);
        let base = &self.state.layout.base;
        let sized = |pool| Some(at(pool, base.kind(pool, target.place_in(pool)?)?));
        let needs = match cursor.on_the_way {
            _ if to != pool => [sized(pool), sized(to)],
            // The first copy took the place for the second.
            Some(_) => [None, None],
            None => [sized(pool), None],
        };
        let queue = self.machine.queue(lane);
        let slot = self.state.free_slot(queue);
        let waits = match (self.state.rooms.take(needs, slot.is_some()), slot) {
            (Took::Places, Some(slot)) => {
                self.state.busy[usize::from(queue.0)][slot.0 as usize] = true;
                cursor.copying = Some((lane, slot));
                let bytes = self.sizes.of(expert);
                wait(instance, expert, cursor, None, self.out);
                self.counts.copies += 1;
                self.out.push(Output::Copy(Copying {
                    instance,
                    expert,
                    lane,
                    slot,
                    from,
                    to,
                    place: target.place_in(to).unwrap_or(bytes),
                    bytes,
                }));
                return;
            }
            (Took::Space(At { pool, size }), _) => {
                let pool = PoolId(pool as u16);
                let place = self.machine.pool(pool).places()[size].bytes;
                Wait::Space { pool, place }
            }
            (Took::Places | Took::Lane, _) => Wait::Lane { lane },
        };
        wait(instance, expert, cursor, Some(waits), self.out);
    }
}

/// The places of `kind` in `pool`, by their numbers.
fn at(pool: PoolId, kind: Kind) -> At {
    At {
        pool: usize::from(pool.0),
        size: kind.index(),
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

/// Moves the cursor past the step of `instance`, which is done; past the last of a plan's entry, onto
/// the next cycle. What a transition's step does stays, so the base has it from then on.
fn next(
    instance: Instance,
    entry: &Entry,
    cursor: &mut Cursor,
    layout: &mut Layout,
    out: &mut Vec<Output>,
) {
    wait(instance, entry.expert, cursor, None, out);
    if instance.list == List::Transition {
        let target = entry.steps[instance.step.0 as usize].target;
        layout.keep(cursor.spot, target.pool());
    }
    cursor.copying = None;
    cursor.step.0 += 1;
    if instance.list == List::Plan && done(entry, cursor) {
        cursor.step = Step(0);
        cursor.cycle.0 += 1;
    }
}
