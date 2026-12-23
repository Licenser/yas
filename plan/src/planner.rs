//! The planner: it keeps the hottest experts on the cards, the next ones in host memory and the rest on the
//! disk, by moves made once.
//!
//! It goes by the rule of yas's own places. An expert hotter than the coldest on a card takes its place,
//! as far as memory holds that one too, since nothing has to be copied back then; what leaves a card goes
//! on to the next. So that the next hot ones find such a place, the coldest on each card are brought back
//! to memory, for the places of experts that the cards hold too and that are hotter. Where there are
//! none, the coldest that only memory holds makes way, if reading it again costs less than the hotter
//! expert saves on the card. What only the disk holds takes the place in memory of something colder.
//! Beside steps, an expert moves to a card only where it saves them more than its copies add, until its heat halved.
//! A place in memory changes hands only where a prompt's read still finds each layer places for its experts
//! that only the disk holds: free ones, or those of experts of layers that are not near it.
//!
//! A transition has no more copies than each lane does while a cycle runs its layers, going by the rates
//! measured, and each is due by the first run of its layer at which it can be done. An expert leaves a pool
//! at once, or after the copy that reads it from there, and whatever gets its place waits for that.

mod fill;
#[cfg(test)]
mod tests;

use crate::executor::Holdings;
use crate::heat::{Heat, Heats};
use crate::machine::{Adds, Alike, Lane, Machine, MachineError};
use crate::model::{Model, ModelError};
use crate::plan::{Action, Entry, Expiry, Item, Moment, Plan, Target, Transition};
use crate::roles::{Free, Roles};
use crate::units::{
    Bytes, Cycles, DeviceId, ExpertId, ExpertSet, LaneId, Layer, PoolId, Seconds, StepTokens,
    Tokens,
};
use fill::{Held, Move, Place, Places, Waiting};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use thiserror::Error;

/// Why a machine cannot be planned for.
#[derive(Debug, Error, PartialEq)]
pub enum PlannerError {
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// A card: its pool, the device that runs from it and the lanes between it and the host.
#[derive(Clone, Copy, Debug)]
struct Card {
    pool: PoolId,
    device: DeviceId,
    up: LaneId,
    down: Option<LaneId>,
}

/// Plans for a model on a machine that keep the hottest experts where they run the fastest.
#[derive(Clone, Debug)]
pub struct Hottest<'a> {
    machine: &'a Machine,
    model: &'a Model,
    host: PoolId,
    cpu: DeviceId,
    read: LaneId,
    /// The cards, the one for the hottest experts first.
    cards: Vec<Card>,
    /// What a cycle takes besides its experts, and when in it each layer starts.
    cycle: Seconds,
    starts: Vec<Seconds>,
    /// The tokens of the steps it plans for, where not those that the machine's own times are of.
    tokens: Option<StepTokens>,
    /// The most bytes of memory for experts that a card holds too, as far as others would leave for them.
    twice: Option<Bytes>,
    /// The experts that cards run from memory lent to them beside their places, which memory keeps.
    lent: ExpertSet,
    /// The largest experts that may lie on the disk alone, where not all may.
    reads: Option<Bytes>,
    /// The layers whose experts stay in memory while a prompt's read brings those of each layer.
    near: Near,
    /// What copies add to the steps beside them, where experts move to cards only as that pays.
    adds: Option<Adds>,
}

/// For each layer, those whose experts stay in memory while a prompt's read brings its own: the layers whose
/// rows lie within a reach of its row, itself among them.
#[derive(Clone, Debug)]
pub struct Near(Vec<Vec<Layer>>);

impl Near {
    /// That of the layers at `rows`, one each in the model's order, near where they lie within `reach` rows.
    pub fn new(rows: impl IntoIterator<Item = usize>, reach: usize) -> Self {
        let rows: Vec<usize> = rows.into_iter().collect();
        let near = |&row: &usize| {
            let layers = (0..)
                .zip(&rows)
                .filter(|(_, other)| row.abs_diff(**other) <= reach);
            layers.map(|(layer, _)| Layer(layer)).collect()
        };
        Self(rows.iter().map(near).collect())
    }

    /// The layers near `layer`.
    fn of(&self, layer: Layer) -> &[Layer] {
        &self.0[layer.0 as usize]
    }
}

impl<'a> Hottest<'a> {
    /// One for `model` on `machine`.
    pub fn new(machine: &'a Machine, model: &'a Model) -> Result<Self, PlannerError> {
        machine.check()?;
        model.check()?;
        let roles = Roles::find(machine).expect("a disk read into a pool that a device runs from");
        let Roles { host, read, cards } = roles;
        let runs = |pool: PoolId| {
            let mut devices = machine.device_ids();
            let found = devices.find(|(_, device)| device.pool == pool);
            found.expect("a device that runs from the pool").0
        };
        let down = |pool: PoolId| {
            let mut lanes = machine.lane_ids();
            let found = lanes.find(|(_, lane)| (lane.from, lane.to) == (pool, host));
            found.map(|(id, _)| id)
        };
        let card = |(pool, up)| Card {
            pool,
            device: runs(pool),
            up,
            down: down(pool),
        };
        let (cycle, starts) = clock(model, |item| machine.fixed(item));
        Ok(Self {
            machine,
            model,
            host,
            cpu: runs(host),
            read,
            cards: cards.into_iter().map(card).collect(),
            cycle,
            starts,
            tokens: None,
            twice: None,
            lent: ExpertSet::none(model.experts),
            reads: None,
            near: Near::new(0..model.layers.0 as usize, 0),
            adds: None,
        })
    }

    /// The same for steps of `tokens`, which leave the copies another time.
    pub fn for_steps_of(self, tokens: StepTokens) -> Self {
        let (cycle, starts) = clock(self.model, |item| self.machine.fixed_in(item, tokens));
        Self {
            cycle,
            starts,
            tokens: Some(tokens),
            ..self
        }
    }

    /// The same, but that no expert leaves memory for one that a card holds too while those take `twice`
    /// bytes there.
    pub fn within(self, twice: Option<Bytes>) -> Self {
        Self { twice, ..self }
    }

    /// The same, but that cards run the experts `lent` from memory lent to them, which memory keeps, as the
    /// loan may end.
    pub fn lent(self, lent: ExpertSet) -> Self {
        Self { lent, ..self }
    }

    /// The same, but that no expert larger than `most` leaves memory for the disk, as steps cannot read it from
    /// there.
    pub fn reading(self, most: Bytes) -> Self {
        let reads = Some(most);
        Self { reads, ..self }
    }

    /// The same, but that the experts of the layers `near` a layer stay in memory while a prompt's read brings
    /// its own; each layer is near itself alone otherwise.
    pub fn near(self, near: Near) -> Self {
        Self { near, ..self }
    }

    /// The same, but that an expert moves to a card only where that pays, for moves made beside steps; any hotter one
    /// does until the machine tells what copies add to steps.
    pub fn beside_steps(self) -> Self {
        let adds = self.machine.adds;
        Self { adds, ..self }
    }

    /// The layout to begin with and the transition to it from a cold start: the hottest experts on the
    /// cards, the first card first, as far as all that find no place there find one in memory; and beside
    /// those in memory the coldest of each card.
    pub fn first(&self, heats: &Heats) -> (Transition, Plan) {
        let mut rest: Vec<ExpertId> = self.model.every().collect();
        rest.sort_unstable_by_key(|&expert| Reverse((heats.of(expert), expert)));
        let mut later: Vec<Alike> = Vec::new();
        let pools = self.cards.iter().map(|card| card.pool).chain([self.host]);
        for pool in pools.skip(1) {
            later.extend(self.machine.pool(pool).places());
        }
        let mut on_cards = Vec::new();
        for (n, card) in self.cards.iter().enumerate() {
            let here = self.machine.pool(card.pool).places();
            let via = |expert: ExpertId| self.passes(self.model.bytes(expert)).is_some();
            let chosen = self.choose(rest.iter().copied().filter(|&one| via(one)), here, &later);
            let next = self.cards.get(n + 1).map_or(self.host, |card| card.pool);
            later.drain(..self.machine.pool(next).places().len());
            // The largest first, so that whatever place one takes, the next ones fit the others.
            let mut largest: Vec<ExpertId> = chosen.iter().copied().collect();
            largest.sort_unstable_by_key(|&one| (Reverse(self.model.bytes(one)), one));
            let mut free = Free::of(self.machine, card.pool);
            let place = |one: ExpertId| Some((one, free.take(self.model.bytes(one), 1)?));
            let places: HashMap<_, _> = largest.into_iter().filter_map(place).collect();
            let its = rest
                .iter()
                .filter_map(|one| Some((*one, *places.get(one)?)));
            on_cards.push(its.collect::<Vec<_>>());
            rest.retain(|one| !places.contains_key(one));
        }
        let mut free = Free::of(self.machine, self.host);
        let mut room = |one: ExpertId| free.take(self.model.bytes(one), 1);
        let in_memory: Vec<_> = (rest.into_iter())
            .filter_map(|one| Some((one, room(one)?)))
            .collect();
        // Each card's coldest in turn, until no place is left for any.
        let mut coldest: Vec<_> = on_cards.iter().map(|card| card.iter().rev()).collect();
        let mut twice = HashMap::new();
        while !coldest.is_empty() {
            coldest.retain_mut(|card| {
                let next = card.next();
                let found = next.and_then(|&(one, _)| Some((one, room(one)?)));
                twice.extend(found);
                next.is_some()
            });
        }
        let start = |target: Target, expert: ExpertId| Action {
            target,
            gate: Moment::FIRST,
            expiry: Expiry::next(Moment::start(expert.layer)),
        };
        let read = |expert: ExpertId, place: Bytes| {
            let (pool, lane) = (self.host, self.read);
            start(Target::Held { pool, lane, place }, expert)
        };
        let (mut passing, mut staying) = (Vec::new(), Vec::new());
        for (card, experts) in self.cards.iter().zip(&on_cards) {
            let (pool, lane) = (card.pool, card.up);
            for &(expert, place) in experts {
                if let Some(&kept) = twice.get(&expert) {
                    let up = start(Target::Held { pool, lane, place }, expert);
                    let steps = vec![read(expert, kept), up];
                    staying.push(Entry { expert, steps });
                } else if let Some(via) = self.passes(self.model.bytes(expert)) {
                    let by = self.read;
                    let brought = Target::Brought {
                        pool,
                        by,
                        via,
                        lane,
                        place,
                    };
                    let steps = vec![start(brought, expert)];
                    passing.push(Entry { expert, steps });
                }
            }
        }
        // Those that only pass through memory go before any that stay there.
        let kept = in_memory.into_iter().map(|(expert, place)| Entry {
            expert,
            steps: vec![read(expert, place)],
        });
        let moves = passing.into_iter().chain(staying).chain(kept).collect();
        (Transition { moves }, self.plan())
    }

    /// The next transition from where `base` has the experts, towards where they are to lie by how hot
    /// they are by now; none where nothing is to move.
    pub fn next(&self, base: &Holdings, heats: &Heats) -> Option<(Transition, Plan)> {
        let mut draft = Draft::new(self, base, heats);
        let mut blocked = Vec::new();
        for card in 0..self.cards.len() {
            draft.fill(card, &mut blocked);
        }
        draft.bring_back(&blocked);
        let moves = draft.moves();
        (!moves.is_empty()).then(|| (Transition { moves }, self.plan()))
    }

    /// The plan that moves nothing.
    fn plan(&self) -> Plan {
        Plan::new(self.model.layers, Vec::new())
    }

    /// The smallest of memory's places that an expert of `bytes` can pass through.
    fn passes(&self, bytes: Bytes) -> Option<Bytes> {
        let mut places = self.machine.pool(self.host).places().iter();
        let holds = places.find(|alike| alike.bytes >= bytes && alike.count.0 > 0);
        holds.map(|alike| alike.bytes)
    }

    /// The hottest experts of `order`, the hottest first, that the places `here` hold together while those
    /// `later` hold all others, as far as they can.
    fn choose(
        &self,
        order: impl Iterator<Item = ExpertId> + Clone,
        here: &[Alike],
        later: &[Alike],
    ) -> HashSet<ExpertId> {
        let mut sizes: Vec<Bytes> = self.model.expert_bytes.clone();
        sizes.sort_unstable_by_key(|&bytes| Reverse(bytes));
        sizes.dedup();
        let room = |places: &[Alike], bytes: Bytes| -> u32 {
            let hold = places.iter().filter(|alike| alike.bytes >= bytes);
            hold.map(|alike| alike.count.0).sum()
        };
        let mut wanted = vec![0; sizes.len()];
        for expert in order.clone() {
            let own = self.model.bytes(expert);
            let such = sizes.iter().zip(&mut wanted);
            let such = such.filter(|(bytes, _)| **bytes <= own);
            such.for_each(|(_, count)| *count += 1);
        }
        // Of experts of each size or larger: how many may be here, how many have to and how many are.
        let mut tally: Vec<(Bytes, u32, u32, u32)> = (sizes.into_iter().zip(wanted))
            .map(|(bytes, wanted)| {
                let most = room(here, bytes);
                let least = u32::saturating_sub(wanted, room(later, bytes)).min(most);
                (bytes, most, least, 0)
            })
            .collect();
        let mut fits = |expert: &ExpertId| {
            let own = self.model.bytes(*expert);
            let mut still = 0;
            let fits = tally.iter().all(|&(bytes, most, least, count)| {
                let count = count + u32::from(bytes <= own);
                still = least.saturating_sub(count).max(still);
                count + still <= most
            });
            if fits {
                let such = tally.iter_mut().filter(|(bytes, ..)| *bytes <= own);
                such.for_each(|(.., count)| *count += 1);
            }
            fits
        };
        order.filter(|expert| fits(expert)).collect()
    }

    /// How long a copy of `bytes` keeps `lane`, where that has copies in all its slots.
    fn takes(&self, lane: LaneId, bytes: Bytes) -> Seconds {
        let lane = self.machine.lane(lane);
        bytes.at(lane.rates.at(u64::from(lane.slots.0)))
    }

    /// Which of memory's sizes of places `place` is.
    fn size(&self, place: Bytes) -> usize {
        let mut sizes = self.machine.pool(self.host).places().iter();
        let size = sizes.position(|alike| alike.bytes == place);
        size.expect("a size of memory's places")
    }

    /// The most copies that `lane` does in a cycle, one at least.
    fn most(&self, lane: LaneId) -> usize {
        let smallest = self.model.expert_bytes.iter().min();
        let each = self.takes(lane, *smallest.expect("a layer"));
        ((self.cycle.0 / each.0) as usize).max(1)
    }

    /// When `layer` ends in a cycle.
    fn end(&self, layer: Layer) -> Seconds {
        let item = Item::Layer(layer);
        let fixed = match self.tokens {
            Some(tokens) => self.machine.fixed_in(item, tokens),
            None => self.machine.fixed(item),
        };
        self.starts[layer.0 as usize] + fixed
    }

    /// The first run of `layer` that starts once `after` has passed since the cycle began.
    fn due(&self, layer: Layer, after: Seconds) -> Expiry {
        let late = after.0 - self.starts[layer.0 as usize].0;
        let cycles = if self.cycle.0 > 0.0 {
            (late / self.cycle.0).ceil().max(0.0) as u32
        } else {
            1
        };
        Expiry {
            cycles: Cycles(cycles),
            moment: Moment::start(layer),
        }
    }
}

/// What a cycle of `model` takes where its items take what `fixed` tells, and when in it each layer starts.
fn clock(model: &Model, fixed: impl Fn(Item) -> Seconds) -> (Seconds, Vec<Seconds>) {
    let (mut cycle, mut starts) = (Seconds(0.0), Vec::new());
    for item in Item::cycle(model.layers) {
        if matches!(item, Item::Layer(_)) {
            starts.push(cycle);
        }
        cycle += fixed(item);
    }
    (cycle, starts)
}

/// The `most` first of `all` by their order.
fn first<T: Ord>(mut all: Vec<T>, most: usize) -> Vec<T> {
    if most < all.len() {
        all.select_nth_unstable(most);
        all.truncate(most);
    }
    all.sort_unstable();
    all
}

/// Experts by the size of their places in a pool, each size's next to take last.
type BySize<T> = BTreeMap<Bytes, Vec<T>>;

/// An expert hotter than one on a card, which memory has to hold before it can leave.
struct Blocked {
    card: usize,
    expert: ExpertId,
    over: ExpertId,
}

/// An expert that memory holds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct InMemory {
    heat: Heat,
    expert: ExpertId,
}

/// The places in memory that others may get.
struct Room {
    free: Free,
    /// The experts that the card of that number holds too, the hottest last, which makes way first.
    twice: BySize<(InMemory, usize)>,
    /// Those that no card holds, the coldest last, which makes way first.
    once: BySize<Reverse<InMemory>>,
}

/// What a prompt's read of the experts that only the disk holds needs and finds, layer by layer.
struct Reads {
    /// The experts of each layer that neither memory nor a card holds.
    alone: Vec<i64>,
    /// The places in memory that the experts of each layer hold, by their size as memory lists them.
    held: Vec<Vec<i64>>,
}

/// An expert that gets a place in memory, and the one that gives it up, if any.
#[derive(Clone, Copy)]
struct Change {
    place: Bytes,
    came: ExpertId,
    went: Option<ExpertId>,
}

/// When an expert leaves a pool.
#[derive(Clone, Copy, Debug)]
enum Leaves {
    AtOnce,
    /// Once a copy has read it, which is so long after the cycle's start and before its layer runs.
    Before(Seconds),
    /// As `Before`, but once its layer ran.
    After(Seconds),
}

impl Leaves {
    /// How long after the cycle's start that is.
    fn at(self) -> Seconds {
        match self {
            Self::AtOnce => Seconds(0.0),
            Self::Before(at) | Self::After(at) => at,
        }
    }
}

/// A transition in the making.
struct Draft<'a, 'p> {
    of: &'a Hottest<'p>,
    heats: &'a Heats,
    /// Where the experts lie once the moves so far are done.
    after: Holdings,
    moves: Vec<Entry>,
    /// Where each expert's entry is among the moves.
    entries: HashMap<ExpertId, usize>,
    /// When each lane's queue is done with the copies so far, from the cycle's start on.
    busy: Vec<Seconds>,
    /// When the copies that read experts from a pool are done.
    read: HashMap<(PoolId, ExpertId), Seconds>,
    /// The experts whose places in memory stay theirs, as moves to come need them there.
    keep: HashSet<ExpertId>,
    /// Where the moves so far leave what a prompt's read needs and finds.
    reads: Reads,
}

impl<'a, 'p> Draft<'a, 'p> {
    fn new(of: &'a Hottest<'p>, base: &Holdings, heats: &'a Heats) -> Self {
        let sizes = of.machine.pool(of.host).places().len();
        let mut draft = Self {
            of,
            heats,
            after: base.clone(),
            moves: Vec::new(),
            entries: HashMap::new(),
            busy: vec![Seconds(0.0); of.machine.lanes.len()],
            read: HashMap::new(),
            keep: HashSet::new(),
            reads: Reads {
                alone: vec![0; of.model.layers.0 as usize],
                held: vec![vec![0; sizes]; of.model.layers.0 as usize],
            },
        };
        for expert in of.model.every() {
            draft.count(expert, 1);
        }
        draft
    }

    /// Adds `by` to the count in [`Draft::reads`] of where `expert` lies: its place in memory, or the disk alone.
    fn count(&mut self, expert: ExpertId, by: i64) {
        let layer = expert.layer.0 as usize;
        match self.after.place(self.of.host, expert) {
            Some(place) => {
                let size = self.of.size(place);
                self.reads.held[layer][size] += by;
            }
            None if self.card(expert).is_none() => self.reads.alone[layer] += by,
            None => {}
        }
    }

    /// How many more experts of `layer` only the disk holds than a prompt's read finds places for, once
    /// `change`, if any, is made: places that fit them and that are free or that layers not near it hold.
    fn short(&self, layer: Layer, change: Option<Change>) -> i64 {
        let of = self.of;
        let (near, bytes) = (of.near.of(layer), of.model.expert_bytes[layer.0 as usize]);
        let places = of.machine.pool(of.host).places().iter().enumerate();
        let mut room = 0;
        for (size, alike) in places.filter(|(_, alike)| alike.bytes >= bytes) {
            let held: i64 = near
                .iter()
                .map(|other| self.reads.held[other.0 as usize][size])
                .sum();
            room += i64::from(alike.count.0) - held;
        }
        let mut alone = self.reads.alone[layer.0 as usize];
        if let Some(Change { place, came, went }) = change {
            let fits = place >= bytes;
            if fits && near.contains(&came.layer) {
                room -= 1;
            }
            if came.layer == layer && !self.in_memory(came) && self.card(came).is_none() {
                alone -= 1;
            }
            if let Some(went) = went {
                if fits && near.contains(&went.layer) {
                    room += 1;
                }
                if went.layer == layer && self.card(went).is_none() {
                    alone += 1;
                }
            }
        }
        alone - room
    }

    /// Whether, once `change` is made, a prompt's read finds each layer places for all its experts that only
    /// the disk holds, or for no fewer than before.
    fn keeps_reads(&self, change: Change) -> bool {
        let moved = [Some(change.came), change.went].into_iter().flatten();
        let mut near = moved.flat_map(|expert| self.of.near.of(expert.layer));
        near.all(|&layer| self.short(layer, Some(change)) <= self.short(layer, None).max(0))
    }

    /// The first card that holds `expert`.
    fn card(&self, expert: ExpertId) -> Option<usize> {
        let mut cards = self.of.cards.iter();
        cards.position(|card| self.after.holds(card.pool, expert))
    }

    fn in_memory(&self, expert: ExpertId) -> bool {
        self.after.holds(self.of.host, expert)
    }

    /// Whether memory may hold `bytes` more of experts that a card holds too.
    fn fits_twice(&self, bytes: Bytes) -> bool {
        let Some(most) = self.of.twice else {
            return true;
        };
        let twice = (self.of.model.every())
            .filter(|&expert| self.in_memory(expert) && self.card(expert).is_some());
        let twice: u64 = twice.map(|expert| self.of.model.bytes(expert).0).sum();
        twice + bytes.0 <= most.0
    }

    /// The places of `pool` that hold no expert.
    fn free(&self, pool: PoolId) -> Free {
        let mut free = Free::of(self.of.machine, pool);
        for expert in self.of.model.every() {
            if let Some(place) = self.after.place(pool, expert) {
                free.take(place, 1);
            }
        }
        free
    }

    /// Whether the cycle leaves `lane` the time for a copy of `bytes`; it always does for the first.
    fn time(&self, lane: LaneId, bytes: Bytes) -> bool {
        let busy = self.busy[usize::from(self.of.machine.queue(lane).0)];
        busy.0 == 0.0 || busy + self.of.takes(lane, bytes) <= self.of.cycle
    }

    /// The moves, those first whose copies are to be done first, as each lane goes by their order.
    fn moves(mut self) -> Vec<Entry> {
        let read = self
            .read
            .iter()
            .map(|(&(_, expert), done)| (expert, done.0));
        let read: HashMap<ExpertId, f64> = read.collect();
        let done = |entry: &Entry| read.get(&entry.expert).copied().unwrap_or(0.0);
        (self.moves).sort_by(|a, b| done(a).total_cmp(&done(b)));
        self.moves
    }

    /// The steps of `expert` so far.
    fn steps(&mut self, expert: ExpertId) -> &mut Vec<Action> {
        let next = self.moves.len();
        let at = *self.entries.entry(expert).or_insert(next);
        if at == next {
            let steps = Vec::new();
            self.moves.push(Entry { expert, steps });
        }
        &mut self.moves[at].steps
    }

    /// When `expert` can have left `pool`: at once, unless a copy reads it from there; none where that is
    /// done too late for this transition.
    fn leaves(&self, pool: PoolId, expert: ExpertId) -> Option<Leaves> {
        let Some(&read) = self.read.get(&(pool, expert)) else {
            return Some(Leaves::AtOnce);
        };
        match self.of.due(expert.layer, read).cycles {
            Cycles(0) => Some(Leaves::Before(read)),
            Cycles(1) => Some(Leaves::After(read.max(self.of.end(expert.layer)))),
            _ => None,
        }
    }

    /// Has `expert` leave `pool` as `leaves` says.
    fn leave(&mut self, pool: PoolId, expert: ExpertId, leaves: Leaves) {
        self.count(expert, -1);
        self.after.clear(pool, expert);
        self.count(expert, 1);
        let (starts, ends) = (Moment::start(expert.layer), Moment::end(expert.layer));
        let (gate, expiry) = match leaves {
            Leaves::AtOnce | Leaves::Before(_) => (Moment::FIRST, Expiry::within(starts)),
            Leaves::After(_) => (ends, Expiry::next(starts)),
        };
        let steps = self.steps(expert);
        let at = match leaves {
            Leaves::AtOnce => 0,
            Leaves::Before(_) | Leaves::After(_) => steps.len(),
        };
        let target = Target::Dropped { pool };
        steps.insert(
            at,
            Action {
                target,
                gate,
                expiry,
            },
        );
    }

    /// Has `lane` copy `expert` into a place of `place` bytes that is free from `free` on.
    fn copy(&mut self, lane: LaneId, expert: ExpertId, place: Bytes, free: Seconds) {
        let of = self.of;
        let queue = of.machine.queue(lane);
        let took = of.takes(lane, of.model.bytes(expert));
        let busy = &mut self.busy[usize::from(queue.0)];
        *busy = busy.max(free) + took;
        let Lane {
            from, to, slots, ..
        } = of.machine.lane(lane);
        // The copies beside it in the lane's slots may take the rate it would have had alone.
        let done = *busy + Seconds(took.0 * f64::from(slots.0 - 1));
        self.count(expert, -1);
        self.after.put(*to, expert, place);
        self.count(expert, 1);
        self.read.insert((*from, expert), done);
        let pool = *to;
        let expiry = of.due(expert.layer, done);
        self.steps(expert).push(Action {
            target: Target::Held { pool, lane, place },
            gate: Moment::FIRST,
            expiry,
        });
    }

    /// Gives the hottest experts that only memory or a later card holds the free places of card `c`, and
    /// those of colder ones there that memory holds too. Adds the pairs to `blocked` whose colder one it
    /// lacks.
    fn fill(&mut self, c: usize, blocked: &mut Vec<Blocked>) {
        let of = self.of;
        let Card { pool, up, .. } = of.cards[c];
        let before = |draft: &Self, expert| draft.card(expert).is_some_and(|card| card < c);
        let wanted = (of.model.every()).filter(|&expert| {
            self.in_memory(expert) && !self.after.holds(pool, expert) && !before(self, expert)
        });
        let wanted: Vec<ExpertId> = wanted.collect();
        if wanted.is_empty() {
            return;
        }
        let waiting = wanted.iter().map(|&expert| Waiting {
            bytes: of.model.bytes(expert).0,
            heat: self.heats.of(expert).rank(),
        });
        let waiting: Vec<Waiting> = waiting.collect();
        let most = of.most(up);
        // One that goes at once may find its place taken and wait too, so twice as many may make way.
        let places = self.places(c, &self.free(pool), 2 * most);
        let experts = of.model.experts;
        let expert = |number: u32| ExpertId::new(number / experts.0, number % experts.0);
        let pays = |one: usize, over: Option<u32>| self.pays(c, wanted[one], over.map(expert));
        let busy = self.busy[usize::from(of.machine.queue(up).0)];
        let time = |moves: &Vec<Move>, one: usize| {
            let takes = |one: usize| of.takes(up, of.model.bytes(wanted[one]));
            let copied = moves.iter().filter(|one| one.goes());
            let busy = copied.fold(busy, |busy, one| busy + takes(one.waiting));
            busy.0 == 0.0 || busy + takes(one) <= of.cycle
        };
        let moves = fill::moves(&places, &waiting, most, pays, time);
        // One that a later card holds comes here from its place in memory.
        let later = moves.iter().map(|one| wanted[one.waiting]);
        let later: Vec<_> = later.filter(|&one| self.card(one).is_some()).collect();
        self.keep.extend(later);
        for Move { waiting, place } in moves {
            let came = wanted[waiting];
            match place {
                Place::Free { size } => self.up(up, came, Bytes(places.bytes[size])),
                Place::Swap { size, at } => {
                    let over = expert(places.twice[size][at].expert);
                    self.leave(pool, over, Leaves::AtOnce);
                    self.up(up, came, Bytes(places.bytes[size]));
                }
                Place::Wait { size, at } => blocked.push(Blocked {
                    card: c,
                    expert: came,
                    over: expert(places.alone[size][at].expert),
                }),
            }
        }
    }

    /// The places of card `c`, of which `free` hold no expert, and of each size and kind the `most` coldest
    /// experts there.
    fn places(&self, c: usize, free: &Free, most: usize) -> Places {
        let sizes = free.sizes();
        let mut places = Places {
            bytes: sizes.iter().map(|alike| alike.bytes.0).collect(),
            free: sizes.iter().map(|alike| alike.count.0).collect(),
            twice: vec![Vec::new(); sizes.len()],
            alone: Vec::new(),
            alone_bytes: Vec::new(),
        };
        // Those that have to come back first, by the size of their place and their own.
        let mut alone: BTreeMap<(Bytes, Bytes), Vec<Held>> = BTreeMap::new();
        for expert in self.of.model.every() {
            if let Some(place) = self.after.place(self.of.cards[c].pool, expert) {
                let moved = self.card(expert).is_some_and(|card| card < c);
                let heat = (!moved).then(|| self.heats.of(expert).rank());
                let held = if moved || self.in_memory(expert) {
                    let size = sizes.iter().position(|alike| alike.bytes == place);
                    &mut places.twice[size.expect("a size of the card's places")]
                } else {
                    alone
                        .entry((place, self.of.model.bytes(expert)))
                        .or_default()
                };
                let expert = expert.flat(self.of.model.experts) as u32;
                held.push(Held { heat, expert });
            }
        }
        for ((place, _), held) in alone {
            places.alone_bytes.push(place.0);
            places.alone.push(held);
        }
        for held in places.twice.iter_mut().chain(&mut places.alone) {
            *held = first(std::mem::take(held), most);
            held.reverse();
        }
        places
    }

    /// Has `lane` copy `expert` from memory to a card's place of `place` bytes. Where cards run experts from lent
    /// memory, the place may be lent, so memory keeps the expert until the next transition tells.
    fn up(&mut self, lane: LaneId, expert: ExpertId, place: Bytes) {
        self.copy(lane, expert, place, Seconds(0.0));
        if !self.of.lent.is_empty() {
            self.keep.insert(expert);
        }
    }

    /// Brings back to memory those that `blocked` ones wait for and, unless moves have to pay, the coldest of each
    /// size on each card, and then the hottest that only the disk holds, as far as others there make way.
    fn bring_back(&mut self, blocked: &[Blocked]) {
        let of = self.of;
        let coldest = self.coldest();
        let disk = of.model.every();
        let disk = disk.filter(|&one| !self.in_memory(one) && self.card(one).is_none());
        let disk = disk.map(|expert| Reverse((self.heats.of(expert), expert)));
        let disk = first(disk.collect(), of.most(of.read));
        // Where moves have to pay, those that a swap that pays waits for are the only ones to come back.
        let spare = if of.adds.is_none() { &coldest[..] } else { &[] };
        let alone = spare.iter().copied();
        let alone: Vec<_> = alone.filter(|&(_, one)| !self.in_memory(one)).collect();
        if blocked.is_empty() && alone.is_empty() && disk.is_empty() {
            return;
        }
        let mut room = self.room();
        for &Blocked { card, expert, over } in blocked {
            let colder = self.heats.of(over);
            let saves = self.saves(card, expert, over);
            let needs = of.model.bytes(over);
            let pays = |draft: &Self, one: InMemory| {
                one.heat < colder && draft.again(one.expert).0 < saves.0 && draft.fits_twice(needs)
            };
            self.back(&mut room, card, over, |_, _| true, pays);
        }
        for (card, expert) in alone {
            let heat = self.heats.of(expert);
            let less = |one: InMemory, on: usize| on > card || one.heat > heat;
            self.back(&mut room, card, expert, less, |_, _| false);
        }
        self.keep.extend(coldest.iter().map(|&(_, expert)| expert));
        for Reverse((heat, expert)) in disk {
            let colder = |_: &Self, one: InMemory| one.heat < heat;
            self.bring(&mut room, of.read, expert, |_, _| true, colder);
        }
    }

    /// The coldest experts on each card, of each size of its places as many as a cycle replaces, and the
    /// card's number: each card's coldest first.
    fn coldest(&self) -> Vec<(usize, ExpertId)> {
        let cards = self.of.cards.iter().enumerate();
        let coldest = cards.flat_map(|(c, card)| {
            let mut sizes: BySize<InMemory> = BTreeMap::new();
            for expert in self.of.model.every() {
                // One that a card before holds too leaves without a place in memory.
                let place = self.after.place(card.pool, expert);
                if let Some(place) = place.filter(|_| self.card(expert) == Some(c)) {
                    let heat = self.heats.of(expert);
                    (sizes.entry(place).or_default()).push(InMemory { heat, expert });
                }
            }
            let most = self.of.most(card.up);
            let alike = sizes.into_values().flat_map(|alike| first(alike, most));
            let mut alike: Vec<InMemory> = alike.collect();
            alike.sort_unstable();
            alike.into_iter().map(move |one| (c, one.expert))
        });
        coldest.collect()
    }

    /// The places in memory that others may get.
    fn room(&self) -> Room {
        let of = self.of;
        let mut twice: BySize<(InMemory, usize)> = BTreeMap::new();
        let mut once: BySize<Reverse<InMemory>> = BTreeMap::new();
        for expert in of.model.every().filter(|expert| !of.lent.contains(*expert)) {
            if let Some(place) = self.after.place(of.host, expert) {
                let heat = self.heats.of(expert);
                let one = InMemory { heat, expert };
                match self.card(expert) {
                    Some(card) => twice.entry(place).or_default().push((one, card)),
                    None if of.reads.is_some_and(|most| of.model.bytes(expert) > most) => {}
                    None => once.entry(place).or_default().push(Reverse(one)),
                }
            }
        }
        twice.values_mut().for_each(|alike| alike.sort_unstable());
        once.values_mut().for_each(|alike| alike.sort_unstable());
        let free = self.free(of.host);
        Room { free, twice, once }
    }

    /// A place in memory for `came` that `lane` can fill in the cycle, and when it is free: an empty one, that
    /// of the hottest expert on a card too that `gives` it, or that of the coldest other one that `goes`; each
    /// as far as a prompt's read still finds what it needs.
    fn make_room(
        &mut self,
        room: &mut Room,
        (lane, came): (LaneId, ExpertId),
        gives: impl Fn(InMemory, usize) -> bool,
        goes: impl Fn(&Self, InMemory) -> bool,
    ) -> Option<(Bytes, Seconds)> {
        let bytes = self.of.model.bytes(came);
        let change = |place, went| Change { place, came, went };
        let mut least = bytes;
        while let Some(place) = room.free.clone().take(least, 1) {
            if self.keeps_reads(change(place, None)) {
                room.free.take(place, 1);
                return Some((place, Seconds(0.0)));
            }
            least = Bytes(place.0 + 1);
        }
        let (host, took) = (self.of.host, self.of.takes(lane, bytes));
        let leaves = |one: InMemory| {
            let soon = |leaves: &Leaves| match leaves {
                Leaves::AtOnce => true,
                leaves => leaves.at() + took <= self.of.cycle,
            };
            let kept = self.keep.contains(&one.expert);
            let leaves = (!kept).then(|| self.leaves(host, one.expert)).flatten();
            leaves.filter(soon)
        };
        // Within a size, whether a read lets one go hangs on its layer alone.
        let keeps = |place: Bytes| {
            let mut layers = HashMap::new();
            move |draft: &Self, went: ExpertId| {
                let keeps = || draft.keeps_reads(change(place, Some(went)));
                *layers.entry(went.layer).or_insert_with(keeps)
            }
        };
        let mut twice = room.twice.range_mut(bytes..);
        let found = twice.find_map(|(&place, alike)| {
            let mut keeps = keeps(place);
            let fits = |&(one, card): &(InMemory, usize)| {
                gives(one, card) && leaves(one).is_some() && keeps(self, one.expert)
            };
            let at = alike.iter().rposition(fits)?;
            Some((place, alike.remove(at).0))
        });
        let found = found.or_else(|| {
            let mut once = room.once.range_mut(bytes..);
            once.find_map(|(&place, alike)| {
                let mut keeps = keeps(place);
                let fits = |&Reverse(one): &Reverse<InMemory>| {
                    leaves(one).is_some() && keeps(self, one.expert)
                };
                let at = alike.iter().rposition(fits)?;
                let may = goes(self, alike[at].0);
                may.then(|| (place, alike.remove(at).0))
            })
        });
        let (place, one) = found?;
        let when = leaves(one)?;
        self.leave(host, one.expert, when);
        Some((place, when.at()))
    }

    /// Has `lane` copy `expert` to memory, where a cycle leaves the time and [`Draft::make_room`] finds a
    /// place.
    fn bring(
        &mut self,
        room: &mut Room,
        lane: LaneId,
        expert: ExpertId,
        gives: impl Fn(InMemory, usize) -> bool,
        goes: impl Fn(&Self, InMemory) -> bool,
    ) {
        let bytes = self.of.model.bytes(expert);
        if self.time(lane, bytes)
            && let Some((place, free)) = self.make_room(room, (lane, expert), gives, goes)
        {
            self.copy(lane, expert, place, free);
        }
    }

    /// As [`Draft::bring`], for an expert on card `c` that memory may hold already.
    fn back(
        &mut self,
        room: &mut Room,
        c: usize,
        expert: ExpertId,
        gives: impl Fn(InMemory, usize) -> bool,
        goes: impl Fn(&Self, InMemory) -> bool,
    ) {
        if let Some(down) = self.of.cards[c].down
            && !self.in_memory(expert)
        {
            self.bring(room, down, expert, gives, goes);
        }
    }

    /// Whether steps save more by card `c` running `expert`, and no longer `over`, until its heat halved than the
    /// copies for it add to them.
    fn pays(&self, c: usize, expert: ExpertId, over: Option<ExpertId>) -> bool {
        let of = self.of;
        let Some(adds) = of.adds else {
            return true;
        };
        let bytes = of.model.bytes(expert);
        let device = |device| of.machine.device(device);
        let pick = match self.card(expert) {
            Some(later) => {
                let takes = |card: usize| device(of.cards[card].device).takes(bytes).0;
                takes(later) - takes(c)
            }
            None => adds.on_cpu.0 * device(of.cpu).over(bytes, Tokens(1)).0 as f64,
        };
        // One that a card before holds too runs there all the same.
        let over = over.filter(|&over| self.card(over) == Some(c));
        let more = self.heats.rate(expert) - over.map_or(0.0, |over| self.heats.rate(over));
        let back = over.filter(|&over| !self.in_memory(over));
        let copied = bytes + back.map_or(Bytes(0), |over| of.model.bytes(over));
        more * self.heats.fades(expert.layer).0 * pick > adds.copied.0 * copied.0 as f64
    }

    /// What each token saves where card `c` runs `expert` and no longer `over`.
    fn saves(&self, c: usize, expert: ExpertId, over: ExpertId) -> Seconds {
        let (of, bytes) = (self.of, self.of.model.bytes(expert));
        let takes = |device| of.machine.device(device).takes(bytes).0;
        let more = self.heats.rate(expert) - self.heats.rate(over);
        Seconds(more * (takes(of.cpu) - takes(of.cards[c].device)))
    }

    /// What each token loses where the disk alone holds `expert`.
    fn again(&self, expert: ExpertId) -> Seconds {
        let rates = &self.of.machine.lane(self.of.read).rates;
        let read = self.of.model.bytes(expert).at(rates.at(1));
        Seconds(self.heats.rate(expert) * read.0)
    }
}
