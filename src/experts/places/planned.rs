//! Runs an answer's steps by a plan: the executor says which expert moves when and what a layer waits for, and
//! the places make the moves.

mod beside;
pub(super) mod shown;
#[cfg(test)]
mod tests;

use super::basis::{Basis, BasisError, Sizes};
use super::disk::{Disk, Took};
use super::moves::Returning;
use super::{Layer, State};
use crate::experts::card::{Copied, Place};
use crate::experts::costs::told::sized;
use crate::experts::routed::Home;
use crate::experts::{Expert, ExpertId, Owner};
use crate::gpu::{Bytes, GpuError, Ordinal};
use crate::probes;
use crate::weights::plan::ReadError;
use beside::{Ask, Beside};
use shown::{Log, Planning};
use std::cmp::Reverse;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;
use std::{io, mem, thread};
use yas_plan::executor::{
    Copying, Dropping, Executor, ExecutorError, Input, Instance, Output, Updating,
};
use yas_plan::live::{DISK, HOST, card_of, machine_of, pool_of};
use yas_plan::machine::Alike;
use yas_plan::plan::{Action, Item, Plan, Transition};
use yas_plan::units::{self, Experts, PoolId};

/// Places that hold no expert.
#[derive(Debug, Default)]
pub(super) struct Vacant {
    pub(super) homes: Vec<Home>,
    /// Those of each card.
    pub(super) slots: Vec<Vec<Place>>,
}

/// A copy or a read on its way.
#[derive(Debug)]
enum Coming<'a> {
    Up {
        card: usize,
        expert: Owner,
        /// Dropped before the copy, as it waits for it.
        copied: Copied,
        copy: Box<Expert<'a>>,
    },
    Down(Returning),
    Read {
        expert: Owner,
        home: Home,
        read: Receiver<io::Result<Took>>,
        /// What it took, once it is there.
        took: Took,
    },
}

/// A copy in its slot that the table of its layer lacks.
#[derive(Debug)]
struct Landed<'a> {
    card: usize,
    expert: Owner,
    copy: Box<Expert<'a>>,
}

/// The plan that steps go by, and how far they are.
#[derive(Debug)]
pub(super) struct Planned<'a> {
    /// The rows of the layers a step runs, and those that have experts.
    range: Range<usize>,
    rows: Vec<usize>,
    /// How many experts each layer has.
    experts: Experts,
    sizes: Sizes,
    /// The places of memory and of each card that the plan has.
    memory: Vec<Alike>,
    cards: Vec<Vec<Alike>>,
    executor: Executor,
    coming: Vec<(Instance, Coming<'a>)>,
    /// Copies that start once the layer of their expert, which lies in lent memory too, ran.
    late: Vec<Copying>,
    landed: Vec<Landed<'a>>,
    planner: Beside,
    out: Vec<Output>,
    log: Log,
    /// Whether copies in use changed besides the plan, so that the cards' tables may be out of date.
    changed: bool,
}

/// Why steps cannot go by a plan.
#[derive(Debug, thiserror::Error)]
enum Unplanned {
    #[error("{0}")]
    Basis(#[from] BasisError),
    #[error("{0}")]
    Executor(#[from] ExecutorError),
    #[error("the planner's thread does not start: {0}")]
    Thread(#[from] io::Error),
    #[error("the experts' files do not open: {0}")]
    Files(#[from] ReadError),
    #[error("memory has no places for the experts that a layer reads from disk")]
    Aside,
}

impl<'a> State<'a> {
    /// Whether a step through the layers of `rows` goes on by the plan of the one before.
    pub(super) fn goes_on(&self, rows: &Range<usize>) -> bool {
        let planned = self.planned.as_ref();
        planned.is_some_and(|planned| planned.goes_on(rows))
    }

    /// Has the steps through the layers of `rows` go by a plan from now on, once all is timed that a planner
    /// goes by; gives whether they do.
    pub(super) fn go_by_plan(&mut self, rows: &Range<usize>) -> Result<bool, GpuError> {
        if self.unplanned {
            return Ok(false);
        }
        if self.disk.as_ref().is_some_and(Disk::reads_ahead) {
            tracing::trace!("no plan yet: experts are read ahead of a layer");
            return Ok(false);
        }
        let joined = self.joined(rows.clone());
        let told = self.told(&joined, Vec::new(), vec![Vec::new(); self.cards.len()]);
        if let Err(err) = machine_of(&told, self.sampled()) {
            tracing::trace!("no plan yet: {err}");
            return Ok(false);
        }
        self.come_to_rest()?;
        if self.moving() {
            tracing::trace!("no plan yet: experts are on their way");
            return Ok(false);
        }
        match self.planned(rows.clone(), joined) {
            Ok(planned) => {
                tracing::debug!("steps go by a plan");
                self.planned = Some(Box::new(planned));
            }
            Err(err) => {
                tracing::warn!("answers without drafts move no experts between places: {err}");
                self.unplanned = true;
                self.vacate();
            }
        }
        Ok(self.planned.is_some())
    }

    /// Waits until every copy of experts is there, and those that are to fill memory lent to them as well.
    fn come_to_rest(&mut self) -> Result<(), GpuError> {
        self.queue_trades(1, 1)?;
        loop {
            for card in &self.cards {
                card.gpu.mark_copies()?.wait()?;
            }
            if let Some(disk) = &mut self.disk {
                drop(disk.queued.take());
            }
            self.arrive()?;
            if !self.fills() {
                return Ok(());
            }
            self.fill_next()?;
        }
    }

    /// Sets places in memory aside that hold the experts that a token picks of any layer of `rows`: free ones,
    /// or those of experts that a card runs too, the hottest first, or else those of the coldest.
    fn set_aside(&mut self, rows: &[usize]) -> Result<(), Unplanned> {
        let layers = || rows.iter().map(|&row| self.layer(row));
        let count = layers().map(|layer| layer.used).max().unwrap_or(0);
        let largest = |layer: &Layer| {
            let ids = (0..layer.routed.count()).map(ExpertId);
            ids.map(|id| layer.needs(id)).max()
        };
        let most = layers().filter_map(largest).max();
        let (Some(&row), Some(most)) = (rows.first(), most) else {
            return Err(Unplanned::Aside);
        };
        let routed = Arc::clone(&self.layer(row).routed);
        if self.disk.is_none() {
            self.disk = Some(self.files()?);
        }
        let disk = self.disk.as_mut().expect("the experts' files");
        let mut free = mem::take(&mut disk.free);
        free.append(&mut self.vacant.homes);
        let holds = |home: &mut Home| routed.at(home).size() >= most;
        let mut aside: Vec<Home> = free.extract_if(.., holds).take(count).collect();
        self.vacant.homes = free;
        if aside.len() < count {
            let mut leaving = self.leaving(rows, most);
            leaving.truncate(count - aside.len());
            aside.extend(leaving.into_iter().map(|expert| self.free_home(expert)));
        }
        let enough = aside.len() == count;
        if let Some(disk) = &mut self.disk {
            disk.aside = Some(aside);
        }
        if enough {
            Ok(())
        } else {
            Err(Unplanned::Aside)
        }
    }

    /// The experts of the layers of `rows` in places of memory that hold `most` bytes, those first that are to
    /// leave first.
    fn leaving(&self, rows: &[usize], most: Bytes) -> Vec<Owner> {
        let experts = rows.iter().flat_map(|&row| {
            let ids = (0..self.layer(row).routed.count()).map(ExpertId);
            ids.map(move |id| (row, id))
        });
        let held = experts.filter(|&(row, id)| {
            let space = self.layer(row).routed.space(id);
            space.is_some_and(|space| space.size() >= most)
        });
        let (mut twice, mut once): (Vec<Owner>, Vec<Owner>) =
            held.partition(|&one| self.gives(one));
        twice.sort_by_cached_key(|&expert| Reverse(self.heats.of(expert)));
        once.sort_by_cached_key(|&expert| self.heats.of(expert));
        twice.append(&mut once);
        twice
    }

    /// Has the experts that the layer run last read from disk leave memory again.
    fn ran(&mut self) {
        if let Some(disk) = &mut self.disk {
            disk.clear_aside(&self.layers);
        }
    }

    /// Gives the places that a plan left to whoever moves the experts next.
    fn vacate(&mut self) {
        if let Some(streaming) = &mut self.streaming {
            // The loan is measured anew, as a plan lends no more.
            streaming.loan.beside = None;
        }
        self.ran();
        if let Some(disk) = &mut self.disk {
            disk.free.append(&mut self.vacant.homes);
            disk.free.extend(disk.aside.take().into_iter().flatten());
        }
    }

    /// The plan that moves nothing yet, for steps through `range`, whose layers of `rows` have experts.
    fn planned(&mut self, range: Range<usize>, rows: Vec<usize>) -> Result<Planned<'a>, Unplanned> {
        self.set_aside(&rows)?;
        let Basis {
            setup, held, sizes, ..
        } = self.basis(range.clone())?;
        let (machine, model) = (setup.machine, setup.model);
        let places = |pool: PoolId| machine.pool(pool).places().to_vec();
        let cards = machine.pool_ids().filter(|(id, _)| card_of(*id).is_some());
        let cards = cards.map(|(id, _)| places(id)).collect();
        let memory = places(HOST);
        let plan = Plan::new(model.layers, Vec::new());
        let executor = Executor::new(machine, &model, Transition::default(), plan, held);
        let twice = self.ram.map(sized);
        self.vacant.slots.resize_with(self.cards.len(), Vec::new);
        Ok(Planned {
            range,
            rows,
            experts: model.experts,
            sizes,
            memory,
            cards,
            executor: executor?,
            coming: Vec::new(),
            late: Vec::new(),
            landed: Vec::new(),
            planner: Beside::start(model, twice)?,
            out: Vec::new(),
            log: Log::default(),
            changed: true,
        })
    }

    /// Has the plan's part of the work done by `act`, where steps go by one; a plan that cannot go on ends.
    pub(super) fn by_plan(
        &mut self,
        act: impl FnOnce(&mut Planned<'a>, &mut Self) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Some(mut planned) = self.planned.take() else {
            return Ok(());
        };
        let done = act(&mut planned, self);
        if done.is_ok() {
            self.planned = Some(planned);
        } else {
            planned.give_up(self);
        }
        done
    }

    /// Ends the plan, if steps go by one, once its moves are done.
    pub(super) fn end_plan(&mut self) -> Result<(), GpuError> {
        self.by_plan(Planned::finish)?;
        if self.planned.take().is_some() {
            self.vacate();
        }
        Ok(())
    }

    /// Takes in what came of the plan's moves; gives whether more are on their way.
    pub(super) fn moves_on_plan(&mut self) -> Result<bool, GpuError> {
        self.by_plan(|planned, state| planned.poll(state).map(drop))?;
        let planned = self.planned.as_ref();
        Ok(planned.is_some_and(|planned| !planned.coming.is_empty()))
    }
}

impl<'a> Planned<'a> {
    /// Whether the next step may go on by it: one through the layers of `rows`, after one that came to its
    /// end.
    fn goes_on(&self, rows: &Range<usize>) -> bool {
        let at_end = match self.executor.computing() {
            Some(computing) => computing.item == Item::Sampling,
            None => self.executor.awaits().is_some(),
        };
        self.range == *rows && at_end
    }

    /// Whether the experts of the layer of row `row` stay where they are.
    pub(super) fn still(&self, row: usize) -> bool {
        self.layer(row)
            .is_none_or(|layer| self.executor.still(layer))
    }

    /// Notes that experts left lent memory.
    pub(super) fn lent_left(&mut self) {
        self.changed = true;
    }

    /// Whether the cards' tables may be out of date beyond what the plan updates, which is told once.
    pub(super) fn take_changed(&mut self) -> bool {
        mem::take(&mut self.changed)
    }

    /// Begins a step, by the next plan where the planner has one.
    pub(super) fn begin(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        if let Some(sampled) = self.executor.computing() {
            self.tell(state, Input::Computed(sampled))?;
        }
        if let Some((transition, plan)) = self.planner.answer() {
            let mut out = mem::take(&mut self.out);
            let once = transition.clone();
            match self.executor.swap(transition, plan, &mut out) {
                Ok(()) => {
                    tracing::debug!("a plan moves {} experts", once.moves.len());
                    self.log.plans.0 += 1;
                    self.log.once = once;
                }
                Err(err) => tracing::error!("a plan is not taken: {err}"),
            }
            self.out = out;
            self.act(state)?;
        }
        if let Some(cycle) = self.executor.awaits() {
            self.tell(state, Input::Token(cycle))?;
        }
        self.log.steps.0 += 1;
        self.go_to(state, Item::Begin)
    }

    /// Goes on to the layer of row `row`, or past the last, once the moves are done that are due by then.
    pub(super) fn enter(
        &mut self,
        state: &mut State<'a>,
        row: Option<usize>,
    ) -> Result<(), GpuError> {
        match row.map(|row| self.layer(row)) {
            Some(Some(layer)) => self.go_to(state, Item::Layer(layer))?,
            Some(None) => {}
            None => self.go_to(state, Item::Head)?,
        }
        self.poll(state).map(drop)
    }

    /// Ends a step's work on the cards, and has the planner plan the next moves once the last are done.
    pub(super) fn end(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        self.go_to(state, Item::Sampling)?;
        if self.executor.settled() {
            let executor = &self.executor;
            self.planner.ask(|| Ask {
                told: state.told(&self.rows, self.memory.clone(), self.cards.clone()),
                sampling: state.sampled(),
                held: executor.base().clone(),
                heats: state.heats.told(&self.rows, self.experts),
            });
        }
        Ok(())
    }

    /// Makes the moves that are left, as if steps went on.
    fn finish(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        state.ran();
        loop {
            let arrived = self.poll(state)?;
            if let Some(done) = self.executor.computing() {
                self.tell(state, Input::Computed(done))?;
            } else if let Some(cycle) = self.executor.awaits() {
                if !self.executor.settled() {
                    self.tell(state, Input::Token(cycle))?;
                } else if self.coming.is_empty() {
                    break;
                }
            } else if !arrived {
                thread::yield_now();
            }
        }
        for landed in mem::take(&mut self.landed) {
            landed.put(state);
        }
        Ok(())
    }

    /// Leaves the experts where they are by now, once what is on its way has come.
    fn give_up(mut self: Box<Self>, state: &mut State<'a>) {
        for (_, coming) in mem::take(&mut self.coming) {
            match coming {
                Coming::Up {
                    card,
                    expert,
                    copy,
                    copied,
                } => {
                    drop(copied);
                    self.landed.push(Landed { card, expert, copy });
                }
                Coming::Down(Returning {
                    expert,
                    home,
                    copied,
                }) => {
                    drop(copied);
                    state.house_one(expert, home);
                }
                Coming::Read {
                    expert, home, read, ..
                } => match read.recv() {
                    Ok(Ok(_)) => state.house_one(expert, home),
                    _ => state.vacant.homes.push(home),
                },
            }
        }
        for landed in mem::take(&mut self.landed) {
            landed.put(state);
        }
        state.vacate();
    }

    /// The plan's layer of row `row`, if its experts are planned.
    fn layer(&self, row: usize) -> Option<units::Layer> {
        let at = self.rows.binary_search(&row).ok()?;
        Some(units::Layer(u32::try_from(at).expect("layers fit in u32")))
    }

    /// The row and number of the plan's `expert`.
    fn owner(&self, expert: units::ExpertId) -> Owner {
        let units::ExpertId { layer, index } = expert;
        (self.rows[layer.0 as usize], ExpertId(index.0 as usize))
    }

    /// Whether the layer of `expert` runs now, so that its experts stay where they are.
    fn runs(&self, expert: Owner) -> bool {
        let running = self.executor.computing().map(|running| running.item);
        let layer = self.layer(expert.0);
        layer.is_some_and(|layer| running == Some(Item::Layer(layer)))
    }

    /// Goes on to `item` of the step, the ones before it done, and waits for the moves due by its start.
    fn go_to(&mut self, state: &mut State<'a>, item: Item) -> Result<(), GpuError> {
        state.ran();
        let mut wait = None;
        loop {
            match self.executor.computing() {
                Some(computing) if computing.item == item => break,
                Some(done) => self.tell(state, Input::Computed(done))?,
                None => {
                    assert!(
                        !(self.coming.is_empty() && self.late.is_empty()),
                        "{item:?} waits for a move that never comes"
                    );
                    if wait.is_none() {
                        let missing = self.missing();
                        let expert = missing.map(|(expert, _)| self.owner(expert));
                        probes::move_wait_start(expert);
                        wait = Some((Instant::now(), missing));
                    }
                    if !self.poll(state)? {
                        thread::yield_now();
                    }
                }
            }
        }
        if let Some((since, missing)) = wait {
            probes::move_wait_done();
            self.log.waited(item, since.elapsed(), missing);
        }
        Ok(())
    }

    /// The first move that the step waits for.
    fn missing(&self) -> Option<(units::ExpertId, Action)> {
        let missing = self.executor.missing()?;
        let action = self.executor.action(missing.instance)?;
        Some((missing.expert, *action))
    }

    /// What the page shows of the plan and of the steps so far, with the experts on `cards`.
    pub(super) fn told(&self, cards: &[Ordinal]) -> Planning {
        self.log.told(self.executor.plan(), &self.rows, cards)
    }

    /// Takes in the copies and reads that are there by now; gives whether one was.
    pub(super) fn poll(&mut self, state: &mut State<'a>) -> Result<bool, GpuError> {
        let captures = state.cards.iter().any(|card| card.gpu.is_capturing());
        debug_assert!(!captures, "copies go on queues that a capture leaves out");
        let mut any = false;
        for copying in mem::take(&mut self.late) {
            self.copy(state, copying)?;
        }
        let mut at = 0;
        while let Some((_, coming)) = self.coming.get(at) {
            let runs = self.runs(coming.expert());
            if runs || !self.coming[at].1.done()? {
                at += 1;
                continue;
            }
            let (instance, coming) = self.coming.remove(at);
            self.land(state, coming);
            self.tell(state, Input::Copied(instance))?;
            any = true;
        }
        Ok(any)
    }

    /// Takes in what came.
    fn land(&mut self, state: &mut State<'a>, coming: Coming<'a>) {
        match coming {
            Coming::Up {
                card, expert, copy, ..
            } => {
                let landed = Landed { card, expert, copy };
                if self.executor.machine().row(pool_of(card)).is_some() {
                    self.landed.push(landed);
                } else {
                    landed.put(state);
                }
            }
            Coming::Down(returning) => state.take_back(returning),
            Coming::Read {
                expert, home, took, ..
            } => {
                if let Some((experts, took)) = took {
                    let bytes = Bytes(experts.0 * state.layer(expert.0).needs(expert.1).0);
                    state.reads.push(experts, bytes, took);
                }
                state.house_one(expert, home);
            }
        }
    }

    /// Tells the executor of `input`, and does what it asks for then.
    fn tell(&mut self, state: &mut State<'a>, input: Input) -> Result<(), GpuError> {
        let told = self.executor.handle(input, &mut self.out);
        told.expect("a step's events in their order");
        self.act(state)
    }

    /// Does what the executor asked for.
    fn act(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        let mut at = 0;
        while let Some(&output) = self.out.get(at) {
            at += 1;
            match output {
                Output::Copy(copying) => self.copy(state, copying)?,
                Output::Drop(dropping) => self.drop(state, dropping),
                Output::Update(updating) => {
                    self.update(state, updating)?;
                    let told = (self.executor).handle(Input::Updated(updating), &mut self.out);
                    told.expect("a table that was to be updated");
                }
                Output::Compute(_)
                | Output::Wait(_)
                | Output::WouldExpire(_)
                | Output::Swapped(_) => {}
            }
        }
        self.out.clear();
        Ok(())
    }

    /// Starts the copy or the read `copying`.
    fn copy(&mut self, state: &mut State<'a>, copying: Copying) -> Result<(), GpuError> {
        let expert = self.owner(copying.expert);
        let coming = if let Some(card) = card_of(copying.to) {
            // Its copy in memory lent to the card makes way.
            if state.cards[card].holds(expert) {
                if self.runs(expert) {
                    self.late.push(copying);
                    return Ok(());
                }
                drop(state.free_slot(card, expert));
                if self.executor.machine().row(copying.to).is_some() {
                    state.cards[card].ready(expert.0)?;
                }
            }
            let place = self.slot(state, card, copying.place);
            let (expert, copy) = state.copy_in(card, expert, place)?;
            let copied = Copied::queued(state.cards[card].gpu)?;
            Coming::Up {
                card,
                expert,
                copy: Box::new(copy),
                copied,
            }
        } else {
            let home = self.home(state, copying.place);
            if let Some(card) = card_of(copying.from) {
                Coming::Down(state.send_back(card, expert, home)?)
            } else {
                debug_assert_eq!(copying.from, DISK, "a read");
                Self::read(state, expert, home)?
            }
        };
        self.coming.push((copying.instance, coming));
        Ok(())
    }

    /// Begins to read `expert` into `home`.
    fn read(state: &mut State<'a>, expert: Owner, home: Home) -> Result<Coming<'a>, GpuError> {
        let (row, id) = expert;
        let disk = state.disk.as_ref().expect("the experts' files");
        let taken = Arc::new(AtomicBool::new(false));
        match disk.read_beside(state.layer(row), id, &home, taken) {
            Ok(read) => Ok(Coming::Read {
                expert,
                home,
                read,
                took: None,
            }),
            Err(err) => {
                state.vacant.homes.push(home);
                Err(GpuError::Disk(err))
            }
        }
    }

    /// Takes a vacant slot of card `card` that the plan knows as one of `size`.
    fn slot(&self, state: &mut State<'a>, card: usize, size: units::Bytes) -> Place {
        let slots = &mut state.vacant.slots[card];
        let alike = |slot: &Place| self.sizes.on_card(slot.size()) == Some(size);
        let at = slots.iter().position(alike);
        slots.swap_remove(at.expect("a vacant slot of the size planned"))
    }

    /// Takes a vacant place in memory that the plan knows as one of `size`.
    fn home(&self, state: &mut State<'a>, size: units::Bytes) -> Home {
        let routed = Arc::clone(&state.layer(self.rows[0]).routed);
        let homes = &mut state.vacant.homes;
        let alike = |home: &Home| self.sizes.in_memory(routed.at(home).size()) == Some(size);
        let at = homes.iter().position(alike);
        homes.swap_remove(at.expect("a vacant place of the size planned"))
    }

    /// Has an expert leave the place that `dropping` names, which is vacant from then on.
    fn drop(&mut self, state: &mut State<'a>, dropping: Dropping) {
        let expert = self.owner(dropping.expert);
        if let Some(card) = card_of(dropping.pool) {
            self.landed
                .retain(|landed| (landed.card, landed.expert) != (card, expert));
            let place = state.free_slot(card, expert);
            debug_assert!(place.lasts(), "a slot that the plan has");
            state.vacant.slots[card].push(place);
        } else {
            let home = state.free_home(expert);
            state.vacant.homes.push(home);
        }
    }

    /// Puts the copies that came for a layer in use and brings its table up to date.
    fn update(&mut self, state: &mut State<'a>, updating: Updating) -> Result<(), GpuError> {
        let Some(card) = card_of(updating.pool) else {
            return Ok(());
        };
        let row = self.rows[updating.layer.0 as usize];
        let its = |landed: &mut Landed| (landed.card, landed.expert.0) == (card, row);
        for landed in self.landed.extract_if(.., its) {
            landed.put(state);
        }
        state.cards[card].ready(row)
    }
}

impl<'a> Landed<'a> {
    /// Has the card run the expert from it.
    fn put(self, state: &mut State<'a>) {
        let Self { card, expert, copy } = self;
        state.cards[card].land(expert, *copy);
        state.list(expert);
    }
}

impl Coming<'_> {
    fn expert(&self) -> Owner {
        match self {
            Self::Up { expert, .. } | Self::Read { expert, .. } => *expert,
            Self::Down(returning) => returning.expert,
        }
    }

    /// Whether it is there.
    fn done(&mut self) -> Result<bool, GpuError> {
        match self {
            Self::Up { copied, .. } => copied.done(),
            Self::Down(returning) => returning.copied.done(),
            Self::Read { read, took, .. } => match read.try_recv() {
                Ok(read) => {
                    *took = read.map_err(GpuError::Disk)?;
                    Ok(true)
                }
                Err(TryRecvError::Empty) => Ok(false),
                Err(TryRecvError::Disconnected) => {
                    Err(GpuError::Disk(io::Error::other("the read stopped")))
                }
            },
        }
    }
}
