//! Runs an answer's steps by a plan: the executor says which expert moves when and what a layer waits for, and
//! the places make the moves.

mod beside;
mod layouts;
mod ledger;
pub(super) mod shown;
#[cfg(test)]
mod tests;

use super::State;
use super::basis::{Basis, BasisError, Sizes};
use super::disk::{Disk, Took};
use super::moves::Returning;
use super::pool::Pool;
use crate::experts::card::{Backed, Copied, Place};
use crate::experts::costs::After;
use crate::experts::costs::told::sized;
use crate::experts::routed::Home;
use crate::experts::{Expert, ExpertId, Owner};
use crate::gpu::{Bytes, GpuError, Marker, Ordinal, Slot};
use crate::probes;
#[cfg(feature = "glados-program")]
use crate::program;
use crate::threads::crew;
use crate::weights::plan::ReadError;
use beside::{Ask, Beside};
use layouts::Layouts;
use ledger::{Ledger, Order};
use shown::{Log, Planning};
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;
use std::{io, iter, mem, thread};
use yas_plan::executor::{Executor, ExecutorError, Input, Instance};
use yas_plan::flow::Now;
use yas_plan::heat::Heats;
#[cfg(feature = "glados-program")]
use yas_plan::live::DISK;
use yas_plan::live::{HOST, card_of, machine_of, pool_of};
use yas_plan::machine::Alike;
use yas_plan::model::LayerType;
use yas_plan::plan::{Action, Item, Plan, Transition};
use yas_plan::units::{self, ExpertSet, Experts, Layers, MoveCount, PoolId};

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

/// A copy whose places are taken, queued once the GPU runs the layer that the step went on to.
enum Later {
    /// To card `card`, into `slot`, which it holds already.
    Up {
        card: usize,
        expert: Owner,
        slot: Slot,
    },
    /// Back from card `card` into `home`.
    Down {
        card: usize,
        expert: Owner,
        home: Home,
    },
}

/// What the copies of a card queued so far wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waiting {
    Not,
    /// The work before the card's marker.
    Marked,
    /// All its work queued so far.
    All,
}

impl Later {
    fn card(&self) -> usize {
        match self {
            Self::Up { card, .. } | Self::Down { card, .. } => *card,
        }
    }

    fn expert(&self) -> Owner {
        match self {
            Self::Up { expert, .. } | Self::Down { expert, .. } => *expert,
        }
    }

    /// The pools it goes between.
    #[cfg(feature = "glados-program")]
    fn way(&self) -> (PoolId, PoolId) {
        match self {
            Self::Up { card, .. } => (HOST, pool_of(*card)),
            Self::Down { card, .. } => (pool_of(*card), HOST),
        }
    }
}

impl fmt::Debug for Later {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (way, card, expert) = match self {
            Self::Up { card, expert, .. } => ("up", card, expert),
            Self::Down { card, expert, .. } => ("down", card, expert),
        };
        write!(f, "{way} {expert:?} on card {card}")
    }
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
    /// The rows of the layers a step runs.
    range: Range<usize>,
    /// How many experts each layer has.
    experts: Experts,
    sizes: Sizes,
    /// The places of memory and of each card that the plan has.
    memory: Vec<Alike>,
    cards: Vec<Vec<Alike>>,
    ledger: Ledger,
    later: VecDeque<(Instance, Later)>,
    /// How many of `later`, from the front, were ordered before the layer entered last was queued, and the
    /// point in each card's work where that layer begins, which they wait for.
    marked: (usize, Vec<Option<Marker>>),
    coming: Vec<(Instance, Coming<'a>)>,
    landed: Vec<Landed<'a>>,
    planner: Beside,
    /// The heats it places the experts by.
    by: HeatsOf,
    log: Log,
    /// Whether copies in use changed besides the plan, so that the cards' tables may be out of date.
    changed: bool,
}

/// The heats a plan places the experts by.
#[derive(Debug)]
enum HeatsOf {
    Steps,
    /// These, of reads, with the layouts the planner was asked from since readying began.
    Reads(Heats, Layouts),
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
    #[error("memory has no places for the experts that steps read from disk")]
    Pool,
}

impl<'a> State<'a> {
    /// Whether a step through the layers of `rows` goes on by the plan of the one before.
    pub(super) fn goes_on(&self, rows: &Range<usize>) -> bool {
        let planned = self.planned.as_ref();
        planned.is_some_and(|planned| planned.goes_on(&self.with_looped(rows.clone())))
    }

    /// Whether a pass through the layers of `rows` runs beside the plan: they are looped ones of it alone.
    pub(super) fn beside_plan(&self, rows: &Range<usize>) -> bool {
        let within = |planned: &Planned| {
            let range = &planned.range;
            !rows.is_empty() && range.start <= rows.start && rows.end <= range.end
        };
        self.planned.as_deref().is_some_and(within) && self.looped_alone(rows)
    }

    /// Whether a pass through the layers of `rows` runs looped ones alone, as a pass that makes drafts does.
    pub(super) fn looped_alone(&self, rows: &Range<usize>) -> bool {
        !rows.is_empty() && rows.clone().all(|row| self.looped(row))
    }

    /// How many experts of the layer of row `row` lie in each pool: on the cards, in memory, and on disk alone.
    #[cfg(feature = "glados-program")]
    fn lie(&self, row: usize) -> Vec<(PoolId, u32)> {
        let count = |count: usize| u32::try_from(count).unwrap_or(u32::MAX);
        let row = self.owner(row);
        let cards = self.cards.iter().enumerate();
        let cards = cards.map(|(c, card)| (pool_of(c), count(card.copies(row).count())));
        let ids = || (0..self.layer(row).routed.count()).map(ExpertId);
        let backed = |id: &ExpertId| self.backed((row, *id)) == Backed::Yes;
        let disk = ids().filter(|id| !backed(id) && self.card_with((row, *id)).is_none());
        let rest = [
            (HOST, count(ids().filter(backed).count())),
            (DISK, count(disk.count())),
        ];
        cards.chain(rest).collect()
    }

    /// Whether a card runs `expert` from memory lent to it.
    fn runs_lent(&self, expert: Owner) -> bool {
        (self.cards.iter()).any(|card| card.runs(expert) && !card.runs_for_good(expert))
    }

    /// The experts of the layers of `rows`, by their place among them, that cards run from memory lent to them, and
    /// those that the moves to come of `executor` copy to the card that memory is lent to, as they may land in it.
    fn lent(&self, rows: &[usize], experts: Experts, executor: &Executor) -> ExpertSet {
        let mut lent = ExpertSet::none(experts);
        let cards = &self.cards;
        let of_row =
            |row| -> Vec<ExpertId> { cards.iter().flat_map(|card| card.lent(row)).collect() };
        for (layer, its) in crew().map(rows.to_vec(), of_row).into_iter().enumerate() {
            for id in its {
                let (layer, index) = (u32::try_from(layer), u32::try_from(id.0));
                let (layer, index) = (layer.expect("a layer"), index.expect("an expert"));
                lent.insert(units::ExpertId::new(layer, index));
            }
        }
        for loan in &self.loans {
            let coming = executor.copies_to(pool_of(loan.card));
            coming.for_each(|expert| lent.insert(expert));
        }
        lent
    }

    /// Whether the layer of row `row` is one that steps run once more as often as they ask.
    fn looped(&self, row: usize) -> bool {
        let layer = self.layers.get(row).and_then(Option::as_ref);
        layer.is_some_and(|layer| layer.runs.steps == LayerType::Looped)
    }

    /// `rows` and the rows of the looped layers right after them, which steps through `rows` run once more.
    pub(super) fn with_looped(&self, rows: Range<usize>) -> Range<usize> {
        let joined = self.layers.len().max(rows.end);
        let end = (rows.end..joined).find(|&row| !self.looped(row));
        rows.start..end.unwrap_or(joined)
    }

    /// Has the steps through the layers of `rows` go by a plan from now on, once all is timed that a planner
    /// goes by; gives whether they do.
    pub(super) fn go_by_plan(&mut self, rows: &Range<usize>) -> Result<bool, GpuError> {
        if self.unplanned || rows.clone().all(|row| self.looped(row)) {
            return Ok(false);
        }
        let rows = &self.with_looped(rows.clone());
        if self.disk.as_ref().is_some_and(Disk::reads_ahead) {
            tracing::trace!("no plan yet: experts are read ahead of a layer");
            return Ok(false);
        }
        let runs = self.runs_in(rows.clone());
        let told = self.told(&runs, Vec::new(), vec![Vec::new(); self.cards.len()]);
        if let Err(err) = machine_of(&told, self.sampled()) {
            tracing::trace!("no plan yet: {err}");
            return Ok(false);
        }
        self.come_to_rest()?;
        if self.moving() {
            tracing::trace!("no plan yet: experts are on their way");
            self.vacate()?;
            return Ok(false);
        }
        match self.planned(rows.clone(), runs) {
            Ok(planned) => {
                tracing::debug!("steps go by a plan");
                self.planned = Some(Box::new(planned));
            }
            Err(err) => {
                tracing::warn!("answers move no experts between places: {err}");
                self.unplanned = true;
                self.vacate()?;
            }
        }
        Ok(self.planned.is_some())
    }

    /// Waits until every copy of experts is there, and leaves what copies are still to fill of memory lent to them
    /// empty, as places of the card for a plan.
    fn come_to_rest(&mut self) -> Result<(), GpuError> {
        self.queue_trades(1, 1)?;
        for card in &self.cards {
            card.gpu.mark_copies()?.wait()?;
        }
        if let Some(disk) = &mut self.disk {
            drop(disk.queued.take());
        }
        self.arrive()?;
        self.leave_empty();
        Ok(())
    }

    /// Hands the executor its own places in memory for the experts that a step picks from disk alone, as many
    /// as a step picks of any layer of `rows`: those of the coldest experts in memory, then free ones. They hold
    /// the largest experts that memory has enough places for, whose size it gives; larger ones have to lie
    /// elsewhere.
    fn pool_up(&mut self, rows: &[usize]) -> Result<Bytes, Unplanned> {
        if self.disk.is_none() {
            self.disk = Some(self.files()?);
        }
        let routed = Arc::clone(&self.layer(*rows.first().ok_or(Unplanned::Pool)?).routed);
        let size = |&row: &usize| {
            let ids = (0..self.layer(row).routed.count()).map(ExpertId);
            ids.map(|id| self.needs((row, id))).max()
        };
        let mut sizes: Vec<Bytes> = rows.iter().filter_map(size).collect();
        sizes.sort_unstable_by_key(|&bytes| Reverse(bytes));
        sizes.dedup();
        for most in sizes {
            let (fit, larger): (Vec<usize>, Vec<usize>) =
                (rows.iter()).partition(|row| size(row).is_none_or(|bytes| bytes <= most));
            if larger.iter().any(|&row| self.any_on_disk_alone(row)) {
                break;
            }
            let layers = || fit.iter().map(|&row| self.layer(row));
            let picks = layers().map(|layer| layer.used).max().unwrap_or(0);
            let experts = layers().map(|layer| layer.routed.count()).max();
            let count = (picks * self.most_step.0 as usize).min(experts.unwrap_or(0));
            let mut held = self.coldest_in_memory(&fit, most);
            held.truncate(count);
            let fits = |home: &Home| routed.at(home).size() >= most;
            let disk = self.disk.as_ref().expect("the experts' files");
            let free = disk.free.iter().chain(&self.vacant.homes);
            if held.len() + free.filter(|home| fits(home)).count() < count {
                continue;
            }
            let disk = self.disk.as_mut().expect("the experts' files");
            let mut free = mem::take(&mut disk.free);
            free.append(&mut self.vacant.homes);
            let empty = free.extract_if(.., |home| fits(home));
            let empty = empty.take(count - held.len()).collect();
            self.vacant.homes = free;
            disk.pool = Some(Pool::new(held, empty));
            return Ok(most);
        }
        Err(Unplanned::Pool)
    }

    /// Whether only the disk holds any expert of the layer of row `row`.
    fn any_on_disk_alone(&self, row: usize) -> bool {
        let layer = self.layer(row);
        (0..layer.routed.count()).map(ExpertId).any(|id| {
            let on_card = self.cards.iter().any(|card| card.holds((row, id)));
            layer.backed[id.0] != Backed::Yes && !on_card
        })
    }

    /// The experts of the layers of `rows` in places of memory of `most` bytes or more: those that memory alone
    /// holds, then those that a card holds too for good, and last those that a card runs from lent memory, as the
    /// loan may end; each the coldest first.
    fn coldest_in_memory(&self, rows: &[usize], most: Bytes) -> Vec<Owner> {
        let experts = rows.iter().flat_map(|&row| {
            let ids = (0..self.layer(row).routed.count()).map(ExpertId);
            ids.map(move |id| (row, id))
        });
        let mut held: Vec<Owner> = experts
            .filter(|&(row, id)| {
                let layer = self.layer(row);
                let space = layer.routed.space(id);
                space.is_some_and(|space| space.size() >= most) && layer.backed[id.0] == Backed::Yes
            })
            .collect();
        held.sort_by_cached_key(|&expert| {
            let carded = self.cards.iter().any(|card| card.holds(expert));
            (self.runs_lent(expert), carded, self.heats.of(expert))
        });
        held
    }

    /// Whether `expert` lies in the executor's own places, which the plan counts as disk.
    pub(super) fn pooled(&self, expert: Owner) -> bool {
        let pool = self.disk.as_ref().and_then(|disk| disk.pool.as_ref());
        pool.is_some_and(|pool| pool.holds(expert))
    }

    /// Gives the places that a plan left to whoever moves the experts next, and the GPU the memory lent to experts
    /// that holds none.
    fn vacate(&mut self) -> Result<(), GpuError> {
        // Memory lent to the cards may be given back once the plan is over.
        (self.vacant.slots.iter_mut()).for_each(|slots| slots.retain(Place::lasts));
        for loan in &mut self.loans {
            // The loan is measured anew, as a plan lends no more.
            loan.lent.forget_room();
        }
        if let Some(disk) = &mut self.disk {
            disk.free.append(&mut self.vacant.homes);
            disk.free
                .extend(disk.pool.take().into_iter().flat_map(Pool::end));
        }
        self.give_back_empty()
    }

    /// The plan that moves nothing yet, for steps through `range`, whose runs of `rows` have experts.
    fn planned(&mut self, range: Range<usize>, rows: Vec<usize>) -> Result<Planned<'a>, Unplanned> {
        let reads = self.pool_up(&self.joined(range.clone()))?;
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
            experts: model.experts,
            sizes,
            memory,
            cards,
            ledger: Ledger::new(rows, executor?),
            later: VecDeque::new(),
            marked: (0, Vec::new()),
            coming: Vec::new(),
            landed: Vec::new(),
            planner: Beside::start(model, twice, sized(reads), self.watched.shared())?,
            by: HeatsOf::Steps,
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
            self.vacate()?;
        }
        Ok(())
    }

    /// Readies the places the cards hold for good for a read, between answers: ends the plan of steps, gives the
    /// memory lent to experts back, and has a plan move the hottest experts by the read heats there; gives whether
    /// one does.
    pub(super) fn ready(&mut self) -> Result<bool, GpuError> {
        let Some(range) = self.planned.as_ref().map(|planned| planned.range.clone()) else {
            return Ok(false);
        };
        self.end_plan()?;
        self.clear(0);
        // TODO: leave lent what the next read has no use for.
        self.give_back(Bytes(usize::MAX))?;
        if !self.go_by_plan(&range)? {
            return Ok(false);
        }
        if let Some(mut planned) = self.planned.take() {
            planned.by = HeatsOf::Reads(self.told_reads(&planned), planned.layouts());
            self.planned = Some(planned);
        }
        Ok(true)
    }

    /// What readies the layers of `planned` for a read: the time each expert saves it, or the read heats until that is
    /// known and where the places cannot hold every expert, as reads from the disk then take the most.
    fn told_reads(&self, planned: &Planned) -> Heats {
        let (rows, experts) = (planned.ledger.rows(), planned.experts);
        let places = iter::once(&planned.memory).chain(&planned.cards).flatten();
        let places: usize = places.map(|alike| alike.count.0 as usize).sum();
        let layers = rows.iter().filter_map(|&row| self.layers[row].as_ref());
        let all = layers.map(|layer| layer.routed.count()).sum();
        let saved = (places >= all).then(|| self.saved_in_reads(rows, experts));
        saved.flatten().unwrap_or_else(|| {
            let runs = |owner| rows.iter().filter(|&&row| self.owner(row) == owner).count();
            let picks = |row| self.layer(row).read_picks().0 * runs(row);
            let weight = self.read_heats.weight();
            self.read_heats.told(rows, experts, weight, picks)
        })
    }

    /// Goes on readying the places for a read; gives whether moves are left.
    pub(super) fn ready_slice(&mut self) -> Result<bool, GpuError> {
        let mut more = false;
        if self.readies() {
            self.by_plan(|planned, state| {
                more = planned.ready_slice(state)?;
                Ok(())
            })?;
        }
        Ok(more)
    }

    /// Ends readying the places for a read, the experts left where they are by then.
    pub(super) fn stop_readying(&mut self) {
        if self.readies()
            && let Some(planned) = self.planned.take()
        {
            planned.give_up(self);
        }
    }

    /// Whether a plan readies the places for a read.
    fn readies(&self) -> bool {
        (self.planned.as_ref()).is_some_and(|planned| matches!(planned.by, HeatsOf::Reads(..)))
    }

    /// Takes in what came of the plan's moves; gives whether more are on their way.
    pub(super) fn moves_on_plan(&mut self) -> Result<bool, GpuError> {
        self.by_plan(|planned, state| planned.poll(state).map(drop))?;
        let planned = self.planned.as_ref();
        Ok(planned.is_some_and(|planned| !(planned.coming.is_empty() && planned.later.is_empty())))
    }
}

impl<'a> Planned<'a> {
    /// Whether the next step may go on by it: one through the layers of `rows`, after one that came to its
    /// end.
    fn goes_on(&self, rows: &Range<usize>) -> bool {
        let executor = self.ledger.executor();
        let at_end = match executor.computing() {
            Some(computing) => computing.item == Item::Sampling,
            None => executor.awaits().is_some(),
        };
        self.range == *rows && at_end
    }

    /// Whether the experts of the layer of row `row` stay where they are.
    pub(super) fn still(&self, row: usize) -> bool {
        let layer = self.ledger.layer(row);
        layer.is_none_or(|layer| self.ledger.executor().still(layer))
    }

    /// How many moves the plan has of experts of the layer of row `row`.
    pub(super) fn moves_of(&self, row: usize) -> usize {
        let layer = self.ledger.layer(row);
        layer.map_or(0, |layer| self.ledger.executor().moves_of(layer))
    }

    /// Notes that experts left lent memory.
    pub(super) fn lent_left(&mut self) {
        self.changed = true;
    }

    /// Whether the cards' tables may be out of date beyond what the plan updates, which is told once.
    pub(super) fn take_changed(&mut self) -> bool {
        mem::take(&mut self.changed)
    }

    /// Begins a step.
    pub(super) fn begin(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        if let Some(sampled) = self.ledger.executor().computing() {
            self.tell(state, Input::Computed(sampled))?;
        }
        #[cfg(feature = "glados-program")]
        program::begins(
            self.ledger.executor(),
            self.ledger.rows(),
            |row| state.lie(row),
            state.foreseen.as_ref(),
            state.cards.iter().map(|card| card.gpu),
        );
        if let Some(cycle) = self.ledger.executor().awaits() {
            self.tell(state, Input::Token(cycle))?;
        }
        self.log.steps.0 += 1;
        self.go_to(state, Item::Begin)
    }

    /// Runs the looped layer of row `row` once more beside the item computed, once the run before ended; with
    /// none, ends that run.
    pub(super) fn again(
        &mut self,
        state: &mut State<'a>,
        row: Option<usize>,
    ) -> Result<(), GpuError> {
        if let Some(run) = self.ledger.executor().again() {
            self.tell(state, Input::Computed(run))?;
        }
        let Some(layer) = row.and_then(|row| self.ledger.layer(row)) else {
            return self.poll(state).map(drop);
        };
        self.tell(state, Input::Again(layer))?;
        while self.ledger.executor().again().is_none() {
            if !self.poll(state)? {
                thread::yield_now();
            }
        }
        Ok(())
    }

    /// Goes on to the layer of row `row`, or past the last, once the moves are done that are due by then; the
    /// copies ordered so far are queued once the layer is, as they wait only for the work before it.
    pub(super) fn enter(
        &mut self,
        state: &mut State<'a>,
        row: Option<usize>,
    ) -> Result<(), GpuError> {
        match row.map(|row| self.ledger.layer(row)) {
            Some(Some(layer)) => self.go_to(state, Item::Layer(layer))?,
            Some(None) => return Ok(()),
            None => self.go_to(state, Item::Head)?,
        }
        self.take_in_arrived(state)?;
        self.mark(state)
    }

    /// Marks where the work of each card stands, for the copies ordered so far to wait for.
    fn mark(&mut self, state: &State<'a>) -> Result<(), GpuError> {
        let (marked, marks) = &mut self.marked;
        *marked = self.later.len();
        marks.clear();
        marks.resize_with(state.cards.len(), || None);
        for (_, later) in &self.later {
            let card = later.card();
            if marks[card].is_none() {
                marks[card] = Some(state.cards[card].gpu.mark()?);
            }
        }
        Ok(())
    }

    /// Ends a step's work on the cards: the planner's next moves take over before the next step once the last
    /// are done, and it plans the ones after them meanwhile, from where those leave the experts.
    pub(super) fn end(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        self.go_to(state, Item::Sampling)?;
        self.queue_later(state)?;
        self.replan(state).map(drop)
    }

    /// Takes the planner's next moves once the last are done, and has it plan the ones after them meanwhile, from
    /// where those leave the experts; gives whether it found none to make.
    fn replan(&mut self, state: &mut State<'a>) -> Result<bool, GpuError> {
        let mut rest = false;
        let heard = self.planner.hear();
        #[cfg(feature = "glados-program")]
        if heard.is_some() {
            program::heard();
        }
        if matches!(self.by, HeatsOf::Steps) && heard.is_some() {
            state.foreseen = heard;
        }
        if self.ledger.executor().settled() {
            let planning = self.planner.planning();
            match self.planner.answer() {
                Some(moves) => {
                    // The next would be the same as long as no step changes the heats.
                    rest = !self.go_by(moves);
                    self.carry_out(state)?;
                }
                None => rest = planning && !self.planner.planning(),
            }
        }
        let (ledger, executor) = (&self.ledger, self.ledger.executor());
        let rows = ledger.rows();
        let heats = match &self.by {
            HeatsOf::Steps => state.step_heats.told(rows, self.experts),
            HeatsOf::Reads(heats, _) => heats.clone(),
        };
        self.planner.ask(|| Ask {
            told: state.told(rows, self.memory.clone(), self.cards.clone()),
            sampling: state.sampled(),
            held: executor.ahead(),
            heats,
            beside_steps: matches!(self.by, HeatsOf::Steps),
            lent: state.lent(rows, self.experts, executor),
            most: state.most_step,
        });
        Ok(rest)
    }

    /// The layouts of a readying that begins with the experts where the moves given so far leave them.
    fn layouts(&self) -> Layouts {
        let layers = u32::try_from(self.ledger.rows().len()).expect("a model's layers");
        let held = self.ledger.executor().ahead();
        Layouts::new(&held, Layers(layers), self.experts, self.cards.len())
    }

    /// Has the executor make the moves of `transition` and go by `plan` then; gives whether it takes them.
    fn go_by(&mut self, (transition, plan): (Transition, Plan)) -> bool {
        let once = transition.clone();
        if let Err(err) = self.ledger.swap(transition, plan) {
            tracing::error!("a plan is not taken: {err}");
            return false;
        }
        tracing::debug!("a plan moves {} experts", once.moves.len());
        self.log.plans.0 += 1;
        self.log.once = once;
        self.end_round();
        true
    }

    /// Ends readying where the plan taken last leads to a layout the planner was asked from before.
    fn end_round(&mut self) {
        let HeatsOf::Reads(_, layouts) = &mut self.by else {
            return;
        };
        let plans = self.log.plans;
        if let Some(before) = layouts.again(&self.ledger.executor().ahead(), plans) {
            tracing::info!(
                "readying ends as the planner's plans went round: after {} plans the experts lie as after {}",
                plans.0,
                before.0
            );
            self.planner.rest();
        }
    }

    /// Goes on with the moves where no steps run, as if they did: the planner's next ones at each step's end once the
    /// last are done; gives whether any are left.
    fn ready_slice(&mut self, state: &mut State<'a>) -> Result<bool, GpuError> {
        self.poll(state)?;
        let executor = self.ledger.executor();
        match (executor.computing(), executor.awaits()) {
            (Some(sampling), _) if sampling.item == Item::Sampling => {
                self.queue_later(state)?;
                if self.replan(state)? {
                    return Ok(false);
                }
                // The next moves start from the end of a step, so the steps wait for the planner.
                if self.ledger.executor().settled() && self.planner.planning() {
                    return Ok(true);
                }
                self.tell(state, Input::Computed(sampling))?;
            }
            (Some(done), _) => self.tell(state, Input::Computed(done))?,
            (None, Some(cycle)) => self.tell(state, Input::Token(cycle))?,
            (None, None) => thread::yield_now(),
        }
        Ok(true)
    }

    /// Makes the moves that are left, as if steps went on.
    fn finish(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        loop {
            let arrived = self.poll(state)?;
            let executor = self.ledger.executor();
            if let Some(done) = executor.computing() {
                self.tell(state, Input::Computed(done))?;
            } else if let Some(cycle) = executor.awaits() {
                if !executor.settled() {
                    self.tell(state, Input::Token(cycle))?;
                } else if self.coming.is_empty() && self.later.is_empty() {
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
        if let Err(err) = self.queue_later(state) {
            tracing::warn!("copies of a plan that ends are not queued: {err}");
        }
        for (_, later) in mem::take(&mut self.later) {
            match later {
                Later::Up { card, expert, .. } => {
                    let place = state.free_slot(card, expert);
                    state.vacant.slots[card].push(place);
                }
                Later::Down { home, .. } => state.vacant.homes.push(home),
            }
        }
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
        if let Err(err) = state.vacate() {
            tracing::warn!("memory lent to experts that holds none stays lent: {err}");
        }
    }

    /// Goes on to `item` of the step, the ones before it done, and waits for the moves due by its start.
    fn go_to(&mut self, state: &mut State<'a>, item: Item) -> Result<(), GpuError> {
        let mut wait = None;
        loop {
            match self.ledger.executor().computing() {
                Some(computing) if computing.item == item => break,
                Some(done) => self.tell(state, Input::Computed(done))?,
                None => {
                    let moving = self.ledger.moving();
                    assert!(moving, "{item:?} waits for a move that never comes");
                    if wait.is_none() {
                        let missing = self.missing();
                        let expert = missing.map(|(expert, _)| self.ledger.owner(expert));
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
            let took = since.elapsed();
            self.log.waited(item, took, missing);
            state.watched.waited(took);
            #[cfg(feature = "glados-program")]
            program::waited(item, since, missing.map(|(expert, _)| expert));
        }
        Ok(())
    }

    /// The first move that the step waits for.
    fn missing(&self) -> Option<(units::ExpertId, Action)> {
        let executor = self.ledger.executor();
        let missing = executor.missing()?;
        let action = executor.action(missing.instance)?;
        Some((missing.expert, *action))
    }

    /// Where things stand by the plan: the places it has taken and the copies its queues run, with
    /// `reading` reads from disk under way.
    pub(super) fn now(&self, reading: MoveCount) -> Now {
        let executor = self.ledger.executor();
        let machine = executor.machine();
        let taken = machine
            .pool_ids()
            .map(|(pool, _)| executor.taken(pool).collect());
        let running = machine.lane_ids();
        let running = running.map(|(lane, _)| MoveCount(u64::from(executor.running(lane))));
        Now {
            taken: taken.collect(),
            running: running.collect(),
            reading,
        }
    }

    /// What the page shows of the plan and of the steps so far, with the experts on `cards`.
    pub(super) fn told(&self, cards: &[Ordinal]) -> Planning {
        let plan = self.ledger.executor().plan();
        self.log.told(plan, self.ledger.rows(), cards)
    }

    /// Takes in the copies and reads that are there by now; gives whether one was.
    pub(super) fn poll(&mut self, state: &mut State<'a>) -> Result<bool, GpuError> {
        self.queue_later(state)?;
        let any = self.take_in_arrived(state)?;
        self.queue_later(state)?;
        Ok(any)
    }

    /// Takes in the copies and reads that are there by now, and carries out what comes of them; gives whether
    /// one was.
    fn take_in_arrived(&mut self, state: &mut State<'a>) -> Result<bool, GpuError> {
        let captures = state.cards.iter().any(|card| card.gpu.is_capturing());
        debug_assert!(!captures, "copies go on queues that a capture leaves out");
        let mut any = false;
        self.ledger.retry_late();
        self.carry_out(state)?;
        let mut at = 0;
        while let Some((_, coming)) = self.coming.get_mut(at) {
            if self.ledger.runs(coming.expert()) || !coming.done()? {
                at += 1;
                continue;
            }
            let (instance, coming) = self.coming.remove(at);
            self.take_in(state, coming);
            self.ledger.arrived(instance, state.watched.counts());
            self.carry_out(state)?;
            any = true;
        }
        Ok(any)
    }

    /// Queues the copies whose places the orders took, in their order, each after the work queued before it was
    /// ordered: the marked after their card's marker, the others after all work so far.
    fn queue_later(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        if self.later.is_empty() {
            return Ok(());
        }
        let (mut before, marks) = mem::take(&mut self.marked);
        let mut waits = vec![Waiting::Not; state.cards.len()];
        while let Some((instance, later)) = self.later.pop_front() {
            let card = later.card();
            let gpu = state.cards[card].gpu;
            let marker = marks
                .get(card)
                .and_then(Option::as_ref)
                .filter(|_| before > 0);
            before = before.saturating_sub(1);
            match marker {
                Some(marker) if waits[card] == Waiting::Not => {
                    gpu.copies_wait_for(marker)?;
                    waits[card] = Waiting::Marked;
                }
                None if waits[card] != Waiting::All => {
                    gpu.copies_wait_for_work()?;
                    waits[card] = Waiting::All;
                }
                Some(_) | None => {}
            }
            // TODO: hold a later card's next matrix while the CPU and an earlier link are busy: 0.16 ms less of a drafted DeepSeek pass of 38, 0.06 more where memory serves all three (replayed).
            let bytes = state.needs(later.expert());
            state.copied.0 += bytes.0;
            #[cfg(feature = "glados-program")]
            let way = later.way();
            let now = Instant::now();
            let queue = || match later {
                Later::Up { card, expert, slot } => {
                    state.cards[card].link.queued(bytes, now);
                    let copy = Box::new(state.queue_in(card, expert, &slot, After::Queued)?);
                    let copied = Copied::queued(state.cards[card].gpu)?;
                    Ok::<_, GpuError>(Coming::Up {
                        card,
                        expert,
                        copied,
                        copy,
                    })
                }
                Later::Down { card, expert, home } => {
                    state.cards[card].link.queued_back(bytes, now);
                    let returning = state.send_back(card, expert, home, After::Queued)?;
                    Ok(Coming::Down(returning))
                }
            };
            #[cfg(feature = "glados-program")]
            let coming = program::copies(gpu, instance, way, bytes, queue)?;
            #[cfg(not(feature = "glados-program"))]
            let coming = queue()?;
            self.coming.push((instance, coming));
        }
        Ok(())
    }

    /// Takes in what came.
    fn take_in(&mut self, state: &mut State<'a>, coming: Coming<'a>) {
        match coming {
            Coming::Up {
                card, expert, copy, ..
            } => self.landed.push(Landed { card, expert, copy }),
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

    /// Tells the executor of `input`, and carries out what comes of it.
    fn tell(&mut self, state: &mut State<'a>, input: Input) -> Result<(), GpuError> {
        self.ledger.tell(input);
        self.carry_out(state)
    }

    /// Carries out the ledger's orders.
    fn carry_out(&mut self, state: &mut State<'a>) -> Result<(), GpuError> {
        loop {
            let lent = |card: usize, expert| state.cards[card].holds(expert);
            let Some(order) = self.ledger.next(lent, state.watched.counts()) else {
                return Ok(());
            };
            self.order(state, order)?;
        }
    }

    /// Carries out `order`.
    fn order(&mut self, state: &mut State<'a>, order: Order) -> Result<(), GpuError> {
        match order {
            Order::FreeLent { card, expert } => drop(state.free_slot(card, expert)),
            Order::Up {
                instance,
                card,
                expert,
                size,
            } => {
                let place = self.slot(state, card, size);
                let slot = state.hold_in(card, expert, place);
                self.later
                    .push_back((instance, Later::Up { card, expert, slot }));
            }
            Order::Down {
                instance,
                card,
                expert,
                size,
            } => {
                let home = self.home(state, size);
                self.later
                    .push_back((instance, Later::Down { card, expert, home }));
            }
            Order::Read {
                instance,
                expert,
                size,
            } => {
                let home = self.home(state, size);
                #[cfg(feature = "glados-program")]
                program::reads(instance, sized(state.needs(expert)));
                let coming = Self::read(state, expert, home)?;
                self.coming.push((instance, coming));
            }
            Order::Put { card, expert } => {
                let at = (self.landed.iter())
                    .position(|landed| (landed.card, landed.expert) == (card, expert));
                self.landed
                    .swap_remove(at.expect("a copy that came"))
                    .put(state);
            }
            Order::Free {
                card: Some(card),
                expert,
            } => {
                self.landed
                    .retain(|landed| (landed.card, landed.expert) != (card, expert));
                let place = state.free_slot(card, expert);
                state.vacant.slots[card].push(place);
            }
            Order::Free { card: None, expert } => {
                let home = state.free_home(expert);
                state.vacant.homes.push(home);
            }
            Order::Table { card, row } => state.cards[card].ready(row)?,
        }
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
        let routed = Arc::clone(&state.layer(self.ledger.rows()[0]).routed);
        let homes = &mut state.vacant.homes;
        let alike = |home: &Home| self.sizes.in_memory(routed.at(home).size()) == Some(size);
        let at = homes.iter().position(alike);
        homes.swap_remove(at.expect("a vacant place of the size planned"))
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
