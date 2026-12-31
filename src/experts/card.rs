//! A GPU as a place for experts: copies of them in slots of its memory, which hotter ones take over.

use crate::experts::costs::{Alike, CardLanes, Link, Rate, Runs, Trips, told};
use crate::experts::heat::Heat;
use crate::experts::places::contents::{Lying, Slots};
use crate::experts::table::Table;
use crate::experts::{Copies, Expert, ExpertId, Owner};
use crate::gpu::{Buffer, Bytes, CopyMemory, Gpu, GpuError, Marker, Slot};
use crate::rows::RowKernels;
use crate::stats::Took;
use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::ops::RangeBounds;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::units::StepTokens;
use yas_plan::{live, machine};

/// Whether memory holds an expert that lies on a card too, so that another may take its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backed {
    Yes,
    /// A [`Trade`](super::places::Trade) takes it there.
    Soon,
    No,
}

/// A place for an expert on a card.
#[derive(Debug)]
pub(super) struct Place {
    slot: Slot,
    /// Whether the slot is the card's for good, not lent to it between long passes.
    lasts: bool,
}

impl Place {
    /// The bytes of its slot.
    pub(super) fn size(&self) -> Bytes {
        self.slot.size()
    }

    /// Whether it is the card's for good.
    pub(super) fn lasts(&self) -> bool {
        self.lasts
    }

    /// A place in `slot` of memory lent to the card.
    pub(super) fn lent(slot: Slot) -> Self {
        Self { slot, lasts: false }
    }
}

/// A copy of an expert on a card.
#[derive(Debug)]
struct Kept {
    place: Place,
    /// Whether the copy is still on its way.
    arriving: bool,
}

/// Copies between memory and a card, waited for where they drop before they are done, as the
/// memory they read or write goes with the experts' places.
#[derive(Debug)]
pub(super) struct Copied(Option<Marker>);

impl Copied {
    /// The copies queued on `gpu` so far.
    pub(super) fn queued(gpu: &Gpu) -> Result<Self, GpuError> {
        Ok(Self(Some(gpu.mark_copies()?)))
    }

    /// Whether they are done.
    pub(super) fn done(&mut self) -> Result<bool, GpuError> {
        let done = self.0.as_ref().map_or(Ok(true), Marker::reached)?;
        if done {
            self.0 = None;
        }
        Ok(done)
    }
}

impl Drop for Copied {
    fn drop(&mut self) {
        if let Some(marker) = &self.0 {
            marker.wait().ok();
        }
    }
}

/// Copies on their way into slots, or filling a memory.
#[derive(Debug)]
pub(super) struct Arriving<'a> {
    copies: Vec<(Owner, Expert<'a>)>,
    /// Whether they fill a memory, which later copies would wait behind.
    fills: bool,
    /// Reached once the copies are done.
    copied: Copied,
}

/// Copies in use, each by a heat its expert had, by the bytes of their slots.
#[derive(Debug, Default)]
struct Coldest(BTreeMap<Bytes, BTreeSet<(Heat, Owner)>>);

impl Coldest {
    fn list(&mut self, size: Bytes, heat: Heat, expert: Owner) {
        self.0.entry(size).or_default().insert((heat, expert));
    }

    /// Takes the coldest copy in a slot of one of `sizes`; `heat` gives each copy's heat by now, none
    /// for one that left the list.
    fn take(
        &mut self,
        sizes: impl RangeBounds<Bytes>,
        heat: impl Fn(Owner, Bytes) -> Option<Heat>,
    ) -> Option<(Heat, Owner, Bytes)> {
        let first = |size: Bytes, list: &mut BTreeSet<(Heat, Owner)>| {
            loop {
                let &(had, expert) = list.first()?;
                match heat(expert, size) {
                    Some(now) if now <= had => return Some((had, expert, size)),
                    now => {
                        list.pop_first();
                        list.extend(now.map(|now| (now, expert)));
                    }
                }
            }
        };
        let sizes = self.0.range_mut(sizes);
        let coldest = sizes.filter_map(|(&size, list)| first(size, list));
        let (had, expert, size) = coldest.min()?;
        self.0.get_mut(&size)?.remove(&(had, expert));
        Some((had, expert, size))
    }
}

/// A layer's experts on a card as the GPU picks among them by itself.
#[derive(Debug, Default)]
enum Tabled {
    /// No table was made of the copies in use.
    #[default]
    Changed,
    /// The GPU runs them only as the host names them.
    Without,
    With(Box<Table>),
}

impl Tabled {
    /// Lets go of the copy of expert `id`, as the one in use changed.
    fn let_go(&mut self, id: ExpertId) {
        match self {
            Self::With(table) => table.let_go(id),
            Self::Changed | Self::Without => *self = Self::Changed,
        }
    }
}

/// A GPU that holds copies of experts and runs them.
#[derive(Debug)]
pub(crate) struct Card<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) kernels: RowKernels<'a>,
    /// Each layer's copies in use, by its row.
    layers: Vec<Copies<'a>>,
    /// Each layer's copies, in use or on their way, by their experts.
    kept: Vec<Vec<Option<Kept>>>,
    /// The slots it has for good, which the load makes.
    slots: Slots,
    /// The copies in use of experts that memory holds too, and those of the others.
    backed: Coldest,
    alone: Coldest,
    arriving: Vec<Arriving<'a>>,
    pub(super) link: Link,
    /// Its runs of the experts it holds, in passes of many tokens and in steps.
    passes: Runs,
    steps: Runs,
    /// The most tokens of a pass that is a step.
    most_step: StepTokens,
    /// Each layer's table, by its row, and the zeros that stand in them for experts elsewhere.
    tables: Vec<Tabled>,
    gap: Option<Arc<Buffer<u8>>>,
    /// The times that bringing a table up to date took the host, in seconds.
    updates: Rate,
    trips: Trips,
}

impl<'a> Card<'a> {
    /// `gpu`, without copies yet.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load the kernels.
    pub(super) fn new(gpu: &'a Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            gpu,
            kernels: RowKernels::new(gpu)?,
            layers: Vec::new(),
            kept: Vec::new(),
            slots: Slots::default(),
            backed: Coldest::default(),
            alone: Coldest::default(),
            arriving: Vec::new(),
            link: Link::default(),
            passes: Runs::of(gpu.ordinal()),
            steps: Runs::of(gpu.ordinal()),
            most_step: StepTokens::ONE,
            tables: Vec::new(),
            gap: None,
            updates: Rate::default(),
            trips: Trips::default(),
        })
    }

    /// Takes in the layer of row `row`, of `experts` experts.
    pub(super) fn join(&mut self, row: usize, experts: usize) {
        if self.layers.len() <= row {
            self.layers.resize_with(row + 1, || Copies::none(0));
            self.kept.resize_with(row + 1, Vec::new);
            self.tables.resize_with(row + 1, Tabled::default);
        }
        self.layers[row] = Copies::none(experts);
        self.kept[row] = (0..experts).map(|_| None).collect();
    }

    /// Has passes of up to `most` tokens count as steps.
    pub(super) fn steps_of_up_to(&mut self, most: StepTokens) {
        self.most_step = most;
    }

    /// Its runs of the experts it holds in passes of `tokens` tokens.
    pub(super) fn timings(&self, tokens: usize) -> &Runs {
        if tokens > self.most_step.0 as usize {
            &self.passes
        } else {
            &self.steps
        }
    }

    /// How long its run of `bytes` of experts takes in a pass of `tokens` tokens, once timed.
    pub(super) fn takes(&self, tokens: usize, bytes: Bytes) -> Option<Duration> {
        self.timings(tokens).prices.takes(bytes)
    }

    /// Learns what a layer's trip to it takes from a step of `tokens` tokens that waited `waited` for its run of
    /// `bytes` of experts, once such a run was timed.
    pub(super) fn came_back(&self, tokens: usize, bytes: Bytes, waited: Duration) {
        if tokens <= self.most_step.0 as usize
            && let Some(ran) = self.takes(tokens, bytes)
        {
            self.trips.push(waited, ran);
        }
    }

    /// Whether its runs of `bytes` of experts in passes of `tokens` tokens have a price of their own.
    pub(super) fn prices(&self, tokens: usize, bytes: Bytes) -> bool {
        self.timings(tokens).prices.has(bytes)
    }

    /// Whether its runs of experts in steps have a price.
    pub(super) fn times_steps(&self) -> bool {
        self.steps.prices.any()
    }

    /// Learns what its runs timed took, once they are done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when one failed.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        self.passes.learn()?;
        self.steps.learn()
    }

    /// What a layer's trip to it took by its own runs, once enough were timed.
    pub(super) fn trip(&self) -> Option<Took> {
        self.trips.took()
    }

    /// The room for experts in its slots and the `lent` memory, and how fast its copies and its runs of
    /// them went of late, with the `trip` there.
    pub(super) fn lanes(&self, lent: Bytes, trip: Option<Took>) -> CardLanes {
        let runs = [&self.passes.prices, &self.steps.prices];
        let kept = || self.kept.iter().flatten().flatten();
        let places = Alike::of(kept().map(|kept| kept.place.slot.size()));
        let slots = kept().filter(|kept| kept.place.lasts);
        let room = Bytes(slots.map(|kept| kept.place.slot.size().0).sum());
        CardLanes::of(
            self.gpu.ordinal(),
            &self.link,
            runs,
            [room, lent],
            places,
            self.tabled(),
            trip,
        )
    }

    /// How many layers' experts it picks by tables, and the times of their updates.
    fn tabled(&self) -> (usize, &Rate) {
        let with = |table: &&Tabled| matches!(table, Tabled::With(_));
        (self.tables.iter().filter(with).count(), &self.updates)
    }

    /// The card as a planner takes it, which has `places` for the experts planned.
    pub(super) fn told(&self, places: Vec<machine::Alike>, trip: Option<Took>) -> live::Card {
        let steps = &self.steps.prices;
        let (gpu, tabled) = (self.gpu.ordinal(), self.tabled());
        told::card(gpu, places, &self.link, steps, tabled, trip)
    }

    /// The copies in use of the layer of row `row`.
    pub(super) fn copies(&self, row: usize) -> &Copies<'a> {
        &self.layers[row]
    }

    /// Brings the table of the layer of row `row` up to its copies in use.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub(super) fn ready(&mut self, row: usize) -> Result<(), GpuError> {
        let (copies, gap) = (&self.layers[row], &mut self.gap);
        let ready = match &mut self.tables[row] {
            Tabled::With(table) if table.is_whole() => true,
            Tabled::With(table) => {
                let began = Instant::now();
                let mended = table.mend(self.gpu, copies, gap)?;
                if mended {
                    self.updates.push(began.elapsed().as_secs_f64());
                }
                mended
            }
            Tabled::Without => true,
            Tabled::Changed => false,
        };
        if !ready {
            let table = Table::of(self.gpu, copies, gap)?;
            self.tables[row] = table.map_or(Tabled::Without, |table| Tabled::With(Box::new(table)));
        }
        Ok(())
    }

    /// Brings a table up to date that no expert changed, where none was timed since `since`; gives whether
    /// it timed one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take it.
    pub(super) fn update_unchanged(&mut self, since: Instant) -> Result<bool, GpuError> {
        let rows = 0..self.tables.len();
        let expert = |row: usize| {
            self.table(row)?;
            let in_use = self.layers[row].experts.iter().position(Option::is_some)?;
            Some((row, ExpertId(in_use)))
        };
        let Some((row, id)) = rows.filter(|_| self.updates.stale(since)).find_map(expert) else {
            return Ok(false);
        };
        let began = Instant::now();
        self.tables[row].let_go(id);
        self.ready(row)?;
        Ok(self.updates.last() >= Some(began))
    }

    /// The table of the layer of row `row`, once readied, where the GPU can pick among its experts.
    pub(super) fn table(&self, row: usize) -> Option<&Table> {
        match &self.tables[row] {
            Tabled::With(table) => Some(table)
                .filter(|table| table.is_whole())
                .map(|table| &**table),
            Tabled::Changed | Tabled::Without => None,
        }
    }

    /// Whether a copy of `expert` is here or on its way.
    pub(super) fn holds(&self, (row, id): Owner) -> bool {
        self.kept[row][id.0].is_some()
    }

    /// How the copy of `expert` lies here, in use or on its way, if one does.
    pub(super) fn lying(&self, (row, id): Owner) -> Option<Lying> {
        let kept = self.kept[row][id.0].as_ref()?;
        Some(if kept.place.lasts {
            Lying::Fixed
        } else {
            Lying::Lent
        })
    }

    /// The slots it has for good.
    pub(super) fn slots(&self) -> Slots {
        self.slots
    }

    /// Whether a copy of `expert` is in use here.
    pub(super) fn runs(&self, (row, id): Owner) -> bool {
        self.layers[row].get(id).is_some()
    }

    /// Whether `expert` runs here from a slot that is the card's for good.
    pub(super) fn runs_for_good(&self, (row, id): Owner) -> bool {
        (self.kept[row][id.0].as_ref()).is_some_and(|kept| kept.place.lasts && !kept.arriving)
    }

    /// The experts of the layer of row `row` that run here from memory lent to the card.
    pub(super) fn lent(&self, row: usize) -> impl Iterator<Item = ExpertId> {
        let slots = self.kept[row].iter().zip(&self.layers[row].experts);
        let lent = slots.enumerate().filter(|(_, (kept, copy))| {
            let lasts = |kept: &Kept| kept.place.lasts && !kept.arriving;
            copy.is_some() && !kept.as_ref().is_some_and(lasts)
        });
        lent.map(|(id, _)| ExpertId(id))
    }

    /// Whether an expert of the layer of row `row` lies here in STQ.
    pub(super) fn any_in_stq(&self, row: usize) -> bool {
        let mut here = self.layers[row].experts.iter().flatten();
        here.any(|expert| expert.is_in_stq(self.gpu))
    }

    /// An expert that runs here, if any does.
    pub(super) fn any(&self) -> Option<Owner> {
        let mut layers = self.layers.iter().enumerate();
        layers.find_map(|(row, copies)| {
            let id = copies.experts.iter().position(Option::is_some)?;
            Some((row, ExpertId(id)))
        })
    }

    /// The size of the slot that holds `expert`, if one does.
    pub(super) fn size_of(&self, (row, id): Owner) -> Option<Bytes> {
        Some(self.kept[row][id.0].as_ref()?.place.slot.size())
    }

    /// Holds `copy` of `expert` in `slot`, a new one of the card's for good, in use at once.
    pub(super) fn put(&mut self, (row, id): Owner, slot: Slot, copy: Expert<'a>) {
        self.slots.count.0 += 1;
        self.slots.bytes.0 += slot.size().0;
        self.kept[row][id.0] = Some(Kept {
            place: Place { slot, lasts: true },
            arriving: false,
        });
        self.layers[row].put(id, copy);
        self.tables[row].let_go(id);
    }

    /// Lists the copy of `expert` in use, as hot as `heat` here, by whether it is `backed`.
    pub(super) fn list(&mut self, expert: Owner, heat: Heat, backed: Backed) {
        let Some(kept) = &self.kept[expert.0][expert.1.0] else {
            return;
        };
        let size = kept.place.slot.size();
        match backed {
            Backed::Yes => self.backed.list(size, heat, expert),
            Backed::No | Backed::Soon => self.alone.list(size, heat, expert),
        }
    }

    /// Takes the coldest copy in use out of its list, of those whose experts memory holds, with
    /// [`Backed::Yes`], or of the others, in slots of one of `sizes`; `heat` is how hot an expert is
    /// here, `now` whether memory holds it.
    pub(super) fn take_coldest(
        &mut self,
        backed: Backed,
        sizes: impl RangeBounds<Bytes>,
        heat: impl Fn(Owner) -> Heat,
        now: impl Fn(Owner) -> Backed,
    ) -> Option<(Heat, Owner)> {
        let kept = &self.kept;
        let listed = |(row, id): Owner, size: Bytes| {
            let here = kept[row][id.0].as_ref();
            let here = here.is_some_and(|kept| !kept.arriving && kept.place.slot.size() == size);
            (here && (now((row, id)) == Backed::Yes) == (backed == Backed::Yes))
                .then(|| heat((row, id)))
        };
        let list = match backed {
            Backed::Yes => &mut self.backed,
            Backed::No | Backed::Soon => &mut self.alone,
        };
        let (heat, expert, _) = list.take(sizes, listed)?;
        Some((heat, expert))
    }

    /// The copies listed as of experts that memory holds too, each at least once.
    pub(super) fn backed(&self) -> impl Iterator<Item = Owner> {
        (self.backed.0.values().flatten()).map(|&(_, expert)| expert)
    }

    /// Whether a copy in use in a slot of `size` or more is listed as colder than `heat`.
    pub(super) fn colder(&self, size: Bytes, heat: Heat) -> bool {
        let lists = (self.backed.0.range(size..)).chain(self.alone.0.range(size..));
        lists
            .filter_map(|(_, list)| list.first())
            .any(|&(coldest, _)| coldest < heat)
    }

    /// The sizes of its slots for good, each once.
    pub(super) fn sizes(&self) -> Vec<Bytes> {
        let sizes = self.backed.0.keys().chain(self.alone.0.keys());
        sizes
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Lets go of the copy of `expert` in use; gives its place.
    pub(super) fn free(&mut self, (row, id): Owner) -> Place {
        self.layers[row].take(id);
        self.tables[row].let_go(id);
        let kept = self.kept[row][id.0].take();
        kept.expect("a copy in use").place
    }

    /// Gives `expert`, whose copy is on its way, the free `place`; gives its slot.
    pub(super) fn hold(&mut self, (row, id): Owner, place: Place) -> Slot {
        let slot = place.slot.clone();
        self.kept[row][id.0] = Some(Kept {
            place,
            arriving: true,
        });
        slot
    }

    /// Notes `copy` of `expert` on its way into memory lent to the card.
    pub(super) fn lend(&mut self, (row, id): Owner, copy: &Expert<'a>) {
        let matrices = copy.matrices_on(self.gpu).expect("a copy on the GPU");
        self.kept[row][id.0] = Some(Kept {
            place: Place {
                slot: Slot::of(matrices.each()),
                lasts: false,
            },
            arriving: true,
        });
    }

    /// Waits for `copies`, queued so far, to arrive; they fill a memory when `fills`.
    pub(super) fn expect(
        &mut self,
        copies: Vec<(Owner, Expert<'a>)>,
        fills: bool,
    ) -> Result<(), GpuError> {
        if !copies.is_empty() {
            self.arriving.push(Arriving {
                copies,
                fills,
                copied: Copied::queued(self.gpu)?,
            });
        }
        Ok(())
    }

    /// Puts the copies that are done in use; gives their experts.
    pub(super) fn arrive(&mut self) -> Result<Vec<Owner>, GpuError> {
        let (mut waiting, mut arrived) = (Vec::new(), Vec::new());
        for mut arriving in mem::take(&mut self.arriving) {
            if !arriving.copied.done()? {
                waiting.push(arriving);
                continue;
            }
            for (expert, copy) in arriving.copies {
                self.land(expert, copy);
                arrived.push(expert);
            }
        }
        self.arriving = waiting;
        Ok(arrived)
    }

    /// Puts `copy` of `expert`, which is done, in use.
    pub(super) fn land(&mut self, (row, id): Owner, copy: Expert<'a>) {
        let kept = self.kept[row][id.0].as_mut();
        kept.expect("a copy on its way").arriving = false;
        self.layers[row].put(id, copy);
        self.tables[row].let_go(id);
    }

    /// How many copies are on their way.
    pub(super) fn arriving(&self) -> usize {
        self.arriving
            .iter()
            .map(|arriving| arriving.copies.len())
            .sum()
    }

    /// Whether copies that fill a memory are on their way, which later copies would wait behind.
    pub(super) fn filling(&self) -> bool {
        self.arriving.iter().any(|arriving| arriving.fills)
    }

    /// The experts whose copies lie in `memory`, lent to the card.
    pub(super) fn lent_in(&self, memory: &CopyMemory) -> impl Iterator<Item = Owner> {
        let layers = self.kept.iter().enumerate();
        layers.flat_map(move |(row, layer)| {
            let lies = |kept: &Option<Kept>| {
                kept.as_ref()
                    .is_some_and(|kept| kept.place.slot.lies_in(memory))
            };
            let here = layer.iter().enumerate().filter(move |(_, kept)| lies(kept));
            here.map(move |(id, _)| (row, ExpertId(id)))
        })
    }

    /// Lets go of the copies in `memories`, lent to the card; gives their experts.
    pub(super) fn leave(&mut self, memories: &[&CopyMemory]) -> Vec<Owner> {
        let goes = |kept: &mut Kept| {
            memories
                .iter()
                .any(|memory| kept.place.slot.lies_in(memory))
        };
        let kept = &mut self.kept;
        let layers = self.layers.iter_mut().zip(&mut self.tables);
        let mut left = Vec::new();
        for (row, (layer, (copies, table))) in kept.iter_mut().zip(layers).enumerate() {
            for (id, kept) in layer.iter_mut().enumerate() {
                if kept.take_if(goes).is_none() {
                    continue;
                }
                left.push((row, ExpertId(id)));
                if copies.take(ExpertId(id)).is_some() {
                    table.let_go(ExpertId(id));
                }
            }
        }
        for arriving in &mut self.arriving {
            (arriving.copies).retain(|((row, id), _)| kept[*row][id.0].is_some());
        }
        self.arriving.retain(|arriving| !arriving.copies.is_empty());
        left
    }
}
