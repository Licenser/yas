//! What the passes through the layers and the polls between answers come to while a page watches GLADOS's
//! work, told to its watch as each ends.

#[cfg(test)]
mod tests;

use super::{Held, Places, State};
use crate::experts::card::{Backed, Place};
use crate::experts::costs::told::sized;
use crate::experts::routed::Routed;
use crate::experts::{Copies, ExpertId, Owner};
use crate::gpu::{Bytes, GpuError};
use crate::matrix::Space;
use crate::stats::glados::Watch;
use crate::tokens::TokenCount;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{fmt, mem};
use yas_plan::flow::{By, Flows, Now, Shown};
use yas_plan::live::{CPU, device_of, machine_to_view, names, up_of};
use yas_plan::machine::Alike;
use yas_plan::plan::Item;
use yas_plan::units::{self, DeviceId, LaneId, MoveCount, PlaceCount, Seconds};

/// Where the watch's time stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Span {
    /// Counts nothing: the pass under way began unwatched, an answer is to begin, or the polls between answers ended.
    #[default]
    Quiet,
    /// Counts what comes to pass since then, in a pass or in polls between answers.
    Since(Instant),
    /// A pass or poll a page watched ended then.
    Ended(Instant),
}

/// The watch, and what the pass under way comes to where a page watched as it began.
#[derive(Default)]
pub(super) struct Watched {
    watch: Option<Arc<Watch>>,
    span: Span,
    /// What the pass under way waited for moves.
    waited: Duration,
    /// What the passes came to since the watch last took it.
    flows: Flows,
    /// Where the experts lay when the watch was last told of the machine without a plan, and when that was.
    unplanned: Option<(Instant, Now)>,
}

/// How long the watch goes by one description of the machine without a plan: a page asks about once a second.
const DESCRIBED: Duration = Duration::from_secs(1);

impl fmt::Debug for Watched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Watched")
            .field("span", &self.span)
            .field("flows", &self.flows)
            .finish_non_exhaustive()
    }
}

impl Watched {
    /// The watch, where the places have one.
    pub(super) fn shared(&self) -> Option<Arc<Watch>> {
        self.watch.clone()
    }

    /// Whether a page watches now.
    fn watched(&self) -> bool {
        self.watch.as_deref().is_some_and(Watch::watched)
    }

    /// Begins an answer, whose first pass counts from its own start and reads its prompt.
    pub(super) fn answers(&mut self) {
        self.span = Span::Quiet;
        self.reads(true);
    }

    /// Ends the answer under way.
    pub(super) fn answered(&self) {
        self.reads(false);
    }

    fn reads(&self, reading: bool) {
        if let Some(watch) = &self.watch {
            watch.reads(reading);
        }
    }

    /// Counts `tokens` that the answer under way went on from, which took `time` from the ones before.
    pub(super) fn wrote(&mut self, tokens: TokenCount, time: Duration) {
        self.reads(false);
        if self.watched() {
            let tokens = units::TokenCount(u64::from(tokens.0));
            self.flows.wrote(tokens, Seconds(time.as_secs_f64()));
        }
    }

    /// Begins a pass or a poll between answers, which counts what it comes to where a page watches: from where the
    /// last one watched ended, as the host waits there for the cards' work.
    pub(super) fn begin(&mut self) {
        self.span = match self.span {
            _ if !self.watched() => Span::Quiet,
            Span::Ended(at) => Span::Since(at),
            Span::Quiet | Span::Since(_) => Span::Since(Instant::now()),
        };
    }

    /// Ends the polls between answers once `moving` tells that no move is on its way: the next counts from its
    /// own start.
    fn polled(&mut self, moving: bool) {
        if !moving {
            self.span = Span::Quiet;
        }
    }

    /// Whether the pass under way counts what it comes to.
    pub(super) fn counting(&self) -> bool {
        matches!(self.span, Span::Since(_))
    }

    /// Where the pass under way counts what it comes to, while a page watches.
    pub(super) fn counts(&mut self) -> Option<&mut Flows> {
        self.counting().then_some(&mut self.flows)
    }

    /// Counts that the pass under way waited `took` for moves.
    pub(super) fn waited(&mut self, took: Duration) {
        if self.counting() {
            self.waited += took;
        }
    }

    /// Counts what the experts of a layer ran: each card's that went over `over`, by place, and the host's
    /// that went over the bytes of `host` and took its time. In a long pass, whose tokens cost less than a step's,
    /// `long` tells what a card's take by its times of such passes, once it has any.
    pub(super) fn count_ran(
        &mut self,
        over: &[Bytes],
        host: Option<(Bytes, Duration)>,
        long: Option<&dyn Fn(usize, Bytes) -> Option<Duration>>,
    ) {
        let Some(counts) = self.counts() else {
            return;
        };
        let cards = over.iter().enumerate().filter(|(_, bytes)| bytes.0 > 0);
        for (card, &bytes) in cards {
            let device = device_of(card);
            match long {
                Some(takes) => counts.priced(
                    device,
                    takes(card, bytes)
                        .map_or(Seconds::UNMEASURED, |took| Seconds(took.as_secs_f64())),
                ),
                None => counts.ran(device, sized(bytes), None),
            }
        }
        if let Some((bytes, took)) = host {
            counts.ran(CPU, sized(bytes), Some(Seconds(took.as_secs_f64())));
        }
    }

    /// Counts the copies `copies` of the experts of `routed`, the layer of row `row`, ahead of it to card
    /// `card`.
    pub(super) fn count_ahead(
        &mut self,
        card: usize,
        row: usize,
        routed: &Routed,
        copies: &Copies,
    ) {
        if self.counting() {
            let ids = (0..routed.count()).map(ExpertId);
            let ids = ids.filter(|&id| copies.get(id).is_some());
            self.count_copies(card, row, routed, ids);
        }
    }

    /// Counts the copies of the experts `ids` of `routed`, the layer of row `row`, to card `card` for the
    /// passes' picks.
    pub(super) fn count_copies(
        &mut self,
        card: usize,
        row: usize,
        routed: &Routed,
        ids: impl IntoIterator<Item = ExpertId>,
    ) {
        let Some(counts) = self.counts() else {
            return;
        };
        for id in ids {
            counts.arrived(shown((row, id), up_of(card), By::Picks, routed.apart(id)));
        }
    }

    /// Ends the pass under way, a step where `step`, and tells the watch what it came to and where things
    /// stand as `now` says, where a page watched as it began.
    fn end(&mut self, step: bool, now: impl FnOnce() -> Option<Now>) {
        let (Span::Since(began), Some(watch)) = (self.span, &self.watch) else {
            return;
        };
        let at = Instant::now();
        let time = Seconds(at.saturating_duration_since(began).as_secs_f64());
        let waited = Seconds(mem::take(&mut self.waited).as_secs_f64());
        if step {
            self.flows.stepped(time, waited);
        } else {
            self.flows.passed(time, waited);
        }
        watch.publish(&mut self.flows, now, at);
        self.span = Span::Ended(at);
    }
}

/// The move of `bytes` of `expert` over `lane` that `by` had made.
pub(super) fn shown(expert: Owner, lane: LaneId, by: By, bytes: Bytes) -> Shown {
    let (row, ExpertId(index)) = expert;
    let (row, index) = (u32::try_from(row), u32::try_from(index));
    Shown {
        expert: units::ExpertId::new(row.expect("a row"), index.expect("an expert")),
        lane,
        by,
        bytes: sized(bytes),
    }
}

/// The places of a pool by their size, and those of them that hold an expert.
#[derive(Debug, Default, PartialEq)]
struct Room {
    places: Vec<Alike>,
    taken: Vec<(Alike, PlaceCount)>,
}

impl Room {
    /// Places of the sizes `all`, of which those of the sizes `held` hold an expert.
    fn of(all: impl Iterator<Item = Bytes>, held: impl Iterator<Item = Bytes>) -> Self {
        let mut sizes: BTreeMap<Bytes, (u32, u32)> = BTreeMap::new();
        all.for_each(|size| sizes.entry(size).or_default().0 += 1);
        held.for_each(|size| sizes.entry(size).or_default().1 += 1);
        let taken = sizes.into_iter().map(|(size, (count, taken))| {
            let (bytes, count) = (sized(size), PlaceCount(count));
            (Alike { bytes, count }, PlaceCount(taken))
        });
        let taken: Vec<_> = taken.collect();
        Self {
            places: taken.iter().map(|&(alike, _)| alike).collect(),
            taken,
        }
    }
}

impl Places<'_> {
    /// Tells `watch` what the passes come to while a page watches GLADOS's work.
    pub fn watch(&self, watch: Arc<Watch>) {
        self.state().watched.watch = Some(watch);
    }
}

impl State<'_> {
    /// Ends the pass under way, a step where `step`: tells the watch what it came to and where things
    /// stand, by the plan where steps go by one.
    pub(super) fn tell_watch(&mut self, step: bool) {
        let unplanned = (self.watched.counting())
            .then(|| self.unplanned())
            .flatten();
        let Self {
            watched,
            planned,
            disk,
            ..
        } = self;
        let reading = || MoveCount(disk.as_ref().map_or(0, |disk| disk.reading() as u64));
        watched.end(step, || match planned {
            Some(planned) => Some(planned.now(reading())),
            None => unplanned,
        });
    }

    /// Takes in what came of the plan's moves between answers, as [`State::moves_on_plan`]; where a page
    /// watches, counts it as a pass that goes on from where the last ended for as long as moves are on their way.
    pub(super) fn moves_between(&mut self) -> Result<bool, GpuError> {
        self.watched.begin();
        let moving = self.moves_on_plan()?;
        self.tell_watch(false);
        self.watched.polled(moving);
        if !moving {
            self.tell_rest();
        }
        Ok(moving)
    }

    /// Tells the watch where things stand with no move on its way, for a page opened between answers.
    fn tell_rest(&mut self) {
        let now = match &self.planned {
            Some(planned) => {
                let reading = (self.disk.as_ref()).map_or(0, |disk| disk.reading() as u64);
                Some(planned.now(MoveCount(reading)))
            }
            None => self.unplanned(),
        };
        if let Some((watch, now)) = self.watched.watch.as_ref().zip(now) {
            watch.rests(now);
        }
    }

    /// Where the experts lie while no plan moves them, as where the cards hold them all; tells the watch of the
    /// machine with it, both anew once [`DESCRIBED`] has passed.
    fn unplanned(&mut self) -> Option<Now> {
        if self.planned.is_some() {
            return None;
        }
        let latest = self.watched.unplanned.as_ref();
        if let Some((_, now)) = latest.filter(|(at, _)| at.elapsed() < DESCRIBED) {
            return Some(now.clone());
        }
        let watch = self.watched.shared()?;
        let rows = self.joined(0..self.layers.len());
        let runs = self.runs_in(0..self.layers.len());
        let experts = || {
            let of = |&row: &usize| {
                (0..self.layer(row).routed.count()).map(move |id| (row, ExpertId(id)))
            };
            rows.iter().flat_map(of)
        };
        let rooms = (rows.first()).map(|&row| self.layer(row).routed.rooms());
        let homes = experts().filter(|&expert| self.backed(expert) == Backed::Yes);
        let homes = homes.filter_map(|(row, id)| self.layer(row).routed.space(id));
        let memory = Room::of(rooms.into_iter().flatten(), homes.map(Space::size));
        let cards = self.cards.iter().enumerate().map(|(c, card)| {
            let held = || {
                experts()
                    .filter(|&expert| card.runs(expert))
                    .filter_map(|expert| card.size_of(expert))
            };
            let vacant = self
                .vacant
                .slots
                .get(c)
                .into_iter()
                .flatten()
                .map(Place::size);
            Room::of(held().chain(vacant), held())
        });
        let cards: Vec<Room> = cards.collect();
        let places = cards.iter().map(|card| card.places.clone()).collect();
        let told = self.told(&runs, memory.places, places);
        let machine = machine_to_view(&told, self.sampled()).ok()?;
        let running = vec![MoveCount(0); machine.lanes.len()];
        let taken = [Vec::new(), memory.taken].into_iter();
        let now = Now {
            taken: taken
                .chain(cards.into_iter().map(|card| card.taken))
                .collect(),
            running,
            reading: MoveCount(0),
        };
        let names = names(&machine, &told);
        watch.machine(Arc::new(machine), names);
        self.watched.unplanned = Some((Instant::now(), now.clone()));
        Some(now)
    }

    /// Counts the copy of `expert` over `lane` that the picks had made.
    pub(super) fn count_picked(&mut self, expert: Owner, lane: LaneId) {
        if self.watched.counting() {
            let bytes = self.needs(expert);
            (self.watched.flows).arrived(shown(expert, lane, By::Picks, bytes));
        }
    }
}

impl Held<'_, '_> {
    /// The device that runs the pass besides its experts: its card, or the host where it has none.
    fn device(&self) -> DeviceId {
        if self.here < self.state.cards.len() {
            device_of(self.here)
        } else {
            CPU
        }
    }

    /// Counts the run of the layer of row `row` besides its experts, where the pass goes on to one.
    pub(super) fn count_entered(&mut self, row: Option<usize>) {
        let Some(row) = row.filter(|_| self.state.watched.counting()) else {
            return;
        };
        let device = self.device();
        let state = &mut *self.state;
        let layer = state.runs_in(0..row).len();
        let layer = units::Layer(u32::try_from(layer).expect("layers fit in u32"));
        state.watched.flows.computed(device, Item::Layer(layer));
    }

    /// Ends the pass, a step where `step`: counts its items besides the layers, where a page watches, and
    /// tells the watch.
    pub(super) fn tell_watch(&mut self, step: bool) {
        if self.state.watched.counting() {
            let (device, whole) = (self.device(), !self.state.looped_alone(&self.rows));
            let flows = &mut self.state.watched.flows;
            if whole {
                flows.computed(device, Item::Begin);
                flows.computed(device, Item::Head);
            }
            if step {
                flows.computed(CPU, Item::Sampling);
            }
        }
        self.state.tell_watch(step);
    }
}
