//! Which experts that lie on no card are copied to the pass's card and which the host runs, by what
//! both took of late.

#[cfg(test)]
mod tests;
pub(super) mod told;

use crate::experts::ExpertId;
use crate::experts::besides::{LayerTime, PassTime};
use crate::experts::limits::HOST_TOKENS;
use crate::gpu::{Bytes, Gpu, GpuError, Lane, Ordinal, TimedWork};
use crate::probes;
use crate::progress::ReadSpeed;
use crate::stats::{ExpertCount, Speed, Took};
use crate::timings::{self, Timings, count};
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::{BTreeMap, VecDeque};
use std::iter;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use yas_plan::model::LayerType;

/// The latest times of work alike, in seconds for each byte gone over.
pub(super) type Rate = timings::Rate<3, 15>;

/// What running experts took of late by the bytes gone over, for each doubling of them, as little
/// work is mostly what any takes to start.
#[derive(Debug, Default)]
pub(super) struct Prices {
    of: Priced,
    sizes: BTreeMap<u32, Price>,
}

/// Whose work is priced.
#[derive(Clone, Copy, Debug, Default)]
enum Priced {
    #[default]
    Host,
    Gpu(Ordinal),
    /// The way between memory and a card, whose copies tracers see by themselves.
    Link,
}

/// What work of about one size takes, in seconds for each byte, once timed as often as a rate.
#[derive(Debug, Default)]
struct Price {
    latest: Rate,
    typical: Option<f64>,
}

impl Prices {
    /// Those of `of`, none yet.
    fn none(of: Priced) -> Self {
        let sizes = BTreeMap::new();
        Self { of, sizes }
    }

    /// Adds that going over `bytes` took `took`.
    pub(super) fn push(&mut self, bytes: Bytes, took: Duration) {
        let Some(size) = bytes.0.checked_ilog2() else {
            return;
        };
        let price = self.sizes.entry(size).or_default();
        (price.latest).push(took.as_secs_f64() / count(bytes.0));
        price.typical = price.latest.typical();
        let place = match self.of {
            Priced::Host => None,
            Priced::Gpu(gpu) => Some(gpu),
            Priced::Link => return,
        };
        probes::priced(place, bytes, took, price.typical);
    }

    /// The price of work of `bytes`, by the nearest size that has one.
    fn nearest(&self, bytes: Bytes) -> Option<f64> {
        let size = bytes.0.max(1).ilog2();
        let priced = |(timed, price): (&u32, &Price)| Some((*timed, price.typical?));
        let below = self.sizes.range(..=size).rev().find_map(priced);
        let above = self.sizes.range(size..).find_map(priced);
        let nearest = below.into_iter().chain(above);
        nearest
            .min_by_key(|(timed, _)| timed.abs_diff(size))
            .map(|(_, price)| price)
    }

    /// The seconds a pick of an expert of `bytes` by one token takes, once any work has a price.
    pub(super) fn pick(&self, bytes: Bytes) -> Option<f64> {
        let over = gone_over(bytes, 1);
        Some(self.nearest(over)? * count(over.0))
    }

    /// How long work of `bytes` takes, once any has a price.
    pub(super) fn takes(&self, bytes: Bytes) -> Option<Duration> {
        Some(Duration::from_secs_f64(self.seconds(bytes)?))
    }

    /// The seconds work of `bytes` takes, once any has a price.
    pub(super) fn seconds(&self, bytes: Bytes) -> Option<f64> {
        Some(self.nearest(bytes)? * count(bytes.0))
    }

    /// The bytes that work goes over in `seconds`, by the largest size that comes to its own bytes in them,
    /// or else by the smallest; none before any has a price.
    fn bytes_in(&self, seconds: f64) -> Option<f64> {
        let mut bytes = None;
        for (size, price) in self.sizes.iter().rev() {
            let Some(price) = price.typical else { continue };
            bytes = Some(seconds / price);
            if bytes >= Some(2.0_f64.powi((*size).cast_signed())) {
                break;
            }
        }
        bytes
    }

    /// Whether work of about `bytes` has no price yet, or was last timed before `since`.
    pub(super) fn stale(&self, bytes: Bytes, since: Instant) -> bool {
        let size = bytes.0.max(1).ilog2();
        (self.sizes.get(&size)).is_none_or(|price| price.latest.stale(since))
    }

    /// Whether work of about `bytes` has a price of its own.
    pub(super) fn has(&self, bytes: Bytes) -> bool {
        let size = bytes.0.max(1).ilog2();
        (self.sizes.get(&size)).is_some_and(|price| price.typical.is_some())
    }

    /// Whether work of `bytes` is to be timed while that of `timing` bytes is: only the first of a size
    /// without a price takes the turn of one that has a price.
    fn times_next(&self, timing: Option<Bytes>, bytes: Bytes) -> bool {
        timing.is_none_or(|timing| self.has(timing) && !self.has(bytes))
    }

    /// Whether work of any size was timed at `since` or later.
    pub(super) fn timed_since(&self, since: Instant) -> bool {
        (self.sizes.values()).any(|price| price.latest.last() >= Some(since))
    }

    /// Whether any size has a price.
    pub(super) fn any(&self) -> bool {
        self.sizes.values().any(|price| price.typical.is_some())
    }

    /// How fast work of each size that has a price goes, the smallest first.
    pub(super) fn speeds(&self) -> Vec<Sized> {
        let sized = |(&size, price): (&u32, &Price)| {
            Some(Sized {
                bytes: Bytes(1 << size),
                speed: price.latest.speed()?,
            })
        };
        self.sizes.iter().filter_map(sized).collect()
    }

    /// How many times of work of about `bytes` are kept.
    #[cfg(test)]
    pub(super) fn times(&self, bytes: Bytes) -> usize {
        let price = self.sizes.get(&bytes.0.max(1).ilog2());
        price.map_or(0, |price| price.latest.held())
    }

    /// How many sizes were timed.
    #[cfg(test)]
    pub(super) fn sizes(&self) -> usize {
        self.sizes.len()
    }
}

/// What reads from disk took of late, in seconds for each byte, for each doubling of how many experts
/// they brought at once.
#[derive(Debug, Default)]
pub(super) struct AtOnce {
    own: BTreeMap<u32, Rate>,
    /// How fast the load read by as many readers at once, as each expert has a reader.
    load: BTreeMap<u32, Speed>,
}

impl AtOnce {
    /// Takes how fast the load read, which holds for as many experts until their own reads are timed.
    pub(super) fn loaded(&mut self, speeds: impl IntoIterator<Item = ReadSpeed>) {
        let sized = |read: ReadSpeed| Some((read.readers.checked_ilog2()?, read.speed));
        self.load.extend(speeds.into_iter().filter_map(sized));
    }

    /// Adds that reading `experts` experts of `bytes` in all took `took`.
    pub(super) fn push(&mut self, experts: ExpertCount, bytes: Bytes, took: Duration) {
        if let (Some(size), 1..) = (experts.0.checked_ilog2(), bytes.0) {
            let rate = self.own.entry(size).or_default();
            rate.push(took.as_secs_f64() / count(bytes.0));
        }
    }

    /// The fewest experts, of one, two, four and so on up to `most`, whose reads at once are not timed
    /// often enough or not since `since`.
    pub(super) fn stale(&self, since: Instant, most: usize) -> Option<usize> {
        let stale = |size: &u32| (self.own.get(size)).is_none_or(|rate| rate.stale(since));
        Some(1 << (0..=most.checked_ilog2()?).find(stale)?)
    }

    /// How fast reads went for each number that was timed as often as a rate or that the load tried, the
    /// fewest first.
    pub(super) fn speeds(&self) -> Vec<ReadAtOnce> {
        let own = self.own.iter();
        let own = own.filter_map(|(&size, rate)| Some((size, rate.speed()?)));
        let mut speeds = self.load.clone();
        speeds.extend(own);
        let read = |(size, speed): (u32, Speed)| ReadAtOnce {
            experts: ExpertCount(1 << size),
            speed,
        };
        speeds.into_iter().map(read).collect()
    }

    /// How many reads are kept for each doubling.
    #[cfg(test)]
    pub(super) fn held(&self) -> BTreeMap<u32, usize> {
        let held = |(&size, rate): (&u32, &Rate)| (size, rate.held());
        self.own.iter().map(held).collect()
    }
}

/// Work of a card on experts that is timed, a piece at a time: its runs of those it holds, or their
/// copies one way.
#[derive(Debug)]
pub(super) struct Runs {
    pub(super) prices: Prices,
    /// The piece being timed.
    timing: Mutex<Option<Run>>,
}

/// The times that a layer's rows took to a card beside the pass's and their sums back, in seconds.
#[derive(Debug, Default)]
pub(super) struct Trips(Mutex<Rate>);

impl Trips {
    /// Learns from a layer that waited `waited` for a run that takes the card `ran`.
    pub(super) fn push(&self, waited: Duration, ran: Duration) {
        let trip = waited.saturating_sub(ran).as_secs_f64();
        self.times().push(trip);
    }

    /// What one takes, once enough were timed.
    pub(super) fn took(&self) -> Option<Took> {
        self.times().took()
    }

    fn times(&self) -> MutexGuard<'_, Rate> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What a copy of an expert waits for before it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum After {
    /// The work queued so far, when it is timed.
    WorkWhenTimed,
    /// What its queue waits for already.
    Queued,
}

/// A piece of a card's work that goes over so many bytes of experts, timed there.
#[derive(Debug)]
struct Run {
    bytes: Bytes,
    timed: TimedWork,
}

impl Runs {
    /// The runs of GPU `gpu`, none timed yet.
    pub(super) fn of(gpu: Ordinal) -> Self {
        Self::priced(Priced::Gpu(gpu))
    }

    /// Copies one way between memory and a card, none timed yet.
    fn over_link() -> Self {
        Self::priced(Priced::Link)
    }

    fn priced(of: Priced) -> Self {
        let (prices, timing) = (Prices::none(of), Mutex::default());
        Self { prices, timing }
    }

    /// Runs `queue`, which queues work on `lane` of `gpu` that goes over `bytes` of experts, and times
    /// it unless other such work keeps its turn or a capture takes it.
    pub(super) fn time<R>(
        &self,
        gpu: &Gpu,
        lane: Lane,
        bytes: Bytes,
        queue: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if !self.times_next(bytes) || gpu.is_capturing() {
            return queue();
        }
        let (queued, timed) = gpu.time(lane, queue)?;
        *self.timing() = Some(Run { bytes, timed });
        Ok(queued)
    }

    /// As [`Runs::time`] for copies that wait for the work of `gpu` as `after` says, without the wait.
    pub(super) fn time_after_work<R>(
        &self,
        gpu: &Gpu,
        after: After,
        bytes: Bytes,
        queue: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if after == After::WorkWhenTimed && self.times_next(bytes) {
            gpu.copies_wait_for_work()?;
        }
        self.time(gpu, Lane::Copies, bytes, queue)
    }

    /// Learns what the piece timed took, once it is done, so that another is timed next.
    pub(super) fn learn(&mut self) -> Result<(), GpuError> {
        let timing = (self.timing.get_mut()).unwrap_or_else(PoisonError::into_inner);
        if let Some(Run { bytes, timed }) = timing
            && let Some(took) = timed.took()?
        {
            self.prices.push(*bytes, took);
            *timing = None;
        }
        Ok(())
    }

    fn timing(&self) -> MutexGuard<'_, Option<Run>> {
        self.timing.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether work of `bytes` queued now is to be timed.
    fn times_next(&self, bytes: Bytes) -> bool {
        let timing = self.timing().as_ref().map(|run| run.bytes);
        self.prices.times_next(timing, bytes)
    }
}

/// Copies of so many bytes to a card, queued at `at` and timed there.
#[derive(Debug)]
pub(super) struct Copying {
    pub(super) bytes: Bytes,
    pub(super) at: Instant,
    pub(super) timed: TimedWork,
}

/// The way from memory to a card.
#[derive(Debug)]
pub(super) struct Link {
    /// Copies of experts to the card and back to memory, by their bytes.
    pub(super) up: Runs,
    pub(super) down: Runs,
    /// Copies being timed.
    timing: Option<Copying>,
    /// When the copies queued so far are done, by their prices.
    done: Option<Instant>,
}

impl Default for Link {
    fn default() -> Self {
        Self {
            up: Runs::over_link(),
            down: Runs::over_link(),
            timing: None,
            done: None,
        }
    }
}

impl Link {
    /// Learns what the copies timed took, once they are done, and notes that `copies` are on their
    /// way, which are timed next.
    pub(super) fn learn(&mut self, copies: Option<Copying>) -> Result<(), GpuError> {
        if let Some(Copying { bytes, timed, .. }) = &self.timing
            && let Some(took) = timed.took()?
        {
            self.up.prices.push(*bytes, took);
            self.timing = None;
        }
        if let Some(copies) = copies {
            self.queued(copies.bytes, copies.at);
            if copies.bytes.0 > 0 {
                self.timing.get_or_insert(copies);
            }
        }
        Ok(())
    }

    /// Notes copies of `bytes` to the card queued at `at`, which start once those before are done.
    pub(super) fn queued(&mut self, bytes: Bytes, at: Instant) {
        self.takes(self.up.prices.takes(bytes), at);
    }

    /// Notes copies of `bytes` back to memory queued at `at`, which go over the same queue as those to the card.
    pub(super) fn queued_back(&mut self, bytes: Bytes, at: Instant) {
        self.takes(self.down.prices.takes(bytes), at);
    }

    /// Notes copies that take `took` queued at `at`.
    fn takes(&mut self, took: Option<Duration>, at: Instant) {
        let start = self.done.map_or(at, |done| done.max(at));
        self.done = took.map(|took| start + took);
    }

    /// The seconds from `at` until the copies queued so far are done.
    pub(super) fn busy(&self, at: Instant) -> f64 {
        let left = self.done.map(|done| done.saturating_duration_since(at));
        left.unwrap_or_default().as_secs_f64()
    }

    /// When the copies queued so far are done, once copies have a price.
    pub(super) fn done(&self) -> Option<Instant> {
        self.done
    }

    /// The seconds by `at` since it was done with its copies, or below zero those until it is; none
    /// before copies have a price.
    fn idle(&self, at: Instant) -> Option<f64> {
        let done = self.done?;
        let since = at.saturating_duration_since(done).as_secs_f64();
        Some(since - done.saturating_duration_since(at).as_secs_f64())
    }

    /// The bytes it could have copied in `idle` seconds, or below zero those it is still to copy.
    fn copied_in(&self, idle: f64) -> Option<f64> {
        let bytes = self.up.prices.bytes_in(idle.abs())?;
        Some(bytes.copysign(idle))
    }
}

/// An expert of a layer that no card holds, and how many tokens picked it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Loose {
    pub(super) id: ExpertId,
    pub(super) tokens: usize,
    pub(super) bytes: Bytes,
}

impl Loose {
    /// An expert of a byte that one token picked, for how often that is gone over.
    const ONE: Self = Self {
        id: ExpertId(0),
        tokens: 1,
        bytes: Bytes(1),
    };

    /// The bytes the host goes over to run it: its own once to read them, and once for each token.
    pub(super) fn on_host(&self) -> Bytes {
        gone_over(self.bytes, self.tokens)
    }

    /// The bytes a card goes over to run it: its own once for each token.
    pub(super) fn on_card(&self) -> Bytes {
        Bytes(self.bytes.0 * self.tokens)
    }
}

/// The bytes the host goes over to run an expert of `bytes` for `tokens` tokens.
fn gone_over(bytes: Bytes, tokens: usize) -> Bytes {
    Bytes(bytes.0 * (1 + tokens))
}

/// The seconds that something takes or saves for each token.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(super) struct PerToken(pub(super) f64);

/// The latest choices of trades that tell which copies are spare, about as many as the tokens over
/// which an expert's heat halves.
const LATELY: usize = 32;

/// What it is worth that memory holds experts on the cards too.
#[derive(Debug, Default)]
pub(super) struct Worth {
    /// What the latest experts that took the slots of such save the host, in seconds for each token.
    saved: Timings<3, 15>,
    /// How many copies each of the latest choices of trades left unused.
    unused: VecDeque<usize>,
}

impl Worth {
    /// Adds that an expert that took the slot of one that memory holds too `saves` the host so much.
    pub(super) fn swapped(&mut self, PerToken(saves): PerToken) {
        self.saved.push(saves);
    }

    /// What a copy in use saves, as its next swap does about as much as the latest did.
    pub(super) fn of_copy(&self) -> Option<PerToken> {
        self.saved.typical().map(PerToken)
    }

    /// Adds that a choice of trades left `copies` unused.
    pub(super) fn unused(&mut self, copies: usize) {
        if self.unused.len() == LATELY {
            self.unused.pop_front();
        }
        self.unused.push_back(copies);
    }

    /// How many copies no choice of late needed.
    pub(super) fn spare(&self) -> usize {
        let known = self.unused.len() == LATELY;
        let least = self.unused.iter().min().filter(|_| known);
        least.copied().unwrap_or(0)
    }

    /// Notes that a copy gave its place in memory up.
    pub(super) fn give_up(&mut self) {
        for copies in &mut self.unused {
            *copies = copies.saturating_sub(1);
        }
    }
}

/// The tokens of a pass whose rows the host gets for its experts, and sends sums back for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    pub(super) tokens: usize,
    pub(super) row: Bytes,
    /// Whether other cards need rows whatever the host runs.
    pub(super) anyway: bool,
}

/// What a layer told of its work: the copies to each card, by its place, and the bytes the host went over for the
/// experts it ran.
#[derive(Debug, Default)]
pub(super) struct Timed {
    pub(super) copies: Vec<(usize, Copying)>,
    pub(super) host: Option<(Bytes, Duration)>,
}

/// Which of a layer's loose experts are copied, and what that says of the next layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Sharing {
    /// Those copied over, in their order.
    pub(super) over: Vec<ExpertId>,
    /// Those copied to each other card that gets some, by its place among the cards.
    pub(super) beside: Vec<(usize, Vec<ExpertId>)>,
    /// What that says of the copies ahead of the next layer, once the link's times are known.
    pub(super) told: Option<Told>,
}

/// What a layer says of the copies ahead of the next, in bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Told {
    /// What the link could have copied besides before the routes were known, or below zero what it
    /// was still to copy.
    idle: f64,
    /// What of the copies once they were known had no room, or below zero the room left.
    beyond: f64,
    /// What a byte of a picked expert copied ahead saves, by the time a layer waits for one that comes late; none
    /// for a layer whose picked experts all lie on cards.
    saves: Option<f64>,
}

impl Told {
    /// Whether copies ahead of the layer were still on their way, which the card's run waited for.
    pub(super) fn late(&self) -> bool {
        self.idle < 0.0
    }
}

/// What the latest layers of a pass tell of the copies ahead of the next.
#[derive(Clone, Debug, Default)]
pub(super) struct Spare {
    /// The bytes the link had time for ahead of each, the latest last.
    bytes: VecDeque<f64>,
    /// [`Told::saves`] of the latest that told.
    saves: f64,
    /// The bytes that go ahead in any case, as the rest would find no room.
    least: f64,
}

impl Spare {
    /// The layers whose times count: a copy that saves little beside a wait needs many that had the time.
    const LATEST: usize = 16;

    /// Takes in what a layer `told`, ahead of which `ahead` bytes went over.
    pub(super) fn learn(&mut self, told: Told, ahead: Bytes) {
        if self.bytes.len() == Self::LATEST {
            self.bytes.pop_front();
        }
        self.bytes.push_back(count(ahead.0) + told.idle);
        self.saves = told.saves.unwrap_or(self.saves);
        self.least = count(ahead.0) + told.beyond;
    }

    /// Whether an expert that is picked with a chance of `picked`, with whose copy `bytes` go ahead of a layer, saves
    /// more by the chance that the link has time for them than the layer waits by the chance that it has not.
    pub(super) fn takes(&self, bytes: Bytes, picked: f64) -> bool {
        let bytes = count(bytes.0);
        let in_time = self.bytes.iter().filter(|spare| **spare >= bytes).count();
        // The next layer counts as one without the time, until it told.
        let late = self.bytes.len() + 1 - in_time;
        bytes <= self.least || count(in_time) * picked * self.saves > count(late)
    }

    /// One that has `least` bytes go ahead and no more.
    #[cfg(test)]
    pub(super) fn at_least(least: Bytes) -> Self {
        Self {
            least: count(least.0),
            ..Self::default()
        }
    }
}

/// Another card than the pass's that may run a layer's loose experts from copies.
#[derive(Clone, Copy, Debug)]
pub(super) struct Beside<'c> {
    /// Its place among the cards.
    pub(super) card: usize,
    pub(super) link: &'c Link,
    /// What it takes to run experts in a pass of as many tokens.
    pub(super) runs: &'c Prices,
    /// The bytes it goes over for the picked experts that it holds.
    pub(super) held: Bytes,
    /// The bytes of copies it has room for.
    pub(super) room: Bytes,
}

/// What a card is given of a layer's loose experts.
#[derive(Clone, Copy, Debug)]
struct Share<'c> {
    /// The card, unless it is the pass's.
    beside: Option<Beside<'c>>,
    room: Bytes,
    copied: Bytes,
    /// The bytes it goes over for those copied.
    run: Bytes,
    /// The seconds before it begins with copies, and those until it is done.
    from: f64,
    ends: f64,
}

impl<'c> Share<'c> {
    /// The pass's card, whose link is free in `from` seconds, given none yet. Its copies are what the layer waits for.
    fn here(from: f64, room: Bytes) -> Self {
        Self {
            beside: None,
            room,
            copied: Bytes(0),
            run: Bytes(0),
            from,
            ends: from,
        }
    }

    /// The `card` beside it, given none yet, to which `rows` go and from which their sums come back, a row in `row`
    /// seconds from the pass's card; none before its link and its runs have prices.
    fn beside(card: &Beside<'c>, rows: Rows, row: f64, now: Instant) -> Option<Self> {
        let way = card
            .link
            .up
            .prices
            .seconds(Bytes(rows.tokens * rows.row.0))?;
        let from = count(rows.tokens) * row + 2.0 * way + card.link.idle(now).map_or(0.0, behind);
        let held = card.runs.seconds(card.held)?;
        Some(Self {
            beside: Some(*card),
            room: card.room,
            copied: Bytes(0),
            run: Bytes(0),
            from,
            ends: if card.held > Bytes(0) {
                from + held
            } else {
                0.0
            },
        })
    }

    /// It with `expert` given to it too, whose copies to the pass's card `costs` prices.
    fn with(mut self, expert: &Loose, costs: Costs) -> Self {
        self.copied.0 += expert.bytes.0;
        self.run.0 += expert.on_card().0;
        let takes = match self.beside {
            None => costs.copies(self.copied),
            Some(card) => {
                let run = Bytes(card.held.0 + self.run.0);
                let takes = [(&card.link.up.prices, self.copied), (card.runs, run)];
                let takes = takes.map(|(prices, bytes)| prices.seconds(bytes));
                takes.into_iter().flatten().sum()
            }
        };
        self.ends = self.from + takes;
        self
    }
}

/// The seconds that a link which is `idle` for so many, or below zero not yet, still takes for its copies.
fn behind(idle: f64) -> f64 {
    (-idle).max(0.0)
}

/// What copies and the host's work cost.
#[derive(Clone, Copy, Debug)]
pub(super) struct Costs<'c> {
    link: &'c Link,
    host: &'c Prices,
}

impl<'c> Costs<'c> {
    /// Those by the times of the `link` and, by the size of its work, of the `host`.
    pub(super) fn of(link: &'c Link, host: &'c Prices) -> Self {
        Self { link, host }
    }

    /// Those of `loose` to copy from `now` on, into `room` on the pass's card and to the cards `beside` it, for the
    /// layer to end the soonest: copies and the host run side by side, so the experts of the most tokens are copied,
    /// each to the card that is done with it first, until all take as long.
    pub(super) fn share(
        self,
        loose: &[Loose],
        rows: Rows,
        room: Bytes,
        beside: &[Beside],
        now: Instant,
    ) -> Sharing {
        let mut order: Vec<&Loose> = loose.iter().collect();
        order.sort_by_key(|expert| Reverse(expert.tokens));
        let all = Bytes(loose.iter().map(|expert| expert.bytes.0).sum());
        let host = self.host(Bytes(loose.iter().map(|expert| expert.on_host().0).sum()));
        // The link and the host share a picked expert's bytes, so one less saves both a part of its time.
        let saves = (all > Bytes(0)).then(|| host / (host + self.copies(all)));
        let idle = self.link.idle(now);
        let row = self.copies(Bytes(rows.tokens * rows.row.0)) / count(rows.tokens.max(1));
        let from = idle.filter(|_| self.timed()).map_or(0.0, behind);
        let lanes = |room| -> Vec<Share> {
            let beside = beside.iter().filter(|_| self.timed());
            let beside = beside.filter_map(|card| Share::beside(card, rows, row, now));
            iter::once(Share::here(from, room)).chain(beside).collect()
        };
        let (cards, given, full) = self.quickest(&order, lanes(room), rows, row);
        // What the pass's card would copy with room without end.
        let wanted = if full {
            self.quickest(&order, lanes(Bytes(usize::MAX)), rows, row).1
        } else {
            given.clone()
        };
        let to = |given: &[usize], lane: usize| -> Vec<&Loose> {
            let given = order.iter().zip(given).filter(|(_, to)| **to == lane);
            given.map(|(expert, _)| *expert).collect()
        };
        let bytes = |experts: &[&Loose]| Bytes(experts.iter().map(|expert| expert.bytes.0).sum());
        let ids = |experts: &[&Loose]| -> Vec<ExpertId> {
            let mut ids: Vec<ExpertId> = experts.iter().map(|expert| expert.id).collect();
            ids.sort_unstable();
            ids
        };
        let over = to(&given, 0);
        let idle = idle.and_then(|idle| self.link.copied_in(idle));
        probes::link_at_routes(idle, bytes(&over));
        let beyond = count(bytes(&to(&wanted, 0)).0) - count(room.0);
        let beside = cards.iter().enumerate();
        let beside = beside.filter_map(|(lane, card)| Some(((*card)?, ids(&to(&given, lane)))));
        Sharing {
            over: ids(&over),
            beside: beside.filter(|(_, ids)| !ids.is_empty()).collect(),
            told: idle.map(|idle| Told {
                idle,
                beyond,
                saves,
            }),
        }
    }

    /// Gives the experts of `order` one after another to that of `lanes` which is done with it first, up to where the
    /// layer ends the soonest: the lanes' cards, the place among them of each expert's, and whether room was lacking.
    fn quickest(
        self,
        order: &[&Loose],
        mut lanes: Vec<Share>,
        rows: Rows,
        row: f64,
    ) -> (Vec<Option<usize>>, Vec<usize>, bool) {
        let cards = lanes.iter().map(|lane| lane.beside.map(|card| card.card));
        let cards: Vec<Option<usize>> = cards.collect();
        let mut on_host = Bytes(order.iter().map(|expert| expert.on_host().0).sum());
        let mut picks = order.iter().map(|expert| expert.tokens).sum();
        let time = |lanes: &[Share], on_host, picks| {
            let copies = lanes.iter().map(|lane| lane.ends).fold(0.0, f64::max);
            let host = self.host(on_host);
            let split = Split {
                copies,
                host,
                picks,
            };
            split.time(rows, row)
        };
        let mut best = (time(&lanes, on_host, picks), 0);
        let mut given = Vec::with_capacity(order.len());
        for expert in order {
            let open = lanes.iter().enumerate();
            let open = open.filter(|(_, lane)| lane.copied.0 + expert.bytes.0 <= lane.room.0);
            let first = open.map(|(at, lane)| (at, lane.with(expert, self)));
            let Some((at, lane)) = first.min_by(|(_, a), (_, b)| a.ends.total_cmp(&b.ends)) else {
                break;
            };
            lanes[at] = lane;
            given.push(at);
            on_host.0 -= expert.on_host().0;
            picks -= expert.tokens;
            let time = time(&lanes, on_host, picks);
            if time < best.0 {
                best = (time, given.len());
            }
        }
        let full = given.len() < order.len();
        given.truncate(best.1);
        (cards, given, full)
    }

    /// Whether the link and the host were timed, which the split goes by.
    pub(super) fn timed(self) -> bool {
        self.link.up.prices.any() && self.host.any()
    }

    /// The seconds the link takes to copy `bytes`, or as many as those are until it and the host were
    /// timed.
    fn copies(self, bytes: Bytes) -> f64 {
        let priced = self.timed().then(|| self.link.up.prices.seconds(bytes));
        priced.flatten().unwrap_or(count(bytes.0))
    }

    /// The seconds the host takes to go over `bytes`; until it and the link were timed, as long as
    /// copies of an expert of [`HOST_TOKENS`] tokens take.
    fn host(self, bytes: Bytes) -> f64 {
        let priced = self.timed().then(|| self.host.seconds(bytes));
        (priced.flatten()).unwrap_or(count(bytes.0) / count(1 + HOST_TOKENS))
    }
}

/// A layer's loose experts split between copies and the host, in seconds once both were timed.
#[derive(Clone, Copy, Debug)]
struct Split {
    /// Those until all cards are done, with the copies still on their way before.
    copies: f64,
    host: f64,
    /// The picks of the host's experts.
    picks: usize,
}

impl Split {
    /// How long the layer takes for both, a row copied in `row`: the host waits for its rows, the card
    /// for the host's sums.
    fn time(self, rows: Rows, row: f64) -> f64 {
        let tokens = if rows.anyway {
            rows.tokens
        } else {
            rows.tokens.min(self.picks)
        };
        let rows = count(tokens) * row;
        self.copies.max(rows + self.host) + rows
    }
}

/// How fast work of about one size went of late: work of `bytes` up to twice as many.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Sized {
    bytes: Bytes,
    #[serde(flatten)]
    speed: Speed,
}

/// How fast reads from disk went of late that brought `experts` up to twice as many experts at once.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ReadAtOnce {
    experts: ExpertCount,
    #[serde(flatten)]
    speed: Speed,
}

/// Places for experts that are of one size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Alike {
    bytes: Bytes,
    count: ExpertCount,
}

impl Alike {
    /// The places of `sizes` by their size, the smallest first.
    pub(super) fn of(sizes: impl IntoIterator<Item = Bytes>) -> Vec<Self> {
        let mut counts: BTreeMap<Bytes, usize> = BTreeMap::new();
        for size in sizes {
            *counts.entry(size).or_default() += 1;
        }
        let alike = |(bytes, count)| Self {
            bytes,
            count: ExpertCount(count),
        };
        counts.into_iter().map(alike).collect()
    }
}

/// What a card was timed at of late.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CardLanes {
    /// The number CUDA gives the card.
    ordinal: Ordinal,
    /// The bytes of its slots for experts, and of the memory lent to copies between long passes.
    #[serde(rename = "room_bytes")]
    room: Bytes,
    #[serde(rename = "lent_bytes")]
    lent: Bytes,
    /// The slots, with those that copies in the memory lent take, by their size.
    places: Vec<Alike>,
    /// How many copies of experts, to it and from it, go at once.
    copies_at_once: usize,
    /// How many times it goes over an expert's bytes to run it for one token.
    times_over: usize,
    /// The speed of the largest copies to it.
    link: Option<Speed>,
    /// Copies of experts from host memory by the bytes copied together, and back to it.
    from_host: Vec<Sized>,
    to_host: Vec<Sized>,
    /// Its runs of the experts it holds in passes of many tokens, and in steps, by the bytes they went
    /// over.
    passes: Vec<Sized>,
    steps: Vec<Sized>,
    /// How many layers' experts it picks by itself, each by a table of where they lie.
    tables: usize,
    /// What bringing one up to date took, once experts of its layer came or went.
    table_update: Option<Took>,
    /// What a layer's rows took to it and their sums back, where it runs experts beside the pass's card.
    trip: Option<Took>,
}

impl CardLanes {
    /// Those of GPU `ordinal`, whose copies from memory went over `link` and whose runs `passes` and
    /// `steps` priced, with `room` for experts and `lent` to them in `places`, and with `tables`, whose
    /// `updates` were timed, and with the `trip` there.
    pub(super) fn of(
        ordinal: Ordinal,
        link: &Link,
        [passes, steps]: [&Prices; 2],
        [room, lent]: [Bytes; 2],
        places: Vec<Alike>,
        (tables, updates): (usize, &Rate),
        trip: Option<Took>,
    ) -> Self {
        Self {
            ordinal,
            room,
            lent,
            places,
            copies_at_once: Lane::AT_ONCE,
            times_over: Loose::ONE.on_card().0,
            link: link.up.prices.speeds().last().map(|sized| sized.speed),
            from_host: link.up.prices.speeds(),
            to_host: link.down.prices.speeds(),
            passes: passes.speeds(),
            steps: steps.speeds(),
            tables,
            table_update: updates.took(),
            trip,
        }
    }
}

/// What the host was timed at of late.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HostLanes {
    /// The bytes of the places for experts in its memory.
    #[serde(rename = "room_bytes")]
    pub(super) room: Bytes,
    /// Those places by their size.
    pub(super) places: Vec<Alike>,
    /// How many experts are read from disk at once ahead of their layer.
    pub(super) reads_at_once: usize,
    /// How many times it goes over an expert's bytes to run it for one token.
    pub(super) times_over: usize,
    /// Reads of an expert from disk into memory that a layer waited for alone, once timed.
    pub(super) one_from_disk: Option<Speed>,
    /// Reads of experts from disk that a layer waited for, by how many came at once.
    pub(super) from_disk: Vec<ReadAtOnce>,
    /// Its runs of experts in passes of many tokens, and in steps, by the bytes they went over.
    pub(super) passes: Vec<Sized>,
    pub(super) steps: Vec<Sized>,
    /// What a layer's rows took to it and their sums back, in steps of a token.
    pub(super) trip: Option<Took>,
}

impl Default for HostLanes {
    fn default() -> Self {
        Self {
            room: Bytes(0),
            places: Vec::new(),
            reads_at_once: 0,
            times_over: Loose::ONE.on_host().0,
            one_from_disk: None,
            from_disk: Vec::new(),
            passes: Vec::new(),
            steps: Vec::new(),
            trip: None,
        }
    }
}

/// The experts of the layer of row `row`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LayerExperts {
    pub(super) row: usize,
    pub(super) experts: ExpertCount,
    /// The bytes of the largest.
    pub(super) bytes: Bytes,
    /// Those of each, where they are not all of one size.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) sizes: Vec<Bytes>,
    /// How many of them each token picks.
    pub(super) picks: ExpertCount,
    /// How steps run it.
    pub(super) layer_type: LayerType,
}

/// How fast the ways experts go between places and the places' runs of them went of late, as yas
/// timed them while it ran: what a plan of where experts lie and run starts from.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Lanes {
    /// The cards, in their order as places.
    pub(super) cards: Vec<CardLanes>,
    pub(super) host: HostLanes,
    /// What steps take before their first layer.
    pub(super) begins: Vec<PassTime>,
    /// What layers take besides their experts in steps.
    pub(super) layers: Vec<LayerTime>,
    /// What steps take after their last layer.
    pub(super) heads: Vec<PassTime>,
    /// What each MiB of experts copied beside a step adds to it, and each that the host goes over to run them.
    pub(super) mib_copied_adds: Option<Took>,
    pub(super) mib_on_host_adds: Option<Took>,
    /// The experts each layer picks among.
    pub(super) experts: Vec<LayerExperts>,
}
