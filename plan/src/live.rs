//! A machine and a model as a running yas tells of them: the rooms, speeds and times it measured of
//! late, and how often its answers picked each expert. Whatever it did not tell is named, not guessed.

#[cfg(test)]
mod tests;

use crate::executor::Holdings;
use crate::machine::{Adds, Alike, Capacity, Device, Drafter, Lane, Machine, Pool, StepTimes};
use crate::model::{LayerType, Model, ModelError, Own};
use crate::scene::Names;
use crate::units::{
    Bytes, Chance, DeviceId, ExpertId, Experts, LaneId, Layers, Measured, Picks, PoolId, Rate,
    Rates, Seconds, Slots, StepTokens, Tokens,
};
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering, Reverse};
use std::iter;
use thiserror::Error;

/// A machine and a model to run on it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub machine: Machine,
    pub model: Model,
    /// The pool that each expert was told to lie in, the fastest of its own, by `ExpertId::flat`; empty where
    /// untold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lies: Vec<PoolId>,
    /// What making drafts was told to take, the drafter's experts included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafting: Option<Drafter>,
}

impl Setup {
    /// Where the experts lay as told, each in the smallest place that holds it; none where untold.
    pub fn held(&self) -> Result<Option<Holdings>, LiveError> {
        if self.lies.is_empty() {
            return Ok(None);
        }
        let model = &self.model;
        let mut held = Holdings::cold(&self.machine, model);
        let pools = self.machine.pools.iter();
        let mut free: Vec<Vec<Alike>> = pools.map(|pool| pool.places().to_vec()).collect();
        let mut told: Vec<(ExpertId, PoolId)> = (model.every())
            .map(|expert| (expert, self.lies[expert.flat(model.experts)]))
            .filter(|(_, pool)| !self.machine.is_disk(*pool))
            .collect();
        // The largest first, which fit the fewest places.
        told.sort_by_key(|&(expert, _)| Reverse(model.bytes(expert)));
        for (expert, pool) in told {
            let mut places = free[usize::from(pool.0)].iter_mut();
            let place = places
                .find(|place| place.bytes >= model.bytes(expert) && place.count.0 > 0)
                .ok_or(LiveError::Room { expert, pool })?;
            place.count.0 -= 1;
            held.put(pool, expert, place.bytes);
        }
        Ok(Some(held))
    }
}

/// What keeps a setup from being made of what yas told.
#[derive(Debug, Error)]
pub enum LiveError {
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A value yas has yet to measure, as by answers that do what it is of.
    #[error("yas has not measured {0} yet")]
    Unmeasured(String),
    #[error("{expert} is told to lie in pool {}, which has no place left for it", .pool.0)]
    Room { expert: ExpertId, pool: PoolId },
    #[error("layer {row} is told of {got} experts' picks and holds {want} experts")]
    Experts { row: usize, got: usize, want: usize },
}

/// The pools of a setup: the disk, the host's memory and each card's after them.
pub const DISK: PoolId = PoolId(0);
pub const HOST: PoolId = PoolId(1);

/// The pool of the card of place `card`.
///
/// # Panics
///
/// When a machine cannot have so many.
pub fn pool_of(card: usize) -> PoolId {
    let after = usize::from(HOST.0) + 1 + card;
    PoolId(u16::try_from(after).expect("a pool for the card"))
}

/// Which place among the cards has `pool`, if one does.
pub fn card_of(pool: PoolId) -> Option<usize> {
    usize::from(pool.0).checked_sub(usize::from(HOST.0) + 1)
}

/// The lane of the reads from disk; each card's copies to it and back come after it.
pub const READ: LaneId = LaneId(0);

/// The lane of the copies to the card of place `card`.
///
/// # Panics
///
/// When a machine cannot have so many.
pub fn up_of(card: usize) -> LaneId {
    LaneId(u16::try_from(1 + 2 * card).expect("a lane for the card"))
}

/// The lane of the copies back from the card of place `card`.
///
/// # Panics
///
/// When a machine cannot have so many.
pub fn down_of(card: usize) -> LaneId {
    LaneId(u16::try_from(2 + 2 * card).expect("a lane for the card"))
}

/// The host's device; each card's comes after it.
pub const CPU: DeviceId = DeviceId(0);

/// The device of the card of place `card`.
///
/// # Panics
///
/// When a machine cannot have so many.
pub fn device_of(card: usize) -> DeviceId {
    DeviceId(u16::try_from(1 + card).expect("a device for the card"))
}

/// A setup, and what to know of the values it is of.
#[derive(Clone, Debug, PartialEq)]
pub struct Live {
    pub setup: Setup,
    /// The value timed the longest ago, and how long.
    pub oldest: (String, Seconds),
}

/// What `/api/stats` says, as far as a setup needs it.
#[derive(Deserialize)]
struct Stats {
    lanes: Option<Told>,
    sampling: Option<Took>,
    #[serde(default)]
    drafting: Option<Drafting>,
}

/// What making a step's drafts took of late: until the first, and each one after it.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Drafting {
    first: Took,
    further: Took,
}

/// What work took of late, and how long ago it was last timed.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Took {
    pub milliseconds: f64,
    pub age_seconds: f64,
}

/// What a part that every pass has once took in passes of `tokens` tokens.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct PassTime {
    pub tokens: u32,
    #[serde(flatten)]
    pub took: Took,
}

/// How fast work went of late, and how long ago it was last timed.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Speed {
    pub bytes_per_second: f64,
    pub age_seconds: f64,
}

/// What yas measured of its machine, and the experts its model's layers pick among.
#[derive(Clone, Debug, Deserialize)]
pub struct Told {
    /// The cards, in their order as places.
    pub cards: Vec<Card>,
    pub host: Host,
    #[serde(default)]
    pub begins: Vec<PassTime>,
    pub layers: Vec<LayerTime>,
    #[serde(default)]
    pub heads: Vec<PassTime>,
    /// What each MiB of experts copied beside a step adds to it, and each that the host goes over to run them.
    #[serde(default)]
    pub mib_copied_adds: Option<Took>,
    #[serde(default)]
    pub mib_on_host_adds: Option<Took>,
    pub experts: Vec<LayerExperts>,
    /// The tokens a step runs, whose times a machine takes; one where yas tells none.
    #[serde(default = "one_token")]
    pub step: StepTokens,
    /// The rows on each side of a layer's own whose experts stay in memory while a read brings that layer's.
    #[serde(default)]
    pub near: usize,
}

fn one_token() -> StepTokens {
    StepTokens::ONE
}

#[derive(Clone, Debug, Deserialize)]
pub struct Card {
    pub ordinal: u32,
    /// Its slots for experts by their size, those in the memory lent to it too.
    pub places: Vec<Alike>,
    pub copies_at_once: u32,
    pub times_over: u32,
    pub from_host: Vec<Sized>,
    pub to_host: Vec<Sized>,
    pub steps: Vec<Sized>,
    /// The layers whose experts it picks by a table, and what bringing one up to date takes.
    pub tables: u32,
    pub table_update: Option<Took>,
    /// What a layer's rows took to it and their sums back, where it runs experts beside the pass's card.
    #[serde(default)]
    pub trip: Option<Took>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Host {
    pub places: Vec<Alike>,
    pub reads_at_once: u32,
    pub times_over: u32,
    pub from_disk: Vec<AtOnce>,
    pub steps: Vec<Sized>,
    /// What a layer's rows took to it and their sums back.
    #[serde(default)]
    pub trip: Option<Took>,
}

/// How fast work of `bytes` up to twice as many went.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Sized {
    pub bytes: u64,
    #[serde(flatten)]
    pub speed: Speed,
}

/// How fast reads of `experts` up to twice as many experts at once went.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct AtOnce {
    pub experts: u64,
    #[serde(flatten)]
    pub speed: Speed,
}

/// What the layer of row `row` took besides its experts in passes of `tokens` tokens.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct LayerTime {
    pub row: usize,
    pub tokens: u32,
    #[serde(flatten)]
    pub took: Took,
}

/// The experts of the layer of row `row`, each of at most `bytes`.
#[derive(Clone, Debug, Deserialize)]
pub struct LayerExperts {
    pub row: usize,
    pub experts: u32,
    pub bytes: u64,
    /// The bytes of each, where they are not all of one size.
    #[serde(default)]
    pub sizes: Vec<u64>,
    pub picks: u32,
    #[serde(default)]
    pub layer_type: LayerType,
}

/// What `/api/experts` says of them: each layer's in each place, the cards, then memory, then the disk, with their shares of its picks.
#[derive(Deserialize)]
struct Picked {
    layers: Vec<Vec<Row>>,
}

#[derive(Deserialize)]
struct Row {
    experts: Vec<usize>,
    shares_ppm: Vec<f64>,
}

/// What is not told yet where no layer is.
const NO_EXPERTS: &str = "any layer's experts";

/// The values taken so far, of which the oldest is kept.
#[derive(Default)]
struct Ages {
    oldest: Option<(String, f64)>,
    /// Whether a value yas has yet to measure is taken as [`Seconds::UNMEASURED`] or as no rates.
    gaps: bool,
}

impl Ages {
    fn note(&mut self, name: &str, age: f64) {
        if (self.oldest.as_ref()).is_none_or(|(_, oldest)| age > *oldest) {
            self.oldest = Some((name.to_owned(), age));
        }
    }

    /// The time `took`, which is of `name`.
    fn time(&mut self, name: &str, took: Option<Took>) -> Result<Seconds, LiveError> {
        let Some(took) = took else {
            let unmeasured = || LiveError::Unmeasured(name.to_owned());
            return self
                .gaps
                .then_some(Seconds::UNMEASURED)
                .ok_or_else(unmeasured);
        };
        self.note(name, took.age_seconds);
        Ok(Seconds::ms(took.milliseconds))
    }

    /// The rates of `speeds`, each from so much on, which are of `name`.
    fn rates(
        &mut self,
        name: &str,
        speeds: impl Iterator<Item = (u64, Speed)>,
    ) -> Result<Rates, LiveError> {
        let measured = speeds.map(|(from, speed)| {
            self.note(name, speed.age_seconds);
            let rate = Rate(speed.bytes_per_second);
            Measured { from, rate }
        });
        let measured: Vec<Measured> = measured.collect();
        if measured.is_empty() && !self.gaps {
            return Err(LiveError::Unmeasured(name.to_owned()));
        }
        Ok(Rates(measured))
    }
}

fn sized(speeds: &[Sized]) -> impl Iterator<Item = (u64, Speed)> {
    speeds.iter().map(|sized| (sized.bytes, sized.speed))
}

/// The setup of what yas told: `stats` as `/api/stats` gives it and `experts` as
/// `/api/experts?heat=steps` does.
pub fn setup(stats: &str, experts: &str) -> Result<Live, LiveError> {
    let Stats {
        lanes,
        sampling,
        drafting,
    } = serde_json::from_str(stats)?;
    let told = lanes.ok_or_else(|| LiveError::Unmeasured("anything".to_owned()))?;
    let picked = serde_json::from_str(experts)?;
    let (chances, lies) = lying(&told.experts, told.cards.len(), &picked)?
        .into_iter()
        .unzip();
    let mut live = setup_of(&told, sampling, chances)?;
    live.setup.lies = lies;
    live.setup.drafting = drafting.map(|Drafting { first, further }| Drafter {
        first: Seconds::ms(first.milliseconds),
        further: Seconds::ms(further.milliseconds),
    });
    Ok(live)
}

/// The setup of what yas `told`, where sampling a token takes `sampling` and the experts are picked as
/// `chances` say, layer by layer, as many for each layer as the one with the most experts has.
///
/// Its pools are the disk, the host's memory and each card's, as far as they hold experts now. A copy
/// to or from a card goes at the speed of copies of the model's mean expert.
pub fn setup_of(
    told: &Told,
    sampling: Option<Took>,
    chances: Vec<Chance>,
) -> Result<Live, LiveError> {
    let mut ages = Ages::default();
    let model = model(&told.experts, chances)?;
    model.check()?;
    let machine = machine(told, sampling, &mut ages)?;
    let (name, age) = ages.oldest.expect("a speed at least");
    Ok(Live {
        setup: Setup {
            machine,
            model,
            lies: Vec::new(),
            drafting: None,
        },
        oldest: (name, Seconds(age)),
    })
}

/// What a view of GLADOS calls the pools, lanes and devices of `machine`, made of what yas `told`.
pub fn names(machine: &Machine, told: &Told) -> Names {
    let cards: Vec<u32> = told.cards.iter().map(|card| card.ordinal).collect();
    named(machine, &cards)
}

/// As [`names`], where yas runs on `cards`, by their numbers in their order as places.
pub(crate) fn named(machine: &Machine, cards: &[u32]) -> Names {
    let gpu = |pool: PoolId| card_of(pool).and_then(|card| cards.get(card));
    let pools = machine.pool_ids().map(|(id, pool)| match (id, gpu(id)) {
        (DISK, _) => "Disk".to_owned(),
        (HOST, _) => "RAM".to_owned(),
        (_, Some(n)) => format!("VRAM · GPU {n}"),
        (_, None) => pool.name.clone(),
    });
    let lanes =
        machine
            .lanes
            .iter()
            .map(|lane| match (lane.from, gpu(lane.from).or(gpu(lane.to))) {
                (_, Some(n)) => format!("PCIe · GPU {n}"),
                (DISK, None) => "Read".to_owned(),
                (_, None) => lane.name.clone(),
            });
    let devices = machine
        .devices
        .iter()
        .map(|device| match (device.pool, gpu(device.pool)) {
            (HOST, _) => "CPU".to_owned(),
            (_, Some(n)) => format!("GPU {n}"),
            (_, None) => device.name.clone(),
        });
    Names {
        pools: pools.collect(),
        lanes: lanes.collect(),
        devices: devices.collect(),
    }
}

/// The pools, lanes and devices of a yas on so many `cards`, as [`machine_of`] has them, with nothing told of them.
pub(crate) fn outline(cards: usize) -> Machine {
    let pool = |capacity| Pool {
        name: String::new(),
        capacity,
    };
    let lane = |from, to, over| Lane {
        name: String::new(),
        from,
        to,
        rates: Rates::default(),
        slots: Slots(1),
        over,
    };
    let device = |pool| Device {
        name: String::new(),
        pool,
        rates: Rates::default(),
        times: 1,
        row: None,
        trip: None,
    };
    let memories = iter::once(HOST).chain((0..cards).map(pool_of));
    let ways = |card| {
        let (its, up) = (pool_of(card), up_of(card));
        [lane(HOST, its, None), lane(its, HOST, Some(up))]
    };
    let room = memories.clone().map(|_| Capacity::Places(Vec::new()));
    Machine {
        name: String::new(),
        pools: iter::once(Capacity::Everything)
            .chain(room)
            .map(pool)
            .collect(),
        lanes: iter::once(lane(DISK, HOST, None))
            .chain((0..cards).flat_map(ways))
            .collect(),
        devices: memories.map(device).collect(),
        begin: Seconds(0.0),
        layer_fixed: Vec::new(),
        head: Seconds(0.0),
        sampling: Seconds(0.0),
        sizes: Vec::new(),
        adds: None,
        drafter: None,
    }
}

/// The machine of what yas `told`, as [`setup_of`] gives it.
pub fn machine_of(told: &Told, sampling: Option<Took>) -> Result<Machine, LiveError> {
    machine(told, sampling, &mut Ages::default())
}

/// As [`machine_of`], for a view alone: what yas has yet to measure has no rates or takes [`Seconds::UNMEASURED`].
///
/// # Errors
///
/// [`LiveError::Unmeasured`] when no layer has experts.
pub fn machine_to_view(told: &Told, sampling: Option<Took>) -> Result<Machine, LiveError> {
    let mut ages = Ages {
        gaps: true,
        ..Ages::default()
    };
    machine(told, sampling, &mut ages)
}

fn machine(told: &Told, sampling: Option<Took>, ages: &mut Ages) -> Result<Machine, LiveError> {
    let pool = |name: &str, places: &[Alike]| Pool {
        name: name.to_owned(),
        capacity: Capacity::Places(places.to_vec()),
    };
    let host = HOST;
    let mut pools = vec![
        Pool {
            name: "disk".to_owned(),
            capacity: Capacity::Everything,
        },
        pool("host", &told.host.places),
    ];
    let StepTokens(tokens) = told.step;
    let (step, steps) = if tokens == 1 {
        ("a token".to_owned(), String::new())
    } else {
        (
            format!("a step of {tokens} tokens"),
            format!(" in steps of {tokens} tokens"),
        )
    };
    let layer_fixed = told.experts.iter().map(|layer| {
        let name = format!("what layer {} takes besides its experts{steps}", layer.row);
        let time = (told.layers.iter()).find(|time| (time.row, time.tokens) == (layer.row, tokens));
        match (time, layer.layer_type) {
            // Steps that pass a looped layer by run it only once more, beside their items.
            (None, LayerType::Looped) => Ok(Seconds(0.0)),
            (time, _) => ages.time(&name, time.map(|time| time.took)),
        }
    });
    let layer_fixed = layer_fixed.collect::<Result<Vec<_>, LiveError>>()?;
    let longest = layer_fixed.iter().copied().fold(Seconds(0.0), Seconds::max);
    let reads = told.host.from_disk.iter();
    let reads = reads.map(|read| (read.experts, read.speed));
    let reads = ages.rates("reads of experts from disk while answering", reads)?;
    let mut lanes = vec![Lane {
        name: "read".to_owned(),
        from: DISK,
        to: host,
        rates: reads,
        slots: Slots(told.host.reads_at_once),
        over: None,
    }];
    let trip = told.host.trip.map(|trip| {
        ages.note("a layer's trip to the host", trip.age_seconds);
        Seconds::ms(trip.milliseconds)
    });
    let mut devices = vec![Device {
        name: "cpu".to_owned(),
        pool: host,
        rates: ages.rates("experts run by the host in steps", sized(&told.host.steps))?,
        times: told.host.times_over,
        row: None,
        trip,
    }];
    let layer_mean = |layer: &LayerExperts| {
        let each = layer.sizes.iter().sum::<u64>();
        each.checked_div(layer.sizes.len() as u64)
            .unwrap_or(layer.bytes)
    };
    let bytes = told.experts.iter().map(layer_mean).sum::<u64>();
    let mean = bytes.checked_div(told.experts.len() as u64);
    let mean = mean.ok_or_else(|| LiveError::Unmeasured(NO_EXPERTS.to_owned()))?;
    for (place, card) in told.cards.iter().enumerate() {
        let n = card.ordinal;
        let its = pool_of(place);
        pools.push(pool(&format!("card{n}"), &card.places));
        let up = up_of(place);
        let ways = [
            ("up", "to", host, its, &card.from_host, None),
            ("down", "from", its, host, &card.to_host, Some(up)),
        ];
        for (name, way, from, to, speeds, over) in ways {
            let rates = ages.rates(&format!("copies {way} GPU {n}"), sized(speeds))?;
            let rate = rates.get(mean);
            lanes.push(Lane {
                name: format!("{name}{n}"),
                from,
                to,
                rates: rate.map_or_else(Rates::default, Rates::flat),
                slots: Slots(
                    card.copies_at_once
                        + rate.map_or(0, |rate| copies_in(longest, Bytes(mean).at(rate))),
                ),
                over,
            });
        }
        let update = || {
            let name = format!("updates of a layer's table on GPU {n}");
            ages.time(&name, card.table_update)
        };
        let row = (card.tables > 0).then(update).transpose()?;
        let trip = card.trip.map(|trip| {
            ages.note(&format!("a layer's trip to GPU {n}"), trip.age_seconds);
            Seconds::ms(trip.milliseconds)
        });
        devices.push(Device {
            name: format!("card{n}"),
            pool: its,
            rates: ages.rates(
                &format!("experts run by GPU {n} in steps"),
                sized(&card.steps),
            )?,
            times: card.times_over,
            row,
            trip,
        });
    }
    let of_step = |times: &[PassTime]| {
        times
            .iter()
            .find(|time| time.tokens == tokens)
            .map(|time| time.took)
    };
    let begin = ages.time(
        &format!("what {step} takes before its first layer"),
        of_step(&told.begins),
    )?;
    let head = ages.time(
        &format!("what {step} takes after its last layer"),
        of_step(&told.heads),
    )?;
    let sampling = ages.time("what follows a step's head", sampling)?;
    let adds =
        adds(told, ages).or_else(|| adds_at_first(&devices[usize::from(CPU.0)], Bytes(mean)));
    Ok(Machine {
        name: "yas".to_owned(),
        pools,
        lanes,
        devices,
        begin,
        layer_fixed,
        head,
        sampling,
        sizes: sizes(told),
        adds,
        drafter: None,
    })
}

/// What copies and experts run by the host add to steps, once both were told.
fn adds(told: &Told, ages: &mut Ages) -> Option<Adds> {
    let (copied, on_host) = told.mib_copied_adds.zip(told.mib_on_host_adds)?;
    let mut byte = |name: &str, took: Took| {
        ages.note(name, took.age_seconds);
        Seconds(Seconds::ms(took.milliseconds).0 / Bytes::mib(1).0 as f64)
    };
    Some(Adds {
        copied: byte("what copies add to steps", copied),
        on_cpu: byte("what experts run by the host add to steps", on_host),
    })
}

/// What is taken for [`adds`] until steps told: a copy keeps memory from `cpu` as long as that goes over as many bytes, at
/// its rate for an expert of `bytes`.
fn adds_at_first(cpu: &Device, bytes: Bytes) -> Option<Adds> {
    let rate = cpu.rates.get(cpu.over(bytes, Tokens(1)).0)?;
    let byte = Bytes(1).at(rate);
    Some(Adds {
        copied: byte,
        on_cpu: byte,
    })
}

/// How many copies that take `each` keep a lane busy for `time`, as the host queues more only between layers.
fn copies_in(time: Seconds, each: Seconds) -> u32 {
    (time.0 / each.0).ceil() as u32
}

/// What steps took by their tokens, of each size whose every part was timed.
fn sizes(told: &Told) -> Vec<StepTimes> {
    let mut sizes: Vec<u32> = told.begins.iter().map(|begin| begin.tokens).collect();
    sizes.sort_unstable();
    sizes.dedup();
    let of = |times: &[PassTime], tokens: u32| {
        let time = times.iter().find(|time| time.tokens == tokens)?;
        Some(Seconds::ms(time.took.milliseconds))
    };
    let layer = |layer: &LayerExperts, tokens: u32| {
        let mut times = told.layers.iter();
        let time = times.find(|time| (time.row, time.tokens) == (layer.row, tokens));
        match (time, layer.layer_type) {
            (Some(time), _) => Some(Seconds::ms(time.took.milliseconds)),
            (None, LayerType::Looped) => Some(Seconds(0.0)),
            (None, LayerType::Once | LayerType::Repeats(_)) => None,
        }
    };
    let times = |tokens: u32| {
        let layers = told.experts.iter().map(|each| layer(each, tokens));
        Some(StepTimes {
            tokens: StepTokens(tokens),
            begin: of(&told.begins, tokens)?,
            layer_fixed: layers.collect::<Option<_>>()?,
            head: of(&told.heads, tokens)?,
        })
    };
    sizes.into_iter().filter_map(times).collect()
}

/// Each expert's chance by its share of the picks told, and the pool it lies in where the first `cards` places
/// are cards, layer by layer; none, on the disk, for those a layer has less than another.
fn lying(
    layers: &[LayerExperts],
    cards: usize,
    picked: &Picked,
) -> Result<Vec<(Chance, PoolId)>, LiveError> {
    let pool = |place: usize| match place.cmp(&cards) {
        Ordering::Less => pool_of(place),
        Ordering::Equal => HOST,
        Ordering::Greater => DISK,
    };
    let most = layers.iter().map(|layer| layer.experts).max();
    let most = most.unwrap_or(0) as usize;
    let mut all = Vec::new();
    for layer in layers {
        let (row, want) = (layer.row, layer.experts as usize);
        let mut shares = vec![None; want];
        let places = picked.layers.get(row).map_or(&[][..], Vec::as_slice);
        for (place, row) in places.iter().enumerate() {
            for (id, share) in row.experts.iter().zip(&row.shares_ppm) {
                if let Some(told) = shares.get_mut(*id) {
                    *told = Some((Chance(*share), pool(place)));
                }
            }
        }
        let told: Vec<(Chance, PoolId)> = shares.into_iter().flatten().collect();
        if told.len() != want {
            let got = told.len();
            return Err(LiveError::Experts { row, got, want });
        }
        all.extend(told);
        all.resize(all.len() + most - want, (Chance(0.0), DISK));
    }
    Ok(all)
}

/// The model of `layers`, whose experts are as likely as `chances` say, each layer's as many as the most.
fn model(layers: &[LayerExperts], chances: Vec<Chance>) -> Result<Model, LiveError> {
    let own = |layer: &LayerExperts| Own {
        experts: Experts(layer.experts),
        picks: Picks(layer.picks),
    };
    let own: Vec<Own> = layers.iter().map(own).collect();
    let most = own.iter().fold(own.first().copied(), |most, own| {
        most.map(|most| Own {
            experts: most.experts.max(own.experts),
            picks: most.picks.max(own.picks),
        })
    });
    let Some(Own { experts, picks }) = most else {
        return Err(LiveError::Unmeasured(NO_EXPERTS.to_owned()));
    };
    let even = own
        .iter()
        .all(|own| (own.experts, own.picks) == (experts, picks));
    let mixed = layers.iter().any(|layer| !layer.sizes.is_empty());
    let own_bytes = layers.iter().filter(|_| mixed).flat_map(|layer| {
        // An expert that the layer lacks counts as its largest.
        let sizes = layer.sizes.iter().copied().chain(iter::repeat(layer.bytes));
        sizes.take(experts.0 as usize).map(Bytes)
    });
    Ok(Model {
        name: "yas".to_owned(),
        layers: Layers(layers.len() as u32),
        experts,
        expert_bytes: layers.iter().map(|layer| Bytes(layer.bytes)).collect(),
        own_bytes: own_bytes.collect(),
        picks,
        chances,
        types: layers.iter().map(|layer| layer.layer_type).collect(),
        own: if even { Vec::new() } else { own },
    })
}
