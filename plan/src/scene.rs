//! A view of GLADOS's work: the machine's pools and devices, the links between them and how busy each
//! was over some steps, laid out on a grid for a page to draw.

mod drawing;
mod loading;
#[cfg(test)]
mod tests;
mod words;

pub use drawing::{DOT, DOTS, Frame, LETTERING, Label, Lettering, Look, Point};
pub use loading::{Coming, Load, loading};

use crate::flow::{DeviceWork, Flows, Moves, Now, Shown};
use crate::machine::Machine;
use crate::units::{
    Bytes, DeviceId, LaneId, MoveCount, PerSecond, PlaceCount, PoolId, Rate, Saturation, Seconds,
    Share, StepCount,
};
use serde::Serialize;
use std::collections::VecDeque;

/// What to call the pools, lanes and devices, each by its id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Names {
    pub pools: Vec<String>,
    pub lanes: Vec<String>,
    pub devices: Vec<String>,
}

impl Names {
    /// The names `machine` gives them itself.
    pub fn of(machine: &Machine) -> Self {
        Self {
            pools: machine.pools.iter().map(|pool| pool.name.clone()).collect(),
            lanes: machine.lanes.iter().map(|lane| lane.name.clone()).collect(),
            devices: (machine.devices.iter())
                .map(|device| device.name.clone())
                .collect(),
        }
    }
}

/// A pool or a device, by its place among the machine's pools and then its devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct ComponentId(pub u32);

/// A column of the grid, the disk's 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Column(pub u32);

/// A row of the grid, the top one 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Row(pub u32);

/// Where on the grid a component is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Cell {
    pub column: Column,
    pub row: Row,
}

/// What a saturation is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The time its work took, as timed.
    Timed,
    /// The time its counted work takes by GLADOS's model of the machine.
    Modelled,
    /// The share of its places that hold an expert or have one copied into them.
    Held,
}

/// The least saturation of each shade from the second on.
const LEAST: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// What each shade of saturation stands for, the idlest first.
pub const SHADES: [&str; LEAST.len() + 2] = [
    "no saturation",
    "under 25%",
    "25–50%",
    "50–75%",
    "75–100%",
    "100% and up",
];

/// A step of the scale saturation is drawn on, by its place in [`SHADES`], or the shade after them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Shade(usize);

impl Shade {
    /// That of weights a load brings.
    pub const COMING: Self = Self(SHADES.len());

    /// The shade of `saturation`, where there is one.
    pub fn of(saturation: Option<Saturation>) -> Self {
        let reached = |saturation: Saturation| {
            let reached = LEAST.iter().take_while(|least| saturation.0 >= **least);
            Self(1 + reached.count())
        };
        saturation.map_or(Self(0), reached)
    }
}

/// The bar under a part's picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Bar {
    /// How long it is, 1 being all of its track; more where the part was busier than it can be.
    pub share: f64,
    pub shade: Shade,
}

impl Bar {
    /// That of a part of `saturation`.
    fn of(saturation: Option<Saturation>) -> Self {
        Self {
            share: saturation.map_or(0.0, |saturation| saturation.0),
            shade: Shade::of(saturation),
        }
    }
}

/// What a component is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum What {
    /// A pool that holds every expert, with the reads from disk under way.
    Disk { pool: PoolId, reading: MoveCount },
    /// A pool with places for experts: the bytes of those taken and of all, and the experts dropped a
    /// second of the steps' time.
    Memory {
        pool: PoolId,
        taken: Bytes,
        places: Bytes,
        drops: Option<PerSecond>,
    },
    /// A device that runs experts from `pool`.
    Device { device: DeviceId, pool: PoolId },
}

/// A pool or a device, and how busy it was.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Component {
    pub name: String,
    pub what: What,
    pub cell: Cell,
    pub saturation: Option<Saturation>,
    pub shade: Shade,
    pub source: Source,
    pub bar: Option<Bar>,
    pub look: Look,
    /// Where its picture is drawn.
    pub picture: Frame,
    pub label: Label,
    /// What its hover panel says.
    pub hover: Vec<String>,
}

/// What moved a second of the steps' time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Flowing {
    pub moves: PerSecond,
    pub bytes: Rate,
}

impl Flowing {
    fn of(moves: Moves, time: Seconds) -> Option<Self> {
        Some(Self {
            moves: PerSecond(per(moves.count.0 as f64, time)?),
            bytes: Rate(per(moves.bytes.0 as f64, time)?),
        })
    }
}

/// A lane over a queue: one way of the link.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Way {
    pub lane: LaneId,
    pub from: ComponentId,
    pub to: ComponentId,
    /// The most it copies a second, where measured.
    pub rate: Option<Rate>,
    /// What plans moved over it.
    pub plan: Option<Flowing>,
    /// What picks moved over it.
    pub picks: Option<Flowing>,
    /// The copies that waited for a free slot, a second of the steps' time.
    pub slot_waits: Option<PerSecond>,
    /// Its latest moves of the steps shown, the oldest first.
    pub recent: Vec<Shown>,
}

/// What a link is.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Linked {
    /// A queue that copies experts, with the copies it runs.
    Queue {
        name: String,
        running: MoveCount,
        ways: Vec<Way>,
    },
    /// A device that runs the experts its pool holds; its saturation is of those runs alone.
    Runs,
    /// The way of a load's weights, as fast as they come, with so many dots under way.
    Weights { rate: Option<Rate>, dots: usize },
}

/// A link between two components, and how busy it was.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Link {
    /// A queue's lane's pools from and to, or a device and the pool it runs from.
    pub ends: [ComponentId; 2],
    /// How many links before it join the same two components, so that a page draws them apart.
    pub track: u32,
    pub saturation: Option<Saturation>,
    pub shade: Shade,
    pub what: Linked,
    /// The curve it is drawn along, from its start through two control points to its end.
    pub curve: [Point; 4],
    /// A queue's name and figures.
    pub label: Option<Label>,
    /// What its hover panel says.
    pub hover: Vec<String>,
}

/// A machine's components and links, and how busy each was over some steps.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Scene {
    pub steps: StepCount,
    /// The steps a second of the passes' time.
    pub steps_per_second: Option<PerSecond>,
    /// The tokens a second of the time that answers took to write them.
    pub tokens_per_second: Option<PerSecond>,
    /// The share of the passes' time they waited for moves.
    pub waited: Option<Share>,
    /// What the answer under way does and how fast, or how far a load has come, in words.
    pub summary: String,
    /// What the drawing shows, for who cannot see it.
    pub about: &'static str,
    /// How many columns and rows the cells take.
    pub columns: Column,
    pub rows: Row,
    /// The pools by `PoolId`, then the devices by `DeviceId`.
    pub components: Vec<Component>,
    /// The graphics cards, each around its memory and what runs from it.
    pub cards: Vec<Frame>,
    /// The queues by the `LaneId` of their own lane, then the devices' runs by `DeviceId`.
    pub links: Vec<Link>,
    /// What each shade stands for, where the drawing goes by saturation.
    pub shades: &'static [&'static str],
    /// The width and height of the drawing.
    pub size: Point,
    pub lettering: Lettering,
    /// The width of a move's dot.
    pub dot: f64,
}

/// The scene of what `flows` came to on `machine`, where things stand as `now` says.
///
/// # Panics
///
/// When a device of `machine` runs from a pool it does not have, as no checked machine does.
pub fn scene(machine: &Machine, names: &Names, flows: &Flows, now: &Now, reading: bool) -> Scene {
    let mut scene = undrawn(machine, names, flows, now);
    scene.summary = words::summary(reading, scene.tokens_per_second, scene.waited);
    let words = words::tell(&mut scene);
    drawing::draw(machine, &mut scene, &words);
    scene
}

/// As [`scene`], with nothing in its place yet and no words but the names.
fn undrawn(machine: &Machine, names: &Names, flows: &Flows, now: &Now) -> Scene {
    let time = flows.time;
    let (pool_cells, device_cells, columns, rows) = cells(machine);
    let pool = |pool: PoolId| ComponentId(u32::from(pool.0));
    let device =
        |device: DeviceId| ComponentId((machine.pools.len() + usize::from(device.0)) as u32);

    let pools = machine.pool_ids().map(|(id, its)| {
        let at = usize::from(id.0);
        let (what, saturation, source) = if machine.is_disk(id) {
            let reads = machine.lane_ids().filter(|(_, lane)| lane.from == id);
            let busy = reads.fold(Seconds(0.0), |busy, (lane, _)| {
                busy + carried(machine, flows, lane)
            });
            let reading = now.reading;
            let what = What::Disk { pool: id, reading };
            (what, saturation(busy, time), Source::Modelled)
        } else {
            let taken = now.taken.get(at).map_or(&[][..], Vec::as_slice);
            let taken = bytes_of(taken.iter().map(|&(alike, count)| (alike.bytes, count)));
            let places = bytes_of(its.places().iter().map(|alike| (alike.bytes, alike.count)));
            let held = (places.0 > 0).then_some(Saturation(taken.0 as f64 / places.0 as f64));
            let drops = flows.drops.get(at).copied().unwrap_or_default();
            let drops = per(drops.0 as f64, time).map(PerSecond);
            let what = What::Memory {
                pool: id,
                taken,
                places,
                drops,
            };
            (what, held, Source::Held)
        };
        Component {
            name: named(&names.pools, at, &its.name),
            what,
            cell: pool_cells[at],
            saturation,
            shade: Shade::of(saturation),
            source,
            bar: Some(Bar::of(saturation)),
            look: Look::default(),
            picture: Frame::default(),
            label: Label::default(),
            hover: Vec::new(),
        }
    });

    let idle = DeviceWork::default();
    let work = |id: DeviceId| flows.devices.get(usize::from(id.0)).unwrap_or(&idle);
    let experts = |id: DeviceId| {
        let (its, work) = (machine.device(id), work(id));
        let modelled = || work.over.takes(&its.rates) + work.priced;
        work.timed.unwrap_or_else(modelled)
    };
    let devices = machine.device_ids().map(|(id, its)| {
        let at = usize::from(id.0);
        let work = work(id);
        let items = work
            .items
            .iter()
            .map(|(&item, count)| Seconds(machine.fixed(item).0 * count.0 as f64));
        let busy = items.fold(experts(id), |busy, item| busy + item);
        let timed = work.timed.is_some() && work.items.is_empty();
        let saturation = saturation(busy, time);
        Component {
            name: named(&names.devices, at, &its.name),
            what: What::Device {
                device: id,
                pool: its.pool,
            },
            cell: device_cells[at],
            saturation,
            shade: Shade::of(saturation),
            source: if timed {
                Source::Timed
            } else {
                Source::Modelled
            },
            bar: Some(Bar::of(saturation)),
            look: Look::default(),
            picture: Frame::default(),
            label: Label::default(),
            hover: Vec::new(),
        }
    });
    let components = pools.chain(devices).collect();

    let queues = machine
        .lane_ids()
        .filter(|&(id, _)| machine.queue(id) == id);
    let queues = queues.map(|(id, its)| {
        let over = machine
            .lane_ids()
            .filter(|&(lane, _)| machine.queue(lane) == id);
        let ways: Vec<Way> = over
            .map(|(lane, its)| {
                let flow = flows.lanes.get(usize::from(lane.0)).copied();
                let flow = flow.unwrap_or_default();
                Way {
                    lane,
                    from: pool(its.from),
                    to: pool(its.to),
                    rate: its.most(),
                    plan: Flowing::of(flow.plan, time),
                    picks: Flowing::of(flow.picks, time),
                    slot_waits: per(flow.slot_waits.0 as f64, time).map(PerSecond),
                    recent: flows.recent.of(lane).copied().collect(),
                }
            })
            .collect();
        let busy = (ways.iter()).fold(Seconds(0.0), |busy, way| {
            busy + carried(machine, flows, way.lane)
        });
        let saturation = saturation(busy, time);
        let running = now.running.get(usize::from(id.0)).copied();
        Link {
            ends: [pool(its.from), pool(its.to)],
            track: 0,
            saturation,
            shade: Shade::of(saturation),
            what: Linked::Queue {
                name: named(&names.lanes, usize::from(id.0), &its.name),
                running: running.unwrap_or_default(),
                ways,
            },
            curve: [Point::default(); 4],
            label: None,
            hover: Vec::new(),
        }
    });
    let runs = machine.device_ids().map(|(id, its)| {
        let saturation = saturation(experts(id), time);
        Link {
            ends: [device(id), pool(its.pool)],
            track: 0,
            saturation,
            shade: Shade::of(saturation),
            what: Linked::Runs,
            curve: [Point::default(); 4],
            label: None,
            hover: Vec::new(),
        }
    });
    let mut links: Vec<Link> = queues.chain(runs).collect();
    for at in 0..links.len() {
        let joins = |link: &Link| joined(link.ends) == joined(links[at].ends);
        let before = links[..at].iter().filter(|link| joins(link)).count();
        links[at].track = before as u32;
    }

    let steps_per_second = per(flows.steps.0 as f64, time).map(PerSecond);
    let written = (flows.written.0 > 0).then_some(flows.written.0 as f64);
    let tokens_per_second = written.and_then(|tokens| per(tokens, flows.writing));
    let waited = per(flows.waited.0, time).map(Share);
    Scene {
        steps: flows.steps,
        steps_per_second,
        tokens_per_second: tokens_per_second.map(PerSecond),
        waited,
        summary: String::new(),
        about: "The machine's parts and links, each coloured by how busy it was",
        columns,
        rows,
        components,
        cards: Vec::new(),
        links,
        shades: &SHADES,
        size: Point::default(),
        lettering: LETTERING,
        dot: DOT,
    }
}

/// So much a second of `time`, where any passed.
fn per(amount: f64, time: Seconds) -> Option<f64> {
    let per = amount / time.0;
    (time.0 > 0.0 && per.is_finite()).then_some(per)
}

/// The saturation of work that took `busy` of `time`, where any passed.
fn saturation(busy: Seconds, time: Seconds) -> Option<Saturation> {
    per(busy.0, time).map(Saturation)
}

/// The time what moved over `lane` takes at its most, unmeasured where that is.
fn carried(machine: &Machine, flows: &Flows, lane: LaneId) -> Seconds {
    let flow = flows.lanes.get(usize::from(lane.0)).copied();
    let flow = flow.unwrap_or_default();
    let bytes = flow.plan.bytes + flow.picks.bytes;
    let most = machine.lane(lane).most();
    if bytes.0 == 0 {
        return Seconds(0.0);
    }
    most.map_or(Seconds::UNMEASURED, |most| bytes.at(most))
}

/// The bytes of places of each size.
fn bytes_of(places: impl Iterator<Item = (Bytes, PlaceCount)>) -> Bytes {
    let bytes = places.map(|(bytes, count)| bytes.0 * u64::from(count.0));
    Bytes(bytes.sum())
}

/// The name at `at` of `names`, or `own` where they have none.
fn named(names: &[String], at: usize, own: &str) -> String {
    names.get(at).map_or(own, String::as_str).to_owned()
}

/// The two ends of a link, either way round.
fn joined([one, other]: [ComponentId; 2]) -> [ComponentId; 2] {
    [one.min(other), one.max(other)]
}

/// Each pool's column, its fewest lanes either way from a disk, and those no lane reaches from one
/// after the farthest.
fn columns(machine: &Machine) -> Vec<u32> {
    let disks = machine.pool_ids().map(|(id, _)| machine.is_disk(id));
    let mut column: Vec<Option<u32>> = disks.map(|disk| disk.then_some(0)).collect();
    let disks = machine.pool_ids().filter(|&(id, _)| machine.is_disk(id));
    let mut next: VecDeque<PoolId> = disks.map(|(id, _)| id).collect();
    while let Some(pool) = next.pop_front() {
        let beyond = column[usize::from(pool.0)].map(|column| column + 1);
        for lane in &machine.lanes {
            let other = if lane.from == pool {
                lane.to
            } else if lane.to == pool {
                lane.from
            } else {
                continue;
            };
            let its = &mut column[usize::from(other.0)];
            if its.is_none() {
                *its = beyond;
                next.push_back(other);
            }
        }
    }
    let farthest = column.iter().flatten().max().map_or(0, |column| column + 1);
    let column = column.into_iter();
    column.map(|column| column.unwrap_or(farthest)).collect()
}

/// The cells of the pools and of the devices, each device under its pool, and the columns and rows
/// they take.
fn cells(machine: &Machine) -> (Vec<Cell>, Vec<Cell>, Column, Row) {
    let columns = columns(machine);
    let mut filled = vec![0; columns.iter().max().map_or(0, |column| column + 1) as usize];
    let mut pools = Vec::with_capacity(machine.pools.len());
    let mut devices: Vec<Option<Cell>> = vec![None; machine.devices.len()];
    for (id, _) in machine.pool_ids() {
        let column = columns[usize::from(id.0)];
        let rows = &mut filled[column as usize];
        let mut next = || {
            *rows += 1;
            Cell {
                column: Column(column),
                row: Row(*rows - 1),
            }
        };
        pools.push(next());
        for (device, _) in machine.device_ids().filter(|(_, device)| device.pool == id) {
            devices[usize::from(device.0)] = Some(next());
        }
    }
    let devices = devices
        .into_iter()
        .map(|cell| cell.expect("a device's pool"));
    let rows = filled.iter().copied().max().unwrap_or(0);
    let columns = Column(filled.len() as u32);
    (pools, devices.collect(), columns, Row(rows))
}
