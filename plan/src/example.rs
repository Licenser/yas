//! Made-up machines, a made-up model and an example plan builder, so that there is something to
//! run. None of this is the planner: the planner is to be a pure function from a machine to a
//! plan, and is not designed yet. The machines are invented and differ on purpose, so that nothing
//! gets fitted to one box.

#[cfg(test)]
mod tests;

use crate::machine::{Capacity, Device, Lane, Machine, Pool};
use crate::model::Model;
use crate::plan::{Action, Entry, Expiry, Moment, Plan, Target, Transition};
use crate::units::{
    Bytes, Chance, ExpertId, Experts, LaneId, Layer, Layers, Picks, PoolId, Rate, Rates, Seconds,
    Slots,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The layers of the example model, and the bytes of each of its experts.
const LAYERS: usize = 24;
const EXPERT: Bytes = Bytes::mib(8);

/// How the made-up pick chances lean.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Skew {
    /// Every expert as likely as the others.
    Even,
    /// The `n`-th likeliest of a layer as likely as `1 / n^exponent`, in an order shuffled for
    /// each layer.
    Zipf { exponent: f64 },
}

/// A model of 24 layers of 64 experts of 8 MiB, of which each token picks 6, with chances that
/// lean as `skew` says, shuffled by `seed`.
pub fn model(skew: Skew, seed: u64) -> Model {
    let layers = Layers(LAYERS as u32);
    let experts = Experts(64);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut chances = Vec::with_capacity(layers.0 as usize * experts.0 as usize);
    for _ in layers.each() {
        let first = chances.len();
        chances.extend((1..=experts.0).map(|nth| match skew {
            Skew::Even => Chance(1.0),
            Skew::Zipf { exponent } => Chance(f64::from(nth).powf(-exponent)),
        }));
        shuffle(&mut chances[first..], &mut rng);
    }
    Model {
        name: "example-moe".to_owned(),
        layers,
        experts,
        expert_bytes: vec![EXPERT; LAYERS],
        picks: Picks(6),
        chances,
    }
}

/// Shuffles `items` evenly.
fn shuffle<T>(items: &mut [T], rng: &mut StdRng) {
    for last in (1..items.len()).rev() {
        let other = rng.random_range(0..=last);
        items.swap(last, other);
    }
}

/// The example machines, each named for what sets it apart.
pub fn machines() -> Vec<Machine> {
    vec![one_card(), two_cards(), slow_disk()]
}

/// One card, a quick disk and plenty of host memory.
pub fn one_card() -> Machine {
    let pools = vec![
        disk(),
        memory("host", Bytes::gib(3)),
        memory("card0", Bytes::mib(1536)),
    ];
    let lanes = vec![
        lane("read", 0, 1, Rate::gb(3.0), 8),
        lane("up0", 1, 2, Rate::gb(24.0), 2),
        lane("down0", 2, 1, Rate::gb(24.0), 2),
    ];
    let devices = vec![
        device("cpu", 1, Seconds::ms(0.5)),
        device("card0", 2, Seconds::ms(0.03)),
    ];
    Machine {
        name: "one-card".to_owned(),
        pools,
        lanes,
        devices,
        begin: Seconds::ms(0.4),
        layer_fixed: vec![Seconds::ms(0.25); LAYERS],
        head: Seconds::ms(0.9),
        sampling: Seconds::ms(0.05),
    }
}

/// Two smaller cards, each with its own lanes.
pub fn two_cards() -> Machine {
    let pools = vec![
        disk(),
        memory("host", Bytes::gib(3)),
        memory("card0", Bytes::gib(1)),
        memory("card1", Bytes::gib(1)),
    ];
    let lanes = vec![
        lane("read", 0, 1, Rate::gb(3.0), 8),
        lane("up0", 1, 2, Rate::gb(24.0), 2),
        lane("up1", 1, 3, Rate::gb(24.0), 2),
        lane("down0", 2, 1, Rate::gb(24.0), 2),
        lane("down1", 3, 1, Rate::gb(24.0), 2),
    ];
    let devices = vec![
        device("cpu", 1, Seconds::ms(0.5)),
        device("card0", 2, Seconds::ms(0.03)),
        device("card1", 3, Seconds::ms(0.03)),
    ];
    Machine {
        name: "two-cards".to_owned(),
        pools,
        lanes,
        devices,
        begin: Seconds::ms(0.4),
        layer_fixed: vec![Seconds::ms(0.3); LAYERS],
        head: Seconds::ms(0.9),
        sampling: Seconds::ms(0.05),
    }
}

/// One card, a slow disk with few readers, less host memory and a slower CPU and bus.
pub fn slow_disk() -> Machine {
    let pools = vec![
        disk(),
        memory("host", Bytes::gib(2)),
        memory("card0", Bytes::mib(1536)),
    ];
    let lanes = vec![
        lane("read", 0, 1, Rate::gb(0.4), 4),
        lane("up0", 1, 2, Rate::gb(12.0), 1),
        lane("down0", 2, 1, Rate::gb(12.0), 1),
    ];
    let devices = vec![
        device("cpu", 1, Seconds::ms(0.8)),
        device("card0", 2, Seconds::ms(0.04)),
    ];
    Machine {
        name: "slow-disk".to_owned(),
        pools,
        lanes,
        devices,
        begin: Seconds::ms(0.4),
        layer_fixed: vec![Seconds::ms(0.3); LAYERS],
        head: Seconds::ms(0.9),
        sampling: Seconds::ms(0.05),
    }
}

fn disk() -> Pool {
    Pool {
        name: "disk".to_owned(),
        capacity: Capacity::Everything,
    }
}

fn memory(name: &str, capacity: Bytes) -> Pool {
    Pool {
        name: name.to_owned(),
        capacity: Capacity::Bytes(capacity),
    }
}

fn lane(name: &str, from: u16, to: u16, rate: Rate, slots: u32) -> Lane {
    Lane {
        name: name.to_owned(),
        from: PoolId(from),
        to: PoolId(to),
        rates: Rates::flat(rate),
        slots: Slots(slots),
        over: None,
    }
}

/// A device that runs an expert of the example model in `expert`, and picks by rows where it is a card.
fn device(name: &str, pool: u16, expert: Seconds) -> Device {
    Device {
        name: name.to_owned(),
        pool: PoolId(pool),
        rates: Rates::flat(Rate(EXPERT.0 as f64 / expert.0)),
        times: 1,
        row: (name != "cpu").then_some(Seconds::ms(0.05)),
    }
}

/// How the example plan builder lays out its plan.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// How many experts of each layer, not kept on a card, are copied onto one just before their
    /// layer and dropped after it.
    pub rotate: u32,
    /// How many layers before its own a rotating expert's copy may start.
    pub lookahead: Layers,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            rotate: 2,
            lookahead: Layers(1),
        }
    }
}

/// Why the example builder cannot lay out a plan for a machine.
#[derive(Debug, Error, PartialEq)]
pub enum ExampleError {
    #[error("no lane reads the disk into a pool the CPU runs from")]
    NoHost,
    #[error("the lookahead must be at least one layer and fewer than the model has")]
    Lookahead,
}

/// The pools and lanes the example builder uses.
#[derive(Clone, Debug, PartialEq)]
struct Roles {
    host: PoolId,
    /// The lane that reads the disk into the host's memory.
    read: LaneId,
    /// Each card's pool and the lane that copies into it from the host.
    cards: Vec<(PoolId, LaneId)>,
}

impl Roles {
    /// Finds the host as the pool a disk is read into that a device runs from, and the cards as
    /// the other pools devices run from that the host copies into.
    fn find(machine: &Machine) -> Option<Self> {
        let runs = |pool: PoolId| machine.devices.iter().any(|device| device.pool == pool);
        let lanes = machine.lane_ids();
        let mut reads = lanes.filter(|(_, lane)| machine.is_disk(lane.from) && runs(lane.to));
        let (read, host) = reads.next().map(|(id, lane)| (id, lane.to))?;
        let cards = machine
            .lane_ids()
            .filter(|(_, lane)| lane.from == host && runs(lane.to));
        let cards = cards.map(|(id, lane)| (lane.to, id)).collect();
        Some(Self { host, read, cards })
    }
}

/// An example plan, only to have something to run, and the transition to it from a cold start: it keeps
/// the hottest experts on the cards and in host memory, and rotates a few experts of each layer onto a
/// card for their layer.
///
/// The transition puts every expert where it stays, and those that rotate where each cycle starts with
/// them, so the plan has only the latter. An expert kept on a card gets there by way of host memory and
/// leaves no copy there, as nothing takes its place; one that rotates keeps its copy there, from which
/// it comes back in every cycle. The transition's order is the cards' experts, hottest first, then the
/// rotating ones by layer, then the others kept in host memory, hottest first.
pub fn example_plan(
    machine: &Machine,
    model: &Model,
    settings: Settings,
) -> Result<(Transition, Plan), ExampleError> {
    let roles = Roles::find(machine).ok_or(ExampleError::NoHost)?;
    let lookahead = settings.lookahead.0;
    if lookahead == 0 || lookahead >= model.layers.0 {
        return Err(ExampleError::Lookahead);
    }
    let bytes = |pool: PoolId| match machine.pool(pool).capacity {
        Capacity::Bytes(capacity) => capacity.0,
        Capacity::Everything => u64::MAX,
    };
    let mut host_room = bytes(roles.host);
    // The experts that take turns may be of the largest layers.
    let largest = model.expert_bytes.iter().max().map_or(0, |bytes| bytes.0);
    let reserve = u64::from(settings.rotate * (lookahead + 1)) * largest;
    let rooms = roles.cards.iter().map(|(pool, _)| bytes(*pool));
    let mut card_room: Vec<u64> = rooms.map(|room| room.saturating_sub(reserve)).collect();

    let mut hottest: Vec<ExpertId> = model.every().collect();
    hottest.sort_by(|a, b| model.heat(*b).total_cmp(&model.heat(*a)));
    let mut placed = vec![false; model.count()];

    // The hottest go onto the cards in turn.
    let mut kept = Vec::new();
    let mut turn = 0;
    for &expert in &hottest {
        let bytes = model.bytes(expert).0;
        if card_room.iter().all(|room| *room < bytes) {
            break;
        }
        while card_room[turn % card_room.len()] < bytes {
            turn += 1;
        }
        let card = turn % card_room.len();
        card_room[card] -= bytes;
        turn += 1;
        placed[expert.flat(model.experts)] = true;
        kept.push((expert, card));
    }

    // The hottest others of each layer rotate onto the layer's card.
    let mut rotating = Vec::new();
    if !roles.cards.is_empty() {
        for layer in model.layers.each() {
            let card = layer.0 as usize % roles.cards.len();
            let others = hottest.iter().filter(|expert| expert.layer == layer);
            let others = others.filter(|expert| !placed[expert.flat(model.experts)]);
            let others = others.take(settings.rotate as usize).copied();
            let others: Vec<ExpertId> = others.collect();
            for expert in others {
                let bytes = model.bytes(expert).0;
                if host_room < bytes {
                    break;
                }
                host_room -= bytes;
                placed[expert.flat(model.experts)] = true;
                rotating.push((expert, card));
            }
        }
    }

    // The hottest of the rest stay in host memory.
    let mut hosted = Vec::new();
    for &expert in &hottest {
        let bytes = model.bytes(expert).0;
        if host_room < bytes {
            break;
        }
        if !placed[expert.flat(model.experts)] {
            host_room -= bytes;
            placed[expert.flat(model.experts)] = true;
            hosted.push(expert);
        }
    }

    let read = Target::Held {
        pool: roles.host,
        lane: roles.read,
    };
    let once = |target: Target, expiry: Expiry| Action {
        target,
        gate: Moment::FIRST,
        expiry,
    };
    let stable = |target, expert: ExpertId| once(target, Expiry::next(Moment::start(expert.layer)));
    let up = |card: usize| {
        let (pool, lane) = roles.cards[card];
        Target::Held { pool, lane }
    };
    let mut moves = Vec::with_capacity(kept.len() + rotating.len() + hosted.len());
    let mut entries = Vec::with_capacity(rotating.len());
    for (expert, card) in kept {
        let (pool, lane) = roles.cards[card];
        let by = roles.read;
        let steps = vec![stable(Target::Brought { pool, by, lane }, expert)];
        moves.push(Entry { expert, steps });
    }
    for (expert, card) in rotating {
        let (pool, _) = roles.cards[card];
        let layers = model.layers.0;
        let own = expert.layer.0;
        let drop = Action {
            target: Target::Dropped { pool },
            gate: Moment::end(expert.layer),
            expiry: if own + 1 < layers {
                Expiry::within(Moment::start(Layer(own + 1)))
            } else {
                Expiry::next(Moment::start(Layer(0)))
            },
        };
        let (before, steps) = if own >= lookahead {
            let gate = Moment::start(Layer(own - lookahead));
            let copy = Action {
                target: up(card),
                gate,
                expiry: Expiry::within(Moment::start(expert.layer)),
            };
            (vec![once(read, Expiry::within(gate))], vec![copy, drop])
        } else {
            // The copy for this layer starts near the end of the cycle before, so that each cycle starts
            // with the expert on the card.
            let copy = Action {
                target: up(card),
                gate: Moment::start(Layer(layers + own - lookahead)),
                expiry: Expiry::next(Moment::start(expert.layer)),
            };
            let due = Expiry::within(Moment::start(expert.layer));
            (vec![once(read, due), once(up(card), due)], vec![drop, copy])
        };
        moves.push(Entry {
            expert,
            steps: before,
        });
        entries.push(Entry { expert, steps });
    }
    for expert in hosted {
        moves.push(Entry {
            expert,
            steps: vec![stable(read, expert)],
        });
    }
    Ok((Transition { moves }, Plan::new(model.layers, entries)))
}
