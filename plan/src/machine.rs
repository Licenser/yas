//! A machine as plans see it: memory pools, the lanes that copy between them, and the devices that
//! run experts. Every number is a parameter, so that nothing fits one box.

#[cfg(test)]
mod tests;

use crate::plan::Item;
use crate::units::{
    Bytes, DeviceId, LaneId, PlaceCount, PoolId, Rate, Rates, Seconds, Slots, StepTokens, Tokens,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The most pools of a machine, and the most sizes of a pool's places, so that where an expert lies
/// takes a byte a pool.
pub const MOST_POOLS: usize = 16;
pub const MOST_SIZES: usize = 255;

/// The pools, lanes and devices of one machine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Machine {
    pub name: String,
    /// Each card's memory, host memory and the disk, by `PoolId`.
    pub pools: Vec<Pool>,
    /// The lanes, by `LaneId`.
    pub lanes: Vec<Lane>,
    /// The cards and the CPU, by `DeviceId`.
    pub devices: Vec<Device>,
    /// What a step takes before its first layer.
    pub begin: Seconds,
    /// What each layer takes besides its routed experts, by `Layer`: attention, norms, the router.
    pub layer_fixed: Vec<Seconds>,
    /// What the scores take after the last layer.
    pub head: Seconds,
    /// What follows the head until the next step begins: sampling, and drafts where they are made.
    pub sampling: Seconds,
    /// What steps take by their tokens, the fewest first; where none is listed, every step the same.
    #[serde(default)]
    pub sizes: Vec<StepTimes>,
    /// What copies beside a step and experts run by the CPU add to it, where known.
    #[serde(default)]
    pub adds: Option<Adds>,
    /// What drafting takes, where something drafts.
    #[serde(default)]
    pub drafter: Option<Drafter>,
}

/// What steps of so many tokens take besides their experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepTimes {
    pub tokens: StepTokens,
    pub begin: Seconds,
    pub layer_fixed: Vec<Seconds>,
    pub head: Seconds,
}

/// What each byte adds to a step: of the experts copied beside it, and of those the CPU goes over to run them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Adds {
    pub copied: Seconds,
    pub on_cpu: Seconds,
}

/// What a drafter takes besides its experts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Drafter {
    /// Until the first draft is made.
    pub first: Seconds,
    /// For each draft after it.
    pub further: Seconds,
}

impl Drafter {
    /// The same without the times of `experts`, as far as it has as much.
    pub fn without(self, experts: Self) -> Self {
        let less = |all: Seconds, its: Seconds| Seconds((all.0 - its.0).max(0.0));
        Self {
            first: less(self.first, experts.first),
            further: less(self.further, experts.further),
        }
    }

    /// What making `drafts` drafts takes.
    pub fn takes(&self, drafts: Tokens) -> Seconds {
        match drafts.0 {
            0 => Seconds(0.0),
            drafts => self.first + Seconds(self.further.0 * f64::from(drafts - 1)),
        }
    }
}

/// A memory that holds experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pool {
    pub name: String,
    pub capacity: Capacity,
}

/// How much a pool holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capacity {
    /// An expert in each of its places, by their size, the smallest first.
    Places(Vec<Alike>),
    /// Every expert, always: the disk.
    Everything,
}

/// Places for experts that are of one size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Alike {
    pub bytes: Bytes,
    pub count: PlaceCount,
}

impl Pool {
    /// Its places for experts by their size, the smallest first; a disk has none.
    pub fn places(&self) -> &[Alike] {
        match &self.capacity {
            Capacity::Places(places) => places,
            Capacity::Everything => &[],
        }
    }
}

/// A way to copy experts from one pool to another, as from the disk to host memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lane {
    pub name: String,
    pub from: PoolId,
    pub to: PoolId,
    /// How fast the copies it runs at once go together, by how many they are; each gets as much.
    pub rates: Rates,
    /// How many copies it may run at once, as so many disk readers.
    pub slots: Slots,
    /// The lane whose slots its copies take, where both go over one queue.
    pub over: Option<LaneId>,
}

impl Lane {
    /// The most it copies a second, with as many of its slots busy as go the fastest together, where measured.
    pub fn most(&self) -> Option<Rate> {
        // Rates go by doublings, so the first count of each doubling stands for all of it.
        let doublings = 0..=self.slots.0.max(1).ilog2();
        let rates = doublings.filter_map(|doubling| self.rates.get(1 << doubling));
        rates.reduce(|most, rate| Rate(most.0.max(rate.0)))
    }
}

/// What runs experts: a card or the CPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Device {
    pub name: String,
    /// The pool it runs experts from.
    pub pool: PoolId,
    /// How fast it runs the experts of a layer, by the bytes it goes over for them all.
    pub rates: Rates,
    /// How many times it goes over an expert's bytes to run it for one token.
    pub times: u32,
    /// What bringing a layer's row up to date takes, its list of the experts in the pool, where the
    /// device picks by one.
    pub row: Option<Seconds>,
    /// What the rows' way to a later card and their sums' way back add to a step for each layer with a pick there,
    /// once timed. Forecasts have it in what a layer takes besides its experts.
    #[serde(default)]
    pub trip: Option<Seconds>,
}

impl Device {
    /// How long running experts of `bytes` in all takes for one token of a layer.
    pub fn takes(&self, bytes: Bytes) -> Seconds {
        self.goes(self.over(bytes, Tokens(1)))
    }

    /// The bytes it goes over to run an expert of `bytes` for `tokens` tokens: once more for each after the first.
    pub fn over(&self, bytes: Bytes, tokens: Tokens) -> Bytes {
        Bytes(bytes.0 * (u64::from(self.times) + u64::from(tokens.0.saturating_sub(1))))
    }

    /// How long it takes to go over `bytes` of experts.
    pub fn goes(&self, bytes: Bytes) -> Seconds {
        bytes.at(self.rates.at(bytes.0))
    }
}

/// Where a picked expert runs, and what that takes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub device: DeviceId,
    /// The pool it is run from: the device's own, or the disk when it is read first.
    pub from: PoolId,
    /// The lane that reads it first, where only the disk holds it.
    pub read: Option<LaneId>,
    /// What running it alone takes, once it is read.
    pub cost: Seconds,
}

/// What makes a machine unusable.
#[derive(Debug, Error, PartialEq)]
pub enum MachineError {
    #[error("no pool holds every expert, so none can be read")]
    NoDisk,
    #[error("{0} pools are more than the {MOST_POOLS} a machine may have")]
    Pools(usize),
    #[error(
        "pool {0:?} must tell its places by size, the smallest first, and at most {MOST_SIZES}"
    )]
    Places(PoolId),
    #[error("lane {0:?} names a pool that does not exist")]
    LanePool(LaneId),
    #[error("lane {0:?} copies a pool to itself")]
    LaneLoop(LaneId),
    #[error("lane {0:?} copies into the disk")]
    LaneIntoDisk(LaneId),
    #[error("lane {0:?} has no slots or no rate")]
    LaneIdle(LaneId),
    #[error("lane {0:?} goes over the queue of a lane that does not exist or has none of its own")]
    LaneQueue(LaneId),
    #[error("device {0:?} names a pool that does not exist or is the disk")]
    DevicePool(DeviceId),
    #[error("device {0:?} has no rate")]
    DeviceIdle(DeviceId),
    #[error("no lane copies from the disk into a pool a device runs from")]
    NoRead,
    #[error("the times of steps must go by their tokens, the fewest first, and tell every layer")]
    Sizes,
}

impl Machine {
    /// What bringing a layer's row for `pool` up to date takes, where a device picks from there by one.
    pub fn row(&self, pool: PoolId) -> Option<Seconds> {
        let device = self.devices.iter().find(|device| device.pool == pool)?;
        device.row
    }

    /// What `item` takes, a layer besides its experts.
    pub fn fixed(&self, item: Item) -> Seconds {
        match item {
            Item::Begin => self.begin,
            Item::Layer(layer) => self.layer_fixed[layer.0 as usize],
            Item::Head => self.head,
            Item::Sampling => self.sampling,
        }
    }

    /// As [`Machine::fixed`], in a step of `tokens`; one of a size not told takes as long as the next larger.
    pub fn fixed_in(&self, item: Item, tokens: StepTokens) -> Seconds {
        let told = self.sizes.iter().find(|times| times.tokens >= tokens);
        let Some(times) = told.or(self.sizes.last()) else {
            return self.fixed(item);
        };
        match item {
            Item::Begin => times.begin,
            Item::Layer(layer) => times.layer_fixed[layer.0 as usize],
            Item::Head => times.head,
            Item::Sampling => self.sampling,
        }
    }

    pub fn pool(&self, pool: PoolId) -> &Pool {
        &self.pools[usize::from(pool.0)]
    }

    pub fn lane(&self, lane: LaneId) -> &Lane {
        &self.lanes[usize::from(lane.0)]
    }

    pub fn device(&self, device: DeviceId) -> &Device {
        &self.devices[usize::from(device.0)]
    }

    /// The lane whose slots the copies of `lane` take: its own, unless it goes over another's queue.
    pub fn queue(&self, lane: LaneId) -> LaneId {
        self.lane(lane).over.unwrap_or(lane)
    }

    /// The pools with their ids.
    pub fn pool_ids(&self) -> impl Iterator<Item = (PoolId, &Pool)> {
        (0u16..).map(PoolId).zip(&self.pools)
    }

    /// The lanes with their ids.
    pub fn lane_ids(&self) -> impl Iterator<Item = (LaneId, &Lane)> {
        (0u16..).map(LaneId).zip(&self.lanes)
    }

    /// The devices with their ids.
    pub fn device_ids(&self) -> impl Iterator<Item = (DeviceId, &Device)> {
        (0u16..).map(DeviceId).zip(&self.devices)
    }

    /// Whether `pool` is a disk, which holds every expert.
    pub fn is_disk(&self, pool: PoolId) -> bool {
        self.pool(pool).capacity == Capacity::Everything
    }

    /// Fails unless the machine hangs together: lanes and devices name pools that exist, and the
    /// disk can be read into a pool some device runs from.
    pub fn check(&self) -> Result<(), MachineError> {
        let pools = self.pools.len();
        if !self.pool_ids().any(|(id, _)| self.is_disk(id)) {
            return Err(MachineError::NoDisk);
        }
        if pools > MOST_POOLS {
            return Err(MachineError::Pools(pools));
        }
        for (id, pool) in self.pool_ids() {
            let places = pool.places();
            let rising = places.is_sorted_by(|a, b| a.bytes < b.bytes);
            if !rising || places.len() > MOST_SIZES {
                return Err(MachineError::Places(id));
            }
        }
        for (id, lane) in self.lane_ids() {
            if usize::from(lane.from.0) >= pools || usize::from(lane.to.0) >= pools {
                return Err(MachineError::LanePool(id));
            }
            if lane.from == lane.to {
                return Err(MachineError::LaneLoop(id));
            }
            if self.is_disk(lane.to) {
                return Err(MachineError::LaneIntoDisk(id));
            }
            if lane.slots.0 == 0 || !lane.rates.work() {
                return Err(MachineError::LaneIdle(id));
            }
            let queue = |over: LaneId| self.lanes.get(usize::from(over.0));
            let own = |over| queue(over).is_some_and(|lane| lane.over.is_none());
            if lane.over.is_some_and(|over| !own(over)) {
                return Err(MachineError::LaneQueue(id));
            }
        }
        for (id, device) in self.device_ids() {
            if usize::from(device.pool.0) >= pools || self.is_disk(device.pool) {
                return Err(MachineError::DevicePool(id));
            }
            if device.times == 0 || !device.rates.work() {
                return Err(MachineError::DeviceIdle(id));
            }
        }
        let layers = |times: &StepTimes| times.layer_fixed.len() == self.layer_fixed.len();
        let rising = self.sizes.is_sorted_by(|a, b| a.tokens < b.tokens);
        if !rising || !self.sizes.iter().all(layers) {
            return Err(MachineError::Sizes);
        }
        let read = |lane: &Lane| {
            self.is_disk(lane.from) && self.devices.iter().any(|device| device.pool == lane.to)
        };
        if !self.lanes.iter().any(read) {
            return Err(MachineError::NoRead);
        }
        Ok(())
    }

    /// Where an expert of `bytes` that lies in the pools `holds` says runs: the device that runs it
    /// soonest. An expert held by none of the devices' pools is read from the disk first, by the lane
    /// whose device has it run soonest if that lane does nothing else.
    ///
    /// This is a gut default, kept in one place so that it is easy to change.
    pub fn fastest(&self, bytes: Bytes, holds: impl Fn(PoolId) -> bool) -> Option<Run> {
        let soonest = |a: &Run, b: &Run| a.cost.0.total_cmp(&b.cost.0);
        let held = self.device_ids().filter(|(_, device)| holds(device.pool));
        let held = held.map(|(id, device)| Run {
            device: id,
            from: device.pool,
            read: None,
            cost: device.takes(bytes),
        });
        // Only what lies nowhere else is read from the disk.
        held.min_by(soonest).or_else(|| {
            let reads = self.lane_ids().filter(|(_, lane)| self.is_disk(lane.from));
            let runs = reads.flat_map(|(read, lane)| {
                let devices = self
                    .device_ids()
                    .filter(|(_, device)| device.pool == lane.to);
                devices.map(move |(id, device)| {
                    let run = Run {
                        device: id,
                        from: lane.from,
                        read: Some(read),
                        cost: device.takes(bytes),
                    };
                    (bytes.at(lane.rates.at(1)) + run.cost, run)
                })
            });
            let first = runs.min_by(|(a, _), (b, _)| a.0.total_cmp(&b.0));
            first.map(|(_, run)| run)
        })
    }
}
