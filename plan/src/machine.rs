//! A machine as plans see it: memory pools, the lanes that copy between them, and the devices that
//! run experts. Every number is a parameter, so that nothing fits one box.

#[cfg(test)]
mod tests;

use crate::units::{Bytes, DeviceId, LaneId, PoolId, Rate, Seconds, Slots};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
    /// What each layer takes besides its routed experts: attention, norms, the router.
    pub layer_fixed: Seconds,
}

/// A memory that holds experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pool {
    pub name: String,
    pub capacity: Capacity,
}

/// How much a pool holds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capacity {
    /// At most so many bytes of experts.
    Bytes(Bytes),
    /// Every expert, always: the disk.
    Everything,
}

/// A way to copy experts from one pool to another, as from the disk to host memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lane {
    pub name: String,
    pub from: PoolId,
    pub to: PoolId,
    /// How fast it copies, shared by the copies it runs at once.
    pub rate: Rate,
    /// How many copies it may run at once, as so many disk readers.
    pub slots: Slots,
}

/// What runs experts: a card or the CPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Device {
    pub name: String,
    /// The pool it runs experts from.
    pub pool: PoolId,
    /// What running one expert for one token takes.
    pub expert: Seconds,
}

/// Where a picked expert runs, and what that takes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub device: DeviceId,
    /// The pool it is run from: the device's own, or the disk when it is read first.
    pub from: PoolId,
    /// The lane that reads it first, where only the disk holds it.
    pub read: Option<LaneId>,
    /// What running it takes, once it is read.
    pub cost: Seconds,
}

/// What makes a machine unusable.
#[derive(Debug, Error, PartialEq)]
pub enum MachineError {
    #[error("no pool holds every expert, so none can be read")]
    NoDisk,
    #[error("lane {0:?} names a pool that does not exist")]
    LanePool(LaneId),
    #[error("lane {0:?} copies a pool to itself")]
    LaneLoop(LaneId),
    #[error("lane {0:?} copies into the disk")]
    LaneIntoDisk(LaneId),
    #[error("lane {0:?} has no slots or no rate")]
    LaneIdle(LaneId),
    #[error("device {0:?} names a pool that does not exist or is the disk")]
    DevicePool(DeviceId),
    #[error("no lane copies from the disk into a pool a device runs from")]
    NoRead,
}

impl Machine {
    pub fn pool(&self, pool: PoolId) -> &Pool {
        &self.pools[usize::from(pool.0)]
    }

    pub fn lane(&self, lane: LaneId) -> &Lane {
        &self.lanes[usize::from(lane.0)]
    }

    pub fn device(&self, device: DeviceId) -> &Device {
        &self.devices[usize::from(device.0)]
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
            let quick = lane.rate.0.is_finite() && lane.rate.0 > 0.0;
            if lane.slots.0 == 0 || !quick {
                return Err(MachineError::LaneIdle(id));
            }
        }
        for (id, device) in self.device_ids() {
            if usize::from(device.pool.0) >= pools || self.is_disk(device.pool) {
                return Err(MachineError::DevicePool(id));
            }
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
            cost: device.expert,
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
                        cost: device.expert,
                    };
                    (bytes.at(lane.rate) + device.expert, run)
                })
            });
            let first = runs.min_by(|(a, _), (b, _)| a.0.total_cmp(&b.0));
            first.map(|(_, run)| run)
        })
    }
}
