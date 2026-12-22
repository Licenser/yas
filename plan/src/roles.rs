//! What the pools and lanes of a machine are for, and the places of its pools that are still free.

use crate::machine::{Alike, Machine};
use crate::units::{Bytes, LaneId, PoolId};

/// The pools that experts run from, and the lanes between them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Roles {
    pub(crate) host: PoolId,
    /// The lane that reads the disk into the host's memory.
    pub(crate) read: LaneId,
    /// Each card's pool and the lane that copies into it from the host.
    pub(crate) cards: Vec<(PoolId, LaneId)>,
}

impl Roles {
    /// Finds the host as the pool a disk is read into that a device runs from, and the cards as
    /// the other pools devices run from that the host copies into.
    pub(crate) fn find(machine: &Machine) -> Option<Self> {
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

/// The places of a pool that no expert was given yet, by their size, the smallest first.
#[derive(Clone, Debug)]
pub(crate) struct Free(Vec<Alike>);

impl Free {
    /// All places of `pool`.
    pub(crate) fn of(machine: &Machine, pool: PoolId) -> Self {
        Self(machine.pool(pool).places().to_vec())
    }

    /// The places left of each size.
    pub(crate) fn sizes(&self) -> &[Alike] {
        &self.0
    }

    /// Takes `count` places of the smallest size of which there are as many and that hold `bytes`; gives
    /// the size.
    pub(crate) fn take(&mut self, bytes: Bytes, count: u32) -> Option<Bytes> {
        let fits = |alike: &&mut Alike| alike.bytes >= bytes && alike.count.0 >= count;
        let places = self.0.iter_mut().find(fits)?;
        places.count.0 -= count;
        Some(places.bytes)
    }
}
