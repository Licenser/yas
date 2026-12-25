//! What the moves of experts and the devices' runs came to over steps, and where things stand at a moment: what
//! a view of GLADOS's work is drawn from.

#[cfg(test)]
mod tests;

use crate::machine::Alike;
use crate::plan::Item;
use crate::scene::DOTS;
use crate::units::{
    Bytes, DeviceId, ExpertId, LaneId, MoveCount, PlaceCount, PoolId, Rates, RunCount, Seconds,
    StepCount, TokenCount,
};
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::ops::AddAssign;

/// What had an expert move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    /// A plan's move.
    Plan,
    /// The picks: the read of an expert a pass missed, or a copy or read made for the passes' picks.
    Picks,
}

/// Moves of experts, and their bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moves {
    pub count: MoveCount,
    pub bytes: Bytes,
}

impl AddAssign<&Self> for Moves {
    fn add_assign(&mut self, other: &Self) {
        self.count.0 += other.count.0;
        self.bytes += other.bytes;
    }
}

/// What moved over a lane, by what had it move.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LaneFlow {
    pub plan: Moves,
    pub picks: Moves,
    /// Copies that waited for a free slot of the lane.
    pub slot_waits: MoveCount,
}

impl AddAssign<&Self> for LaneFlow {
    fn add_assign(&mut self, other: &Self) {
        self.plan += &other.plan;
        self.picks += &other.picks;
        self.slot_waits.0 += other.slot_waits.0;
    }
}

/// Bytes by the doubling they lie in, as a device's rates go by doublings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Doublings([Bytes; DOUBLINGS]);

/// One doubling for each bit of a count of bytes.
const DOUBLINGS: usize = u64::BITS as usize;

impl Default for Doublings {
    fn default() -> Self {
        Self([Bytes(0); DOUBLINGS])
    }
}

impl Doublings {
    /// Adds a run that went over `over`.
    pub fn add(&mut self, over: Bytes) {
        let doubling = over.0.max(1).ilog2() as usize;
        self.0[doubling] += over;
    }

    /// What its runs take at `rates`, each at the rate of the bytes it went over; unmeasured where they have none.
    pub fn takes(&self, rates: &Rates) -> Seconds {
        let doublings = (0..u64::BITS).zip(&self.0);
        let run = doublings.filter(|(_, bytes)| bytes.0 > 0);
        run.fold(Seconds(0.0), |took, (doubling, &bytes)| {
            let rate = rates.get(1 << doubling);
            took + rate.map_or(Seconds::UNMEASURED, |rate| bytes.at(rate))
        })
    }
}

impl AddAssign<&Self> for Doublings {
    fn add_assign(&mut self, other: &Self) {
        for (ours, theirs) in self.0.iter_mut().zip(other.0) {
            *ours += theirs;
        }
    }
}

/// What a device ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceWork {
    /// What its runs of experts took, where they are timed.
    pub timed: Option<Seconds>,
    /// The bytes its runs of experts went over, for the runs that go at its rates.
    pub over: Doublings,
    /// What its other runs of experts take by prices of their own, as those of a prompt's pass do.
    pub priced: Seconds,
    /// How often it ran each item besides its experts.
    pub items: BTreeMap<Item, RunCount>,
}

impl AddAssign<&Self> for DeviceWork {
    fn add_assign(&mut self, other: &Self) {
        if let Some(took) = other.timed {
            *self.timed.get_or_insert_default() += took;
        }
        self.over += &other.over;
        self.priced += other.priced;
        for (&item, runs) in &other.items {
            self.items.entry(item).or_default().0 += runs.0;
        }
    }
}

/// What the moves of experts and the devices' runs came to over some passes through the layers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flows {
    /// The steps among the passes.
    pub steps: StepCount,
    /// The time of every pass whose moves and runs are counted, prompts' too, each from its begin to its end.
    pub time: Seconds,
    /// The time the passes waited for moves.
    pub waited: Seconds,
    /// The tokens that answers went on from after their prompts.
    pub written: TokenCount,
    /// The time those tokens took, what lies between the passes included.
    pub writing: Seconds,
    /// By `LaneId`.
    pub lanes: Vec<LaneFlow>,
    /// The experts dropped from each pool, by `PoolId`.
    pub drops: Vec<MoveCount>,
    /// By `DeviceId`.
    pub devices: Vec<DeviceWork>,
    /// The latest moves over each lane.
    pub recent: Recent,
}

impl Flows {
    /// Counts a step: a pass of `time` that waited `waited` for moves.
    pub fn stepped(&mut self, time: Seconds, waited: Seconds) {
        self.steps.0 += 1;
        self.passed(time, waited);
    }

    /// Counts a pass of `time`, a step's or a prompt's, that waited `waited` for moves.
    pub fn passed(&mut self, time: Seconds, waited: Seconds) {
        self.time += time;
        self.waited += waited;
    }

    /// Counts `tokens` that an answer went on from, which took `time` from the ones before.
    pub fn wrote(&mut self, tokens: TokenCount, time: Seconds) {
        self.written.0 += tokens.0;
        self.writing += time;
    }

    /// Counts a move of `bytes` over `lane` that `by` made.
    pub fn moved(&mut self, lane: LaneId, by: By, bytes: Bytes) {
        let flow = at(&mut self.lanes, usize::from(lane.0));
        let moves = match by {
            By::Plan => &mut flow.plan,
            By::Picks => &mut flow.picks,
        };
        moves.count.0 += 1;
        moves.bytes += bytes;
    }

    /// Counts the move `shown`, and keeps it among the latest over its lane.
    pub fn arrived(&mut self, shown: Shown) {
        self.moved(shown.lane, shown.by, shown.bytes);
        self.recent.push(shown);
    }

    /// Counts a copy over `lane` that waited for a free slot.
    pub fn waited_for_slot(&mut self, lane: LaneId) {
        at(&mut self.lanes, usize::from(lane.0)).slot_waits.0 += 1;
    }

    /// Counts an expert dropped from `pool`.
    pub fn dropped(&mut self, pool: PoolId) {
        at(&mut self.drops, usize::from(pool.0)).0 += 1;
    }

    /// Counts a run of experts on `device` that went over `over`, and what it took where timed.
    pub fn ran(&mut self, device: DeviceId, over: Bytes, took: Option<Seconds>) {
        let work = at(&mut self.devices, usize::from(device.0));
        work.over.add(over);
        if let Some(took) = took {
            *work.timed.get_or_insert_default() += took;
        }
    }

    /// Counts a run of experts on `device` that takes `takes` by a price of its own.
    pub fn priced(&mut self, device: DeviceId, takes: Seconds) {
        at(&mut self.devices, usize::from(device.0)).priced += takes;
    }

    /// Counts a run of `item` on `device`, its experts aside.
    pub fn computed(&mut self, device: DeviceId, item: Item) {
        let work = at(&mut self.devices, usize::from(device.0));
        work.items.entry(item).or_default().0 += 1;
    }
}

impl AddAssign<&Self> for Flows {
    fn add_assign(&mut self, other: &Self) {
        self.steps.0 += other.steps.0;
        self.time += other.time;
        self.waited += other.waited;
        self.wrote(other.written, other.writing);
        add_each(&mut self.lanes, &other.lanes, |ours, theirs| {
            *ours += theirs
        });
        add_each(&mut self.drops, &other.drops, |ours, theirs| {
            ours.0 += theirs.0
        });
        add_each(&mut self.devices, &other.devices, |ours, theirs| {
            *ours += theirs
        });
        self.recent += &other.recent;
    }
}

/// The one of `all` at `at`, which grows to hold it.
fn at<T: Default>(all: &mut Vec<T>, at: usize) -> &mut T {
    if all.len() <= at {
        all.resize_with(at + 1, T::default);
    }
    &mut all[at]
}

/// Adds each of `theirs` to the one of `ours` at its place, `ours` growing to hold them all.
fn add_each<T: Default>(ours: &mut Vec<T>, theirs: &[T], add: impl Fn(&mut T, &T)) {
    if ours.len() < theirs.len() {
        ours.resize_with(theirs.len(), T::default);
    }
    for (ours, theirs) in ours.iter_mut().zip(theirs) {
        add(ours, theirs);
    }
}

/// A move to show.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Shown {
    /// The expert, by the model's row of its layer.
    pub expert: ExpertId,
    pub lane: LaneId,
    pub by: By,
    pub bytes: Bytes,
}

/// The latest moves over each lane, as many of each as a link shows at once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Recent {
    /// By `LaneId`, the oldest first.
    lanes: Vec<VecDeque<Shown>>,
}

impl Recent {
    /// Notes `shown`, the latest over its lane.
    pub fn push(&mut self, shown: Shown) {
        let lane = at(&mut self.lanes, usize::from(shown.lane.0));
        lane.push_back(shown);
        if lane.len() > DOTS {
            lane.pop_front();
        }
    }

    /// Those over `lane`, the oldest first.
    pub fn of(&self, lane: LaneId) -> impl Iterator<Item = &Shown> {
        self.lanes.get(usize::from(lane.0)).into_iter().flatten()
    }
}

impl AddAssign<&Self> for Recent {
    /// Notes the moves of `other` as later than its own.
    fn add_assign(&mut self, other: &Self) {
        other
            .lanes
            .iter()
            .flatten()
            .for_each(|&shown| self.push(shown));
    }
}

/// Where things stand at a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Now {
    /// The places of each pool that hold an expert or have one copied into them, by their size, by `PoolId`.
    pub taken: Vec<Vec<(Alike, PlaceCount)>>,
    /// The copies each lane's queue runs, by `LaneId`.
    pub running: Vec<MoveCount>,
    /// The reads from disk under way.
    pub reading: MoveCount,
}
