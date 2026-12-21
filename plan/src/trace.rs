//! What a run did, in the form the page reads: the simulator writes it now, and the engine is to
//! record the same later.

use crate::executor::{Counts, Instance, Updating, Wait};
use crate::machine::{Alike, Machine};
use crate::model::Model;
use crate::plan::{Event, Item, Plan, Transition};
use crate::sim::Workload;
use crate::units::{
    Bytes, Cycle, DeviceId, ExpertId, LaneId, Layer, PlaceCount, Places, PoolId, Seconds, Slot,
    Slots, Time, Tokens,
};
use serde::{Deserialize, Serialize};

/// The version of the format, raised when a change would confuse an older page.
pub const FORMAT: u32 = 8;

/// Everything one run did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub format: u32,
    /// What ran it: the simulator, or the engine.
    pub source: String,
    pub machine: Machine,
    pub model: Model,
    /// The plans that it ran by, in order, the first from the first cycle on.
    pub plans: Vec<Planned>,
    /// What the simulator was asked to run; none where the engine recorded it.
    pub workload: Option<Workload>,
    pub tokens: Vec<TokenSpan>,
    /// What was computed, in order.
    pub items: Vec<ItemSpan>,
    pub copies: Vec<CopySpan>,
    pub drops: Vec<DropMark>,
    /// The rows brought up to date.
    pub updates: Vec<UpdateSpan>,
    /// Waits for a source, space or a lane. Waits for gates are only tallied in the summary, as
    /// nearly every step waits for its gate.
    pub waits: Vec<WaitSpan>,
    pub expiries: Vec<ExpiryMark>,
    pub runs: Vec<RunMark>,
    /// For each pool, the bytes held or being copied into it, from each time they changed.
    pub occupancy: Vec<Vec<Sample>>,
    pub broken: Vec<Broken>,
    pub summary: Summary,
}

/// A plan, and the moves made once that lead to it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Planned {
    /// The cycle it took over before.
    pub from: Cycle,
    pub transition: Transition,
    pub plan: Plan,
}

/// When a step ran, from the end of the one before.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenSpan {
    pub cycle: Cycle,
    pub start: Time,
    pub end: Time,
    /// The tokens it took the answer on by.
    #[serde(default = "one")]
    pub kept: Tokens,
    /// The drafts it read, and what making them took at its start.
    #[serde(default)]
    pub drafts: Tokens,
    #[serde(default)]
    pub drafting: Seconds,
}

/// What a step without drafts keeps.
fn one() -> Tokens {
    Tokens(1)
}

/// When an item of a token was computed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemSpan {
    pub cycle: Cycle,
    pub item: Item,
    /// When every step due by its start was done and the item before it had ended.
    pub start: Time,
    /// When a layer's fixed part was done and its experts were picked; the end of any other item.
    pub routed: Time,
    pub end: Time,
}

/// A copy, from start to end.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopySpan {
    pub instance: Instance,
    pub expert: ExpertId,
    pub lane: LaneId,
    pub slot: Slot,
    pub from: PoolId,
    pub to: PoolId,
    pub bytes: Bytes,
    pub start: Time,
    pub end: Time,
}

/// A drop.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DropMark {
    pub instance: Instance,
    pub expert: ExpertId,
    pub pool: PoolId,
    pub at: Time,
}

/// A row brought up to date, from start to end.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpdateSpan {
    pub row: Updating,
    pub start: Time,
    pub end: Time,
}

/// A wait of one step, for one thing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaitSpan {
    pub instance: Instance,
    pub expert: ExpertId,
    pub wait: Wait,
    pub start: Time,
    pub end: Time,
}

/// A step that was not done when its expiry was due, which waited for it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpiryMark {
    pub instance: Instance,
    pub expert: ExpertId,
    pub expiry: Event,
    pub at: Time,
}

/// Where a picked expert ran, and what that took.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunMark {
    pub cycle: Cycle,
    pub layer: Layer,
    pub expert: ExpertId,
    pub device: DeviceId,
    pub from: PoolId,
    /// When the device began to run it, after the runs before it and any read from the disk.
    pub start: Time,
    pub cost: Seconds,
    /// In how many pools besides the disk it lay.
    pub places: Places,
}

/// The bytes a pool held from `at` on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub at: Time,
    pub used: Bytes,
}

/// Something that broke a limit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Broken {
    /// A pool held more experts than it has places for.
    PoolOver {
        pool: PoolId,
        /// Its places of one size, and how many of them were taken.
        places: Alike,
        taken: PlaceCount,
        at: Time,
    },
    /// A lane ran more copies than it may.
    LaneOver {
        lane: LaneId,
        running: u32,
        slots: Slots,
        at: Time,
    },
    /// An expert was dropped from the pool it ran from, while its layer ran.
    DroppedWhileRunning {
        expert: ExpertId,
        pool: PoolId,
        at: Time,
    },
}

/// The numbers at a glance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub tokens: Tokens,
    /// The steps that gave them, and the drafts read and kept.
    #[serde(default)]
    pub steps: u64,
    #[serde(default)]
    pub drafts_read: u64,
    #[serde(default)]
    pub drafts_kept: u64,
    /// From the first token's start to the last token's end.
    pub seconds: Seconds,
    /// The mean time of a token.
    pub per_token: Seconds,
    /// The mean time of a token in the run's second half, once the first cycles moved the stable
    /// experts into place.
    pub steady_per_token: Seconds,
    /// What a token of that half spent its time on.
    pub parts: Parts,
    /// How many items waited for steps due by their start or for a row, and how long.
    pub waited: Tally,
    /// How many rows were brought up to date, and what that took.
    pub rows: Tally,
    /// What the executor counted; `two_places` is the open measurement of how often a picked
    /// expert lay in two places.
    pub counts: Counts,
    /// The picked experts that were read from the disk to run, and how long their reads took.
    pub picks_read: Tally,
    pub waits: Waits,
    /// The bytes each lane copied.
    pub copied: Vec<Bytes>,
    pub broken: u64,
}

/// The mean time of a token, by what it went to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Parts {
    pub begin: Seconds,
    /// The layers together, their experts among them.
    pub layers: Seconds,
    pub head: Seconds,
    pub sampling: Seconds,
    #[serde(default)]
    pub drafting: Seconds,
    /// The items' waits for steps due by their start and for rows.
    pub waited: Seconds,
}

/// How often and how long steps waited, by what for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Waits {
    pub gate: Tally,
    pub source: Tally,
    pub space: Tally,
    pub lane: Tally,
    #[serde(default)]
    pub running: Tally,
}

/// How many waits, and how long they took together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Tally {
    pub count: u64,
    pub seconds: Seconds,
}

impl Waits {
    /// Adds a wait for `wait` that took `took`.
    pub fn add(&mut self, wait: Wait, took: Seconds) {
        let tally = match wait {
            Wait::Gate => &mut self.gate,
            Wait::Source { .. } => &mut self.source,
            Wait::Space { .. } => &mut self.space,
            Wait::Lane { .. } => &mut self.lane,
            Wait::Running => &mut self.running,
        };
        tally.count += 1;
        tally.seconds += took;
    }
}
