//! The values plans, the executor and the simulator deal in, each its own type.

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, Sub};

/// A number of bytes.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Bytes(pub u64);

impl Bytes {
    /// So many gibibytes.
    pub const fn gib(gib: u64) -> Self {
        Self(gib << 30)
    }

    /// So many mebibytes.
    pub const fn mib(mib: u64) -> Self {
        Self(mib << 20)
    }

    /// The time these bytes take at `rate`.
    pub fn at(self, rate: Rate) -> Seconds {
        Seconds(self.0 as f64 / rate.0)
    }
}

impl Add for Bytes {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl AddAssign for Bytes {
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
}

impl Sub for Bytes {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
}

impl fmt::Display for Bytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1} MiB", self.0 as f64 / (1u64 << 20) as f64)
    }
}

/// How fast a lane copies, in bytes each second.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Rate(pub f64);

impl Rate {
    /// So many gigabytes (10⁹ bytes) each second.
    pub const fn gb(gb: f64) -> Self {
        Self(gb * 1e9)
    }
}

/// How fast work goes that there is `from` up to twice as much of.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub from: u64,
    pub rate: Rate,
}

/// How fast work goes by how much of it there is at once, as measured for some doublings of it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Rates(pub Vec<Measured>);

impl Rates {
    /// The same rate for any amount.
    pub fn flat(rate: Rate) -> Self {
        Self(vec![Measured { from: 1, rate }])
    }

    /// The rate of `amount` of work, by the nearest doubling measured, the lower of two as near.
    ///
    /// # Panics
    ///
    /// When none was measured.
    pub fn at(&self, amount: u64) -> Rate {
        self.get(amount).expect("a rate that was measured")
    }

    /// As [`Rates::at`], where any was measured.
    pub fn get(&self, amount: u64) -> Option<Rate> {
        let doublings = |amount: u64| amount.max(1).ilog2();
        let far = |measured: &&Measured| {
            let from = doublings(measured.from);
            (from.abs_diff(doublings(amount)), from)
        };
        let nearest = self.0.iter().min_by_key(far);
        nearest.map(|measured| measured.rate)
    }

    /// Whether some rate was measured and each is one that work gets done at.
    pub fn work(&self) -> bool {
        let quick = |measured: &Measured| measured.rate.0.is_finite() && measured.rate.0 > 0.0;
        !self.0.is_empty() && self.0.iter().all(quick)
    }
}

/// A span of time, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Seconds(pub f64);

impl Seconds {
    /// The time of what was never timed, which leaves every sum it is part of unmeasured.
    pub const UNMEASURED: Self = Self(f64::NAN);

    /// So many milliseconds.
    pub const fn ms(ms: f64) -> Self {
        Self(ms / 1e3)
    }

    /// The longer of the two.
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }
}

impl Add for Seconds {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl AddAssign for Seconds {
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
}

/// A moment of a run, in seconds since it began.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Time(pub f64);

impl Add<Seconds> for Time {
    type Output = Self;
    fn add(self, span: Seconds) -> Self {
        Self(self.0 + span.0)
    }
}

impl Sub for Time {
    type Output = Seconds;
    fn sub(self, earlier: Self) -> Seconds {
        Seconds(self.0 - earlier.0)
    }
}

/// A layer of the model, counted from the first.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Layer(pub u32);

/// How many layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Layers(pub u32);

impl Layers {
    /// Each of them, the first first.
    pub fn each(self) -> impl Iterator<Item = Layer> {
        (0..self.0).map(Layer)
    }
}

/// An expert's place among its layer's experts.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct ExpertIndex(pub u32);

/// How many experts each layer has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Experts(pub u32);

/// An expert of the model: its layer and its place in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertId {
    pub layer: Layer,
    pub index: ExpertIndex,
}

impl ExpertId {
    pub const fn new(layer: u32, index: u32) -> Self {
        Self {
            layer: Layer(layer),
            index: ExpertIndex(index),
        }
    }

    /// Its place among all the model's experts, layer by layer, where each layer has `experts`.
    pub fn flat(self, experts: Experts) -> usize {
        self.layer.0 as usize * experts.0 as usize + self.index.0 as usize
    }
}

/// Some of the experts of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSet {
    /// How many experts each layer has.
    experts: Experts,
    /// Whether each expert is among them, by `ExpertId::flat`, as far as the last that is.
    among: Vec<bool>,
}

impl ExpertSet {
    /// None of the experts of layers with `experts` each.
    pub fn none(experts: Experts) -> Self {
        let among = Vec::new();
        Self { experts, among }
    }

    /// Adds `expert`.
    pub fn insert(&mut self, expert: ExpertId) {
        let at = expert.flat(self.experts);
        if self.among.len() <= at {
            self.among.resize(at + 1, false);
        }
        self.among[at] = true;
    }

    /// Whether `expert` is among them.
    pub fn contains(&self, expert: ExpertId) -> bool {
        let at = expert.flat(self.experts);
        self.among.get(at).copied().unwrap_or(false)
    }

    /// Whether none is.
    pub fn is_empty(&self) -> bool {
        self.among.is_empty()
    }
}

impl fmt::Display for ExpertId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}E{}", self.layer.0, self.index.0)
    }
}

/// How many experts each token picks in each layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Picks(pub u32);

/// How many tokens a run decodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Tokens(pub u32);

/// How many tokens a step runs through the layers together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StepTokens(pub u32);

impl StepTokens {
    /// That of a step of a single token, the fewest a step runs.
    pub const ONE: Self = Self(1);
}

/// One run of the plan, once for each token, counted from the first.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Cycle(pub u32);

/// How many cycles one moment lies after another.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Cycles(pub u32);

impl Add<Cycles> for Cycle {
    type Output = Cycle;
    fn add(self, later: Cycles) -> Cycle {
        Cycle(self.0 + later.0)
    }
}

/// A memory pool of a machine: a card's memory, host memory or the disk.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PoolId(pub u16);

/// A lane of a machine, which copies from one pool to another.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct LaneId(pub u16);

/// A device of a machine that runs experts: a card or the CPU.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DeviceId(pub u16);

/// How many copies a lane may run at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Slots(pub u32);

/// One of a lane's slots, each running at most one copy.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Slot(pub u32);

/// An expert's place in the plan's order: the lower goes first where two want the same space or
/// lane.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Rank(pub u32);

/// One of an expert's actions in the plan, counted from its first.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Step(pub u32);

/// How many places for experts of one size a pool has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PlaceCount(pub u32);

/// In how many memory pools an expert lies, the disk aside.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Places(pub u32);

/// How likely a drafter says that a draft and all before it hit, from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Belief(pub f64);

/// How likely an expert is to be picked, against the others of its layer: a weight, not a share.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Chance(pub f64);

/// How many steps ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StepCount(pub u64);

/// So many tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TokenCount(pub u64);

/// How many moves of experts, copies or reads, there were.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MoveCount(pub u64);

/// How many times a device ran an item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RunCount(pub u64);

/// How busy something was: the share of a span its work took, or of its places taken; above 1 where
/// the work outran the rate it is modelled at.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Saturation(pub f64);

/// So many of something a second.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct PerSecond(pub f64);

/// A part of a whole, from none at 0 to all of it at 1.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Share(pub f64);
