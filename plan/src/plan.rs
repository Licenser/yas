//! Plans: what each expert that moves should do, step by step, in each cycle of the plan.
//!
//! A plan runs once for each token. Its entries are in the planner's order, which decides between
//! ready actions that want the same space or lane; each entry is one expert's actions in the order
//! they run, so an expert's next step is simply its next action. An action is a target, so it is
//! done at once where its target already holds: the first cycle makes every move, and later cycles
//! only those that rotate.

#[cfg(test)]
mod tests;

use crate::machine::Machine;
use crate::model::Model;
use crate::units::{Cycle, Cycles, ExpertId, LaneId, Layer, PoolId, Rank, Step};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use thiserror::Error;

/// The experts that move, in the planner's order: the outer index is an expert's `Rank`, not its
/// id, so the plan holds only the experts that move.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub entries: Vec<Entry>,
}

/// One expert's actions, in the order they run within each cycle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub expert: ExpertId,
    pub steps: Vec<Action>,
}

/// What should be true of the entry's expert, from when on, and by when.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub target: Target,
    /// The event of the cycle after which it may start.
    pub gate: Moment,
    /// The event it is due by, which waits until it is done.
    pub expiry: Expiry,
}

/// What an action makes true.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    /// The expert is held in `pool`, copied over `lane` where it is not; the lane copies into it.
    Held { pool: PoolId, lane: LaneId },
    /// As `Held`, where `by` copies the expert to what the lane copies from if that lacks it; the copy
    /// there leaves again once `pool` holds the expert.
    Brought {
        pool: PoolId,
        by: LaneId,
        lane: LaneId,
    },
    /// The expert is not held in `pool`, which frees its space there.
    Dropped { pool: PoolId },
}

impl Target {
    /// The pool the target is about.
    pub fn pool(self) -> PoolId {
        match self {
            Self::Held { pool, .. } | Self::Brought { pool, .. } | Self::Dropped { pool } => pool,
        }
    }
}

/// An event within a cycle: a layer starts or ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Moment {
    pub layer: Layer,
    pub edge: Edge,
}

/// Which end of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Start,
    End,
}

impl Moment {
    /// The first of each cycle.
    pub const FIRST: Self = Self::start(Layer(0));

    /// Where `layer` starts.
    pub const fn start(layer: Layer) -> Self {
        Self {
            layer,
            edge: Edge::Start,
        }
    }

    /// Where `layer` ends.
    pub const fn end(layer: Layer) -> Self {
        Self {
            layer,
            edge: Edge::End,
        }
    }
}

/// When an action is due: a moment so many cycles after the one it runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Expiry {
    pub cycles: Cycles,
    pub moment: Moment,
}

impl Expiry {
    /// `moment` of the same cycle.
    pub const fn within(moment: Moment) -> Self {
        Self {
            cycles: Cycles(0),
            moment,
        }
    }

    /// `moment` of the next cycle.
    pub const fn next(moment: Moment) -> Self {
        Self {
            cycles: Cycles(1),
            moment,
        }
    }
}

/// A moment of one cycle. Events come in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Event {
    pub cycle: Cycle,
    pub moment: Moment,
}

impl Event {
    /// The event an action of `cycle` expires at.
    pub fn expiry(cycle: Cycle, expiry: Expiry) -> Self {
        Self {
            cycle: cycle + expiry.cycles,
            moment: expiry.moment,
        }
    }
}

/// Where a plan does not hang together.
#[derive(Debug, Error, PartialEq)]
pub enum PlanError {
    #[error("entry {0:?} has no steps")]
    NoSteps(Rank),
    #[error("entry {0:?} names an expert the model does not have")]
    Expert(Rank),
    #[error("entry {0:?} repeats an expert an earlier entry has")]
    Repeated(Rank),
    #[error("step {1:?} of entry {0:?} names a pool or lane that does not exist")]
    Missing(Rank, Step),
    #[error("step {1:?} of entry {0:?} copies over a lane into another pool")]
    LaneElsewhere(Rank, Step),
    #[error("step {1:?} of entry {0:?} drops from the disk")]
    DropsDisk(Rank, Step),
    #[error("step {1:?} of entry {0:?} names a layer the model does not have")]
    Layer(Rank, Step),
    #[error("step {1:?} of entry {0:?} has a gate before the one of the step before")]
    GateBack(Rank, Step),
    #[error("step {1:?} of entry {0:?} expires no later than its gate")]
    ExpiresFirst(Rank, Step),
}

impl Plan {
    /// The entries with their ranks.
    pub fn ranked(&self) -> impl Iterator<Item = (Rank, &Entry)> {
        (0u32..).map(Rank).zip(&self.entries)
    }

    /// The entry of `rank`.
    pub fn entry(&self, rank: Rank) -> &Entry {
        &self.entries[rank.0 as usize]
    }

    /// Fails unless every entry names an expert of `model` once, its steps name pools and lanes of
    /// `machine` that fit, their gates do not go back within a cycle, and each expires after its
    /// gate.
    ///
    /// This does not check that space is freed before it is wanted; see the crate's notes on why.
    pub fn check(&self, machine: &Machine, model: &Model) -> Result<(), PlanError> {
        let mut seen = HashSet::with_capacity(self.entries.len());
        for (rank, entry) in self.ranked() {
            if entry.steps.is_empty() {
                return Err(PlanError::NoSteps(rank));
            }
            if !model.has(entry.expert) {
                return Err(PlanError::Expert(rank));
            }
            if !seen.insert(entry.expert) {
                return Err(PlanError::Repeated(rank));
            }
            let mut gate = Moment::FIRST;
            for (step, action) in (0u32..).map(Step).zip(&entry.steps) {
                check_action(machine, model, action).map_err(|error| error(rank, step))?;
                if action.gate < gate {
                    return Err(PlanError::GateBack(rank, step));
                }
                gate = action.gate;
            }
        }
        Ok(())
    }
}

/// Fails unless `action` fits `machine` and `model`; the error wants the rank and step.
fn check_action(
    machine: &Machine,
    model: &Model,
    action: &Action,
) -> Result<(), fn(Rank, Step) -> PlanError> {
    let pools = machine.pools.len();
    let pool = action.target.pool();
    if usize::from(pool.0) >= pools {
        return Err(PlanError::Missing);
    }
    match action.target {
        Target::Held { pool, lane } => {
            if usize::from(lane.0) >= machine.lanes.len() {
                return Err(PlanError::Missing);
            }
            if machine.lane(lane).to != pool {
                return Err(PlanError::LaneElsewhere);
            }
        }
        Target::Brought { pool, by, lane } => {
            if usize::from(by.0.max(lane.0)) >= machine.lanes.len() {
                return Err(PlanError::Missing);
            }
            let (by, lane) = (machine.lane(by), machine.lane(lane));
            if lane.to != pool || by.to != lane.from {
                return Err(PlanError::LaneElsewhere);
            }
        }
        Target::Dropped { pool } => {
            if machine.is_disk(pool) {
                return Err(PlanError::DropsDisk);
            }
        }
    }
    let layers = model.layers.0;
    if action.gate.layer.0 >= layers || action.expiry.moment.layer.0 >= layers {
        return Err(PlanError::Layer);
    }
    let gate = Expiry::within(action.gate);
    if action.expiry <= gate {
        return Err(PlanError::ExpiresFirst);
    }
    Ok(())
}
