//! What yas tells of the plan that an answer's steps go by.

#[cfg(test)]
mod tests;

use crate::experts::ExpertId;
use crate::gpu::Ordinal;
use crate::stats::Milliseconds;
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Duration;
use yas_plan::live::card_of;
use yas_plan::plan::{Action, Entry, Expiry, Item, Moment, Plan, Target, Transition};
use yas_plan::units::{self, Layer};

/// How many steps of an answer there were.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct StepCount(pub u64);

/// How many plans took over from the one before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct PlanCount(pub u64);

/// The plan that an answer's steps go by, the moves that led to it, and what the steps waited for.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Planning {
    /// The steps that went by this plan and by those of the answer before it.
    steps: StepCount,
    plans: PlanCount,
    /// What experts do in every step.
    every_step: Vec<Move>,
    /// What experts did once to get to where the plan starts from.
    once: Vec<Move>,
    /// In the order of a step.
    waits: Vec<Waited>,
}

/// An expert that comes to a place or leaves it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
struct Move {
    /// The row of its layer.
    row: usize,
    expert: ExpertId,
    way: Way,
    /// The card that it comes to or leaves, none for memory.
    gpu: Option<Ordinal>,
    /// What has to happen before it may start.
    after: Moment,
    /// What waits until it is done.
    by: Expiry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Way {
    To,
    From,
}

/// What steps waited for before they went on to one of their parts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
struct Waited {
    part: Item,
    /// How many of them waited.
    steps: StepCount,
    /// How long, all together.
    milliseconds: Milliseconds,
    /// The first of the moves that the last of them waited for.
    #[serde(rename = "for")]
    last: Option<Move>,
}

/// What an answer's steps did by plans so far.
#[derive(Debug, Default)]
pub(super) struct Log {
    pub(super) steps: StepCount,
    pub(super) plans: PlanCount,
    /// The moves that led to the plan.
    pub(super) once: Transition,
    waits: BTreeMap<Item, Waits>,
}

/// The waits before a part of a step.
#[derive(Debug, Default)]
struct Waits {
    steps: StepCount,
    took: Duration,
    last: Option<(units::ExpertId, Action)>,
}

impl Log {
    /// Notes that a step waited for `took` before `part`, first for the move `missing`.
    pub(super) fn waited(
        &mut self,
        part: Item,
        took: Duration,
        missing: Option<(units::ExpertId, Action)>,
    ) {
        let waits = self.waits.entry(part).or_default();
        waits.steps.0 += 1;
        waits.took += took;
        waits.last = missing;
    }

    /// What the page shows of it and of `plan`, whose layers are those of `rows`, with experts on `cards`.
    pub(super) fn told(&self, plan: &Plan, rows: &[usize], cards: &[Ordinal]) -> Planning {
        let names = Names { rows, cards };
        let waited = |(&part, waits): (&Item, &Waits)| Waited {
            part: names.part(part),
            steps: waits.steps,
            milliseconds: Milliseconds(waits.took.as_secs_f64() * 1e3),
            last: waits
                .last
                .map(|(expert, action)| names.told(expert, &action)),
        };
        Planning {
            steps: self.steps,
            plans: self.plans,
            every_step: names.moves(&plan.entries),
            once: names.moves(&self.once.moves),
            waits: self.waits.iter().map(waited).collect(),
        }
    }
}

/// What the plan's layers and the pools of its cards are in yas.
struct Names<'a> {
    rows: &'a [usize],
    cards: &'a [Ordinal],
}

impl Names<'_> {
    fn moves(&self, entries: &[Entry]) -> Vec<Move> {
        let each = |entry: &Entry| {
            let steps = entry.steps.iter();
            let told = steps.map(|action| self.told(entry.expert, action));
            told.collect::<Vec<_>>()
        };
        entries.iter().flat_map(each).collect()
    }

    /// What `action` has `expert` do.
    fn told(&self, expert: units::ExpertId, action: &Action) -> Move {
        let way = match action.target {
            Target::Held { .. } | Target::Brought { .. } => Way::To,
            Target::Dropped { .. } => Way::From,
        };
        let expiry = action.expiry;
        Move {
            row: self.rows[expert.layer.0 as usize],
            expert: ExpertId(expert.index.0 as usize),
            way,
            gpu: card_of(action.target.pool()).map(|card| self.cards[card]),
            after: self.moment(action.gate),
            by: Expiry {
                moment: self.moment(expiry.moment),
                ..expiry
            },
        }
    }

    fn moment(&self, moment: Moment) -> Moment {
        Moment {
            item: self.part(moment.item),
            ..moment
        }
    }

    /// `part` with its layer named by its row.
    fn part(&self, part: Item) -> Item {
        match part {
            Item::Layer(Layer(at)) => {
                let row = self.rows[at as usize];
                Item::Layer(Layer(u32::try_from(row).expect("layers fit in u32")))
            }
            Item::Begin | Item::Head | Item::Sampling => part,
        }
    }
}
