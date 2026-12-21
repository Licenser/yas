//! What a plan's moves come to in yas: the places they take and give back, the copies that wait, and when a
//! card's table changes. The places carry out its orders.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Owner};
#[cfg(feature = "glados-program")]
use crate::program;
use std::collections::VecDeque;
use yas_plan::executor::{
    Copying, Dropping, Executor, ExecutorError, Input, Instance, Output, Updating, Wait, Waiting,
};
use yas_plan::flow::{By, Flows, Shown};
use yas_plan::live::{DISK, card_of, pool_of};
use yas_plan::plan::{Item, Plan, Transition};
use yas_plan::units::{self, LaneId};

/// What the places are to do for a plan, in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    /// `expert` leaves the memory lent to card `card`.
    FreeLent { card: usize, expert: Owner },
    /// Copy `expert` to card `card`, into a vacant slot of `size`.
    Up {
        instance: Instance,
        card: usize,
        expert: Owner,
        size: units::Bytes,
    },
    /// Copy `expert` back from card `card`, into a vacant place in memory of `size`.
    Down {
        instance: Instance,
        card: usize,
        expert: Owner,
        size: units::Bytes,
    },
    /// Read `expert` from disk, into a vacant place in memory of `size`.
    Read {
        instance: Instance,
        expert: Owner,
        size: units::Bytes,
    },
    /// Card `card` runs `expert` from the copy that came.
    Put { card: usize, expert: Owner },
    /// `expert` leaves its slot on card `card`, or its place in memory where none, which is vacant then.
    Free { card: Option<usize>, expert: Owner },
    /// Card `card`'s table of the layer of row `row` is brought up to date.
    Table { card: usize, row: usize },
}

/// A move on its way, of `bytes` over `lane`, to card `up` where it goes to one.
#[derive(Clone, Copy, Debug)]
struct Underway {
    instance: Instance,
    expert: Owner,
    up: Option<usize>,
    lane: LaneId,
    bytes: units::Bytes,
}

/// The executor of a plan and what its moves come to so far.
#[derive(Debug)]
pub(super) struct Ledger {
    /// The rows of the layers that have experts, by the plan's layers.
    rows: Vec<usize>,
    executor: Executor,
    underway: Vec<Underway>,
    /// Copies that start once the layer of their expert, which lies in lent memory too, ran.
    late: Vec<Copying>,
    /// Copies in their slots that the table of their layer lacks.
    landed: Vec<(usize, Owner)>,
    /// What the executor asked for, turned into orders up to `at`.
    out: Vec<Output>,
    at: usize,
    orders: VecDeque<Order>,
}

impl Ledger {
    /// The ledger of `executor`, whose layers are those of `rows`.
    pub(super) fn new(rows: Vec<usize>, executor: Executor) -> Self {
        Self {
            rows,
            executor,
            underway: Vec::new(),
            late: Vec::new(),
            landed: Vec::new(),
            out: Vec::new(),
            at: 0,
            orders: VecDeque::new(),
        }
    }

    pub(super) fn executor(&self) -> &Executor {
        &self.executor
    }

    /// The rows of the layers that have experts, by the plan's layers.
    pub(super) fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Tells the executor of `input`; [`Ledger::next`] gives the orders that come of it.
    pub(super) fn tell(&mut self, input: Input) {
        let told = self.executor.handle(input, &mut self.out);
        told.expect("a step's events in their order");
    }

    /// Has the executor go by `plan` once the moves of `transition` are made.
    ///
    /// # Errors
    ///
    /// [`ExecutorError`] when the executor cannot take them.
    pub(super) fn swap(&mut self, transition: Transition, plan: Plan) -> Result<(), ExecutorError> {
        self.executor.swap(transition, plan, &mut self.out)
    }

    /// Has the copies that waited for the layer of their expert try again.
    pub(super) fn retry_late(&mut self) {
        self.out.extend(self.late.drain(..).map(Output::Copy));
    }

    /// The next order, where `lent` tells whether memory lent to a card holds an expert as it is then;
    /// counts the drops and the copies that wait for a slot in `counts`, where given.
    pub(super) fn next(
        &mut self,
        lent: impl Fn(usize, Owner) -> bool,
        mut counts: Option<&mut Flows>,
    ) -> Option<Order> {
        loop {
            if let Some(order) = self.orders.pop_front() {
                return Some(order);
            }
            let Some(&output) = self.out.get(self.at) else {
                self.out.clear();
                self.at = 0;
                return None;
            };
            self.at += 1;
            match output {
                Output::Copy(copying) => self.copy(copying, &lent),
                Output::Drop(dropping) => {
                    if let Some(counts) = counts.as_deref_mut() {
                        counts.dropped(dropping.pool);
                    }
                    self.drop(dropping);
                }
                Output::Update(updating) => self.update(updating),
                Output::Wait(Waiting {
                    wait: Some(Wait::Lane { lane }),
                    ..
                }) => {
                    if let Some(counts) = counts.as_deref_mut() {
                        counts.waited_for_slot(lane);
                    }
                }
                Output::Compute(_)
                | Output::Wait(_)
                | Output::WouldExpire(_)
                | Output::Swapped(_) => {}
            }
        }
    }

    /// Notes that the move `instance` came and was taken in, and counts it in `counts`, where given.
    ///
    /// # Panics
    ///
    /// When no such move is on its way.
    pub(super) fn arrived(&mut self, instance: Instance, counts: Option<&mut Flows>) {
        let at = self
            .underway
            .iter()
            .position(|one| one.instance == instance);
        #[cfg(feature = "glados-program")]
        program::arrived(instance);
        let Underway {
            expert,
            up,
            lane,
            bytes,
            ..
        } = self.underway.swap_remove(at.expect("a move on its way"));
        if let Some(counts) = counts {
            let (row, ExpertId(index)) = expert;
            let (row, index) = (u32::try_from(row), u32::try_from(index));
            counts.arrived(Shown {
                expert: units::ExpertId::new(row.expect("a row"), index.expect("an expert")),
                lane,
                by: By::Plan,
                bytes,
            });
        }
        if let Some(card) = up {
            if self.executor.machine().row(pool_of(card)).is_some() {
                self.landed.push((card, expert));
            } else {
                self.orders.push_back(Order::Put { card, expert });
            }
        }
        self.tell(Input::Copied(instance));
    }

    /// Whether the layer of `expert` runs now, so that its experts stay where they are.
    pub(super) fn runs(&self, expert: Owner) -> bool {
        let running = [self.executor.computing(), self.executor.again()];
        let layer = self.layer(expert.0);
        let runs = |layer| {
            running
                .iter()
                .flatten()
                .any(|run| run.item == Item::Layer(layer))
        };
        layer.is_some_and(runs)
    }

    /// Whether moves are on their way or wait to start.
    pub(super) fn moving(&self) -> bool {
        !(self.underway.is_empty() && self.late.is_empty())
    }

    /// The plan's layer of row `row`, if its experts are planned.
    pub(super) fn layer(&self, row: usize) -> Option<units::Layer> {
        let at = self.rows.binary_search(&row).ok()?;
        Some(units::Layer(u32::try_from(at).expect("layers fit in u32")))
    }

    /// The row and number of the plan's `expert`.
    pub(super) fn owner(&self, expert: units::ExpertId) -> Owner {
        let units::ExpertId { layer, index } = expert;
        (self.rows[layer.0 as usize], ExpertId(index.0 as usize))
    }

    /// Orders the copy or the read `copying`; a copy to a card whose memory lent to it holds the expert waits
    /// while its layer runs, and the lent copy makes way.
    fn copy(&mut self, copying: Copying, lent: &impl Fn(usize, Owner) -> bool) {
        let (instance, size) = (copying.instance, copying.place);
        let expert = self.owner(copying.expert);
        let up = card_of(copying.to);
        let order = if let Some(card) = up {
            if lent(card, expert) {
                if self.runs(expert) {
                    self.late.push(copying);
                    return;
                }
                self.orders.push_back(Order::FreeLent { card, expert });
                if self.executor.machine().row(copying.to).is_some() {
                    let row = expert.0;
                    self.orders.push_back(Order::Table { card, row });
                }
            }
            Order::Up {
                instance,
                card,
                expert,
                size,
            }
        } else if let Some(card) = card_of(copying.from) {
            Order::Down {
                instance,
                card,
                expert,
                size,
            }
        } else {
            debug_assert_eq!(copying.from, DISK, "a read");
            Order::Read {
                instance,
                expert,
                size,
            }
        };
        self.orders.push_back(order);
        self.underway.push(Underway {
            instance,
            expert,
            up,
            lane: copying.lane,
            bytes: copying.bytes,
        });
    }

    /// Orders an expert out of the place that `dropping` names.
    fn drop(&mut self, dropping: Dropping) {
        let expert = self.owner(dropping.expert);
        let card = card_of(dropping.pool);
        if let Some(card) = card {
            self.landed.retain(|&landed| landed != (card, expert));
        }
        self.orders.push_back(Order::Free { card, expert });
        #[cfg(feature = "glados-program")]
        program::dropped(dropping.instance, dropping.bytes);
    }

    /// Orders the copies that came for a layer in use and its table up to date.
    fn update(&mut self, updating: Updating) {
        if let Some(card) = card_of(updating.pool) {
            let row = self.rows[updating.layer.0 as usize];
            let its = |landed: &mut (usize, Owner)| (landed.0, landed.1.0) == (card, row);
            for (_, expert) in self.landed.extract_if(.., its) {
                self.orders.push_back(Order::Put { card, expert });
            }
            self.orders.push_back(Order::Table { card, row });
        }
        let told = self
            .executor
            .handle(Input::Updated(updating), &mut self.out);
        told.expect("a table that was to be updated");
    }
}
