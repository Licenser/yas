//! The planner on a thread of its own, beside the steps.

#[cfg(test)]
mod tests;

#[cfg(feature = "glados-program")]
use crate::program;
use crate::stats::glados::Watch;
use crate::threads;
use std::fmt::Display;
use std::io;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread;
use yas_plan::drafting::StepCosts;
use yas_plan::executor::Holdings;
use yas_plan::heat::Heats;
use yas_plan::live::{Told, Took, machine_of, names};
use yas_plan::machine::Machine;
use yas_plan::model::Model;
use yas_plan::plan::{Plan, Transition};
use yas_plan::planner::{Hottest, Near};
use yas_plan::units::{Bytes, ExpertSet, StepTokens};

/// What a planner goes by.
#[derive(Debug)]
pub(super) struct Ask {
    pub(super) told: Told,
    pub(super) sampling: Option<Took>,
    /// Where the experts lie once every move given so far is done.
    pub(super) held: Holdings,
    pub(super) heats: Heats,
    /// Whether steps run while the moves are made.
    pub(super) beside_steps: bool,
    /// The experts that cards run from memory lent to them.
    pub(super) lent: ExpertSet,
    /// The most tokens of a step.
    pub(super) most: StepTokens,
}

/// The moves to make and the plan after them, or none where no expert is to move.
type Moves = Option<(Transition, Plan)>;

/// What it gives.
#[derive(Debug, Default)]
pub(super) struct Answer {
    /// What steps take with the experts where they lie by then, by their tokens.
    pub(super) costs: Option<StepCosts>,
    pub(super) moves: Moves,
}

/// The planner's thread, which ends once this is dropped.
#[derive(Debug)]
pub(super) struct Beside {
    asks: Sender<Ask>,
    answers: Receiver<Answer>,
    /// Whether it is at work, or its moves are still to be taken.
    asked: bool,
    /// The moves of its answer, once that came.
    came: Option<Moves>,
}

impl Beside {
    /// One that plans for `model`, with at most `twice` bytes of memory for experts on a card too as far as
    /// others would leave for them, and that leaves none larger than `reads` to the disk alone; it shows `watch`
    /// the machine of its first plan, and of each while a page watches.
    pub(super) fn start(
        model: Model,
        twice: Option<Bytes>,
        reads: Bytes,
        watch: Option<Arc<Watch>>,
    ) -> io::Result<Self> {
        let (asks, asked) = channel::<Ask>();
        let (answer, answers) = channel();
        thread::Builder::new().name("plan".into()).spawn(move || {
            threads::leave_engine_core();
            let mut shown = false;
            let mut unplanned = Unplanned::default();
            for ask in asked {
                let machine = machine_of(&ask.told, ask.sampling);
                let planned = match &machine {
                    Ok(machine) => planned(&model, (twice, reads), &ask, machine, &mut unplanned),
                    Err(err) => {
                        unplanned.tell(err);
                        Answer::default()
                    }
                };
                // Nobody waits for it any more once the plan has ended.
                if answer.send(planned).is_err() {
                    break;
                }
                if let (Ok(machine), Some(watch)) = (machine, &watch)
                    && (!shown || watch.watched())
                {
                    let names = names(&machine, &ask.told);
                    watch.machine(Arc::new(machine), names);
                    shown = true;
                }
            }
        })?;
        Ok(Self {
            asks,
            answers,
            asked: false,
            came: None,
        })
    }

    /// One that never plans.
    #[cfg(test)]
    pub(super) fn idle() -> Self {
        let (asks, _) = channel();
        let (_, answers) = channel();
        Self {
            asks,
            answers,
            asked: false,
            came: None,
        }
    }

    /// One whose asks the caller gets, and that gives what the caller answers.
    #[cfg(test)]
    pub(super) fn listening() -> (Self, Receiver<Ask>, Sender<Answer>) {
        let (asks, asked) = channel();
        let (answer, answers) = channel();
        let beside = Self {
            asks,
            answers,
            asked: false,
            came: None,
        };
        (beside, asked, answer)
    }

    /// Has it plan by `ask`, unless it still plans.
    pub(super) fn ask(&mut self, ask: impl FnOnce() -> Ask) {
        if !self.asked {
            self.asked = self.asks.send(ask()).is_ok();
        }
    }

    /// Takes its answer to be that no expert moves, in place of asking it.
    pub(super) fn rest(&mut self) {
        debug_assert!(!self.asked, "an ask is under way");
        self.asked = true;
        self.came = Some(None);
    }

    /// Whether it plans by an ask it has not answered yet.
    pub(super) fn planning(&self) -> bool {
        self.asked
    }

    /// Takes in its answer once it is there, and gives what steps take by it.
    pub(super) fn hear(&mut self) -> Option<StepCosts> {
        if !self.asked || self.came.is_some() {
            return None;
        }
        match self.answers.try_recv() {
            Ok(Answer { costs, moves }) => {
                self.came = Some(moves);
                costs
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.came = Some(None);
                None
            }
        }
    }

    /// The moves of the answer heard, which it plans on from once they are taken.
    pub(super) fn answer(&mut self) -> Moves {
        let moves = self.came.take()?;
        self.asked = false;
        moves
    }
}

/// Why the last ask got no plan, so that the log names each reason once while it lasts.
#[derive(Default)]
struct Unplanned(Option<String>);

impl Unplanned {
    /// Whether `why` differs from the reason of the ask before, which it replaces.
    fn changed(&mut self, why: &dyn Display) -> bool {
        let why = why.to_string();
        let changed = self.0.as_ref() != Some(&why);
        self.0 = Some(why);
        changed
    }

    /// Logs `why` an ask got no plan, unless the ask before got none for the same reason.
    fn tell(&mut self, why: &dyn Display) {
        if self.changed(why) {
            tracing::warn!("no plan: {why}");
        }
    }

    /// An ask got a plan.
    fn ended(&mut self) {
        self.0 = None;
    }
}

/// The next moves for `model` on `machine` by `ask`, and what steps take once those before are done.
fn planned(
    model: &Model,
    (twice, reads): (Option<Bytes>, Bytes),
    ask: &Ask,
    machine: &Machine,
    unplanned: &mut Unplanned,
) -> Answer {
    let holds = |pool, expert| ask.held.holds(pool, expert);
    let costs = StepCosts::expected(machine, model, &ask.heats, ask.most, holds);
    #[cfg(feature = "glados-program")]
    program::foresees(machine, model, &ask.heats, ask.most, holds);
    let moves = match Hottest::new(machine, model) {
        Ok(planner) => {
            let near = Near::new(
                model,
                ask.told.experts.iter().map(|layer| layer.row),
                ask.told.near,
            );
            // The smallest steps leave the copies the least time.
            let planner = planner.for_steps_of(StepTokens::ONE);
            let planner = planner
                .within(twice)
                .reading(reads)
                .lent(ask.lent.clone())
                .near(near);
            let planner = if ask.beside_steps {
                planner.beside_steps()
            } else {
                planner
            };
            unplanned.ended();
            planner.next(&ask.held, &ask.heats)
        }
        Err(err) => {
            unplanned.tell(&err);
            None
        }
    };
    Answer {
        costs: Some(costs),
        moves,
    }
}
