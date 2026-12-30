use super::{Ledger, Order};
use crate::experts::{ExpertId, Owner};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::mem;
use yas_plan::example::{self, Skew};
use yas_plan::executor::{Executor, Holdings, Input, Instance};
use yas_plan::flow::Flows;
use yas_plan::heat::Heats;
use yas_plan::live::{HOST, card_of};
use yas_plan::machine::Machine;
use yas_plan::model::Model;
use yas_plan::plan::{Entry, Item, Target, Transition};
use yas_plan::planner::Hottest;
use yas_plan::units;

/// The rows of `model`'s layers in yas, which differ from the plan's numbers.
fn rows(model: &Model) -> Vec<usize> {
    (0..model.layers.0 as usize)
        .map(|layer| 2 * layer + 1)
        .collect()
}

/// What the places hold as a ledger's orders leave them.
#[derive(Debug, Default)]
struct Places {
    /// How many places of each size each card has vacant, or memory where none.
    vacant: BTreeMap<(Option<usize>, units::Bytes), u32>,
    /// The size of the place that each expert holds on each card, or in memory where none.
    held: BTreeMap<(Option<usize>, Owner), units::Bytes>,
    /// Copies that came to a card, and those that it runs.
    landed: BTreeSet<(usize, Owner)>,
    used: BTreeSet<(usize, Owner)>,
    /// Copies in memory lent to a card.
    lent: BTreeSet<(usize, Owner)>,
    /// The tables of a card and a row that changed since their last update.
    stale: BTreeSet<(usize, usize)>,
    /// Moves on their way, to a card or to memory where none.
    coming: Vec<(Instance, Option<usize>, Owner)>,
    /// The kinds of orders carried out.
    kinds: HashSet<mem::Discriminant<Order>>,
}

impl Places {
    /// Places of `machine` that hold no expert yet.
    fn vacant(machine: &Machine) -> Self {
        let mut vacant = BTreeMap::new();
        for (id, pool) in machine.pool_ids() {
            let at = match card_of(id) {
                Some(card) => Some(card),
                None if id == HOST => None,
                None => continue,
            };
            for alike in pool.places() {
                *vacant.entry((at, alike.bytes)).or_default() += alike.count.0;
            }
        }
        Self {
            vacant,
            ..Self::default()
        }
    }

    /// Takes a vacant place of `size` on card `at`, or in memory where none, for `expert`.
    fn take(&mut self, at: Option<usize>, size: units::Bytes, expert: Owner) {
        let left = self.vacant.get_mut(&(at, size));
        let left = left.filter(|left| **left > 0);
        *left.unwrap_or_else(|| panic!("no vacant place of {size:?} on {at:?}")) -= 1;
        assert!(
            self.held.insert((at, expert), size).is_none(),
            "{expert:?} twice on {at:?}"
        );
    }

    /// Carries `order` out as the places do, checking what `ledger` says runs.
    fn carry_out(&mut self, order: Order, ledger: &Ledger) {
        self.kinds.insert(mem::discriminant(&order));
        match order {
            Order::FreeLent { card, expert } => {
                assert!(
                    !ledger.runs(expert),
                    "{expert:?} leaves while its layer runs"
                );
                assert!(
                    self.lent.remove(&(card, expert)),
                    "{expert:?} lent to {card}"
                );
                self.stale.insert((card, expert.0));
            }
            Order::Up {
                instance,
                card,
                expert,
                size,
            } => {
                self.take(Some(card), size, expert);
                self.coming.push((instance, Some(card), expert));
            }
            Order::Down {
                instance,
                expert,
                size,
                ..
            }
            | Order::Read {
                instance,
                expert,
                size,
            } => {
                self.take(None, size, expert);
                self.coming.push((instance, None, expert));
            }
            Order::Put { card, expert } => {
                assert!(
                    self.landed.remove(&(card, expert)),
                    "{expert:?} came to {card}"
                );
                self.used.insert((card, expert));
                self.stale.insert((card, expert.0));
            }
            Order::Free { card, expert } => {
                let size = self.held.remove(&(card, expert));
                let size = size.unwrap_or_else(|| panic!("{expert:?} holds no place on {card:?}"));
                *self.vacant.entry((card, size)).or_default() += 1;
                if let Some(card) = card {
                    self.landed.remove(&(card, expert));
                    if self.used.remove(&(card, expert)) {
                        self.stale.insert((card, expert.0));
                    }
                }
            }
            Order::Table { card, row } => {
                self.stale.remove(&(card, row));
            }
        }
    }
}

/// A ledger driven as the places drive it: each order carried out at once, and the moves taken in, in any
/// order, while nothing runs or while a layer of other experts does.
struct Run<'m> {
    machine: &'m Machine,
    model: &'m Model,
    ledger: Ledger,
    places: Places,
    /// Where the transitions so far put the experts.
    told: Holdings,
    rng: StdRng,
    /// What the ledger counted of the moves.
    counts: Flows,
}

impl<'m> Run<'m> {
    /// A run from where nothing is held yet, by the planner's first plan for `model`, with a few of the experts
    /// that it brings to the cards in memory lent to them already.
    fn new(machine: &'m Machine, model: &'m Model, seed: u64) -> Self {
        let rows = rows(model);
        let held = Holdings::cold(machine, model);
        let (transition, plan) = Hottest::new(machine, model)
            .unwrap()
            .first(&Heats::steady(model));
        let mut told = held.clone();
        lay(&mut told, &transition);
        let mut places = Places::vacant(machine);
        let steps = transition.moves.iter().flat_map(|entry| {
            let to = entry.steps.iter().filter_map(|action| match action.target {
                Target::Held { pool, .. } | Target::Brought { pool, .. } => card_of(pool),
                Target::Dropped { .. } => None,
            });
            to.map(|card| (card, entry.expert))
        });
        for (card, expert) in steps.step_by(3) {
            let row = rows[expert.layer.0 as usize];
            places
                .lent
                .insert((card, (row, ExpertId(expert.index.0 as usize))));
        }
        let executor = Executor::new(machine.clone(), model, transition, plan, held).unwrap();
        Self {
            machine,
            model,
            ledger: Ledger::new(rows, executor),
            places,
            told,
            rng: StdRng::seed_from_u64(seed),
            counts: Flows::default(),
        }
    }

    /// Carries out the orders that there are.
    fn carry_out(&mut self) {
        loop {
            let lent = &self.places.lent;
            let lent = |card, expert| lent.contains(&(card, expert));
            let Some(order) = self.ledger.next(lent, Some(&mut self.counts)) else {
                return;
            };
            self.places.carry_out(order, &self.ledger);
        }
    }

    fn tell(&mut self, input: Input) {
        self.ledger.tell(input);
        self.carry_out();
    }

    /// Takes in one of the moves that are there and may be taken in; gives whether there was one.
    fn take_in(&mut self) -> bool {
        self.ledger.retry_late();
        self.carry_out();
        let coming = self.places.coming.iter().enumerate();
        let may: Vec<usize> = coming
            .filter(|(_, (_, _, expert))| !self.ledger.runs(*expert))
            .map(|(at, _)| at)
            .collect();
        if may.is_empty() {
            return false;
        }
        let at = may[self.rng.random_range(0..may.len())];
        let (instance, card, expert) = self.places.coming.swap_remove(at);
        if let Some(card) = card {
            self.places.landed.insert((card, expert));
        }
        self.ledger.arrived(instance, Some(&mut self.counts));
        self.carry_out();
        true
    }

    /// Goes on to `item` once what it waits for is there, and takes in a few moves while it runs.
    fn go_to(&mut self, item: Item) {
        loop {
            match self.ledger.executor().computing() {
                Some(computing) if computing.item == item => break,
                Some(done) => self.tell(Input::Computed(done)),
                None => assert!(self.take_in(), "{item:?} waits for a move that never comes"),
            }
        }
        if let Item::Layer(layer) = item {
            let row = self.ledger.rows()[self.model.owner(layer).0 as usize];
            let stale = self.places.stale.iter().find(|(_, of)| *of == row);
            assert!(stale.is_none(), "{layer:?} runs by the old table {stale:?}");
        }
        for _ in 0..self.rng.random_range(0..3) {
            self.take_in();
        }
    }

    /// Runs a cycle, after the plan for `heats` where they are given.
    fn cycle(&mut self, heats: Option<&Heats>) {
        if let Some(sampled) = self.ledger.executor().computing() {
            self.tell(Input::Computed(sampled));
        }
        if let Some(heats) = heats {
            let base = self.ledger.executor().base().clone();
            let planner = Hottest::new(self.machine, self.model).unwrap();
            let (transition, plan) = planner.next(&base, heats).expect("moves to other heats");
            lay(&mut self.told, &transition);
            self.ledger.swap(transition, plan).unwrap();
            self.carry_out();
        }
        if let Some(cycle) = self.ledger.executor().awaits() {
            self.tell(Input::Token(cycle));
        }
        for item in Item::cycle(self.model.layers) {
            self.go_to(item);
        }
    }

    /// Runs cycles until every move is made, and checks that each expert lies where the transitions put it.
    fn settle(&mut self) {
        for _ in 0..1000 {
            if self.ledger.executor().settled() && !self.ledger.moving() {
                return self.lies_as_told();
            }
            self.cycle(None);
        }
        panic!("the moves never end");
    }

    fn lies_as_told(&self) {
        for (pool, _) in self.machine.pool_ids() {
            let at = match card_of(pool) {
                Some(card) => Some(card),
                None if pool == HOST => None,
                None => continue,
            };
            for expert in self.model.every() {
                let owner = self.ledger.owner(expert);
                let lies = self.places.held.contains_key(&(at, owner));
                assert_eq!(lies, self.told.holds(pool, expert), "{expert:?} on {at:?}");
            }
        }
    }
}

/// Has `held` hold the experts as `transition` leaves them.
fn lay(held: &mut Holdings, transition: &Transition) {
    for Entry { expert, steps } in &transition.moves {
        for action in steps {
            match action.target {
                Target::Held { pool, place, .. } | Target::Brought { pool, place, .. } => {
                    held.put(pool, *expert, place);
                }
                Target::Dropped { pool } => held.clear(pool, *expert),
            }
        }
    }
}

/// The example model with picks drawn from `seed`, a layer of which runs twice a cycle.
fn model(seed: u64) -> Model {
    let model = example::model(Skew::Zipf { exponent: 1.1 }, seed);
    example::repeating(model, units::Layer(14), units::Layer(6))
}

/// Carried out as the places do, with moves coming in any order, a ledger's orders put every expert where the
/// transitions say, run a layer only by a table that its card brought up to date after its experts last
/// changed, take a copy from lent memory only while its layer is still, give no place out twice, and leave
/// every place vacant or held once the moves are made, through the first plan and the change to the next.
#[test]
fn orders_make_the_moves_and_keep_tables_up_to_date_and_places_whole() {
    for machine in [example::one_card(), example::two_cards()] {
        let mut kinds = HashSet::new();
        for seed in 0..3 {
            let picked = model(seed);
            let mut run = Run::new(&machine, &picked, seed);
            assert!(!run.places.lent.is_empty());
            run.settle();
            let other = model(seed + 100);
            run.cycle(Some(&Heats::steady(&other)));
            run.settle();
            assert!(run.places.coming.is_empty() && run.places.landed.is_empty());
            let mut counted = run.places.vacant.clone();
            for (&(at, _), &size) in &run.places.held {
                *counted.get_mut(&(at, size)).unwrap() += 1;
            }
            assert_eq!(counted, Places::vacant(&machine).vacant);
            kinds.extend(run.places.kinds.drain());
        }
        assert_eq!(kinds.len(), 7, "every kind of order on {}", machine.name);
    }
}

/// A ledger counts as many moves that came and as many drops as its executor made, through the first plan and
/// the change to the next.
#[test]
fn a_ledger_counts_every_copy_that_came_and_every_drop() {
    let machine = example::two_cards();
    let model = example::model(Skew::Zipf { exponent: 1.1 }, 0);
    let mut run = Run::new(&machine, &model, 0);
    run.settle();
    let other = example::model(Skew::Zipf { exponent: 1.1 }, 100);
    run.cycle(Some(&Heats::steady(&other)));
    run.settle();
    let made = run.ledger.executor().counts();
    let lanes = run.counts.lanes.iter();
    let came: u64 = lanes
        .map(|lane| lane.plan.count.0 + lane.picks.count.0)
        .sum();
    let dropped: u64 = run.counts.drops.iter().map(|drops| drops.0).sum();
    assert_eq!((came, dropped), (made.copies, made.drops));
    assert!(came > 0 && dropped > 0);
}
