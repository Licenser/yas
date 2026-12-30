use super::super::beside::Beside;
use super::super::ledger::Ledger;
use super::super::{HeatsOf, Log, Planned, Sizes};
use super::{Layouts, PlanCount};
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use serde_json::json;
use std::collections::VecDeque;
use yas_plan::executor::{Executor, Holdings, Input};
use yas_plan::heat::Heats;
use yas_plan::live::{HOST, Setup, Told, Took, pool_of, setup_of};
use yas_plan::plan::{Plan, Target, Transition};
use yas_plan::planner::{Hottest, Near};
use yas_plan::units::{Bytes, Chance, ExpertId, StepTokens};

/// The layers, the experts of each, and the cards of the setups here.
const LAYERS: u32 = 2;
const EXPERTS: u32 = 8;
const CARDS: u32 = 2;

/// The places a layout tells of: one of each expert in memory and on each card.
const SPOTS: usize = (LAYERS * EXPERTS * (CARDS + 1)) as usize;

/// What yas tells of two cards with three places of each of `sizes` and memory with `host` of each, with given times.
fn told(sizes: &[u64], host: u32) -> Told {
    let speed =
        |by: &str, gb: f64| json!({by: 1, "bytes_per_second": gb * 1e9, "age_seconds": 1.0});
    let part = json!([{"tokens": 1, "milliseconds": 0.5, "age_seconds": 1.0}]);
    let layer = |row: usize| json!({"row": row, "experts": EXPERTS, "bytes": 1000, "picks": 2});
    let time =
        |row: usize| json!({"row": row, "tokens": 1, "milliseconds": 0.25, "age_seconds": 1.0});
    let places = |count: u32| -> Vec<_> {
        let alike = sizes.iter();
        alike
            .map(|bytes| json!({"bytes": bytes, "count": count}))
            .collect()
    };
    let card = |ordinal: u32| {
        json!({
            "ordinal": ordinal, "places": places(3), "copies_at_once": 1, "times_over": 1,
            "from_host": [speed("bytes", 0.02)], "to_host": [speed("bytes", 0.02)],
            "steps": [speed("bytes", 300.0)], "tables": 0, "table_update": null,
        })
    };
    serde_json::from_value(json!({
        "cards": (0..CARDS).map(card).collect::<Vec<_>>(),
        "host": {
            "places": places(host), "reads_at_once": 1, "times_over": 1,
            "from_disk": [speed("experts", 3.0)], "steps": [speed("bytes", 40.0)],
        },
        "begins": part, "heads": part,
        "layers": [time(1), time(3)],
        "experts": [layer(1), layer(3)],
    }))
    .unwrap()
}

/// The machine and the model that a planner makes of `told`.
fn setup(told: &Told) -> Setup {
    let sampling = Some(Took {
        milliseconds: 0.05,
        age_seconds: 1.0,
    });
    let chances = vec![Chance(1.0); (LAYERS * EXPERTS) as usize];
    setup_of(told, sampling, chances).unwrap().setup
}

/// A setup whose memory and cards have places of 1000 and of 2000 bytes.
fn two_sizes() -> Setup {
    setup(&told(&[1000, 2000], 16))
}

/// The expert at `flat` among all, layer by layer.
fn expert(flat: u32) -> ExpertId {
    ExpertId::new(flat / EXPERTS, flat % EXPERTS)
}

/// The layout of `places`: for each expert in memory and on each card a small place (1), a large one (2) or none (0).
fn layout(setup: &Setup, places: &[u8]) -> Holdings {
    let mut held = Holdings::cold(&setup.machine, &setup.model);
    let pools = [HOST, pool_of(0), pool_of(1)];
    for (spot, &size) in places.iter().enumerate() {
        if size > 0 {
            let flat = u32::try_from(spot / pools.len()).unwrap();
            let pool = pools[spot % pools.len()];
            held.put(pool, expert(flat), Bytes(1000 * u64::from(size)));
        }
    }
    held
}

/// The layouts of a readying on `setup` that begins with the experts as in `held`.
fn asked_from(setup: &Setup, held: &Holdings) -> Layouts {
    let cards = CARDS as usize;
    Layouts::new(held, setup.model.layers, setup.model.experts, cards)
}

fn count(plans: usize) -> PlanCount {
    PlanCount(plans as u64)
}

/// What tells a layout.
fn places() -> impl Strategy<Value = Vec<u8>> {
    vec(0..3u8, SPOTS)
}

/// As many layouts as `count` tells, each another.
fn others(count: usize) -> impl Strategy<Value = Vec<Vec<u8>>> {
    btree_set(places(), count).prop_map(Vec::from_iter)
}

/// Has `held` hold the experts as `transition` leaves them.
fn lay(held: &mut Holdings, transition: &Transition) {
    for entry in &transition.moves {
        for action in &entry.steps {
            match action.target {
                Target::Dropped { pool } => held.clear(pool, entry.expert),
                Target::Held { pool, place, .. } | Target::Brought { pool, place, .. } => {
                    if !held.holds(pool, entry.expert) {
                        held.put(pool, entry.expert, place);
                    }
                }
            }
        }
    }
}

proptest! {
    /// Layouts that differ in one expert's place in one pool are told apart, and each is known again by its plans.
    #[test]
    fn layouts_that_differ_in_one_place_are_told_apart(
        places in places(),
        spot in 0..SPOTS,
        by in 1..3u8,
    ) {
        let setup = two_sizes();
        let mut other = places.clone();
        other[spot] = (other[spot] + by) % 3;
        let mut asked = asked_from(&setup, &layout(&setup, &places));
        prop_assert_eq!(asked.again(&layout(&setup, &other), count(1)), None);
        prop_assert_eq!(asked.again(&layout(&setup, &places), count(2)), Some(count(0)));
        prop_assert_eq!(asked.again(&layout(&setup, &other), count(3)), Some(count(1)));
    }

    /// Plans are all taken up to the first that leads back to a layout, however long the way there and the round.
    #[test]
    fn plans_that_go_round_end_with_the_first_that_leads_back(
        (lead, layouts) in (0..8usize, 1..8usize)
            .prop_flat_map(|(lead, round)| (Just(lead), others(lead + round))),
    ) {
        let setup = two_sizes();
        let mut asked = asked_from(&setup, &layout(&setup, &layouts[0]));
        for (plans, places) in layouts.iter().enumerate().skip(1) {
            prop_assert_eq!(asked.again(&layout(&setup, places), count(plans)), None);
        }
        // The plan after the round's last leads back to its first.
        let back = asked.again(&layout(&setup, &layouts[lead]), count(layouts.len()));
        prop_assert_eq!(back, Some(count(lead)));
    }
}

/// Two cards short of memory whose coldest experts lie on the cards, so that a planner first brings the hottest there.
fn coldest_on_the_cards() -> (Told, Setup, Holdings, Heats) {
    let told = told(&[1000], 11);
    let setup = setup(&told);
    let mut held = Holdings::cold(&setup.machine, &setup.model);
    for flat in 0..LAYERS * EXPERTS {
        let pool = match flat {
            0..3 => pool_of(0),
            3..6 => pool_of(1),
            _ => HOST,
        };
        held.put(pool, expert(flat), Bytes(1000));
    }
    let rates = (0..LAYERS * EXPERTS).map(|flat| 0.05 + 0.1 * f64::from(flat));
    let heats = Heats::at_rates(setup.model.experts, rates);
    (told, setup, held, heats)
}

/// The planner of a readying on `setup`, made of `told`.
fn planner<'s>(told: &Told, setup: &'s Setup) -> Hottest<'s> {
    let rows = told.experts.iter().map(|layer| layer.row);
    let planner = Hottest::new(&setup.machine, &setup.model).unwrap();
    let planner = planner.for_steps_of(StepTokens::ONE).reading(Bytes(1000));
    planner.near(Near::new(&setup.model, rows, told.near))
}

/// Readying two cards short of memory ends, by the planner's rest or by a plan that leads back to a layout.
#[test]
fn readying_two_cards_short_of_memory_comes_to_an_end() {
    let (told, setup, mut held, heats) = coldest_on_the_cards();
    let planner = planner(&told, &setup);
    let mut asked = asked_from(&setup, &held);
    let mut lain = vec![held.clone()];
    for plans in 1..=100 {
        let Some((transition, _)) = planner.next(&held, &heats) else {
            return;
        };
        lay(&mut held, &transition);
        if let Some(before) = asked.again(&held, count(plans)) {
            let before = usize::try_from(before.0).unwrap();
            assert_eq!(
                lain[before], held,
                "the experts lie as after {before} plans"
            );
            return;
        }
        lain.push(held.clone());
    }
    panic!("readying goes on after 100 plans");
}

/// Runs a step until the moves `ledger` began with are done.
fn settle(ledger: &mut Ledger) {
    while !ledger.executor().settled() {
        let executor = ledger.executor();
        let runs = executor.computing().map(Input::Computed);
        let input = executor.awaits().map(Input::Token).or(runs);
        ledger.tell(input.expect("a step that goes on"));
    }
}

/// Readying has the planner rest once a plan leads to where it was asked from before; a plan that leads elsewhere, and
/// any plan of steps, leaves it to plan on.
#[test]
fn a_plan_that_leads_back_has_the_planner_rest_while_readying() {
    let (told, setup, held, heats) = coldest_on_the_cards();
    let (machine, model) = (&setup.machine, &setup.model);
    let moves = planner(&told, &setup).next(&held, &heats);
    let (transition, plan) = moves.expect("the hottest experts move to the cards");
    let mut there = held.clone();
    lay(&mut there, &transition);
    let mut been_there = asked_from(&setup, &held);
    been_there.again(&there, count(1));
    let cases = [
        (HeatsOf::Steps, false),
        (
            HeatsOf::Reads(heats.clone(), asked_from(&setup, &held)),
            false,
        ),
        (HeatsOf::Reads(heats, been_there), true),
    ];
    for (by, rests) in cases {
        let still = Plan::new(model.layers, Vec::new());
        let executor = Executor::new(
            machine.clone(),
            model,
            Transition::default(),
            still,
            held.clone(),
        );
        let mut ledger = Ledger::new(vec![1, 3], executor.unwrap());
        settle(&mut ledger);
        let (beside, asks, _answers) = Beside::listening();
        let mut planned = Planned {
            range: 0..LAYERS as usize,
            experts: model.experts,
            sizes: Sizes::default(),
            memory: Vec::new(),
            cards: vec![Vec::new(); CARDS as usize],
            ledger,
            later: VecDeque::new(),
            marked: (0, Vec::new()),
            coming: Vec::new(),
            landed: Vec::new(),
            planner: beside,
            by,
            log: Log::default(),
            changed: false,
        };
        assert!(planned.go_by((transition.clone(), plan.clone())));
        assert_eq!(planned.log.plans, count(1));
        assert_eq!(planned.planner.planning(), rests);
        assert!(planned.planner.answer().is_none());
        assert!(asks.try_recv().is_err(), "nothing is asked");
    }
}
