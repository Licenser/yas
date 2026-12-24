use super::{Layouts, PlanCount};
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use serde_json::json;
use yas_plan::executor::Holdings;
use yas_plan::heat::Heats;
use yas_plan::live::{HOST, Setup, Told, Took, pool_of, setup_of};
use yas_plan::plan::{Target, Transition};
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

/// Readying two cards short of memory ends, by the planner's rest or by a plan that leads back to a layout.
#[test]
fn readying_two_cards_short_of_memory_comes_to_an_end() {
    let told = told(&[1000], 11);
    let setup = setup(&told);
    let (machine, model) = (&setup.machine, &setup.model);
    // The coldest experts lie on the cards, so the planner first brings the hottest there.
    let mut held = Holdings::cold(machine, model);
    for flat in 0..LAYERS * EXPERTS {
        let pool = match flat {
            0..3 => pool_of(0),
            3..6 => pool_of(1),
            _ => HOST,
        };
        held.put(pool, expert(flat), Bytes(1000));
    }
    let rates = (0..LAYERS * EXPERTS).map(|flat| 0.05 + 0.1 * f64::from(flat));
    let heats = Heats::at_rates(model.experts, rates);
    let rows = told.experts.iter().map(|layer| layer.row);
    let planner = Hottest::new(machine, model).unwrap();
    let planner = planner.for_steps_of(StepTokens::ONE).reading(Bytes(1000));
    let planner = planner.near(Near::new(rows, told.near));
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
