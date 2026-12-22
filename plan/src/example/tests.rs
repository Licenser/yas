use super::{Settings, Skew, example_plan, machines, model};
use crate::executor::List;
use crate::machine::{Alike, Capacity, Machine};
use crate::plan::{Entry, Target};
use crate::sim::{Workload, simulate};
use crate::units::{Bytes, Cycle, Layers, PlaceCount, Seconds, Tokens};
use std::collections::BTreeMap;

fn zipf() -> crate::model::Model {
    model(Skew::Zipf { exponent: 1.0 }, 3)
}

/// As [`zipf`], with experts of three sizes.
fn sized() -> crate::model::Model {
    let mut model = zipf();
    for (bytes, mib) in model.expert_bytes.iter_mut().zip([8, 5, 11].iter().cycle()) {
        *bytes = Bytes::mib(*mib);
    }
    model
}

#[test]
fn even_chances_are_all_alike() {
    let even = model(Skew::Even, 3);
    assert!(even.chances.iter().all(|chance| *chance == even.chances[0]));
    assert_eq!(even.check(), Ok(()));
}

#[test]
fn skewed_chances_are_shuffled_in_each_layer() {
    let skewed = zipf();
    let first = crate::units::Layer(0);
    let second = crate::units::Layer(1);
    assert_ne!(skewed.chances(first), skewed.chances(second));
    let mut sorted = skewed.chances(first).to_vec();
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
    assert_eq!(sorted[0].0, 1.0);
}

/// `machine` with places for the experts of [`sized`], a third of them of each size.
fn places_sized(mut machine: Machine) -> Machine {
    for pool in &mut machine.pools {
        if let Capacity::Places(places) = &mut pool.capacity {
            let alike = |mib| Alike {
                bytes: Bytes::mib(mib),
                count: PlaceCount(places[0].count.0 / 3),
            };
            *places = [5, 8, 11].map(alike).to_vec();
        }
    }
    machine
}

/// The experts kept take every place of every pool, but for those of one size on each card that the ones
/// that take turns need.
#[test]
fn the_example_plans_fit_every_machine() {
    let settings = Settings::default();
    let reserve = settings.rotate * (settings.lookahead.0 + 1);
    let alike = machines().into_iter().map(|machine| (zipf(), machine));
    let mixed = (machines().into_iter()).map(|machine| (sized(), places_sized(machine)));
    for (model, machine) in &alike.chain(mixed).collect::<Vec<_>>() {
        let largest = model.expert_bytes.iter().max().unwrap();
        let (transition, plan) = example_plan(machine, model, settings).unwrap();
        assert_eq!(plan.check(machine, model), Ok(()), "{}", machine.name);
        let checked = transition.check(&plan, machine, model);
        assert_eq!(checked, Ok(()), "{}", machine.name);
        let host = machine.devices[0].pool;
        for (id, pool) in machine.pool_ids().filter(|(id, _)| !machine.is_disk(*id)) {
            let places = pool.places().iter();
            let mut free: BTreeMap<Bytes, u32> =
                places.map(|alike| (alike.bytes, alike.count.0)).collect();
            let turns = |moved: &Entry| {
                let mut entries = plan.entries.iter();
                id != host && entries.any(|entry| entry.expert == moved.expert)
            };
            for step in transition.moves.iter().filter(|moved| !turns(moved)) {
                for target in step.steps.iter().map(|step| step.target) {
                    if target.pool() == id {
                        let place = target.place_in(id).unwrap();
                        assert!(place >= model.bytes(step.expert));
                        *free.get_mut(&place).unwrap() -= 1;
                    }
                }
            }
            free.retain(|_, count| *count > 0);
            let left: Vec<(Bytes, u32)> = free.into_iter().collect();
            let want = if id == host {
                vec![]
            } else {
                vec![(*largest, reserve)]
            };
            assert_eq!(left, want, "{} {}", machine.name, pool.name);
        }
    }
}

/// The plan has the experts that rotate, each with a copy and a drop, and the transition leaves those in
/// host memory, where a copy starts from.
#[test]
fn the_plan_has_only_the_experts_that_rotate() {
    let (model, settings) = (zipf(), Settings::default());
    for machine in machines() {
        let (transition, plan) = example_plan(&machine, &model, settings).unwrap();
        let rotating = settings.rotate * model.layers.0;
        assert_eq!(plan.entries.len(), rotating as usize, "{}", machine.name);
        let host = machine.devices[0].pool;
        for entry in &plan.entries {
            let drops = |target| matches!(target, Target::Dropped { .. });
            let dropped = entry.steps.iter().filter(|step| drops(step.target)).count();
            assert_eq!((entry.steps.len(), dropped), (2, 1), "{}", machine.name);
            let mut moves = transition.moves.iter();
            let moved = moves.find(|moved| moved.expert == entry.expert).unwrap();
            let first = moved.steps[0].target;
            assert!(matches!(first, Target::Held { pool, .. } if pool == host));
        }
        // The others that go to a card lie there alone.
        let rest = transition.moves.iter().flat_map(|moved| &moved.steps);
        let brought = rest.filter(|step| matches!(step.target, Target::Brought { .. }));
        let cards = transition.moves.len() - plan.entries.len();
        assert!((1..=cards).contains(&brought.count()), "{}", machine.name);
    }
}

/// Each expert that rotates comes and goes once a cycle, so that all of them are alike, and nothing else
/// moves once the transition is done.
#[test]
fn every_cycle_ends_with_the_experts_where_it_began() {
    let model = zipf();
    let workload = Workload {
        drafts: Tokens(0),
        chooses: false,
        tokens: Tokens(6),
        seed: 5,
        jitter: Seconds(0.0),
    };
    for (machine, lookahead) in machines()
        .into_iter()
        .flat_map(|m| [(m.clone(), 1), (m, 3)])
    {
        let settings = Settings {
            lookahead: Layers(lookahead),
            ..Settings::default()
        };
        let (transition, plan) = example_plan(&machine, &model, settings).unwrap();
        let trace = simulate(&machine, &model, &transition, &plan, &workload).unwrap();
        assert!(trace.broken.is_empty(), "{}", machine.name);
        let of = |list: List, cycle| {
            let copies = trace.copies.iter().map(|copy| copy.instance);
            let drops = trace.drops.iter().map(|drop| drop.instance);
            let each = [copies.collect::<Vec<_>>(), drops.collect()];
            each.map(|made| {
                let made = made
                    .iter()
                    .filter(|i| i.list == list && i.cycle == Cycle(cycle));
                made.count()
            })
        };
        let all = plan.entries.len();
        for cycle in 1..5 {
            assert_eq!(of(List::Plan, cycle), [all, all], "{}", machine.name);
            assert_eq!(of(List::Transition, cycle), [0, 0], "{}", machine.name);
        }
    }
}
