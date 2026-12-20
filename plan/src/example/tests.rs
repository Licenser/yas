use super::{Settings, Skew, example_plan, machines, model};
use crate::executor::List;
use crate::machine::Capacity;
use crate::plan::{Entry, Target};
use crate::sim::{Workload, simulate};
use crate::units::{Bytes, Cycle, Layers, Seconds, Tokens};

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

#[test]
fn the_example_plans_fit_every_machine() {
    let settings = Settings::default();
    let reserve = u64::from(settings.rotate * (settings.lookahead.0 + 1));
    let models = [zipf(), sized()];
    for (model, machine) in models
        .iter()
        .flat_map(|m| machines().into_iter().map(move |k| (m, k)))
    {
        let largest = model.expert_bytes.iter().max().unwrap().0;
        let (transition, plan) = example_plan(&machine, model, settings).unwrap();
        assert_eq!(plan.check(&machine, model), Ok(()), "{}", machine.name);
        let checked = transition.check(&plan, &machine, model);
        assert_eq!(checked, Ok(()), "{}", machine.name);
        let host = machine.devices[0].pool;
        // The experts each pool keeps, and the room it saves for those that take turns, fit it.
        for (id, pool) in machine.pool_ids() {
            let Capacity::Bytes(capacity) = pool.capacity else {
                continue;
            };
            let holds =
                |target: Target| target != Target::Dropped { pool: id } && target.pool() == id;
            let drops = Target::Dropped { pool: id };
            let leaves = |moved: &Entry| {
                let mut entries = plan.entries.iter();
                let entry = entries.find(|entry| entry.expert == moved.expert);
                entry.is_some_and(|entry| entry.steps.iter().any(|step| step.target == drops))
            };
            let kept = transition.moves.iter().filter(|moved| {
                let mut targets = moved.steps.iter().map(|action| action.target);
                targets.any(holds) && !leaves(moved)
            });
            let kept: u64 = kept.map(|entry| model.bytes(entry.expert).0).sum();
            let saved = if id == host { 0 } else { reserve * largest };
            let what = format!("{} {}", machine.name, pool.name);
            assert!(kept + saved <= capacity.0, "{what}");
            // Less than one more expert is left of the room.
            assert!(kept + saved + largest > capacity.0, "{what}");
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
