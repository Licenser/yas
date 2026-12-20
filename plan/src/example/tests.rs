use super::{Settings, Skew, example_plan, machines, model};
use crate::machine::Capacity;
use crate::plan::Target;
use crate::sim::{Workload, simulate};
use crate::units::{Bytes, Cycle, Seconds, Tokens};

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
        let plan = example_plan(&machine, model, settings).unwrap();
        assert_eq!(plan.check(&machine, model), Ok(()), "{}", machine.name);
        let host = machine.devices[0].pool;
        // The experts each pool keeps, and the room it saves for those that take turns, fit it.
        for (id, pool) in machine.pool_ids() {
            let Capacity::Bytes(capacity) = pool.capacity else {
                continue;
            };
            let holds =
                |target: Target| target != Target::Dropped { pool: id } && target.pool() == id;
            let drops = |target| target == Target::Dropped { pool: id };
            let kept = plan.entries.iter().filter(|entry| {
                let targets = entry.steps.iter().map(|action| action.target);
                targets.clone().any(holds) && !targets.clone().any(drops)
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

/// Once every move is made, an expert kept on a card lies there alone, and one that rotates in host
/// memory for good.
#[test]
fn only_rotating_experts_lie_in_two_places() {
    let model = zipf();
    for machine in machines() {
        let plan = example_plan(&machine, &model, Settings::default()).unwrap();
        let host = machine.devices[0].pool;
        for entry in &plan.entries {
            let targets = entry.steps.iter().map(|action| action.target);
            let targets: Vec<Target> = targets.collect();
            let rotates = targets
                .iter()
                .any(|target| matches!(target, Target::Dropped { .. }));
            let held =
                |target: &Target| matches!(target, Target::Held { pool, .. } if *pool == host);
            let alone = matches!(targets[..], [Target::Brought { .. }]);
            assert_eq!(targets.iter().any(held), !alone, "{}", machine.name);
            assert!(!(rotates && alone), "{}", machine.name);
        }
    }
}

#[test]
fn after_the_first_cycle_only_rotating_experts_move_and_nothing_breaks() {
    let model = zipf();
    let workload = Workload {
        tokens: Tokens(6),
        seed: 5,
        jitter: Seconds(0.0),
    };
    for machine in machines() {
        let plan = example_plan(&machine, &model, Settings::default()).unwrap();
        let trace = simulate(&machine, &model, &plan, &workload).unwrap();
        assert!(trace.broken.is_empty(), "{}", machine.name);
        let later = trace
            .copies
            .iter()
            .filter(|copy| copy.instance.cycle > Cycle(0));
        for copy in later {
            let steps = &plan.entry(copy.instance.rank).steps;
            let rotates = steps
                .iter()
                .any(|a| matches!(a.target, Target::Dropped { .. }));
            assert!(rotates, "{} copied {} again", machine.name, copy.expert);
        }
    }
}
