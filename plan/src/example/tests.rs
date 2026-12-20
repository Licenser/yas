use super::{Settings, Skew, example_plan, machines, model};
use crate::machine::Capacity;
use crate::plan::Target;
use crate::sim::{Workload, simulate};
use crate::units::{Cycle, Seconds, Tokens};

fn zipf() -> crate::model::Model {
    model(Skew::Zipf { exponent: 1.0 }, 3)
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
    let model = zipf();
    let settings = Settings::default();
    let reserve = (settings.rotate * (settings.lookahead.0 + 1)) as usize;
    for machine in machines() {
        let plan = example_plan(&machine, &model, settings).unwrap();
        assert_eq!(plan.check(&machine, &model), Ok(()), "{}", machine.name);
        let host = machine.devices[0].pool;
        // The experts each pool keeps, and the room it saves for those that take turns, fit it.
        for (id, pool) in machine.pool_ids() {
            let Capacity::Bytes(capacity) = pool.capacity else {
                continue;
            };
            let holds = |target| matches!(target, Target::Held { pool, .. } if pool == id);
            let drops = |target| target == Target::Dropped { pool: id };
            let kept = plan.entries.iter().filter(|entry| {
                let targets = entry.steps.iter().map(|action| action.target);
                targets.clone().any(holds) && !targets.clone().any(drops)
            });
            let saved = if id == host { 0 } else { reserve };
            let fits = capacity.fits(model.expert_bytes) as usize;
            let what = format!("{} {}", machine.name, pool.name);
            assert!(kept.count() + saved <= fits, "{what}");
        }
    }
}

#[test]
fn experts_kept_on_a_card_keep_their_host_copy() {
    let model = zipf();
    for machine in machines() {
        let plan = example_plan(&machine, &model, Settings::default()).unwrap();
        let host = machine.devices[0].pool;
        for entry in &plan.entries {
            let mut targets = entry.steps.iter().map(|action| action.target);
            assert!(!targets.any(|target| target == Target::Dropped { pool: host }));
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
