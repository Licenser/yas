use super::{MOST, run};
use crate::experts::Picks;
use crate::gpu::own_of_each_architecture;
use crate::model::Model;
use crate::model::fixture::{deepseek41, deepseek41_files};
use crate::qwen4::config::Config;
use crate::qwen4::fixture::{LEVELS, VOCAB, among, tiny};
use crate::tokens::TokenId;
use std::slice;
use yas_plan::live::{AtOnce, Speed, Told, Took, machine_of};

/// After a trial a planner knows all it goes by but the disk's speed, every expert lies where the load put it, and
/// none counts as picked.
#[test]
fn a_trial_times_what_a_planner_goes_by_and_leaves_the_experts_as_they_were() {
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let experts = config.layers.len() * config.moe.experts;
    for gpu in own_of_each_architecture() {
        let model = among(&gguf, slice::from_ref(&gpu), false, experts / 2, 0);
        let model = Model::Qwen4(Box::new(model));
        let places = model.places();
        let before = places.places();
        run(&model, TokenId(0)).unwrap();
        assert_eq!(places.places(), before);
        let picks = places.take_picks();
        assert!(picks.iter().flatten().all(|picks| *picks == Picks(0)));
        assert!(places.steps_are_timed(), "{MOST} steps are too few");
        let told = serde_json::to_value(places.lanes()).unwrap();
        let mut told: Told = serde_json::from_value(told).unwrap();
        let speed = Speed {
            bytes_per_second: 1e9,
            age_seconds: 0.0,
        };
        told.host.from_disk.push(AtOnce { experts: 1, speed });
        let sampling = Took {
            milliseconds: 0.1,
            age_seconds: 0.0,
        };
        machine_of(&told, Some(sampling)).unwrap();
    }
}

/// A model without a card, between whose places no expert moves, runs no step before its first answer.
#[test]
fn a_model_without_a_card_needs_no_trial() {
    let files = deepseek41_files();
    let model = deepseek41(&files, &[]).model;
    run(&model, TokenId(0)).unwrap();
    assert!(!model.places().steps_are_timed());
}
