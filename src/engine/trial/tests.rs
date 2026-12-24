use super::{MOST, after_load, run};
use crate::experts::Picks;
use crate::gpu::own_of_each_architecture;
use crate::model::Model;
use crate::model::fixture::{deepseek41, deepseek41_files};
use crate::progress::{LoadProgress, Phase};
use crate::qwen4::config::Config;
use crate::qwen4::fixture::{LEVELS, VOCAB, among, tiny};
use crate::tokens::TokenId;
use std::slice;
use yas_plan::live::{Told, Took, machine_of};
use yas_plan::units::StepTokens;

/// After a trial a planner knows all it goes by in steps of every size the places count as steps, every expert
/// lies where the load put it, and none counts as picked.
#[test]
fn a_trial_times_what_a_planner_goes_by_and_leaves_the_experts_as_they_were() {
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let experts = config.layers.len() * config.moe.experts;
    for gpu in own_of_each_architecture() {
        let model = among(&gguf, slice::from_ref(&gpu), false, experts / 2, 0);
        let model = Model::Qwen4(Box::new(model));
        let places = model.places();
        places.steps_of_up_to(StepTokens(3));
        let before = places.places();
        run(&model, TokenId(0)).unwrap();
        assert_eq!(places.places(), before);
        let picks = places.take_picks();
        assert!(picks.iter().flatten().all(|picks| *picks == Picks(0)));
        assert!(places.steps_are_timed(), "{MOST} steps are too few");
        let told = serde_json::to_value(places.lanes()).unwrap();
        let mut told: Told = serde_json::from_value(told).unwrap();
        let sampling = Took {
            milliseconds: 0.1,
            age_seconds: 0.0,
        };
        for tokens in 1..=3 {
            told.step = StepTokens(tokens);
            machine_of(&told, Some(sampling)).unwrap();
        }
    }
}

/// A card with no place of its own for an expert is timed running those in the memory it lends them.
#[test]
fn a_trial_times_a_card_that_runs_lent_experts_alone() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in own_of_each_architecture() {
        let model = among(&gguf, slice::from_ref(&gpu), false, 0, 0);
        let model = Model::Qwen4(Box::new(model));
        assert!(model.fill_unused().unwrap().0 > 0);
        run(&model, TokenId(0)).unwrap();
        let told = serde_json::to_value(model.places().lanes()).unwrap();
        let told: Told = serde_json::from_value(told).unwrap();
        assert!(!told.cards[0].steps.is_empty(), "the card's runs");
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

/// Once a model is loaded, a pass counts as a step up to a step's token and the drafts its sequence takes back
/// inside where drafts are made, and of one token where none are; the load's progress tells of the timing.
#[test]
fn after_a_load_a_step_is_as_long_as_its_drafts_make_it() {
    let files = deepseek41_files();
    for drafts in [false, true] {
        let model = deepseek41(&files, &[]).model;
        let progress = LoadProgress::default();
        after_load(&model, drafts, TokenId(0), &progress);
        let back = u32::try_from(model.sequence().back()).unwrap();
        assert!(back > 1, "a pass with drafts is taken back inside");
        let most = if drafts { back } else { 1 };
        assert_eq!(model.places().most_of_a_step(), StepTokens(most));
        assert_eq!(progress.snapshot().phase, Phase::Timing);
    }
}
