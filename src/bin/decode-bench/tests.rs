use super::{Cli, median, pace, paired, rules};
use clap::CommandFactory;
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;
use yas::payoff::{Phase, Rule};
use yas::replay::Step;
use yas::variant::{Variant, alternating};

/// The options of the benchmark and those it shares with the server go together.
#[test]
fn the_options_do_not_clash() {
    Cli::command().debug_assert();
}

/// Without rules asked for, the one the model is served with is timed, if it decodes with drafts;
/// rules asked for are timed in their order, and refused for a model without drafts.
#[test]
fn the_rules_timed_are_those_asked_for_or_the_served_one() {
    let fixed = Rule::Set("fixed:3".parse().unwrap());
    assert_eq!(rules(&[], None), Some(vec![]));
    assert_eq!(rules(&[], Some(Rule::Tuned)), Some(vec![Rule::Tuned]));
    let asked = [fixed, Rule::Tuned];
    assert_eq!(rules(&asked, Some(Rule::Tuned)), Some(asked.to_vec()));
    assert_eq!(rules(&asked, None), None);
}

/// An answer that reasons is told with its reasoning and its text apart, each at its own speed.
#[test]
fn reasoning_and_text_are_timed_apart() {
    let steps = |phase, ms, count| {
        let time = Duration::from_millis(ms);
        vec![Step { phase, time }; count]
    };
    let (reasoning, text) = (steps(Phase::Thinking, 10, 3), steps(Phase::Answer, 50, 1));
    assert_eq!(pace(&text), "50.00 ms a token (20.0 tok/s)");
    assert_eq!(
        pace(&[reasoning, text].concat()),
        "20.00 ms a token (50.0 tok/s), 3 of reasoning at 10.00 ms a token (100.0 tok/s) and 1 of text at 50.00 ms a token (20.0 tok/s)"
    );
}

proptest! {
    /// Each pair gives B's time less A's, whichever of them ran first.
    #[test]
    fn each_pair_gives_b_less_a(times in vec((0.0_f64..100.0, 0.0_f64..100.0), 0..16)) {
        let timed: Vec<(Variant, f64)> = (alternating(times.len()).enumerate())
            .map(|(i, variant)| {
                let (a, b) = times[i / 2];
                (variant, if variant == Variant::A { a } else { b })
            })
            .collect();
        let differences: Vec<f64> = times.iter().map(|(a, b)| b - a).collect();
        prop_assert_eq!(paired(&timed), differences);
    }

    /// At least half the values lie at or below the median and at least half at or above it, and
    /// moving every value moves the median as far.
    #[test]
    fn the_median_splits_the_values_in_halves(values in vec(-50.0_f64..50.0, 1..16), by in -10.0_f64..10.0) {
        let middle = median(&mut values.clone()).unwrap();
        let below = values.iter().filter(|&&v| v <= middle).count();
        let above = values.iter().filter(|&&v| v >= middle).count();
        prop_assert!(2 * below >= values.len() && 2 * above >= values.len(), "{middle} of {values:?}");
        let mut moved: Vec<f64> = values.iter().map(|v| v + by).collect();
        prop_assert!((median(&mut moved).unwrap() - (middle + by)).abs() < 1e-9);
    }
}

/// No values have no median, and an even count of them has the mean of its two middle ones.
#[test]
fn an_even_count_of_values_has_the_mean_of_its_middle_two() {
    assert_eq!(median(&mut []), None);
    assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), Some(2.5));
}
