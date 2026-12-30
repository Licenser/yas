use super::{Strays, above, against, csv, median, of, other_ways, settings_told, short, wrong};
use crate::profile::thorough::measured::{Build, Profiled, Timed};
use crate::profile::thorough::parts::{Folder, Part, With, Work};
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::fs;

proptest! {
    /// The median has as many values above it as below, whatever their order.
    #[test]
    fn the_median_is_in_the_middle(values in vec(-1e6..1e6_f64, 1..40)) {
        let middle = median(&values).unwrap();
        let below = values.iter().filter(|x| **x < middle).count();
        let beyond = values.iter().filter(|x| **x > middle).count();
        prop_assert!(below <= values.len() / 2 && beyond <= values.len() / 2);
    }

    /// Of two sets of times at most one is above the other, and neither where they overlap.
    #[test]
    fn times_that_overlap_tell_nothing(a in vec(0.0..10.0_f64, 1..8), b in vec(0.0..10.0_f64, 1..8)) {
        prop_assert!(!(above(&a, &b) && above(&b, &a)));
        prop_assert!(!above(&a, &a));
    }

    /// What equal builds differ by covers 19 of 20 operations, and is taken from those of about the same length.
    #[test]
    fn equal_builds_tell_how_far_times_stray(
        shares in vec(0.0..0.1_f64, 1..200),
        longer in 0.0..0.1_f64,
    ) {
        let short = || (0..).zip(&shares).map(|(n, &share)| (1.0 + 1e-4 * f64::from(n), share));
        let far = Strays(short().chain([(1e3, longer); Strays::ALIKE]).collect());
        prop_assert!((far.at(2e3) - longer).abs() < f64::EPSILON);
        let strays = Strays(short().collect());
        let within = shares.iter().filter(|share| **share <= strays.at(1.0)).count();
        prop_assert!(shares.len() > Strays::ALIKE || within * 20 >= shares.len() * 19);
        prop_assert!(Strays(Vec::new()).at(1.0).abs() < f64::EPSILON);
    }
}

/// A profile with one length of prompts and one answer.
fn profile(read: f64, step: f64, answer: [u32; 3]) -> Value {
    json!({
        "model": {"architecture": "a", "tensors": [{"part": "experts", "type": "Q4_K", "bytes": 1e9}]},
        "decoding": [{
            "question": "prose", "prompt_tokens": 5, "answer": answer,
            "runs": [{"drafts": false, "replays": [{"step_milliseconds": [step, step]}]}],
        }],
        "reading": [{"tokens": 100, "drafts": false, "milliseconds": [read]}],
        "kernels": [{
            "part": "steps", "drafts": false, "tokens": 2,
            "gpus": [{"work": [{"name": "k", "milliseconds": 3.0}]}],
        }],
    })
}

fn operation(own: f64, shared: f64, differs: Value) -> Value {
    let took = |ms: f64, differs: Value| json!({"ways": [], "milliseconds": [ms, ms * 1.01], "differs": differs});
    json!({
        "operation": "product", "type": "Q4_K", "rows": 8, "tokens": 1,
        "builds": [
            {"build": "own", "took": took(own, json!(0.0))},
            {"build": "shared", "took": took(shared, differs)},
            {"build": {"resized": 1}, "failed": "no room"},
        ],
    })
}

/// A build is told as sooner and later by the cases, and a failure or other results are told apart.
#[test]
fn operations_are_compared_case_by_case() {
    let all = [
        operation(1.0, 2.0, json!(0.0)),
        operation(3.0, 2.0, json!(null)),
        operation(2.0, 2.0, json!(0.0)),
    ];
    let all: Vec<Timed> = all
        .into_iter()
        .map(|of| serde_json::from_value(of).unwrap())
        .collect();
    let compared = against(&all, Build::Own, Build::Shared, &Strays::of(&all));
    let [((operation, weights), of)] = &compared[..] else {
        panic!("one kind of operation")
    };
    assert_eq!((operation.as_str(), weights.as_str()), ("product", "Q4_K"));
    assert_eq!((of.cases, of.sooner, of.later), (3, 1, 1));
    // Three failures of the build with other sizes, and one result that is no number.
    assert_eq!(wrong(&all).len(), 4);
}

/// Where yas's own build differs from itself by a tenth, as much against the shared kernels is no difference.
#[test]
fn only_more_than_equal_builds_differ_by_is_sooner_or_later() {
    let took = |ms: f64| json!({"ways": [], "milliseconds": [ms, ms * 1.001], "differs": 0.0});
    let timed = |own: f64, again: f64, shared: f64| {
        let builds = [("own", own), ("own_again", again), ("shared", shared)];
        let builds = builds.map(|(build, ms)| json!({"build": build, "took": took(ms)}));
        let what = json!({"operation": "product", "type": "Q4_K", "builds": builds});
        serde_json::from_value::<Timed>(what).unwrap()
    };
    let all = [
        timed(1.0, 1.1, 1.09),
        timed(1.0, 1.0, 1.5),
        timed(1.0, 1.0, 0.92),
    ];
    let of = |build, reference| {
        let compared = against(&all, build, reference, &Strays::of(&all));
        let [(_, of)] = &compared[..] else {
            panic!("one kind of operation")
        };
        (of.cases, of.sooner, of.later)
    };
    assert_eq!(of(Build::Own, Build::Shared), (3, 1, 0));
    assert_eq!(of(Build::OwnAgain, Build::Own), (3, 0, 0));
}

/// Another way is told against the one that yas took for the same choice, and not against that of another.
#[test]
fn other_ways_are_compared_with_the_one_taken() {
    let in_way = |tokens: u32, way: &str, taken: bool, ms: f64| {
        json!({
            "choice": "few_tokens", "tokens": tokens, "way": way, "taken": taken,
            "milliseconds": [ms, ms * 1.01],
        })
    };
    let each_way = json!([
        in_way(2, "spread", true, 1.0),
        in_way(2, "warp_a_row", false, 2.0),
        in_way(4, "spread", true, 4.0),
        in_way(4, "warp_a_row", false, 3.0),
    ]);
    let took = json!({"ways": [], "each_way": each_way, "milliseconds": [1.0], "differs": 0.0});
    let timed = json!({
        "operation": "product", "type": "Q4_K", "builds": [{"build": "own", "took": took}],
    });
    let all = [serde_json::from_value::<Timed>(timed).unwrap()];
    let others = other_ways(&all, Build::Own, &Strays::of(&all));
    let [((choice, way), of)] = &others.iter().collect::<Vec<_>>()[..] else {
        panic!("one other way")
    };
    assert_eq!(
        (choice.as_str(), way.as_str()),
        ("`few_tokens`", "`warp_a_row`")
    );
    assert_eq!((of.cases, of.sooner, of.later), (2, 1, 1));
    assert!(other_ways(&all, Build::Shared, &Strays::of(&all)).is_empty());
}

/// Only values outside the range of yas's own runs are listed.
#[test]
fn settings_are_told_where_they_change_a_speed() {
    let run = |name: &str, read: f64, step: f64| {
        let profiled: Profiled = serde_json::from_value(profile(read, step, [1, 2, 3])).unwrap();
        (name.to_owned(), profiled)
    };
    let runs = [
        run("own", 10.0, 5.0),
        run("a=1", 8.0, 5.1),
        run("own", 11.0, 5.2),
    ];
    let text = settings_told(&runs);
    assert!(
        text.contains("| `a=1` | prefill of 100 tokens | faster |"),
        "{text}"
    );
    assert!(!text.contains("| `a=1` | decode"), "{text}");
}

/// The report holds what each part found, and names what is missing.
#[test]
fn the_report_tells_all_that_is_there() {
    let place = tempfile::tempdir().unwrap();
    let folder = Folder::at(&place.path().join("run"), Vec::new()).unwrap();
    assert!(
        of(&folder, &[])
            .unwrap()
            .contains("Nothing that compares kernels is measured yet")
    );
    fs::create_dir(folder.path("model-1")).unwrap();
    for (name, read, answer) in [("no-blackwell", 20.0, [1, 2, 3]), ("own", 10.0, [1, 2, 4])] {
        let text = profile(read, 5.0, answer).to_string();
        fs::write(folder.path(format!("model-1/{name}.json")), text).unwrap();
    }
    // The last line is one that a run was stopped in.
    let lines = format!("{}\n{{\"oper", operation(1.0, 2.0, json!(0.0)));
    fs::write(folder.path("operations.jsonl"), lines).unwrap();
    let text = of(&folder, &[]).unwrap();
    for part in [
        "Model 1, prefill: yas's own kernels were faster than the shared ones in 1 of 1 cases",
        "The answer in prose differs from token 3 of 3 on",
        "sooner than the shared ones in 1 of 1 operations",
        "leaves out the tests of single kernels",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    assert_eq!(csv(&folder).unwrap().lines().count(), 2);
}

/// The report tells how many choices take a way of newer cards, of those that had one.
#[test]
fn the_ways_of_newer_cards_that_a_model_takes_are_counted() {
    let place = tempfile::tempdir().unwrap();
    let folder = Folder::at(&place.path().join("run"), Vec::new()).unwrap();
    let raced = |ways: &[&str], takes: &str| {
        let ways: Vec<_> = ways
            .iter()
            .map(|way| json!({"way": way, "milliseconds": [1.0]}))
            .collect();
        json!({"choice": "few_tokens", "tokens": 1, "ways": ways, "takes": takes})
    };
    let mut told = profile(10.0, 5.0, [1, 2, 3]);
    told["gpus"] = json!([{"choices": [
        raced(&["spread", "in_bulk"], "in_bulk"),
        raced(&["spread", "in_bulk"], "spread"),
        raced(&["spread", "warp_a_row"], "spread"),
    ]}]);
    fs::create_dir(folder.path("model-1")).unwrap();
    fs::write(folder.path("model-1/own.json"), told.to_string()).unwrap();
    let text = of(&folder, &[]).unwrap();
    for part in [
        "Model 1: launches take a way that yas has for newer cards alone in 1 of the 2 choices",
        "1 of 2 of `few_tokens` `in_bulk`",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

/// The report on a card that has no kernels of its own compares none, and names no option that would turn them off.
#[test]
fn a_card_without_kernels_of_its_own_is_told_alone() {
    let place = tempfile::tempdir().unwrap();
    let folder = Folder::at(&place.path().join("run"), Vec::new()).unwrap();
    let card = json!({
        "yas": "0", "machine": {}, "connected": {}, "trials": [],
        "gpu": {"name": "A card", "kernels": "Ampere"},
    });
    fs::write(folder.path("card.json"), card.to_string()).unwrap();
    fs::create_dir(folder.path("model-1")).unwrap();
    let text = profile(10.0, 5.0, [1, 2, 3]).to_string();
    fs::write(folder.path("model-1/own.json"), text).unwrap();
    let text = of(&folder, &[]).unwrap();
    for told in [
        "# yas on A card",
        "no kernels for Ampere cards alone",
        "|  | own | own, least to most |",
        "| kernel | own |",
    ] {
        assert!(text.contains(told), "{told}: {text}");
    }
    for left_out in ["Blackwell", "--no-ada", "--no-blackwell", "shared", "MXFP8"] {
        assert!(!text.contains(left_out), "{left_out}: {text}");
    }
}

/// A model that could not be loaded is told once with why, and not by each part that was left out, until a part of it
/// is done.
#[test]
fn a_model_that_cannot_be_loaded_is_told_once() {
    let place = tempfile::tempdir().unwrap();
    let folder = Folder::at(&place.path().join("run"), Vec::new()).unwrap();
    let parts = ["own", "own-again", "own-later"].map(|name| Part {
        about: format!("a profile, `{name}`"),
        file: format!("model-1/{name}.json").into(),
        work: Work::Profile {
            model: 0,
            with: With::Own,
        },
    });
    fs::create_dir(folder.path("model-1")).unwrap();
    fs::write(folder.path("model-1/own.json.failed"), "no such file").unwrap();
    folder.note_unloaded(0).unwrap();
    let text = of(&folder, &parts).unwrap();
    assert!(text.contains("- model 1: it could not be loaded"), "{text}");
    assert!(text.contains("`own` failed: no such file"), "{text}");
    assert!(!text.contains("not run yet"), "{text}");

    let done = profile(10.0, 5.0, [1, 2, 3]).to_string();
    fs::write(folder.path("model-1/own-again.json"), done).unwrap();
    let text = of(&folder, &parts).unwrap();
    assert!(!text.contains("could not be loaded"), "{text}");
    assert!(text.contains("`own-later`: not run yet"), "{text}");
}

#[test]
fn numbers_have_three_digits() {
    let numbers = [1234.5, 12.345, 1.2345, 0.12345];
    assert_eq!(numbers.map(short), ["1234", "12.3", "1.23", "0.123"]);
}
