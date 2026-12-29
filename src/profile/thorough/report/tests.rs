use super::{above, against, csv, median, of, settings_told, short, wrong};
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
    let compared = against(&all, Build::Own, Build::Shared);
    let [((operation, weights), of)] = &compared[..] else {
        panic!("one kind of operation")
    };
    assert_eq!((operation.as_str(), weights.as_str()), ("product", "Q4_K"));
    assert_eq!((of.cases, of.sooner, of.later), (3, 1, 1));
    // Three failures of the build with other sizes, and one result that is no number.
    assert_eq!(wrong(&all).len(), 4);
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
        "no test program was given",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    assert_eq!(csv(&folder).unwrap().lines().count(), 2);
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
    for left_out in ["Blackwell", "--no-", "shared", "MXFP8"] {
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
