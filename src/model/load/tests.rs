use super::{Architecture, Asked, DraftSource, Drafts, LoadError, Opened};
use crate::engine::LearnedError;
use crate::gguf::{Metadata, Value};
use crate::gpu::{Bytes, Gpu};
use crate::model::asked::EXPERT_RAM;
use crate::model::asked::tests::nothing;
use crate::payoff::Rule;
use crate::progress::LoadProgress;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The file `name` of the tiny model and what belongs to it.
fn file(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    root.join("src/deepseek41/testdata").join(name)
}

/// A file of an architecture yas does not run is refused by the architecture's name.
#[test]
fn an_unknown_architecture_is_refused_by_name() {
    let name = Value::String("perceptron".into());
    let metadata: Metadata = [("general.architecture".to_owned(), name)]
        .into_iter()
        .collect();
    let error = Architecture::of(&metadata).err().unwrap();
    assert_eq!(
        error.to_string(),
        "yas does not run the model's architecture perceptron, only deepseek41 and qwen4exp"
    );
}

/// Opens the tiny model with what is `asked`.
fn open(asked: Asked) -> Result<Opened, LoadError> {
    Opened::open(&file("tiny.gguf"), asked, &Arc::default()).map(|(opened, _)| opened)
}

/// The bytes of a profile of `layers` layers of `experts` experts, all picked alike.
fn profile(layers: usize, experts: usize) -> Vec<u8> {
    [1, 0, 0, 0].repeat(layers * experts)
}

/// Experts make way for hotter ones by default wherever a profile places them, whichever option
/// named it; a value given counts, and without a profile there is no memory for them.
#[test]
fn experts_make_way_wherever_a_profile_places_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile");
    let shipped = || Asked {
        expert_profile: Some(path.clone()),
        ..nothing()
    };
    let learned = || Asked {
        learned_profile: Some(path.clone()),
        ..nothing()
    };
    let ram = |asked: Asked| open(asked).unwrap().asked.expert_ram;
    assert_eq!(ram(nothing()), None);
    assert_eq!(ram(learned()), None, "a profile yet to be learned");
    fs::write(&path, profile(8, 8)).unwrap();
    assert_eq!(ram(shipped()), Some(EXPERT_RAM));
    assert_eq!(ram(learned()), Some(EXPERT_RAM));
    for bytes in [Bytes(0), Bytes(5)] {
        let given = |asked| Asked {
            expert_ram: Some(bytes),
            ..asked
        };
        assert_eq!(ram(given(shipped())), Some(bytes));
        assert_eq!(ram(given(learned())), Some(bytes));
        assert_eq!(ram(given(nothing())), None);
    }
}

/// A profile is taken when it counts the model's layers, with or without those of its drafter, and
/// refused as another model's when it counts others, whichever option names it.
#[test]
fn a_profile_of_another_model_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile");
    let drafter = || {
        Some(Drafts {
            from: DraftSource::File(file("draft.gguf")),
            rule: None,
            card: None,
            out: None,
        })
    };
    // The tiny model has 8 layers of 8 experts and its drafter 3 stages.
    let cases = [
        (8, 8, None, true),
        (11, 8, None, true),
        (16, 8, None, false),
        (7, 8, None, false),
        (0, 8, None, false),
        (8, 5, None, false),
        (8, 8, drafter(), true),
        (11, 8, drafter(), true),
        (10, 8, drafter(), false),
    ];
    for (layers, experts, drafts, fits) in cases {
        fs::write(&path, profile(layers, experts)).unwrap();
        let what = format!("{layers} layers of {experts}");
        let shipped = open(Asked {
            expert_profile: Some(path.clone()),
            drafts: drafts.clone(),
            ..nothing()
        });
        let learned = open(Asked {
            learned_profile: Some(path.clone()),
            drafts,
            ..nothing()
        });
        assert_eq!((shipped.is_ok(), learned.is_ok()), (fits, fits), "{what}");
        if let (Err(shipped), Err(learned)) = (shipped, learned) {
            assert!(matches!(shipped, LoadError::Profile { .. }), "{what}");
            let unfit = matches!(learned, LoadError::Learned(LearnedError::Profile(_)));
            assert!(unfit, "{what}");
            for error in [shipped, learned] {
                assert!(error.to_string().ends_with("of another model"), "{error}");
            }
        }
    }
}

/// A drafter of either kind is read by the tuned rule unless given another, and may rest beside any
/// rule that tells whether drafts pay.
#[test]
fn a_drafter_rests_beside_a_rule_that_judges_drafts() {
    let with = |name: &str, rule: Option<&str>, out: Option<&str>| {
        open(Asked {
            drafts: Some(Drafts {
                from: DraftSource::File(file(name)),
                rule: rule.map(|rule| rule.parse().unwrap()),
                card: None,
                out: out.map(|out| out.parse().unwrap()),
            }),
            ..nothing()
        })
    };
    let reads = |opened: Result<Opened, _>| {
        let (rule, breaker) = opened.unwrap().reads.unwrap();
        (rule, breaker.is_some())
    };
    let rest = Some("3:256:4096");
    assert_eq!(reads(with("draft.gguf", None, None)), (Rule::Tuned, false));
    let gated = Rule::Set("gated:2:0.3".parse().unwrap());
    for name in ["draft.gguf", "dfly2-draft.gguf"] {
        assert_eq!(reads(with(name, None, rest)), (Rule::Tuned, true), "{name}");
        let given = reads(with(name, Some("gated:2:0.3"), rest));
        assert_eq!(given, (gated, true), "{name}");
        let fixed = with(name, Some("fixed:2"), rest);
        assert!(matches!(fixed, Err(LoadError::Unjudged(_))), "{name}");
    }
}

/// The load of a model with a drafter counts the bytes of both, each once it is in its place.
#[test]
fn a_load_tells_the_drafters_bytes_too() {
    let load = |drafts: Option<Drafts>| {
        let progress = Arc::new(LoadProgress::default());
        let asked = Asked {
            cards: vec![Gpu::roomiest().unwrap()],
            drafts,
            ..nothing()
        };
        let (opened, _) = Opened::open(&file("tiny.gguf"), asked, &progress).unwrap();
        let cards = opened.cards().unwrap();
        let loaded = opened.load(&cards).unwrap();
        assert_eq!(loaded.drafter.is_some(), loaded.reads.is_some());
        let told = progress.snapshot();
        assert_eq!(told.memory.done, told.memory.total);
        assert_eq!(told.gpus.done, told.gpus.total);
        told.memory.total.0 + told.gpus.total.0
    };
    let drafter = Drafts {
        from: DraftSource::File(file("draft.gguf")),
        rule: None,
        card: None,
        out: None,
    };
    assert!(load(Some(drafter)) > load(None));
}
