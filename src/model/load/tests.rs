use super::{
    Architecture, Asked, DraftSource, Drafting, Drafts, LoadError, Opened, room_for_weights,
};
use crate::engine::LearnedError;
use crate::experts::places::{Places, Settings};
use crate::gguf::{Gguf, Metadata, Value};
use crate::gpu::{Bytes, Gpu, Ordinal, own_of_each_architecture};
use crate::model::Model;
use crate::model::asked::tests::nothing;
use crate::model::fixture::{QWEN4, each_of};
use crate::payoff::{Plan, Rule};
use crate::progress::LoadProgress;
use crate::qwen4::fixture::{LEVELS, VOCAB, split, tiny};
use crate::tokens::TokenId;
use std::fs;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;

/// Weights leave the bytes asked for, whatever is free, and else 5% of it, on a machine of any size.
#[test]
fn weights_leave_what_was_asked_or_a_share() {
    let mib = Bytes::mib;
    for (free, share) in [
        (mib(20 << 10), mib(1 << 10)),
        (mib(200 << 10), mib(10 << 10)),
    ] {
        assert_eq!(room_for_weights(None, free), Bytes(free.0 - share.0));
        assert_eq!(
            room_for_weights(Some(mib(5)), free),
            Bytes(free.0 - mib(5).0)
        );
        assert_eq!(room_for_weights(Some(Bytes(free.0 + 1)), free), Bytes(0));
    }
}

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
    let load = |card: Ordinal, drafts: Option<Drafts>| {
        let progress = Arc::new(LoadProgress::default());
        let asked = Asked {
            cards: vec![card],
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
    for card in Gpu::roomiest_of_each_architecture().unwrap() {
        let drafter = Drafts {
            from: DraftSource::File(file("draft.gguf")),
            rule: None,
            card: None,
            out: None,
        };
        assert!(load(card, Some(drafter)) > load(card, None));
    }
}

/// A model whose files hold no next-token layer drafts with that of a drafter's file as one that
/// holds the same layer itself.
#[test]
fn a_drafters_file_brings_the_next_token_layer() {
    let files = split(&tiny(LEVELS, VOCAB));
    let [trunk, layer] = (files.each_ref()).map(|gguf: &Gguf| gguf.paths().next().unwrap());
    let drafts = Drafts {
        from: DraftSource::File(layer.to_owned()),
        rule: None,
        card: None,
        out: None,
    };
    let asked = Asked {
        drafts: Some(drafts),
        ..nothing()
    };
    let (opened, _) = Opened::open(trunk, asked, &Arc::default()).unwrap();
    assert!(opened.reads.is_some() && opened.drafter.is_none());
    let drafted = |model: &Model| {
        let Model::Qwen4(model) = model else {
            unreachable!("a Qwen4 model")
        };
        let mut sequence = model.sequence();
        let tokens: Vec<TokenId> = (2..30).map(TokenId).collect();
        let logits = model.forward_each(&tokens, &mut sequence).unwrap();
        let (drafts, _) = model
            .draft(&mut sequence, TokenId(30), 4, Plan::Count(usize::MAX))
            .unwrap();
        assert_eq!(drafts.len(), 4);
        let drafts = drafts.iter().map(|d| (d.token, d.chance.to_bits()));
        let bits = logits.iter().flatten().map(|logit| logit.to_bits());
        (bits.collect::<Vec<_>>(), drafts.collect::<Vec<_>>())
    };
    for (shared, gpu) in QWEN4.iter().zip(own_of_each_architecture()) {
        let places = Places::new([&*gpu], Settings::default()).unwrap();
        let own = Drafting {
            drafter: None,
            own: true,
        };
        let (joined, _) = opened
            .architecture
            .load(&opened.gguf, None, own, places)
            .unwrap();
        let got = drafted(&joined);
        each_of(slice::from_ref(shared), |whole| {
            assert!(got == drafted(&whole.model), "as the layer of its own");
        });
    }
}
