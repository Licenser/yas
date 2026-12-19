use super::{
    Architecture, Asked, DraftSource, Drafting, Drafts, LoadError, Opened, all_fit,
    room_for_weights,
};
use crate::attention::kept::Precision;
use crate::deepseek41::fixture::Reference;
use crate::engine::LearnedError;
use crate::experts::places::{Places, Settings};
use crate::gguf::{GgmlType, Gguf, Metadata, TensorRef, Value};
use crate::gpu::{Bytes, Gpu, Ordinal, own_of_each_architecture};
use crate::model::Model;
use crate::model::asked::tests::nothing;
use crate::model::fixture::{QWEN4, each_of};
use crate::payoff::Plan;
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
        "yas does not run the model's architecture perceptron, only deepseek41, qwen4exp, nemochonk"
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
            full_precision: false,
            card: None,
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
        let (mut opened, _) = Opened::open(&file("tiny.gguf"), asked, &progress).unwrap();
        let (cards, drafted) = (opened.cards().unwrap(), opened.drafter.is_some());
        let loaded = opened.load(&cards).unwrap();
        assert_eq!(loaded.drafter.is_some(), drafted);
        let told = progress.snapshot();
        assert_eq!(told.memory.done, told.memory.total);
        assert_eq!(told.gpus.done, told.gpus.total);
        told.memory.total.0 + told.gpus.total.0
    };
    for card in Gpu::roomiest_of_each_architecture().unwrap() {
        let drafter = Drafts {
            from: DraftSource::File(file("draft.gguf")),
            full_precision: false,
            card: None,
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
        full_precision: true,
        card: None,
    };
    let asked = Asked {
        drafts: Some(drafts),
        ..nothing()
    };
    let (opened, _) = Opened::open(trunk, asked, &Arc::default()).unwrap();
    assert!(opened.asked.drafts.is_some() && opened.drafter.is_none());
    let drafted = |model: &Model| {
        let Model::Qwen4(model) = model else {
            unreachable!("a Qwen4 model")
        };
        let mut sequence = model.sequence();
        let tokens: Vec<TokenId> = (2..30).map(TokenId).collect();
        let logits = model.forward_each(&tokens, &mut sequence).unwrap();
        let (drafts, _) = model
            .draft(&mut sequence, TokenId(30), 4, &Plan::Count(usize::MAX))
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

/// A model opens with its keys and values in the precision asked for, and in f16 unless one is.
#[test]
fn a_model_keeps_the_cache_in_the_precision_asked_for() {
    let whole = tiny(LEVELS, VOCAB);
    let path = whole.paths().next().unwrap();
    for (cache_precision, want) in [
        (None, Precision::Halves),
        (Some(Precision::Halves), Precision::Halves),
        (Some(Precision::Bytes), Precision::Bytes),
    ] {
        let asked = Asked {
            cache_precision,
            ..nothing()
        };
        let (opened, _) = Opened::open(path, asked, &Arc::default()).unwrap();
        let Architecture::Qwen4(config) = opened.architecture else {
            unreachable!("a Qwen4 model")
        };
        assert_eq!(config.attention.kept, want);
    }
}

/// The weights fit up to the last byte that the pass on the first card and the spare memory of the others
/// leave, and a card with less than that takes nothing from what the others hold.
#[test]
fn weights_fit_beside_what_the_cards_keep() {
    let gib = Bytes::gib;
    let room = gib(6);
    for (free, holds) in [
        (vec![gib(48)], gib(42)),
        (vec![gib(48), gib(24)], gib(64)),
        (vec![gib(4), gib(24)], gib(22)),
        (vec![gib(4)], Bytes(0)),
    ] {
        assert!(all_fit(holds, room, &free), "{free:?}");
        assert!(!all_fit(Bytes(holds.0 + 1), room, &free), "{free:?}");
    }
}

/// The experts of the network that drafts are 2-bit where the cards are short of memory, unless its full
/// precision is asked for, whether it is a file beside the model, a layer from another file or the model's own; the model's experts stay, and
/// those whose rows are no whole blocks of 64.
#[test]
fn drafting_experts_are_rounded_where_memory_is_short() {
    let whole = tiny(LEVELS, VOCAB);
    let files = split(&whole);
    let [trunk, layer] = (files.each_ref()).map(|gguf: &Gguf| gguf.paths().next().unwrap());
    let of_deepseek = Reference::drafter_of_other_experts();
    let beside = of_deepseek.gguf().paths().next().unwrap().to_owned();
    let cases = [
        (trunk.to_owned(), DraftSource::File(layer.to_owned())),
        (whole.paths().next().unwrap().to_owned(), DraftSource::Own),
        (file("tiny.gguf"), DraftSource::File(beside)),
    ];
    for (path, from) in cases {
        let (short, plenty) = (Bytes(0), Bytes::gib(1 << 10));
        for (full_precision, free, rounds) in [
            (false, short, true),
            (false, plenty, false),
            (true, short, false),
        ] {
            let drafts = Drafts {
                from: from.clone(),
                full_precision,
                card: None,
            };
            let asked = Asked {
                drafts: Some(drafts),
                ..nothing()
            };
            let (mut opened, _) = Opened::open(&path, asked, &Arc::default()).unwrap();
            opened.round_where_short(&[free]).unwrap();
            let coarse = |gguf: &Gguf| {
                let coarse = (gguf.tensors()).filter(|(_, tensor)| tensor.kind == GgmlType::Q2_0);
                coarse.map(|(name, _)| name.to_owned()).collect::<Vec<_>>()
            };
            let (own, drafter) = (&opened.gguf, opened.drafter.as_ref());
            let experts = |gguf: &Gguf, prefix: &str| {
                let named = |name: &str| name.starts_with(prefix) && name.contains("_exps.");
                let whole = |tensor: TensorRef| tensor.shape.dims()[0].is_multiple_of(64);
                let experts = gguf.tensors().filter(|(name, _)| named(name));
                experts.filter(|(_, tensor)| whole(*tensor)).count()
            };
            let (rounded, all) = match (&opened.architecture, drafter) {
                (_, Some(drafter)) => {
                    assert_eq!(coarse(own), Vec::<String>::new());
                    (coarse(drafter), experts(drafter, ""))
                }
                (Architecture::Qwen4(config), None) => {
                    let layer = format!("blk.{}.", config.layers.len());
                    let rounded = coarse(own);
                    assert!(rounded.iter().all(|name| name.starts_with(&layer)));
                    (rounded, experts(own, &layer))
                }
                _ => unreachable!("a drafter's file stands beside the model"),
            };
            assert!(all > 0);
            assert_eq!(rounded.len(), if rounds { all } else { 0 }, "{from:?}");
        }
    }
}
