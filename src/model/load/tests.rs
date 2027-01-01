use super::{
    Answer, Architecture, Asked, DraftSource, Drafting, Drafts, LoadError, Opened, Routed, all_fit,
    f16_products, name, room_for_weights,
};
use crate::attention::kept::Precision;
use crate::deepseek41::fixture::Reference;
use crate::experts::places::{Places, Settings};
use crate::gpu::{Bytes, Gpu, Ordinal, own_of_each_architecture};
use crate::logits::Needs;
use crate::model::asked::tests::nothing;
use crate::model::asked::{MaxContext, Named};
use crate::model::{self, Model, Sequence};
use crate::model_files::fixture::{Spec, model, parts, spec};
use crate::model_files::{Metadata, ModelFiles, NumberFormat, TensorRef, Value};
use crate::payoff::{Chooser, Phase, Plan};
use crate::progress::LoadProgress;
use crate::quant::exl3::Bits;
use crate::quant::stq::{Code, Rate};
use crate::tokens::{TokenCount, TokenId};
use crate::vision::fixture::tiny_for;
use crate::{deepseek41, glm, hy, nemochonk, qwen4};
use serde_json::json;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Without a wish weights leave 5% of what is free, on a machine of any size.
#[test]
fn weights_leave_a_share_of_what_is_free() {
    for (free, share) in [(20, 1), (200, 10)] {
        let [free, share] = [free, share].map(Bytes::gib);
        let total = Bytes(2 * free.0);
        assert_eq!(room_for_weights(None, free, total), Bytes(free.0 - share.0));
    }
}

/// The bytes asked for are kept of all the memory, so what other programs hold is a part of them; where these hold
/// more, weights still leave the bytes asked for or 5% of what is free, whichever is less.
#[test]
fn weights_leave_what_was_asked_of_the_total() {
    let total = 200;
    for (kept, free, room) in [
        (32, 200, 168),
        (32, 180, 168),
        (32, 160, 152),
        (4, 160, 156),
        (0, 160, 160),
        (201, 160, 0),
    ] {
        let [kept, free, total, room] = [kept, free, total, room].map(Bytes::gib);
        let got = room_for_weights(Some(kept), free, total);
        assert_eq!(got, room, "{kept:?} of {total:?}, {free:?} free");
    }
}

/// The file `name` of the tiny model and what belongs to it.
pub(super) fn file(name: &str) -> PathBuf {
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
        "yas does not run the model's architecture perceptron, only deepseek41, qwen4exp, nemochonk, glm-loop, hy_v4_flash"
    );
}

/// The longest pass of a model whose files hold experts in STQ is given more room than that of the same model
/// with all experts in rows, and more still where they hold a dense matrix so.
#[test]
fn matrices_in_tiles_widen_the_room_of_a_pass() {
    let holding = |kind: NumberFormat| {
        let bytes = 256 / kind.layout().block * kind.layout().bytes;
        model(
            &[],
            &[spec("blk.0.ffn_up.0.weight", kind, &[256], vec![0; bytes])],
        )
    };
    let in_rows = holding(NumberFormat::Q4_K);
    let in_stq = holding(NumberFormat::STQ(Rate::new(48).unwrap()));
    let coded = NumberFormat::EXL3(Bits::new(12).unwrap());
    let tiles = vec![0; 128 * 1024 / 256 * coded.layout().bytes];
    let dense = model(
        &[],
        &[spec("blk.0.attn_k.weight", coded, &[128, 1024], tiles)],
    );
    let tiny = Reference::open("tiny.gguf");
    let qwen4 = Metadata::from_iter(qwen4::fixture::metadata());
    let nemochonk = Metadata::from_iter(nemochonk::fixture::metadata("score"));
    let glm = glm::fixture::TINY.0.metadata();
    let glm = glm.with("glm-loop.expert_count", Value::U32(8));
    let hy = hy::fixture::TINY.0.metadata();
    for (settings, used) in [
        (tiny.gguf().metadata(), "deepseek41.expert_used_count"),
        (&qwen4, "qwen4exp.expert_used_count"),
        (&nemochonk, "nemochonk.expert_used_count"),
        (&glm, "glm-loop.expert_used_count"),
        (hy, "hy_v4_flash.expert_used_count"),
    ] {
        // As many picks as make the experts the widest part of a layer.
        let settings = settings.with(used, Value::U32(8));
        let room = |files| Architecture::of(&settings).unwrap().stored_as(files).room();
        assert_eq!(room(&in_rows), Architecture::of(&settings).unwrap().room());
        assert!(room(&in_stq) > room(&in_rows));
        assert!(room(&dense) > room(&in_stq));
    }
}

/// A capped model of any family reads as many tokens and takes as much room as one whose files state that context, and
/// a cap as long as its own context changes neither. Only caps below what a family keeps room for lower its room.
#[test]
fn a_cap_is_the_context_of_every_family() {
    let tiny = Reference::open("tiny.gguf");
    let deepseek = "deepseek41.context_length";
    let families = [
        (
            tiny.gguf().metadata().with(deepseek, Value::U32(8192)),
            deepseek,
            // A pass of 8192 tokens, whose keys get room for a quarter more.
            10_240,
        ),
        (
            Metadata::from_iter(qwen4::fixture::metadata()),
            "qwen4exp.context_length",
            32_768,
        ),
        (
            Metadata::from_iter(nemochonk::fixture::metadata("score")),
            "nemochonk.context_length",
            32_768,
        ),
        (
            (glm::fixture::TINY.0.metadata()).with("glm-loop.context_length", Value::U32(8192)),
            "glm-loop.context_length",
            32_768,
        ),
        (
            (hy::fixture::TINY.0.metadata()).with("hy_v4_flash.context_length", Value::U32(8192)),
            "hy_v4_flash.context_length",
            32_768,
        ),
    ];
    let told = |it: &Architecture| (it.context(), it.room());
    for (settings, key, kept) in families {
        let with = |context| Architecture::of(&settings.with(key, Value::U32(context))).unwrap();
        let own = told(&with(8192));
        for most in [1, 100, 4096, 8191, 8192] {
            let capped = with(8192).capped(MaxContext(NonZeroU32::new(most).unwrap()));
            assert_eq!(told(&capped), told(&with(most)), "{key} {most}");
            assert_eq!(capped.context(), TokenCount(most), "{key}");
            assert_eq!(capped.room() < own.1, most < 8192, "{key} {most}");
        }
        let long = 1 << 20;
        for most in [kept - 1, kept, long / 2] {
            let capped = with(long).capped(MaxContext(NonZeroU32::new(most).unwrap()));
            let lower = capped.room() < with(long).room();
            assert_eq!(lower, most < kept, "{key} {most}");
        }
    }
}

/// An opened model has the cap it is asked for as its context.
#[test]
fn a_model_opens_with_the_cap_as_its_context() {
    let context = |most| {
        let max_context = NonZeroU32::new(most).map(MaxContext);
        let asked = Asked {
            max_context,
            ..nothing()
        };
        open(asked).unwrap().context()
    };
    // The tiny model reads up to 64 tokens.
    for (most, want) in [(0, 64), (40, 40), (64, 64), (100, 64)] {
        assert_eq!(context(most), TokenCount(want), "{most}");
    }
}

/// A cap frees GPU memory where it is shorter than the context that the model keeps room for.
#[test]
fn a_cap_frees_memory_below_the_context_kept_room_for() {
    let frees = |most| {
        let max_context = NonZeroU32::new(most).map(MaxContext);
        let asked = Asked {
            max_context,
            ..nothing()
        };
        open(asked).unwrap().cap_frees_memory()
    };
    // The tiny model keeps room for all of its 64 tokens.
    for (most, want) in [(0, false), (40, true), (64, false), (100, false)] {
        assert_eq!(frees(most), want, "{most}");
    }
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
/// refused as another model's when it counts others.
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
    let none = || nothing().drafts;
    // The tiny model has 8 layers of 8 experts and its drafter 3 stages.
    let cases = [
        (8, 8, none(), true),
        (11, 8, none(), true),
        (16, 8, none(), false),
        (7, 8, none(), false),
        (0, 8, none(), false),
        (8, 5, none(), false),
        (8, 8, drafter(), true),
        (11, 8, drafter(), true),
        (10, 8, drafter(), false),
    ];
    for (layers, experts, drafts, fits) in cases {
        fs::write(&path, profile(layers, experts)).unwrap();
        let what = format!("{layers} layers of {experts}");
        let shipped = open(Asked {
            expert_profile: Some(path.clone()),
            drafts,
            ..nothing()
        });
        assert_eq!(shipped.is_ok(), fits, "{what}");
        if let Err(error) = shipped {
            assert!(matches!(error, LoadError::Profile { .. }), "{what}");
            assert!(error.to_string().ends_with("of another model"), "{error}");
        }
    }
}

/// A model is learned in a file of its own name, but not while its picks are steered, and one whose file is
/// damaged loads without it and leaves it as it is.
#[test]
fn a_model_is_learned_in_its_own_file() {
    let dir = tempfile::tempdir().unwrap();
    let learns = |expert_bonus| {
        let asked = Asked {
            profiles: Some(dir.path().to_owned()),
            expert_bonus,
            ..nothing()
        };
        let opened = Opened::open(&file("tiny.gguf"), asked, &Arc::default());
        opened.unwrap().1.is_some()
    };
    assert!(learns(None));
    assert!(!learns("0.2".parse().ok()));
    let path = dir.path().join("tiny-8x8.json");
    fs::write(&path, "{").unwrap();
    assert!(!learns(None));
    assert_eq!(fs::read(&path).unwrap(), b"{");
}

/// What yas has learned of the picks of a model's own layer is found by the name that it is kept under.
#[test]
fn what_an_own_layer_picked_is_found_again() {
    let dir = tempfile::tempdir().unwrap();
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let path = whole.paths().next().unwrap();
    let asked = Asked {
        profiles: Some(dir.path().to_owned()),
        ..nothing()
    };
    let open = || {
        Opened::open(path, asked.clone(), &Arc::default())
            .unwrap()
            .0
    };
    let Routed { layers, widest, .. } = open().architecture.routed(None).unwrap();
    let rows = |count| vec![vec![1; widest]; count];
    let picks = json!({"version": 1, "model": rows(layers), "drafters": {"own": rows(1)}});
    let file = format!("{}-{layers}x{widest}.json", name(path));
    fs::write(dir.path().join(file), json!({ "picks": picks }).to_string()).unwrap();
    assert_eq!(open().profile.unwrap().layers(), layers + 1);
}

/// The load of a model with a drafter counts the bytes of both, each once it is in its place.
#[test]
fn a_load_tells_the_drafters_bytes_too() {
    let load = |card: Ordinal, drafts: Option<Drafts>| {
        let progress = Arc::new(LoadProgress::default());
        let asked = Asked {
            cards: vec![Named::One(card)],
            drafts,
            ..nothing()
        };
        let (mut opened, _) = Opened::open(&file("tiny.gguf"), asked, &progress).unwrap();
        let (cards, drafted) = (opened.cards().unwrap(), opened.drafter.is_some());
        let loaded = opened.load(&cards).unwrap();
        assert_eq!(loaded.drafter.is_some(), drafted);
        let told = progress.snapshot();
        assert_eq!(told.memory.done, told.memory.total);
        let gpus = told.on_gpus();
        assert_eq!(gpus.done, gpus.total);
        told.memory.total.0 + gpus.total.0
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

/// The model `gguf` as two files: its trunk, and its next-token layer with the settings a drafter's
/// file gives.
pub(crate) fn split(gguf: &ModelFiles) -> [ModelFiles; 2] {
    let (settings, tensors) = parts(gguf);
    let count = |(key, value): &(String, Value)| match value {
        Value::U32(count) if key.ends_with(".block_count") => Some(*count),
        _ => None,
    };
    let trunk = settings.iter().find_map(count).unwrap() - 1;
    let next = format!("blk.{trunk}.");
    let (next, own): (Vec<_>, _) = (tensors.into_iter()).partition(|t| t.name.starts_with(&next));
    let (mut of_trunk, mut of_next) = (settings.clone(), settings);
    of_trunk.retain(|(key, _)| !key.ends_with(".nextn_predict_layers"));
    let by_layer = ["feed_forward_length", "head_count_kv"];
    for (key, value) in &mut of_trunk {
        match value {
            Value::U32(count) if key.ends_with(".block_count") => *count = trunk,
            Value::Array(each) if by_layer.iter().any(|name| key.ends_with(name)) => {
                each.pop();
            }
            _ => {}
        }
    }
    of_next.retain(|(key, _)| !key.contains(".ple."));
    [model(&of_trunk, &own), model(&of_next, &next)]
}

/// A model whose files hold no next-token layer drafts with that of a drafter's file as one that
/// holds the same layer itself, and gives each token the logits it gets without drafts.
#[test]
fn a_drafters_file_brings_the_next_token_layer() {
    const PROMPT: usize = 12;
    let tokens: Vec<TokenId> = (2..26).map(TokenId).collect();
    let decoded = |model: &Model| {
        let mut drafting = model::Drafting::of(
            model,
            None,
            Chooser::Always(Plan::Count(3)),
            model.context(),
        )
        .unwrap();
        let (mut sequence, mut plain) = (model.sequence(), model.sequence());
        let (prompt, rest) = tokens.split_at(PROMPT);
        drafting.read(model, &mut sequence, prompt).unwrap();
        model.forward(prompt, &mut plain).unwrap();
        for &token in rest {
            let got = drafting.next(model, &mut sequence, token, Phase::Answer, Needs::All, None);
            let want = model.forward(&[token], &mut plain).unwrap();
            assert!(got.unwrap().all() == want, "the logits without drafts");
        }
        drafts_after(model, &mut sequence)
    };
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    for whole in [&qwen4, &*nemochonk::fixture::LEVELLED_LOGIT] {
        let files = split(whole);
        let [trunk, layer] = (files.each_ref()).map(|gguf| gguf.paths().next().unwrap());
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
        let itself = Architecture::of(whole.metadata()).unwrap();
        for gpu in own_of_each_architecture() {
            let [joined, own] =
                [(&opened.architecture, &opened.files), (&itself, whole)].map(|(it, gguf)| {
                    let places = Places::new([&*gpu], Settings::default()).unwrap();
                    let own = Drafting {
                        drafter: None,
                        own: true,
                    };
                    decoded(&it.load(gguf, None, own, places).unwrap().0)
                });
            assert_eq!(joined, own, "as the layer of its own");
        }
    }
}

/// A model opens with the next-token layer made for it and refuses another model's drafter, whether it has such a layer
/// itself or not.
#[test]
fn another_models_drafter_is_refused() {
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let wholes = [&qwen4, &*nemochonk::fixture::LEVELLED_LOGIT];
    let files = wholes.map(split);
    let path = |gguf: &ModelFiles| gguf.paths().next().unwrap().to_owned();
    let opens = |its: &Path, drafter: &ModelFiles| {
        let drafts = Drafts {
            from: DraftSource::File(path(drafter)),
            full_precision: false,
            card: None,
        };
        let asked = Asked {
            drafts: Some(drafts),
            ..nothing()
        };
        Opened::open(its, asked, &Arc::default()).is_ok()
    };
    for (own, other) in [(0, 1), (1, 0)] {
        let [trunk, layer] = &files[own];
        // Its layer has the number of the model's own, as those of models as deep do.
        let others = model(&parts(&files[other][1]).0, &parts(layer).1);
        for its in [wholes[own], trunk].map(path) {
            assert!(opens(&its, layer), "{own}");
            assert!(!opens(&its, &others), "{own}");
        }
        assert!(!opens(&file("tiny.gguf"), layer), "DeepSeek");
    }
}

/// A model is shown pictures by an encoder that makes rows of its width, where its file names the token that stands for
/// them; one that is shown none opens without the encoder.
#[test]
fn an_image_encoder_goes_with_its_model() {
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let seeing = qwen4::fixture::seeing(&qwen4);
    let path = |gguf: &ModelFiles| gguf.paths().next().unwrap().to_owned();
    let opens = |its: &Path, out: u32| {
        let asked = Asked {
            mmproj: Some(path(&tiny_for(out))),
            ..nothing()
        };
        let opened = Opened::open(its, asked, &Arc::default());
        opened.map(|(opened, _)| opened.sight().is_some())
    };
    assert!(opens(&path(&seeing), 256).unwrap());
    let other = opens(&path(&seeing), 128);
    let wrong = LoadError::EncoderWidth { out: 128, dim: 256 };
    assert_eq!(other.unwrap_err().to_string(), wrong.to_string());
    let mistral = &*nemochonk::fixture::LEVELLED_LOGIT;
    let dim = nemochonk::config::Config::from_metadata(mistral.metadata())
        .unwrap()
        .dim;
    let dim = u32::try_from(dim).unwrap();
    assert!(opens(&path(&nemochonk::fixture::seeing(mistral)), dim).unwrap());
    let deepseek = Reference::open("tiny.gguf");
    let dim = u32::try_from(deepseek.config().dim).unwrap();
    let seeing_deepseek = deepseek41::fixture::seeing(deepseek.gguf());
    assert!(opens(&path(&seeing_deepseek), dim).unwrap());
    for blind in [path(&qwen4), path(mistral), file("tiny.gguf")] {
        assert!(!opens(&blind, 256).unwrap());
    }
    let (alone, _) = Opened::open(&path(&seeing), nothing(), &Arc::default()).unwrap();
    assert!(alone.sight().is_none());

    // The encoder in the model's own file, which one of the wrong width does not keep from its text.
    let architecture = Architecture::of(seeing.metadata()).unwrap();
    let shown = |given: Option<u32>, own: u32| {
        let given = given.map(|out| path(&tiny_for(out)));
        let beside = architecture.shown_by(given.as_deref(), Some(tiny_for(own)));
        beside.map(|beside| beside.map(|beside| beside.files.paths().next().unwrap().to_owned()))
    };
    assert!(shown(None, 256).unwrap().is_some());
    assert_eq!(shown(None, 128).unwrap(), None);
    assert!(shown(Some(256), 128).unwrap().is_some());
    assert!(shown(Some(128), 256).is_err());
}

/// The tiny GLM-5.4 with a next-token layer: its last layer once more, with norms and a projection of its pairs.
fn glm_with_next() -> ModelFiles {
    const LAYERS: u32 = 9;
    let (mut settings, mut tensors) = parts(&glm::fixture::TINY.0);
    let count = settings
        .iter_mut()
        .find(|(key, _)| key == "glm-loop.block_count");
    count.unwrap().1 = Value::U32(LAYERS + 1);
    settings.push(("glm-loop.nextn_predict_layers".into(), Value::U32(1)));
    let last = format!("blk.{}.", LAYERS - 1);
    let again = tensors.iter().filter_map(|tensor| {
        let part = tensor.name.strip_prefix(&last)?;
        let name = format!("blk.{LAYERS}.{part}");
        Some(Spec {
            name,
            ..tensor.clone()
        })
    });
    let mut next: Vec<Spec> = again.collect();
    let dim = u64::try_from(glm::fixture::TINY.1.dim).unwrap();
    let own = [
        ("enorm", vec![dim]),
        ("hnorm", vec![dim]),
        ("shared_head_norm", vec![dim]),
        ("eh_proj", vec![2 * dim, dim]),
    ];
    next.extend(own.map(|(part, dims)| {
        let name = format!("blk.{LAYERS}.nextn.{part}.weight");
        let values = usize::try_from(dims.iter().product::<u64>()).unwrap();
        let ones = 1.0_f32.to_le_bytes().repeat(values);
        spec(&name, NumberFormat::F32, &dims, ones)
    }));
    tensors.extend(next);
    model(&settings, &tensors)
}

/// A model drafts with its own next-token layer where its files hold one, unless it is given a drafter. One whose
/// settings count a layer that its files do not hold opens as one without it, until a drafter's file brings it.
#[test]
fn a_next_token_layer_is_known_by_its_tensors() {
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    for whole in [
        &qwen4,
        &*nemochonk::fixture::LEVELLED_LOGIT,
        &glm_with_next(),
    ] {
        let [trunk, layer] = split(whole);
        let counted = model(&parts(whole).0, &parts(&trunk).1);
        let path = |gguf: &ModelFiles| gguf.paths().next().unwrap().to_owned();
        let drafts = |its: &ModelFiles, asked: Asked| {
            let (opened, _) = Opened::open(&path(its), asked, &Arc::default()).unwrap();
            opened.drafts().map(|drafts| drafts.from.clone())
        };
        assert_eq!(drafts(whole, nothing()), Some(DraftSource::Own));
        assert_eq!(drafts(&trunk, nothing()), None);
        assert_eq!(drafts(&counted, nothing()), None);
        let file = DraftSource::File(path(&layer));
        for its in [whole, &trunk, &counted] {
            let drafter = Drafts {
                from: file.clone(),
                full_precision: false,
                card: None,
            };
            let asked = Asked {
                drafts: Some(drafter),
                ..nothing()
            };
            assert_eq!(drafts(its, asked), Some(file.clone()));
        }
    }
}

/// A model drafts with the drafter in its own file where that drafts for its layers; one that does not leaves it to
/// decode without drafts.
#[test]
fn a_drafter_in_the_models_file_drafts_where_it_fits() {
    let [tiny, drafter] =
        ["tiny.gguf", "draft.gguf"].map(|name| ModelFiles::open(&file(name)).unwrap());
    let architecture = Architecture::of(tiny.metadata()).unwrap();
    let (settings, tensors) = parts(&drafter);
    let past = settings.iter().cloned().map(|(key, value)| match value {
        Value::Array(layers) if key.ends_with(".target_layers") => {
            (key, Value::Array(vec![Value::U32(99); layers.len()]))
        }
        value => (key, value),
    });
    let unfit = model(&past.collect::<Vec<_>>(), &tensors);
    let answer = |own: Option<ModelFiles>| {
        let own = architecture.own_drafter(own);
        let answers = architecture
            .answers(own.as_ref(), [Answer::Acts; 2])
            .unwrap();
        (own.is_some(), answers.own_drafts == Answer::Acts)
    };
    assert_eq!(answer(Some(drafter)), (true, true));
    assert_eq!(answer(Some(unfit)), (false, false));
    assert_eq!(answer(None), (false, false));
}

/// A model opens with its keys and values in the precision asked for, and in f16 unless one is.
#[test]
fn a_model_keeps_the_cache_in_the_precision_asked_for() {
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    for whole in [&qwen4, &*nemochonk::fixture::LEVELLED] {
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
            let kept = match opened.architecture {
                Architecture::Qwen4(config) => config.attention.kept,
                Architecture::NemoChonk(config) => config.kept,
                Architecture::DeepSeek(_) | Architecture::Glm(_) | Architecture::Hy(_) => {
                    unreachable!("a model with a precision to choose")
                }
            };
            assert_eq!(kept, want);
        }
    }
}

/// A model with a matrix in f16, BF16, MXFP8, HC8, STQ or EXL3 for whole passes multiplies it in f16 where asked to;
/// one with such routers or embeddings alone does not.
#[test]
fn f16_products_need_a_matrix_that_can_multiply_in_f16() {
    let holding = |name: &str, kind: NumberFormat, dims: &[u64]| {
        let values = usize::try_from(dims.iter().product::<u64>()).unwrap();
        let layout = kind.layout();
        let bytes = vec![0; values / layout.block * layout.bytes];
        f16_products([&model(&[], &[spec(name, kind, dims, bytes)])].into_iter())
    };
    let none = Answer::Cannot(
        "the model has no matrices in f16, BF16, MXFP8, HC8, STQ or EXL3 but its routers",
    );
    for kind in [
        NumberFormat::F16,
        NumberFormat::BF16,
        NumberFormat::MXFP8,
        NumberFormat::HC8,
    ] {
        assert_eq!(
            holding("blk.0.ffn_up_shexp.weight", kind, &[128, 4]),
            Answer::Acts
        );
        assert_eq!(holding("blk.0.ffn_gate_inp.weight", kind, &[128, 4]), none);
        assert_eq!(holding("token_embd.weight", kind, &[128, 4]), none);
        assert_eq!(holding("blk.0.attn_norm.weight", kind, &[128]), none);
    }
    assert_eq!(
        holding("blk.0.ffn_up_shexp.weight", NumberFormat::F32, &[64, 4]),
        none
    );
    for coded in Code::families().map(NumberFormat::from) {
        assert_eq!(holding("ffn.0.weight", coded, &[256, 128]), Answer::Acts);
    }
}

/// A matrix in STQ or EXL3, a dense one that an Ada card multiplies long passes with in f16, or an expert in MXFP8 or
/// MXFP4 can multiply them in FP8; other experts, routers, embeddings and matrices for int8 tiles alone cannot.
#[cfg(feature = "warps")]
#[test]
fn fp8_products_need_a_matrix_that_multiplies_in_f16() {
    let acts = |name: &str, kind: NumberFormat| {
        let layout = kind.layout();
        let bytes = vec![0; 256 * 128 / layout.block * layout.bytes];
        let files = model(&[], &[spec(name, kind, &[256, 128], bytes)]);
        super::fp8_products([&files].into_iter()) == Answer::Acts
    };
    for kind in [
        NumberFormat::BF16,
        NumberFormat::MXFP8,
        NumberFormat::HC8,
        NumberFormat::Q8_0,
        NumberFormat::T4_K,
    ] {
        assert!(acts("blk.0.ffn_up_shexp.weight", kind), "{kind:?}");
        for name in ["blk.0.ffn_gate_inp.weight", "token_embd.weight"] {
            assert!(!acts(name, kind), "{name} in {kind:?}");
        }
        let expert = acts("blk.0.ffn_up_exps.weight", kind);
        assert_eq!(expert, kind == NumberFormat::MXFP8, "an expert in {kind:?}");
    }
    assert!(!acts("blk.0.ffn_up_shexp.weight", NumberFormat::MXFP4));
    assert!(acts("blk.0.ffn_up_exps.weight", NumberFormat::MXFP4));
    for coded in Code::families().map(NumberFormat::from) {
        assert!(acts("blk.0.ffn_up_exps.weight", coded));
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
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let wholes = [&qwen4, &*nemochonk::fixture::LEVELLED_LOGIT];
    let files = wholes.map(split);
    let of_deepseek = Reference::drafter_of_other_experts();
    let beside = of_deepseek.gguf().paths().next().unwrap().to_owned();
    let path = |gguf: &ModelFiles| gguf.paths().next().unwrap().to_owned();
    let mut cases = vec![(file("tiny.gguf"), DraftSource::File(beside))];
    for (whole, [trunk, layer]) in wholes.iter().zip(&files) {
        cases.push((path(trunk), DraftSource::File(path(layer))));
        cases.push((path(whole), DraftSource::Own));
    }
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
            let coarse = |gguf: &ModelFiles| {
                let coarse =
                    (gguf.tensors()).filter(|(_, tensor)| tensor.kind == NumberFormat::Q2_0);
                coarse.map(|(name, _)| name.to_owned()).collect::<Vec<_>>()
            };
            let (own, drafter) = (&opened.files, opened.drafter.as_ref());
            let experts = |gguf: &ModelFiles, prefix: &str| {
                let named = |name: &str| name.starts_with(prefix) && name.contains("_exps.");
                let whole = |tensor: TensorRef| tensor.shape.dims()[0].is_multiple_of(64);
                let experts = gguf.tensors().filter(|(name, _)| named(name));
                experts.filter(|(_, tensor)| whole(*tensor)).count()
            };
            let (rounded, all) = match (opened.architecture.next_layer(), drafter) {
                (_, Some(drafter)) => {
                    assert_eq!(coarse(own), Vec::<String>::new());
                    (coarse(drafter), experts(drafter, ""))
                }
                (Some(layer), None) => {
                    let layer = format!("blk.{layer}.");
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

/// The tokens and chances of the drafts after the next token of `sequence`.
fn drafts_after(model: &Model, sequence: &mut Sequence) -> Vec<(TokenId, u32)> {
    let (token, whole) = (TokenId(30), Plan::Count(usize::MAX));
    let drafts = match (model, sequence) {
        (Model::Qwen4(model), Sequence::Qwen4(sequence)) => model.draft(sequence, token, 4, &whole),
        (Model::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
            model.draft(sequence, token, 4, &whole)
        }
        _ => unreachable!("a model with a next-token layer"),
    };
    let (drafts, _) = drafts.unwrap();
    assert_eq!(drafts.len(), 4);
    (drafts.iter().map(|d| (d.token, d.chance.to_bits()))).collect()
}
