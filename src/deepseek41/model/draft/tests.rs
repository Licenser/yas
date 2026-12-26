use super::decode::chances;
use super::{Draft, DraftMemory, DraftSettings, Drafter, Handed, Kind};
use crate::deepseek41::config::{self, ConfigError};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::model::{Hidden, Model};
use crate::experts::PlaceId;
use crate::experts::limits::HALVED_OVER;
use crate::experts::places::{Places, Settings};
use crate::experts::profile::Profile;
use crate::gpu::{Bytes, MATRIX_ALIGN, own_of_each_architecture};
use crate::model_files::Value;
use crate::ops::sigmoid;
use crate::payoff::Plan;
use crate::tokens::{Position, TokenCount, TokenId};
use std::ops::Range;
use std::sync::Arc;

/// The tiny model and its drafter.
fn tiny<'a>(tiny: &'a Reference, draft: &'a Reference) -> (Model<'a>, Drafter<'a>) {
    let config = tiny.config();
    let model = Model::load(tiny.gguf(), config.clone(), &[], TokenCount(64), None);
    let model = model.unwrap();
    let drafter = Drafter::load(draft.gguf(), &config, model.vocab(), None);
    (model, drafter.unwrap())
}

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// A plan that reads a block to its end.
const WHOLE: Plan = Plan::Count(usize::MAX);

/// The drafts of the tiny drafter as far as `plan` reads them, its windows filled one position at a
/// time from the reference's inputs, or `prefilled` at once first: one from each position after the
/// first, its anchor the token after the position.
fn drafts(drafter: &Drafter, model: &Model, prefilled: usize, plan: &Plan) -> Vec<Draft> {
    let reference = Reference::open("dspark.gguf");
    let hidden = reference.floats("draft.hidden");
    let tokens = tokens(&Reference::open("model.gguf"));
    let width = hidden.len() / tokens.len();
    let mut memory = drafter.memory();
    let remember = |tokens: Range<usize>, memory: &mut DraftMemory| {
        let rows = hidden[tokens.start * width..tokens.end * width].to_vec();
        let read = drafter.read_tokens(Hidden::Host(rows), position(tokens.start));
        drafter.remember(&read, read.positions(), memory);
    };
    if prefilled > 0 {
        remember(0..prefilled, &mut memory);
    }
    let mut drafts = Vec::new();
    for p in prefilled..tokens.len() {
        remember(p..p + 1, &mut memory);
        if p >= 1 && p + 1 < tokens.len() {
            drafts.push(drafter.draft(model, tokens[p + 1], position(p), &memory, plan));
        }
    }
    drafts
}

fn position(p: usize) -> Position {
    Position(u32::try_from(p).unwrap())
}

/// Fed the reference's inputs to the target layers, the stages draft the reference's tokens with
/// its logits, Markov bias included, and its confidences; windows filled from many positions at
/// once draft as those filled one at a time.
#[test]
fn stages_draft_what_the_reference_drafts() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let reference = Reference::open("dspark.gguf");
    let got = drafts(&drafter, &model, 0, &WHOLE);
    let tokens: Vec<i32> = got
        .iter()
        .flat_map(|d| &d.tokens)
        .map(|t| i32::try_from(t.0).unwrap())
        .collect();
    let block = got[0].tokens.len();
    let want: Vec<i32> = (reference.ints("draft.tokens").chunks_exact(block + 1))
        .flat_map(|draft| draft[1..].to_vec())
        .collect();
    assert_eq!(tokens, want);
    let logits: Vec<f32> = got.iter().flat_map(Draft::logits).collect();
    assert_close(&logits, &reference.floats("draft.logits"), 4e-6, "logits");
    let confidence: Vec<f32> = got
        .iter()
        .flat_map(|d| d.confidence.iter().copied())
        .collect();
    assert_close(
        &confidence,
        &reference.floats("draft.confidence"),
        4e-6,
        "confidence",
    );
    // Eleven positions at once pass the window of four.
    let prefilled = drafts(&drafter, &model, 11, &WHOLE);
    let bits = |drafts: &[Draft]| -> Vec<u32> {
        drafts
            .iter()
            .flat_map(|d| d.logits().into_iter().map(f32::to_bits))
            .collect()
    };
    assert_eq!(bits(&prefilled), bits(&got[got.len() - prefilled.len()..]));
}

/// A drafter whose dense weights and experts sit on a card drafts what it drafts in memory,
/// its windows filled one position at a time or many at once.
#[test]
fn a_drafter_on_a_card_drafts_as_in_memory() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, in_memory) = tiny(&tiny_model, &draft_model);
    let config = tiny_model.config();
    // Eleven positions at once pass the window of four.
    let want = [0, 11].map(|prefilled| (prefilled, drafts(&in_memory, &model, prefilled, &WHOLE)));
    blocks_end_where_their_plan_stops_reading(&in_memory, &model);
    for gpu in own_of_each_architecture() {
        let on_card = Drafter::load(draft_model.gguf(), &config, model.vocab(), Some(&gpu));
        let on_card = on_card.unwrap();
        let tokens = |drafts: &[Draft]| {
            let tokens = drafts.iter().flat_map(|d| d.tokens.clone());
            tokens.collect::<Vec<_>>()
        };
        let logits = |drafts: &[Draft]| drafts.iter().flat_map(Draft::logits).collect::<Vec<_>>();
        for (prefilled, want) in &want {
            let got = drafts(&on_card, &model, *prefilled, &WHOLE);
            assert_eq!(tokens(&got), tokens(want));
            assert_close(&logits(&got), &logits(want), 4e-6, "logits");
        }
        blocks_end_where_their_plan_stops_reading(&on_card, &model);
    }
}

/// A drafter on a card drafts the same whatever type its file holds the hyper-connections' mixers in.
#[test]
fn a_drafter_with_mixers_of_another_type_drafts_by_their_values() {
    let tiny_model = Reference::open("tiny.gguf");
    let files = Reference::of_mixers_in_half("draft.gguf");
    let config = tiny_model.config();
    let model = Model::load(tiny_model.gguf(), config.clone(), &[], TokenCount(64), None).unwrap();
    for gpu in own_of_each_architecture() {
        let [half, floats] = files.each_ref().map(|draft| {
            let drafter = Drafter::load(draft.gguf(), &config, model.vocab(), Some(&gpu)).unwrap();
            let drafts = drafts(&drafter, &model, 0, &WHOLE);
            let logits = drafts.iter().flat_map(Draft::logits);
            logits.map(f32::to_bits).collect::<Vec<_>>()
        });
        assert_eq!(half, floats);
    }
}

/// Whatever a plan reads of a whole block, the block made for it holds those tokens, with their
/// scores and the next one's.
fn blocks_end_where_their_plan_stops_reading(drafter: &Drafter, model: &Model) {
    let whole = drafts(drafter, model, 0, &WHOLE);
    let bars = [0.1, 0.3, 0.5, 0.7, 0.9].map(|read| Plan::Chances { read, make: 0.0 });
    for plan in (0..=whole[0].tokens.len()).map(Plan::Count).chain(bars) {
        for (got, whole) in drafts(drafter, model, 0, &plan).iter().zip(&whole) {
            let read = plan.reads(&chances(&whole.confidence));
            assert_eq!(got.tokens, whole.tokens[..read], "{plan:?}");
            let scored = (read + 1).min(whole.confidence.len());
            assert_eq!(got.confidence, whole.confidence[..scored], "{plan:?}");
        }
    }
}

/// A drafter on the GPU that runs the model's blocks drafts what it drafts in memory beside the
/// model in memory, its experts placed with the model's, some on the GPU and some in memory.
#[test]
fn a_drafter_beside_the_model_on_its_gpu_drafts_as_in_memory() {
    for gpu in own_of_each_architecture() {
        let (tiny_model, draft_model) =
            (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
        let (alone, in_memory) = tiny(&tiny_model, &draft_model);
        let config = tiny_model.config();
        // The last stage's experts are the hottest, and all others as hot as one another.
        let (rows, experts) = (config.layers.len() + 3, config.moe.experts);
        let counts = (0..rows * experts).map(|i| u32::from(i >= (rows - 1) * experts));
        let bytes: Vec<u8> = counts.flat_map(u32::to_le_bytes).collect();
        let profile = Profile::from_bytes(&bytes, experts).unwrap();
        let expert = 3 * (config.dim * config.moe.hidden * 2).next_multiple_of(MATRIX_ALIGN);
        for count in [8, 40] {
            let settings = Settings {
                profile: Some(&profile),
                card: Bytes(count * expert + expert / 2),
                ..Settings::default()
            };
            let places = Places::new([&*gpu], settings).unwrap();
            let beside = Drafter::load_among(
                draft_model.gguf(),
                &config,
                alone.vocab(),
                None,
                None,
                Arc::clone(&places),
            );
            let beside = beside.unwrap();
            let pass = TokenCount(64);
            let model = Model::load_among(tiny_model.gguf(), None, config.clone(), pass, places);
            let model = model.unwrap();
            let places = model.places().places();
            let on_gpu = |row: &[PlaceId]| row.iter().filter(|place| place.0 == 0).count();
            let held: Vec<usize> = places.iter().map(|row| on_gpu(row)).collect();
            assert_eq!(held.iter().sum::<usize>(), count, "{held:?}");
            assert_eq!(
                held.last(),
                places.last().map(Vec::len).as_ref(),
                "{held:?}"
            );
            let want = drafts(&in_memory, &alone, 0, &WHOLE);
            let got = drafts(&beside, &model, 0, &WHOLE);
            let tokens = |drafts: &[Draft]| {
                drafts
                    .iter()
                    .flat_map(|d| d.tokens.clone())
                    .collect::<Vec<_>>()
            };
            assert_eq!(tokens(&got), tokens(&want));
            let logits =
                |drafts: &[Draft]| drafts.iter().flat_map(Draft::logits).collect::<Vec<_>>();
            assert_close(&logits(&got), &logits(&want), 4e-6, "logits");
        }
    }
}

/// A prompt leaves the experts of a drafter beside the model as hot as if each of its tokens had picked among them.
#[test]
fn a_prompt_keeps_a_drafters_experts_hot() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (alone, _) = tiny(&tiny_model, &draft_model);
    let config = tiny_model.config();
    let places = Places::new([], Settings::default()).unwrap();
    let (files, vocab) = (draft_model.gguf(), alone.vocab());
    let drafter =
        Drafter::load_among(files, &config, vocab, None, None, Arc::clone(&places)).unwrap();
    let model = Model::load_among(tiny_model.gguf(), None, config, TokenCount(64), places).unwrap();
    let count = |count: usize| f64::from(u32::try_from(count).unwrap());
    let (rows, used) = (drafter.rows(), count(drafter.settings.stages.moe.used));
    let tokens = tokens(&Reference::open("model.gguf"));
    let mut want = 0.0;
    for prompt in [&tokens[..], &tokens[..3], &tokens[..11]] {
        model.forward(prompt, &mut model.sequence());
        // Half as hot after so many tokens, those of a pass counted by the share of all layers it runs.
        let halvings = count(prompt.len()) / HALVED_OVER;
        let cooled = (-halvings * count(rows.start) / count(rows.end)).exp2();
        want = want * cooled + used * (1.0 - (-halvings).exp2());
        for stage in &model.places().rates()[rows.clone()] {
            let rate: f64 = stage.iter().sum();
            assert!(
                (rate / want - 1.0).abs() < 1e-9,
                "{rate} picks a token for {want}"
            );
        }
    }
}

/// A file of kind `dfly2` holds stages that each attend over the keys a target layer of the
/// backbone reads, rotated as those layers rotate theirs; a file without a kind holds `DSpark`.
#[test]
fn a_dfly2_file_reads_as_stages_over_the_keys_of_its_targets() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let read =
        |name| DraftSettings::from_metadata(Reference::open(name).gguf().metadata(), &config);
    let fly = read("dfly2-draft.gguf").unwrap();
    assert_eq!(fly.kind, Kind::DFly2);
    assert_eq!(
        (fly.targets.as_slice(), fly.block),
        ([2, 4, 6].as_slice(), 4)
    );
    let layers = &fly.stages.layers;
    assert!(
        layers
            .iter()
            .all(|l| l.attention == config::Attention::Handed)
    );
    assert_eq!(
        fly.stages.rope.compressed_theta,
        config.rope.compressed_theta
    );
    assert_eq!(fly.stages.rope.yarn, config.rope.yarn);
    let spark = read("draft.gguf").unwrap();
    assert_eq!(spark.kind, Kind::DSpark);
    let layers = &spark.stages.layers;
    assert!(
        layers
            .iter()
            .all(|l| l.attention == config::Attention::Window)
    );
}

/// What the stages do not calculate is refused by name: streams mixed once more for the head, rows
/// of a block that see only those before, and keys other than those the backbone hands out.
#[test]
fn settings_the_stages_do_not_calculate_are_refused() {
    let backbone = Reference::open("tiny.gguf").config();
    let (heads, top_k) = (&backbone.attention, backbone.indexer.top_k);
    let size = |n: usize| Value::U32(u32::try_from(n).unwrap());
    let flag = Value::Bool;
    let either = ["draft.gguf", "dfly2-draft.gguf"].as_slice();
    let fly = &either[1..];
    for (files, name, calculated, other) in [
        (
            either,
            "hyper_connection.single_pass",
            flag(true),
            flag(false),
        ),
        (either, "attention.causal", flag(false), flag(true)),
        (fly, "attention.indexer.top_k", size(top_k), size(top_k + 1)),
        (
            fly,
            "attention.sliding_window",
            size(heads.window),
            size(heads.window + 1),
        ),
    ] {
        let key = format!("dflash.{name}");
        for file in files {
            let file = Reference::open(file);
            let read = |value: &Value| {
                let metadata = file.gguf().metadata().with(&key, value.clone());
                DraftSettings::from_metadata(&metadata, &backbone)
            };
            read(&calculated).unwrap();
            match read(&other) {
                Err(ConfigError::Invalid { key: refused, .. }) => assert_eq!(refused, key),
                other => panic!("{key}: {other:?}"),
            }
        }
    }
}

/// A drafter that reads a layer of the backbone twice is refused by the setting that names it.
#[test]
fn a_target_layer_named_twice_is_refused() {
    let backbone = Reference::open("tiny.gguf").config();
    let layers = |layers: &[u32]| Value::Array(layers.iter().copied().map(Value::U32).collect());
    for (file, names, once, twice) in [
        ("draft.gguf", &["target_layers"][..], [2, 4, 6], [2, 4, 2]),
        (
            "dfly2-draft.gguf",
            &["target_index_layers", "target_kv_layers"],
            [6, 2, 4],
            [2, 4, 4],
        ),
    ] {
        let file = Reference::open(file);
        let keys: Vec<String> = names.iter().map(|name| format!("dflash.{name}")).collect();
        let read = |named: &[u32]| {
            let mut metadata = file.gguf().metadata().with(&keys[0], layers(named));
            for key in &keys[1..] {
                metadata = metadata.with(key, layers(named));
            }
            DraftSettings::from_metadata(&metadata, &backbone)
        };
        let targets: Vec<usize> = once.map(|layer| layer as usize).to_vec();
        assert_eq!(read(&once).unwrap().targets, targets);
        match read(&twice) {
            Err(ConfigError::Invalid { key, .. }) => assert_eq!(Some(&key), keys.last()),
            other => panic!("{keys:?}: {other:?}"),
        }
    }
}

/// Handed the backbone's last row at each position as its head read it, and the keys and picks of
/// the target layers there, `DFly2` drafts the reference's tokens with its logits and chances, and no
/// further than after the first whose chance is below what its plan makes another from.
#[test]
fn dfly2_drafts_what_the_reference_drafts() {
    let (tiny_model, fly_model) = (
        Reference::open("tiny.gguf"),
        Reference::open("dfly2-draft.gguf"),
    );
    let (model, drafter) = tiny(&tiny_model, &fly_model);
    let reference = Reference::open("dfly2.gguf");
    let tokens = tokens(&Reference::open("model.gguf"));
    let hidden = reference.floats("dfly2.hidden");
    let dim = hidden.len() / tokens.len();
    let indexer = Reference::open("indexer.gguf");
    let top_k = tiny_model.config().indexer.top_k;
    let picks: Vec<Vec<i32>> = (drafter.settings().targets.iter())
        .map(|layer| indexer.ints(&format!("indexer.{layer}.picks")))
        .collect();
    let mut sequence = model.sequence();
    let mut got = Vec::new();
    for p in 0..tokens.len() - 1 {
        model.forward(&tokens[p..=p], &mut sequence);
        let row = |picks: &Vec<i32>| -> Vec<usize> {
            (picks[p * top_k..(p + 1) * top_k].iter())
                .filter_map(|p| usize::try_from(*p).ok())
                .collect()
        };
        let picks: Vec<Vec<usize>> = picks.iter().map(row).collect();
        let normed = hidden[p * dim..(p + 1) * dim].to_vec();
        let handed = Handed { normed, picks };
        let fly = |plan: Plan| drafter.fly(&model, &sequence, tokens[p + 1], &handed, &plan);
        let whole = fly(Plan::Count(usize::MAX));
        // Cut where the chance that all hit falls below what a further draft needs.
        let all = chances(&whole.confidence);
        for make in all.iter().map(|chance| chance * 1.001) {
            let last = all.iter().position(|chance| *chance < make).unwrap();
            let cut = fly(Plan::Chances { read: 0.0, make });
            assert_eq!(cut.tokens, whole.tokens[..=last]);
        }
        got.push(whole);
    }
    let picked: Vec<i32> = (got.iter().flat_map(|d| &d.tokens))
        .map(|t| i32::try_from(t.0).unwrap())
        .collect();
    assert_eq!(picked, reference.ints("dfly2.tokens"));
    let logits: Vec<f32> = got.iter().flat_map(Draft::logits).collect();
    assert_close(&logits, &reference.floats("dfly2.logits"), 1e-5, "logits");
    let chances: Vec<f32> = (got.iter().flat_map(|d| &d.confidence))
        .map(|c| sigmoid(*c))
        .collect();
    assert_close(&chances, &reference.floats("dfly2.probs"), 1e-5, "chances");
}
