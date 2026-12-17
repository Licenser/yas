use super::decode::chances;
use super::{Around, Card, Draft, DraftSettings, Drafter, Handed, Kind, hottest};
use crate::deepseek41::config::{self, ConfigError};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::model::Model;
use crate::experts::ExpertId;
use crate::experts::profile::Profile;
use crate::gguf::Value;
use crate::gpu::{Bytes, Gpu, GpuMatrix};
use crate::ops::sigmoid;
use crate::payoff::Plan;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::Readers;

/// The tiny model and its drafter.
fn tiny<'a>(tiny: &'a Reference, draft: &'a Reference) -> (Model<'a>, Drafter<'a>) {
    let config = tiny.config();
    let model = Model::load(
        tiny.gguf(),
        config.clone(),
        &[],
        Readers::default(),
        TokenCount(64),
        None,
    );
    let model = model.unwrap();
    let drafter = Drafter::load(
        draft.gguf(),
        &config,
        model.vocab(),
        Readers::default(),
        None,
    );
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
fn drafts(drafter: &Drafter, model: &Model, prefilled: usize, plan: Plan) -> Vec<Draft> {
    let reference = Reference::open("dspark.gguf");
    let hidden = reference.floats("draft.hidden");
    let tokens = tokens(&Reference::open("model.gguf"));
    let width = hidden.len() / tokens.len();
    let mut memory = drafter.memory();
    drafter.remember(&hidden[..prefilled * width], Position(0), &mut memory);
    let mut drafts = Vec::new();
    for p in prefilled..tokens.len() {
        drafter.remember(
            &hidden[p * width..(p + 1) * width],
            position(p),
            &mut memory,
        );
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
    let got = drafts(&drafter, &model, 0, WHOLE);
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
    let prefilled = drafts(&drafter, &model, 11, WHOLE);
    let bits = |drafts: &[Draft]| -> Vec<u32> {
        drafts
            .iter()
            .flat_map(|d| d.logits().into_iter().map(f32::to_bits))
            .collect()
    };
    assert_eq!(bits(&prefilled), bits(&got[got.len() - prefilled.len()..]));
}

/// A drafter whose dense weights and some experts sit on a card drafts what it drafts in memory,
/// its windows filled one position at a time or many at once.
#[test]
fn a_drafter_on_a_card_drafts_as_in_memory() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, in_memory) = tiny(&tiny_model, &draft_model);
    let config = tiny_model.config();
    // Some of each stage's experts on the card, the others in memory.
    let hot = vec![
        vec![ExpertId(0), ExpertId(3)],
        vec![ExpertId(1)],
        vec![ExpertId(5), ExpertId(2)],
    ];
    let card = Card { gpu: &gpu, hot };
    let readers = Readers::default();
    let on_card = Drafter::load(
        draft_model.gguf(),
        &config,
        model.vocab(),
        readers,
        Some(&card),
    );
    let on_card = on_card.unwrap();
    let tokens = |drafts: &[Draft]| {
        drafts
            .iter()
            .flat_map(|d| d.tokens.clone())
            .collect::<Vec<_>>()
    };
    let logits = |drafts: &[Draft]| drafts.iter().flat_map(Draft::logits).collect::<Vec<_>>();
    // Eleven positions at once pass the window of four.
    for prefilled in [0, 11] {
        let want = drafts(&in_memory, &model, prefilled, WHOLE);
        let got = drafts(&on_card, &model, prefilled, WHOLE);
        assert_eq!(tokens(&got), tokens(&want));
        assert_close(&logits(&got), &logits(&want), 4e-6, "logits");
    }
    for drafter in [&in_memory, &on_card] {
        blocks_end_where_their_plan_stops_reading(drafter, &model);
    }
}

/// Whatever a plan reads of a whole block, the block made for it holds those tokens, with their
/// scores and the next one's.
fn blocks_end_where_their_plan_stops_reading(drafter: &Drafter, model: &Model) {
    let whole = drafts(drafter, model, 0, WHOLE);
    let bars = [0.1, 0.3, 0.5, 0.7, 0.9].map(|read| Plan::Chances { read, make: 0.0 });
    for plan in (0..=whole[0].tokens.len()).map(Plan::Count).chain(bars) {
        for (got, whole) in drafts(drafter, model, 0, plan).iter().zip(&whole) {
            let read = plan.reads(&chances(&whole.confidence));
            assert_eq!(got.tokens, whole.tokens[..read], "{plan:?}");
            let scored = (read + 1).min(whole.confidence.len());
            assert_eq!(got.confidence, whole.confidence[..scored], "{plan:?}");
        }
    }
}

/// The copy of `weights` on `gpu`.
fn on_gpu<'w>(weights: &'w Weights, gpu: &Gpu) -> &'w GpuMatrix {
    weights.matrix_on(gpu).expect("weights on the card")
}

/// A drafter on a card holds the matrices it has there in one arena, which they fill back to back:
/// each dense matrix in a range of its own, each hot expert's three in one range, as experts lie
/// in the model's arena. One in memory has no arena.
#[test]
fn a_drafter_on_a_card_holds_its_matrices_there_in_one_arena() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, in_memory) = tiny(&tiny_model, &draft_model);
    assert!(in_memory.arena().is_none());
    let hot = vec![
        vec![ExpertId(0), ExpertId(3)],
        vec![ExpertId(1)],
        vec![ExpertId(2), ExpertId(5)],
    ];
    let card = Card {
        gpu: &gpu,
        hot: hot.clone(),
    };
    let (config, readers) = (tiny_model.config(), Readers::default());
    let on_card = Drafter::load(
        draft_model.gguf(),
        &config,
        model.vocab(),
        readers,
        Some(&card),
    );
    let mut on_card = on_card.unwrap();
    let Drafter {
        stages,
        around,
        arena,
        ..
    } = &mut on_card;
    let arena = arena.as_ref().expect("an arena of the card's matrices");
    let Around::DSpark(weights) = around else {
        panic!("a DSpark drafter");
    };
    assert!(weights.markov_embed.in_memory().is_some());
    let alone = |weights: &Weights| arena.range([on_gpu(weights, &gpu)]);
    let mut ranges = vec![alone(&weights.main), alone(&weights.markov_head)];
    for (block, hot) in stages.iter_mut().zip(&hot) {
        assert_eq!(block.moe.on(&gpu).collect::<Vec<_>>(), *hot);
        let (always, experts) = block.weights_mut();
        ranges.extend(always.map(|weights| alone(weights)));
        for (id, expert) in experts.enumerate() {
            if hot.contains(&ExpertId(id)) {
                ranges.push(arena.range(expert.map(|weights| on_gpu(weights, &gpu))));
            } else {
                assert!(expert.iter().all(|weights| weights.in_memory().is_some()));
            }
        }
    }
    let mut ranges: Vec<_> = (ranges.into_iter())
        .map(|range| range.expect("matrices placed together in one range"))
        .collect();
    assert!(
        ranges.len() > 5 + 2,
        "dense matrices beside the five hot experts"
    );
    ranges.sort_unstable_by_key(|range| range.start);
    let mut end = 0;
    for range in ranges {
        assert_eq!(range.start, end, "ranges back to back");
        end = range.end;
    }
    assert_eq!(arena.holes().free(), Bytes(0));
}

/// A drafter on the GPU that runs the model's blocks drafts what it drafts in memory beside the
/// model in memory, its experts run in the model's queue there.
#[test]
fn a_drafter_beside_the_model_on_its_gpu_drafts_as_in_memory() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (alone, in_memory) = tiny(&tiny_model, &draft_model);
    let config = tiny_model.config();
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let model = Model::load(
        tiny_model.gguf(),
        config.clone(),
        gpus,
        readers,
        TokenCount(64),
        None,
    );
    let model = model.unwrap();
    // Some of each stage's experts on the GPU, the others in memory.
    let hot = vec![
        vec![ExpertId(0), ExpertId(3)],
        vec![ExpertId(1)],
        vec![ExpertId(5), ExpertId(2)],
    ];
    let card = Card { gpu: &gpu, hot };
    let beside = Drafter::load(
        draft_model.gguf(),
        &config,
        model.vocab(),
        readers,
        Some(&card),
    );
    let beside = beside.unwrap();
    let want = drafts(&in_memory, &alone, 0, WHOLE);
    let got = drafts(&beside, &model, 0, WHOLE);
    let tokens = |drafts: &[Draft]| {
        drafts
            .iter()
            .flat_map(|d| d.tokens.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(tokens(&got), tokens(&want));
    let logits = |drafts: &[Draft]| drafts.iter().flat_map(Draft::logits).collect::<Vec<_>>();
    assert_close(&logits(&got), &logits(&want), 4e-6, "logits");
}

/// Each stage keeps its hottest experts by the profile's rows after the backbone's layers, as many
/// as take the share asked for of the stage's picks; a stage without picks keeps none.
#[test]
fn each_stage_keeps_the_hottest_experts_that_take_the_share_asked_for() {
    // One backbone layer, then two of three stages' rows, of five experts.
    let counts: [u32; 15] = [9, 9, 9, 9, 9, 2, 8, 0, 4, 2, 0, 0, 0, 0, 0];
    let bytes: Vec<u8> = counts.iter().flat_map(|c| c.to_le_bytes()).collect();
    let profile = Profile::from_bytes(&bytes, 5).unwrap();
    let ids = |ids: &[usize]| ids.iter().copied().map(ExpertId).collect::<Vec<_>>();
    let kept = |share| hottest(&profile, 1, 3, 5, share);
    assert_eq!(kept(0.5), [ids(&[1]), ids(&[]), ids(&[])]);
    assert_eq!(kept(0.75), [ids(&[1, 3]), ids(&[]), ids(&[])]);
    assert_eq!(kept(1.0), [ids(&[1, 3, 0, 4]), ids(&[]), ids(&[])]);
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
        let fly = |plan| drafter.fly(&model, &sequence, tokens[p + 1], &handed, plan);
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
