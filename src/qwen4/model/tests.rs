use super::{FEW, FIRST_IDS, Model, Sequence};
use crate::drafting::{Drafting, Verify};
use crate::experts::PlaceId;
use crate::experts::limits::PREFETCH_TOKENS;
use crate::experts::places::unused::Unused;
use crate::experts::places::{Places, Settings};
use crate::fixture::assert_close;
use crate::gguf::Gguf;
use crate::gpu::{Bytes, Gpu, GpuError, own_of_each_architecture, several_of_each_architecture};
use crate::lora::Loras;
use crate::lora::fixture::adapted;
use crate::model::Model as Loaded;
use crate::model::fixture::{QWEN4, Tiny, each_of, qwen4};
use crate::pass::length::SLACK;
use crate::payoff::{Phase, Plan};
use crate::qwen4::config::{ARCHITECTURE, Config};
use crate::qwen4::draft::NextToken;
use crate::qwen4::fixture::{FLOATS, HALVES, LEVELS, LONG_VOCAB, STEPS, VOCAB, among, apart, tiny};
use crate::rows::Likeliest;
use crate::sequence::MARKS;
use crate::tokens::{Position, TokenId};
use serde_json::{Value, json};
use std::sync::Mutex;
use std::time::Duration;
use std::{iter, slice};

/// Tokens of most tests: enough for the attention layers to pick among their blocks of rows and
/// for a long call of the delta nets.
const TOKENS: usize = 60;

/// The experts of each of the made model's layers.
const EXPERTS: usize = 10;

/// A plan that makes as many drafts as asked for.
const WHOLE: Plan = Plan::Count(usize::MAX);

/// `n` tokens of a made-up text, some of them the one that cuts the n-grams before it.
fn text(n: usize) -> Vec<TokenId> {
    let token = |i: usize| match i % 13 {
        5 => 1,
        _ => (i * i * 31 + i * 17 + i / 7) % VOCAB,
    };
    (0..n).map(|i| id(token(i))).collect()
}

fn id(token: usize) -> TokenId {
    TokenId(u32::try_from(token).unwrap())
}

fn position(at: usize) -> Position {
    Position(u32::try_from(at).unwrap())
}

/// The logits after each of `tokens` that `sequence` reads in `chunks`.
fn read(model: &Model, sequence: &mut Sequence, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    let (mut logits, mut at) = (Vec::new(), 0);
    for &chunk in chunks {
        let rows = model.forward_each(&tokens[at..at + chunk], sequence);
        logits.extend(rows.unwrap().into_iter().flatten());
        at += chunk;
    }
    assert_eq!(at, tokens.len(), "chunks of all the tokens");
    logits
}

/// [`read`] by a new sequence.
fn each(model: &Model, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    read(model, &mut model.sequence(), tokens, chunks)
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

/// The tokens and chances of `drafts`.
fn drafted(drafts: &[Likeliest]) -> Vec<(TokenId, u32)> {
    (drafts.iter().map(|d| (d.token, d.chance.to_bits()))).collect()
}

/// Runs `check` with each of `models` in turn.
fn on_each(models: &[Mutex<Tiny<'static>>], check: impl Fn(&Model)) {
    each_of(models, |tiny| match &tiny.model {
        Loaded::Qwen4(model) => check(model),
        Loaded::DeepSeek(_) => unreachable!("a Qwen4 model"),
    });
}

/// However few tokens a pass takes, each of them gets the logits it gets alone, bit for bit, also
/// where a sequence grows past its first room for rows; and a pass captured into graphs gives
/// those of its work queued directly.
#[test]
fn a_few_tokens_at_once_get_the_logits_each_gets_alone() {
    on_each(&QWEN4, |model| {
        let tokens = text(TOKENS);
        let alone = each(model, &tokens, &[1; TOKENS]);
        for chunks in [
            &[8, 8, 8, 8, 8, 8, 8, 4][..],
            &[3, 5, 2, 7, 8, 6, 4, 8, 8, 8, 1],
        ] {
            let together = each(model, &tokens, chunks);
            assert!(bits(&together) == bits(&alone), "{chunks:?}");
        }
        model.gpu.set_captures(false);
        let queued = each(model, &tokens, &[1, 3, 8, 8, 8, 8, 8, 8, 8]);
        assert!(bits(&queued) == bits(&alone), "without graphs");
        model.gpu.set_captures(true);
        // Rows past the first 1,024, which the two readings grow to at different tokens.
        let tokens = text(1036);
        let [alone, together] = [
            &[1020, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1][..],
            &[1020, 8, 8],
        ]
        .map(|chunks| bits(&each(model, &tokens, chunks)));
        assert!(alone == together, "growing");
    });
}

/// Leaves `model` room for a pass of `tokens` tokens beside the rows of `held`.
fn leave_room(model: &mut Model, tokens: usize, held: usize) {
    let pass = model.lengths().pass_bytes(tokens).0 - SLACK.0;
    let row = model.config.row_bytes(model.next.is_some());
    model.room = Bytes(pass + row.0 * held);
}

/// How many experts of the trunk there are.
const EVERY: usize = 3 * EXPERTS;

/// Ways for the trunk's experts to lie: on how many GPUs, with room for how many on each, and the
/// count in each place, those in memory last.
const LIES: [(usize, usize, [usize; 3]); 4] = [
    (1, EVERY, [EVERY, 0, 0]),
    (1, EVERY - 1, [EVERY - 1, 1, 0]),
    (2, EVERY / 3, [EVERY / 3; 3]),
    (1, 0, [0, EVERY, 0]),
];

/// How many of `model`'s experts lie in each of `places` places.
fn counts(model: &Model, places: usize) -> Vec<usize> {
    let lie = model.places().places();
    let at = |place| lie.iter().flatten().filter(|at| at.0 == place).count();
    (0..places).map(at).collect()
}

/// A pass of a few tokens whose layers are captured gives the logits of one whose layers are queued
/// directly, also where the host reads the picks or runs some of the experts.
#[test]
fn captured_layers_give_the_logits_of_queued_ones_wherever_their_experts_lie() {
    let tokens = text(20);
    // Between passes, experts move as their copies land, so those that move run one pass alone.
    let passes: [(usize, &[usize]); 4] = [
        (EVERY - 1, &[FEW]),
        (EVERY, &[1, 3, 8, 1, 7]),
        (EVERY - 1, &[1]),
        (0, &[FEW]),
    ];
    for (kinds, passes) in [(LEVELS, &passes[..]), (FLOATS, &passes[..1])] {
        let gguf = tiny(kinds, VOCAB);
        for gpu in own_of_each_architecture() {
            for &(experts, chunks) in passes {
                let read = &tokens[..chunks.iter().sum()];
                let [captured, queued] = [true, false].map(|captures| {
                    gpu.set_captures(captures);
                    let model = among(&gguf, std::slice::from_ref(&gpu), false, experts, 0);
                    each(&model, read, chunks)
                });
                let on = gpu.architecture();
                assert!(
                    bits(&captured) == bits(&queued),
                    "{on:?} {experts} {chunks:?}"
                );
            }
        }
    }
}

/// Steps that go by a plan, their layers captured where none of their experts moves, give the logits of steps
/// with every expert on the card but for rounding, which tips a near tie among experts now and then.
#[test]
fn steps_by_a_plan_give_the_logits_of_steps_with_every_expert_on_the_card() {
    const STEPS: usize = 200;
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(STEPS));
    for gpu in own_of_each_architecture() {
        let one = slice::from_ref(&gpu);
        let whole = among(&gguf, one, false, EVERY, 0);
        // Few experts on the card, or as many as let a layer start whole there.
        for experts in [4, 8] {
            let mut part = among(&gguf, one, false, experts, 6);
            // Without memory lent, where every expert would lie.
            leave_room(&mut part, 1, STEPS);
            part.places().answers_singly(true);
            // The tables are there from the first step on.
            part.forward_each(&tokens[..1], &mut part.sequence())
                .unwrap();
            let mut unused = Unused::default();
            while unused.slice(part.places()).unwrap() {}
            let mut sequences = [&part, &whole].map(Model::sequence);
            let (mut off, mut planned) = (Vec::new(), 0);
            for token in tokens.chunks(1) {
                let [by_plan, with_all] = &mut sequences;
                let got = part.forward_each(token, by_plan).unwrap().remove(0);
                let want = whole.forward_each(token, with_all).unwrap().remove(0);
                part.places().sampled(Duration::from_micros(50));
                planned += usize::from(part.places().by_plan());
                let length = |values: &mut dyn Iterator<Item = f32>| {
                    values.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
                };
                let apart = length(&mut got.iter().zip(&want).map(|(got, want)| got - want));
                off.push(apart / length(&mut want.iter().copied()));
            }
            off.sort_by(f64::total_cmp);
            let what = format!("{:?}, {experts} on the card", gpu.architecture());
            assert!(planned > STEPS / 2, "{what}: {planned} steps by a plan");
            assert!(off[STEPS / 2] < 0.03, "{what}: off by {}", off[STEPS / 2]);
        }
    }
}

/// Passes of a token that time every part know them all after a few, wherever the experts lie and whether
/// the layers are captured or queued.
#[test]
fn a_few_passes_that_time_every_part_know_them_all() {
    const FEW: usize = 8;
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(FEW));
    for gpu in own_of_each_architecture() {
        for (experts, captures) in [(EVERY, true), (4, true), (4, false), (0, true)] {
            gpu.set_captures(captures);
            let model = among(&gguf, slice::from_ref(&gpu), false, experts, 0);
            model.places().time_every_part(true);
            each(&model, &tokens, &[1; FEW]);
            let told = serde_json::to_value(model.places().lanes()).unwrap();
            let times = ["begins", "layers", "heads"].map(|of| told[of].as_array().unwrap().len());
            let on = gpu.architecture();
            assert_eq!(times, [1, 3, 1], "{on:?} {experts} {captures}");
        }
        gpu.set_captures(true);
    }
}

/// Passes of a token tell what each layer takes besides its experts and what comes before the first and
/// after the last, and the passes' card what it takes for the experts it runs, wherever they lie and
/// whether the layers are captured or queued.
#[test]
fn passes_of_a_token_time_their_every_part_and_the_cards_experts() {
    // Few enough that some stay in memory, though a layer's experts are smaller than the largest.
    const FEWER: usize = EVERY - 4;
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(24));
    for gpu in own_of_each_architecture() {
        for (experts, captures) in [(EVERY, true), (FEWER, true), (FEWER, false), (0, true)] {
            gpu.set_captures(captures);
            let model = among(&gguf, slice::from_ref(&gpu), false, experts, 0);
            // Other tests' work on the GPU may spoil the times of some passes.
            let mut read = iter::repeat_with(|| {
                each(&model, &tokens, &[1; 24]);
                serde_json::to_value(model.places().lanes()).unwrap()
            });
            let times = |told: &Value, of: &str| told[of].as_array().map_or(0, Vec::len);
            let every = |told: &Value| ["begins", "layers", "heads"].map(|of| times(told, of));
            let told = read.by_ref().take(20).find(|told| every(told) == [1, 3, 1]);
            let on = gpu.architecture();
            let told = told.unwrap_or_else(|| panic!("{on:?} {experts} {captures}: no times"));
            let layers = told["layers"].as_array().unwrap();
            let what = format!("{on:?} {experts} {captures}: {told}");
            for (row, layer) in layers.iter().enumerate() {
                assert_eq!(
                    (&layer["row"], &layer["tokens"]),
                    (&json!(row), &json!(1)),
                    "{what}"
                );
                // None is left of a layer that other tests' work makes quicker than its experts usually are.
                assert!(layer["milliseconds"].as_f64().unwrap() >= 0.0, "{what}");
            }
            for around in [&told["begins"][0], &told["heads"][0]] {
                assert_eq!(around["tokens"], json!(1), "{what}");
                assert!(around["milliseconds"].as_f64().unwrap() > 0.0, "{what}");
            }
            let card = &told["cards"][0];
            let sizes = told["experts"].as_array().unwrap().iter();
            let least = sizes
                .map(|layer| layer["bytes"].as_u64().unwrap())
                .min()
                .unwrap();
            let [room, lent] = ["room_bytes", "lent_bytes"].map(|of| card[of].as_u64().unwrap());
            let places = card["places"].as_array().unwrap().iter();
            let places =
                places.map(|alike| ["bytes", "count"].map(|of| alike[of].as_u64().unwrap()));
            let taken: u64 = places.map(|[bytes, count]| bytes * count).sum();
            assert!((room..=room + lent).contains(&taken), "{what}");
            assert!(room >= least * experts as u64, "{what}");
            assert_eq!(
                (room > 0, lent > 0),
                (experts > 0, experts < EVERY),
                "{what}"
            );
            let ran = card["steps"].as_array().unwrap();
            assert!(!ran.is_empty() || experts == 0, "{what}");
        }
        gpu.set_captures(true);
    }
}

/// A prompt read in one pass, in several and token by token gives the same logits within the
/// rounding of its sums, wherever its experts lie: on the GPU, on it but for one, on two GPUs and in
/// memory, or all in memory.
#[test]
fn a_prompt_gives_the_same_logits_in_any_passes_and_places() {
    let gguf = tiny(FLOATS, VOCAB);
    let tokens = text(TOKENS);
    for gpus in several_of_each_architecture::<2>() {
        let mut alone = None;
        for (cards, room, lie) in LIES {
            let model = among(&gguf, &gpus[..cards], false, room, 0);
            assert_eq!(counts(&model, cards + 1), lie[..=cards]);
            let what = format!("{lie:?} experts in the places");
            let singles = each(&model, &tokens, &[1; TOKENS]);
            let alone = alone.get_or_insert_with(|| singles.clone());
            assert_close(&singles, alone, HALVES, &what);
            for chunks in [&[TOKENS][..], &[20, 1, 9, 24, 6]] {
                let got = each(&model, &tokens, chunks);
                assert_close(&got, alone, HALVES, &format!("{what}, {chunks:?}"));
            }
        }
    }
}

/// Projections that read the same input give the same logits stored in a tensor each as in one: the
/// same bits where the two share a type, else within the rounding of the sums.
#[test]
fn projections_stored_apart_give_the_logits_of_those_stored_together() {
    let alike = apart(&tiny(LEVELS, VOCAB), false);
    let floats = tiny(FLOATS, VOCAB);
    let decoded = apart(&floats, true);
    let tokens = text(34);
    let logits = |model: &Model| each(model, &tokens, &[1, 8, 25]);
    for (shared, gpu) in QWEN4.iter().zip(own_of_each_architecture()) {
        let loaded = |gguf| {
            let gpus = slice::from_ref(&gpu);
            logits(&among(gguf, gpus, true, EVERY + EXPERTS, 0))
        };
        let got = loaded(&alike);
        on_each(slice::from_ref(shared), |model| {
            assert!(bits(&got) == bits(&logits(model)), "in one type");
        });
        assert_close(&loaded(&decoded), &loaded(&floats), HALVES, "in two types");
    }
}

/// A read's down projection multiplies in int8 as stored beside an injection of another type.
#[test]
fn a_down_projection_keeps_its_type_beside_another_injection() {
    let decoded = apart(&tiny(LEVELS, VOCAB), true);
    for gpu in own_of_each_architecture() {
        let model = among(&decoded, slice::from_ref(&gpu), true, EVERY + EXPERTS, 0);
        let next = model.next.iter().map(|next| &next.layer);
        for layer in model.layers.iter().chain(next) {
            for read in [&layer.before_mix, &layer.before_moe] {
                assert!(read.down.takes_int8(&gpu, 1));
                assert_eq!(read.down.rows(), model.config.hyper.rank);
            }
        }
    }
}

/// With matrices that the GPU multiplies in int8 and picks among by itself, a prompt's first token
/// gets the logits it gets with every expert on the GPU, within the order of the sums, and where the
/// host runs some within its own rounding to int8; the tokens after it grow these apart.
#[test]
fn a_token_gets_the_same_logits_wherever_its_experts_lie() {
    let gguf = tiny(LEVELS, VOCAB);
    let tokens = text(FEW);
    for gpus in several_of_each_architecture::<2>() {
        let mut alone = None;
        for (cards, room, lie) in LIES {
            for count in [1, FEW] {
                let model = among(&gguf, &gpus[..cards], false, room, 0);
                let mut got = each(&model, &tokens[..count], &[count]);
                got.truncate(VOCAB);
                let want = alone.get_or_insert_with(|| got.clone());
                let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
                let apart: Vec<f32> = got.iter().zip(&*want).map(|(g, w)| g - w).collect();
                let bound = if lie[cards] > 0 { 0.03 } else { 1e-6 };
                let off = norm(&apart) / norm(want);
                assert!(off <= bound, "{lie:?} {count} tokens: {off}");
            }
        }
    }
}

/// On each architecture, the experts that a text picks move forward among the places, long and
/// short passes alike, and the logits stay those of the experts all on the GPU.
#[test]
fn experts_follow_the_text() {
    let gguf = tiny(FLOATS, VOCAB);
    let tokens = text(TOKENS);
    for gpus in several_of_each_architecture::<2>() {
        let want = each(
            &among(&gguf, &gpus[..1], false, EVERY, 0),
            &tokens,
            &[10; 6],
        );
        let model = among(&gguf, &gpus, false, EVERY / 3, 4);
        let lie = model.places().places();
        for chunks in [&[1; TOKENS][..], &[8, 8, 8, 8, 8, 8, 8, 4]] {
            let got = each(&model, &tokens, chunks);
            assert_close(&got, &want, HALVES, &format!("{chunks:?}"));
        }
        assert_ne!(model.places().places(), lie, "the experts stayed");
        // The memory of long passes holds copies beside those in slots.
        assert!(counts(&model, 1)[0] >= EVERY / 3);
        let picked = model.places().picked();
        assert!(
            picked
                .iter()
                .all(|layer| (layer.iter().sum::<f64>() - 1.0).abs() < 1e-9)
        );
    }
}

/// On each architecture, without a profile, one GPU or two start with the last layers whole, and
/// memory holds two of the experts there too: after a text, the hottest experts lie on the first GPU,
/// whichever layers they are of, and the next hottest on the second.
#[test]
fn the_hottest_experts_take_the_places_of_layers_that_started_whole() {
    let (gguf, tokens) = (tiny(FLOATS, VOCAB), text(TOKENS));
    for gpus in several_of_each_architecture::<2>() {
        for count in [1, 2] {
            let mut model = among(&gguf, &gpus[..count], false, EXPERTS + 1, 2);
            // Without memory lent, where every expert would lie, each must take a place of its own.
            leave_room(&mut model, PREFETCH_TOKENS, 2 * PREFETCH_TOKENS);
            let at_start = model.places().for_good();
            assert_eq!(at_start[2], [PlaceId(0); EXPERTS]);
            let want = each(&model, &tokens, &[TOKENS]);
            let lie = model.places().follow(|| {
                // The prompt is so long that it takes the memory lent to the experts back.
                let mut sequence = model.sequence();
                for tokens in [PREFETCH_TOKENS, 1, 1, 1] {
                    let tokens = vec![id(0); tokens];
                    model.forward(&tokens, &mut sequence).unwrap();
                    for gpu in &gpus {
                        gpu.synchronize().unwrap();
                    }
                }
            });
            assert_ne!(lie[2], [PlaceId(0); EXPERTS], "{count} GPUs");
            let got = each(&model, &tokens, &[TOKENS]);
            assert_close(&got, &want, HALVES, &format!("{count} GPUs"));
        }
    }
}

/// A conversation that outgrows its room beside experts in memory lent to them gets the logits it gets
/// with all of them on the GPU for good, and they stay there.
#[test]
fn a_conversation_grows_beside_the_loan() {
    let (gguf, tokens) = (tiny(FLOATS, VOCAB), text(1050));
    let chunks = [&[1, 1019][..], &[8; 3], &[1; 6]].concat();
    for gpu in own_of_each_architecture() {
        let gpus = std::slice::from_ref(&gpu);
        let want = each(&among(&gguf, gpus, false, EVERY, 0), &tokens, &chunks);
        let model = among(&gguf, gpus, false, 0, 0);
        let mut sequence = model.sequence();
        let got = read(&model, &mut sequence, &tokens, &chunks);
        assert!(sequence.room() > model.sequence().room_to(position(1)));
        assert_close(&got, &want, HALVES, "growing");
        assert_eq!(counts(&model, 1)[0], EVERY);
    }
}

/// A pass in which a read gave up waiting gives that error in place of logits, and a new sequence
/// the logits from before it.
#[test]
fn a_pass_whose_read_gave_up_gives_no_logits() {
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(FEW));
    for gpu in own_of_each_architecture() {
        let mut model = among(&gguf, std::slice::from_ref(&gpu), false, EVERY, 0);
        let want = each(&model, &tokens, &[1; FEW]);
        model.kernels.give_up();
        let spoiled = model.forward(&tokens, &mut model.sequence());
        assert!(matches!(spoiled, Err(GpuError::GaveUp)), "{spoiled:?}");
        let got = each(&model, &tokens, &[1; FEW]);
        assert!(bits(&got) == bits(&want), "{:?}", gpu.architecture());
    }
}

/// The most tokens `model` reads in one pass, after having it keep room for short ones.
fn shorten(model: &mut Model) -> usize {
    model.pass = 256;
    model.lengths().longest(0, model.config.context)
}

/// A prompt longer than a pass takes is read in even passes, also where a pass reads all but a few of
/// its tokens.
#[test]
fn a_long_prompt_is_read_in_even_passes() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in own_of_each_architecture() {
        let mut model = Model::load(&gguf, std::slice::from_ref(&*gpu), true, None).unwrap();
        let most = shorten(&mut model);
        for more in [40, 3] {
            let tokens = text(most + more);
            let whole = model.forward(&tokens, &mut model.sequence()).unwrap();
            let mut sequence = model.sequence();
            let (first, last) = tokens.split_at(tokens.len().div_ceil(2));
            model.forward(first, &mut sequence).unwrap();
            let cut = model.forward(last, &mut sequence).unwrap();
            assert!(bits(&whole) == bits(&cut), "the same logits");
            assert_eq!(sequence.next(), position(tokens.len()));
        }
    }
}

/// Without a next-token layer, a prompt's passes before the last leave out the last layer's experts,
/// and the logits are those of passes that run them.
#[test]
fn passes_before_a_prompts_last_leave_out_the_last_layers_experts() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in own_of_each_architecture() {
        let mut model = among(&gguf, std::slice::from_ref(&gpu), false, EVERY, 0);
        let tokens = text(shorten(&mut model) + 40);
        let (first, last) = tokens.split_at(tokens.len().div_ceil(2));
        let got = model.forward(&tokens, &mut model.sequence()).unwrap();
        let picks = model.places().take_picks();
        let picks = picks
            .iter()
            .map(|layer| layer.iter().map(|picks| picks.0).sum::<u32>());
        let used = u32::try_from(model.config.moe.used).unwrap();
        let ran: Vec<u32> = picks.map(|picks| picks / used).collect();
        let [all, last_alone] = [tokens.len(), last.len()].map(|tokens| position(tokens).0);
        assert_eq!(ran, [all, all, last_alone], "{:?}", gpu.architecture());
        let mut sequence = model.sequence();
        model.forward(first, &mut sequence).unwrap();
        let want = model.forward(last, &mut sequence).unwrap();
        assert!(bits(&got) == bits(&want), "{:?}", gpu.architecture());
    }
}

/// Where the GPU has less room, a prompt is read in as long passes as fit beside its rows, the last
/// the shortest, and gives the logits it gives where there is room for long ones.
#[test]
fn a_prompt_is_read_in_passes_that_fit_the_room() {
    let gguf = tiny(FLOATS, VOCAB);
    let tokens = text(TOKENS);
    for gpu in own_of_each_architecture() {
        let mut model = Model::load(&gguf, std::slice::from_ref(&*gpu), true, None).unwrap();
        let want = model.forward(&tokens, &mut model.sequence()).unwrap();
        leave_room(&mut model, 25, 40);
        let first = model.lengths().longest(0, TOKENS);
        assert!((25..40).contains(&first), "{first} tokens");
        let got = model.forward(&tokens, &mut model.sequence()).unwrap();
        assert_close(&got, &want, HALVES, &format!("{:?}", gpu.architecture()));
        assert!(model.context().0 as usize >= TOKENS);
    }
}

/// Steps that read drafts after a token and take back those past the tokens kept give each token
/// the logits it gets without drafts, and draft as a sequence that never read what was taken back.
#[test]
fn a_sequence_that_takes_back_its_drafts_goes_on_as_one_that_never_read_them() {
    on_each(&QWEN4, |model| {
        let tokens = text(TOKENS);
        let prompt = 11;
        let begun = || {
            let mut sequence = model.sequence();
            read(model, &mut sequence, &tokens[..prompt], &[prompt]);
            sequence
        };
        let want = read(model, &mut begun(), &tokens[prompt..], &[1; TOKENS - 11]);
        let (mut drafting, mut kept_only) = (begun(), begun());
        let (mut got, mut at) = (Vec::new(), prompt);
        // Drafts read a step, and how many of them are the text's.
        for (reads, kept) in [
            (3, 0),
            (1, 1),
            (7, 7),
            (7, 2),
            (2, 0),
            (0, 0),
            (1, 0),
            (5, 4),
        ]
        .into_iter()
        .cycle()
        {
            if at + reads >= TOKENS {
                break;
            }
            let what = format!("at {at}: {kept} of {reads}");
            let (drafts, _) = model
                .draft(&mut drafting, tokens[at], reads, WHOLE)
                .unwrap();
            let (same, _) = model
                .draft(&mut kept_only, tokens[at], reads, WHOLE)
                .unwrap();
            assert_eq!(drafts.len(), reads, "{what}");
            assert_eq!(drafted(&drafts), drafted(&same), "{what}");
            // The text's tokens as far as they are kept, then drafts that the text passes over.
            let mut fed = tokens[at..=at + kept].to_vec();
            let passed = drafts[kept..]
                .iter()
                .map(|d| id((d.token.0 as usize + 1) % VOCAB));
            fed.extend(passed);
            let rows = model.forward_each(&fed, &mut drafting).unwrap();
            got.extend(rows.into_iter().take(1 + kept).flatten());
            at += 1 + kept;
            assert!(model.cut(&mut drafting, position(at)).unwrap(), "{what}");
            assert_eq!(drafting.next(), position(at), "{what}");
            model
                .forward_each(&tokens[at - 1 - kept..at], &mut kept_only)
                .unwrap();
        }
        assert!(at > prompt + 30, "steps through most of the text");
        assert!(bits(&got) == bits(&want[..got.len()]), "the same logits");
    });
}

/// Decoded with the layer's drafts, some of which the sampler picks, and across a rest of the layer,
/// each token gets the logits it gets without drafts.
#[test]
fn decoding_with_drafts_gives_the_logits_of_plain_decoding() {
    on_each(&QWEN4, |model| {
        let tokens = text(TOKENS);
        let (mut plain, mut sequence) = (model.sequence(), model.sequence());
        let mut drafting = Drafting::new(NextToken, Verify::Fixed(3), model.context());
        let want = model.forward(&tokens[..11], &mut plain).unwrap();
        let got = drafting.read(model, &mut sequence, &tokens[..11]).unwrap();
        assert_eq!(bits(&got), bits(&want));
        for (step, token) in tokens[11..].iter().enumerate() {
            if step % 16 == 0 {
                drafting.settle(model, &mut sequence).unwrap();
                drafting.rest(step % 32 == 16);
            }
            let ahead = drafting.ahead().first().filter(|_| step % 3 != 0);
            let token = *ahead.unwrap_or(token);
            let want = model.forward(&[token], &mut plain).unwrap();
            let got = (drafting.next(model, &mut sequence, token, Phase::Answer)).unwrap();
            assert!(bits(&got) == bits(&want), "step {step}");
        }
        let counts = drafting.counts();
        assert!(counts.kept > 0 && counts.read < counts.steps, "{counts:?}");
    });
}

/// Passes of a few tokens taken back one after another, without a draft in between, leave the
/// next-token layer drafting as after the tokens kept alone.
#[test]
fn passes_taken_back_without_drafts_leave_the_drafts_of_the_tokens_kept() {
    on_each(&QWEN4, |model| {
        let tokens = text(TOKENS);
        let drafts = |sequence: &mut Sequence, token| {
            let (drafts, _) = model.draft(sequence, token, FEW - 1, WHOLE).unwrap();
            drafted(&drafts)
        };
        let (mut back, mut straight) = (model.sequence(), model.sequence());
        let mut at = 0;
        for (reads, kept) in [(FEW, FEW), (FEW, 3), (FEW, FEW), (5, 2), (FEW, 7), (2, 1)] {
            read(model, &mut back, &tokens[at..at + reads], &[reads]);
            assert!(model.cut(&mut back, position(at + kept)).unwrap());
            read(model, &mut straight, &tokens[at..at + kept], &[kept]);
            at += kept;
        }
        let want = drafts(&mut straight, tokens[at]);
        assert_eq!(drafts(&mut back, tokens[at]), want);
    });
}

/// A sequence is cut only after a token of its last pass of a few, or where it ends, and else stays
/// as it is.
#[test]
fn a_sequence_is_cut_inside_its_last_pass_alone() {
    on_each(&QWEN4, |model| {
        let tokens = text(9);
        let mut sequence = model.sequence();
        read(model, &mut sequence, &tokens[..4], &[4]);
        model.draft(&mut sequence, tokens[4], 1, WHOLE).unwrap();
        read(model, &mut sequence, &tokens[4..], &[5]);
        // Where to cut, whether it could, and where the sequence then is.
        for (to, could, at) in [
            (3, false, 9),
            (4, false, 9),
            (10, false, 9),
            (9, true, 9),
            (6, true, 6),
            (5, false, 6),
            (6, true, 6),
        ] {
            let cut = model.cut(&mut sequence, position(to)).unwrap();
            assert_eq!((cut, sequence.next()), (could, position(at)), "{to}");
        }
    });
}

/// A sequence goes back to its last mark at or before a position, which drops those after it, and
/// keeps its [`MARKS`] latest, one at a position.
#[test]
fn a_sequence_goes_back_to_the_last_of_its_latest_marks_at_or_before_a_position() {
    on_each(&QWEN4, |model| {
        let mut sequence = model.sequence();
        sequence.mark(Some(model.gpu())).unwrap();
        assert_eq!(sequence.marks(), [], "nothing read, nothing to mark");
        // A mark after each of the first tokens, one more than a sequence keeps, the last twice.
        for token in text(MARKS + 1) {
            model.forward(&[token], &mut sequence).unwrap();
            sequence.mark(Some(model.gpu())).unwrap();
        }
        sequence.mark(Some(model.gpu())).unwrap();
        let latest = MARKS + 1;
        let kept: Vec<Position> = (2..=latest).map(position).collect();
        assert_eq!(sequence.marks(), kept);
        for (to, at) in [
            (1, None),
            (latest - 1, Some(latest - 1)),
            (latest, Some(latest - 1)),
            (2, Some(2)),
            (latest, Some(2)),
        ] {
            let back = sequence.rewind(Some(model.gpu()), position(to)).unwrap();
            assert_eq!(back, at.map(position), "{to}");
        }
        assert_eq!(sequence.next(), position(2));
    });
}

/// A sequence that went back to a mark, and one saved and restored in between, read on and draft as
/// one that read only the tokens up to there.
#[test]
fn a_sequence_goes_on_from_a_mark_or_a_copy_as_one_that_read_the_same_tokens() {
    on_each(&QWEN4, |model| {
        let tokens = text(TOKENS);
        let detour: Vec<TokenId> = (tokens.iter().rev().copied()).take(30).collect();
        let rest = |sequence: &mut Sequence| {
            let at = sequence.next().0 as usize;
            let logits = read(model, sequence, &tokens[at..at + 20], &[12, 1, 3, 4]);
            let (drafts, _) = model
                .draft(sequence, tokens[at + 20], FEW - 1, WHOLE)
                .unwrap();
            (bits(&logits), drafted(&drafts))
        };
        // Marks within and past the rows that every token reads, and after each size of pass.
        for (passes, mark) in [(&[7][..], 7), (&[21, 3], 24), (&[9, 1, 1, 22], 33)] {
            let what = format!("from {mark}");
            let new = || {
                let mut sequence = model.sequence();
                read(model, &mut sequence, &tokens[..mark], passes);
                sequence
            };
            let want = rest(&mut new());
            let mut marked = new();
            marked.mark(Some(model.gpu())).unwrap();
            let save = |sequence: &mut Sequence| sequence.save(Some(model.gpu())).unwrap();
            let saved = save(&mut marked);
            // The later copy takes what this one holds and adds what is read since.
            while marked.save_part(Some(model.gpu())).unwrap() {}
            read(model, &mut marked, &detour, &[2, 28]);
            marked.mark(Some(model.gpu())).unwrap();
            let further = save(&mut marked);
            assert_eq!(saved.marks(), [position(mark)], "{what}");
            assert_eq!(
                further.marks(),
                [position(mark), position(mark + 30)],
                "{what}"
            );
            let back = |sequence: &mut Sequence| {
                let to = position(mark + 29);
                assert_eq!(
                    sequence.rewind(Some(model.gpu()), to).unwrap(),
                    Some(position(mark))
                );
                rest(sequence)
            };
            assert!(back(&mut marked) == want, "{what}: gone back");
            assert!(back(&mut marked) == want, "{what}: gone back again");
            assert!(
                rest(&mut model.restore(saved).unwrap()) == want,
                "{what}: a copy"
            );
            let copy = &mut model.restore(further).unwrap();
            assert!(back(copy) == want, "{what}: a later copy gone back");
        }
    });
}

/// A vocabulary past the ids that each draft's head reads is drafted from as far as the sequence
/// has read it, whatever the passes it read it in.
#[test]
fn drafts_come_from_the_first_ids_and_those_a_sequence_read() {
    on_each(&qwen4(LEVELS, LONG_VOCAB), |model| {
        let later: Vec<TokenId> = (0..24).map(|i| id(FIRST_IDS + i * 9)).collect();
        let mut tokens = text(20);
        tokens.extend(&later);
        let drafts = |chunks: &[usize]| {
            let mut sequence = model.sequence();
            read(model, &mut sequence, &tokens, chunks);
            let (drafts, _) = model
                .draft(&mut sequence, tokens[3], FEW - 1, WHOLE)
                .unwrap();
            drafted(&drafts)
        };
        let want = drafts(&[1; 44]);
        assert_eq!(drafts(&[8, 8, 8, 8, 8, 4]), want);
        let may = |token: TokenId| (token.0 as usize) < FIRST_IDS || later.contains(&token);
        assert!(want.iter().all(|(token, _)| may(*token)), "{want:?}");
    });
}

/// Whether the model multiplies with the matrix `name`, other than as a routed expert's.
fn multiplied(name: &str) -> bool {
    let others = [
        "token_embd",
        "_exps.",
        "norm",
        "conv1d",
        "ffn_gate_inp_shexp",
    ];
    name.ends_with(".weight") && !others.iter().any(|other| name.contains(other))
}

/// Whether `name` is a projection of the attention layers.
fn attends(name: &str) -> bool {
    let parts = ["attn_q.", "attn_k.", "attn_v.", "attn_output."];
    parts.iter().any(|part| name.contains(part))
}

/// A model, whether a LoRA changes the tensor of a name in it, and how far its logits may lie apart from
/// those of the model with the LoRA merged in.
type Adapted = (Gguf, fn(&str) -> bool, f32);

/// The logits after each token of a text that the model in `gguf`, changed by `loras`, gives on `gpu`,
/// and the tokens it drafts after them.
fn answers(gpu: &Gpu, gguf: &Gguf, loras: Option<&Loras>) -> (Vec<f32>, Vec<TokenId>) {
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let places = Places::new([gpu], Settings::default()).unwrap();
    let model = Model::load_among(gguf, loras, config, true, places).unwrap();
    let (tokens, mut sequence) = (text(34), model.sequence());
    let logits = read(&model, &mut sequence, &tokens, &[1, 8, 25]);
    let (drafts, _) = (model.draft(&mut sequence, tokens[3], FEW - 1, WHOLE)).unwrap();
    (logits, drafts.iter().map(|draft| draft.token).collect())
}

/// A model with a LoRA gives the logits and the drafts of the model with the LoRA merged into its
/// matrices, in passes of any length, whichever matrices the LoRA changes and however they are stored.
#[test]
fn a_model_with_a_lora_is_the_model_with_it_merged_in() {
    let floats = tiny(FLOATS, VOCAB);
    let cases: [Adapted; 3] = [
        (apart(&floats, true), multiplied, HALVES),
        (floats, multiplied, HALVES),
        // The merged matrices are in f32, so only here do the two round their products apart.
        (tiny(LEVELS, VOCAB), attends, STEPS),
    ];
    for (case, (gguf, takes, rounding)) in cases.iter().enumerate() {
        let (lora, merged) = adapted(gguf, 1, takes);
        let loras = Loras::open(&[lora], ARCHITECTURE).unwrap();
        for gpu in own_of_each_architecture() {
            let what = format!("case {case} on {:?}", gpu.architecture());
            let (want, drafts) = answers(&gpu, &merged, None);
            let (got, drafted) = answers(&gpu, gguf, Some(&loras));
            assert_close(&got, &want, *rounding, &what);
            if *rounding == HALVES {
                assert_eq!(drafted, drafts, "{what}");
            }
            let (plain, _) = answers(&gpu, gguf, None);
            let most = |of: &[f32]| {
                of.iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max)
            };
            assert!(
                most(&plain) > 5.0 * most(&got),
                "{what}: the LoRA changes the logits"
            );
        }
    }
}
