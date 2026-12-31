use super::{FEW, Injections, Model, Sequence, Streams, Waiting};
use crate::attention::kept::Precision;
use crate::backend::ReadShape;
use crate::drafting::Drafting;
use crate::drafting::next_token::FIRST_IDS;
use crate::experts::Picks;
use crate::experts::places::{Places, Settings};
use crate::fixture::{assert_close, sigmoid, values};
use crate::gpu::{
    Bytes, Choice, Forms, Gpu, GpuError, GpuMatrix, Graph, Own, Ranked, Way, Written,
    own_of_each_architecture, several_of_each_architecture,
};
use crate::logits::{Logits, Needs};
use crate::lora::Loras;
use crate::lora::fixture::adapted;
use crate::model::Model as Loaded;
use crate::model::fixture::{QWEN4, Tiny, each_of, qwen4};
use crate::model_files::ModelFiles;
use crate::payoff::{Chooser, Phase, Plan};
use crate::quant::{Rounding, WeightType};
use crate::qwen4::config::{ARCHITECTURE, Config};
use crate::qwen4::draft::NextToken;
use crate::qwen4::fixture::{
    FLOATS, HALVES, LEVELS, LONG_VOCAB, STEPS, VOCAB, among, apart, keeping, tiny, tiny_with,
};
use crate::qwen4::memory::Drafted;
use crate::qwen4::moe::{Gates, Output};
use crate::rows::Likeliest;
use crate::sequence::MARKS;
use crate::sequence::fixture::parts;
use crate::tokens::{Position, TokenCount, TokenId};
use serde_json::{Value, json};
use std::sync::Mutex;
use std::time::Instant;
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
        let rows = model.forward_each(&tokens[at..at + chunk], sequence, Needs::All);
        logits.extend(rows.unwrap().into_iter().flat_map(Logits::into_all));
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
        _ => unreachable!("a Qwen4 model"),
    });
}

/// The first card, as what yas does with passes, sequences and their times is the same on any card.
fn one_card() -> impl Iterator<Item = Own> {
    own_of_each_architecture().take(1)
}

/// Runs `check` with the model on the first card, as [`one_card`] does.
fn on_one(check: impl Fn(&Model)) {
    on_each(QWEN4.get(..1).unwrap_or_default(), check);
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
    let pass = model.lengths().pass_bytes(tokens).0;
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

/// Passes of a few tokens whose layers are captured give the logits of ones whose layers are queued
/// directly, also where the host reads the picks or runs some of the experts.
#[test]
fn captured_layers_give_the_logits_of_queued_ones_wherever_their_experts_lie() {
    // Rounds within which every size of run has its price, without which no layer is captured.
    const ROUNDS: usize = 40;
    let tokens = text(20);
    let few: &[usize] = &[1, 3, 8, 1, 7];
    let ways = [(EVERY, few), (EVERY - 1, few), (4, few), (0, &[FEW])];
    for (kinds, ways) in [(LEVELS, &ways[..]), (FLOATS, &ways[1..2])] {
        let gguf = tiny(kinds, VOCAB);
        for gpu in own_of_each_architecture() {
            for &(experts, chunks) in ways {
                let read = &tokens[..chunks.iter().sum()];
                let model = among(&gguf, slice::from_ref(&gpu), false, experts, 0);
                let captured = |&count: &usize| {
                    let graphs = model.graphs.of(count);
                    graphs.iter().skip(1).all(Graph::is_captured)
                };
                let on = gpu.architecture();
                // A trial moves no experts, so that all its passes run them in the same places.
                model.places().on_trial(|| {
                    let mut rounds = iter::repeat_with(|| each(&model, read, chunks));
                    let got = (rounds.by_ref().take(ROUNDS))
                        .find(|_| chunks.iter().all(captured))
                        .unwrap_or_else(|| panic!("{on:?} {experts} {chunks:?}: not captured"));
                    let again = each(&model, read, chunks);
                    gpu.set_captures(false);
                    let queued = each(&model, read, chunks);
                    gpu.set_captures(true);
                    for captured in [got, again] {
                        let same = bits(&captured) == bits(&queued);
                        assert!(same, "{on:?} {experts} {chunks:?}");
                    }
                });
            }
        }
    }
}

/// The made models with streams of the shapes whose reads add the write before them on `gpu`, and the
/// picked experts a token of the output they add.
fn joining(gpu: &Gpu) -> Vec<(ModelFiles, usize)> {
    let rows = gpu.backend().write_reads().iter();
    let joins = rows.filter(|(shape, up, reads)| {
        // The made model holds its injections in the down projection, of the type of the up.
        *up == WeightType::Q8_0 && !shape.apart && reads.parts.or(reads.summed).is_some()
    });
    joins
        .map(|(shape, _, reads)| {
            let sizes = [
                ("embedding_length", shape.dim),
                // One of the four heads that make a stream.
                ("embedding_length_per_layer_input", shape.dim / 4),
                ("hyper_connection.low_rank", shape.rank),
                ("expert_used_count", reads.picks),
                ("expert_count", reads.picks + 1),
                ("expert_feed_forward_length", 256),
            ];
            (tiny_with(LEVELS, VOCAB, &sizes), reads.picks)
        })
        .collect()
}

/// The reads of a model that add the write before them give the logits of the writes and the reads apart, bit
/// for bit, in layers captured and queued; and the streams they leave are those the host writes.
#[test]
fn reads_that_add_the_write_before_them_give_the_logits_of_both_apart() {
    let (tokens, chunks) = (text(14), [1, FEW, 2, 3]);
    for gpu in own_of_each_architecture() {
        for (gguf, picks) in joining(&gpu) {
            let model = among(&gguf, slice::from_ref(&gpu), false, 3 * (picks + 1), 0);
            let on = gpu.architecture();
            let by = model.layers[2].before_mix.matrices_on(&gpu).unwrap();
            let (dim, copies) = (model.config.dim, model.config.hyper.copies);
            if !(model.kernels).reads_persistent(by, dim, copies, FEW) {
                println!("{on:?} runs too few blocks at once for streams of {dim}");
                continue;
            }
            write_in(&model, picks, Way::ByRows);
            for tokens in [2, FEW] {
                for picks in [None, Some(picks)] {
                    writes_as_the_host(&model, tokens, picks);
                }
            }
            let mut logits = |captures| {
                gpu.set_captures(captures);
                bits(&each(&model, &tokens, &chunks))
            };
            let joined = [true, false].map(&mut logits);
            write_in(&model, picks, Way::Apart);
            gpu.set_captures(true);
            let apart = bits(&each(&model, &tokens, &chunks));
            assert!(joined[0] == apart, "{on:?} {dim}: captured");
            assert!(joined[1] == apart, "{on:?} {dim}: queued");
        }
    }
}

/// Has the reads of `model` that a write of an output waits for, one in parts with `picks` picked experts a token too,
/// go `way`.
fn write_in(model: &Model, picks: usize, way: Way) {
    let (dim, copies) = (model.config.dim, model.config.hyper.copies);
    let begun = if way == Way::Apart {
        Way::ByRows
    } else {
        Way::Apart
    };
    for layer in &model.layers {
        for hyper in [&layer.before_mix, &layer.before_moe] {
            let by = hyper.matrices_on(model.gpu).unwrap();
            let shape = ReadShape {
                down: by.down.kind().unwrap(),
                copies,
                dim,
                rank: by.up.cols(),
                apart: by.inject.is_some(),
            };
            let up = by.up.kind().unwrap();
            for write in [Written::Summed, Written::Parts(picks)] {
                let write = Some(write);
                let ranked = (1..=FEW).map(|tokens| Ranked {
                    tokens: TokenCount::of(tokens),
                    ways: vec![way],
                    begun,
                });
                let ranked: Vec<_> = ranked.collect();
                let router = layer.moe.routed.router().matrix_on(model.gpu);
                for router in [None, router.and_then(GpuMatrix::kind)] {
                    let choice = Choice::StreamRead {
                        shape,
                        up,
                        write,
                        router,
                    };
                    model.gpu.know_choices([(choice, ranked.clone())]);
                }
            }
        }
    }
}

/// Checks that a read of `tokens` tokens' streams by `model` leaves them with the write that waits as the host
/// adds it, once: a summed output's, or one's in parts with `picks` picked experts a token; and that it gives
/// what a read of those streams gives.
fn writes_as_the_host(model: &Model, tokens: usize, picks: Option<usize>) {
    let (gpu, hyper) = (model.gpu, &model.layers[2].before_mix);
    let (dim, copies, rank) = (
        model.config.dim,
        model.config.hyper.copies,
        model.config.hyper.rank,
    );
    let (stride, forms) = (rank + copies, Forms::int8(Rounding::Plain) | Forms::FLOATS);
    let streams = values(1, tokens * copies * dim, 3.0);
    let projected = values(2, tokens * stride, 4.0);
    let mut out = values(3, tokens * dim, 2.0);
    let up = |values: &[f32]| gpu.upload(values).unwrap();
    let waiting = match picks {
        None => Output::Summed(up(&out)),
        Some(picks) => {
            let gates: Vec<_> = values(4, tokens, 3.0).into_iter().map(sigmoid).collect();
            let picked = values(5, tokens * picks * dim, 1.0);
            let parts = Output::Parts {
                shared: up(&out),
                gates: Gates::Made(up(&gates)),
                picked: up(&picked),
            };
            for (at, value) in out.iter_mut().enumerate() {
                let (token, column) = (at / dim, at % dim);
                let rows = picked[token * picks * dim..][..picks * dim].chunks_exact(dim);
                *value = *value * gates[token] + rows.map(|row| row[column]).sum::<f32>();
            }
            parts
        }
    };
    let mut want = streams.clone();
    for (at, value) in want.iter_mut().enumerate() {
        let (token, copy) = (at / (copies * dim), at / dim % copies);
        #[allow(clippy::cast_precision_loss)]
        let weight = 2.0 * sigmoid(projected[token * stride + rank + copy] / copies as f32);
        *value += out[token * dim + at % dim] * weight;
    }
    let mut joined = Streams {
        rows: up(&streams),
        write: Some(Waiting {
            out: waiting,
            injections: Injections::after(rank, up(&projected)),
        }),
        begun: None,
        tapped: None,
    };
    let read = |streams: &mut Streams| {
        let read = model.read_on(streams, hyper, forms, None).unwrap();
        [read.x.floats(), &*read.injections.rows].map(|rows| bits(&gpu.download(rows).unwrap()))
    };
    let got = read(&mut joined);
    let written = gpu.download(&joined.rows).unwrap();
    assert_close(&written, &want, 1e-5, "streams after the write");
    let what = format!("{tokens} tokens, {picks:?} picks");
    assert!(joined.write.is_none(), "{what}: the write is taken");
    assert!(got == read(&mut up(&written).into()), "{what}: the read");
}

/// Steps that go by a plan, their layers captured where none of their experts moves, give the logits of steps
/// with every expert on the card but for rounding, which tips a near tie among experts now and then.
#[test]
fn steps_by_a_plan_give_the_logits_of_steps_with_every_expert_on_the_card() {
    const STEPS: usize = 20;
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(STEPS));
    for gpu in one_card() {
        let one = slice::from_ref(&gpu);
        let whole = among(&gguf, one, false, EVERY, 0);
        // Few experts on the card, or as many as let a layer start whole there.
        for experts in [4, 8] {
            let mut part = among(&gguf, one, false, experts, 6);
            // Without memory lent, where every expert would lie.
            leave_room(&mut part, 1, STEPS);
            let places = part.places();
            let mut sequence = part.sequence();
            let timed = places.on_trial(|| {
                tokens.chunks(1).any(|token| {
                    (part.forward_each(token, &mut sequence, Needs::All)).unwrap();
                    places.logits_given(Some(Instant::now()));
                    places.steps_are_timed()
                })
            });
            assert!(timed, "steps time every part");
            places.time_links().unwrap();
            places.answers();
            let mut sequences = [&part, &whole].map(Model::sequence);
            let (mut off, mut planned) = (Vec::new(), 0);
            for token in tokens.chunks(1) {
                let [by_plan, with_all] = &mut sequences;
                let got = part.forward(token, by_plan).unwrap();
                let want = whole.forward(token, with_all).unwrap();
                places.logits_given(Some(Instant::now()));
                planned += usize::from(places.by_plan());
                let length = |values: &mut dyn Iterator<Item = f32>| {
                    values.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
                };
                let apart = length(&mut got.iter().zip(&want).map(|(got, want)| got - want));
                off.push(apart / length(&mut want.iter().copied()));
            }
            off.sort_by(f64::total_cmp);
            let what = format!("{experts} on the card");
            assert_eq!(planned, STEPS, "{what}: steps by a plan");
            assert!(off[STEPS / 2] < 0.03, "{what}: off by {}", off[STEPS / 2]);
        }
    }
}

/// Passes of a token that time every part know them all after a few, wherever the experts lie and whether
/// the layers are captured or queued.
#[test]
fn a_few_passes_that_time_every_part_know_them_all() {
    const FEW: usize = 16;
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(FEW));
    for gpu in one_card() {
        for (experts, captures) in [(EVERY, true), (4, true), (4, false), (0, true)] {
            gpu.set_captures(captures);
            let model = among(&gguf, slice::from_ref(&gpu), false, experts, 0);
            (model.places()).on_trial(|| each(&model, &tokens, &[1; FEW]));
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
    for gpu in one_card() {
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

/// The experts that a text picks move forward among the places of two cards, long and short passes alike,
/// and the logits stay those of the experts all on the GPU.
#[test]
fn experts_follow_the_text() {
    let gguf = tiny(FLOATS, VOCAB);
    let tokens = text(TOKENS);
    for gpus in several_of_each_architecture::<2>().take(1) {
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

/// A conversation that outgrows its room beside experts in memory lent to them gets the logits it gets
/// with all of them on the GPU for good, and they stay there.
#[test]
fn a_conversation_grows_beside_the_loan() {
    let (gguf, tokens) = (tiny(FLOATS, VOCAB), text(1050));
    let chunks = [&[1, 1019][..], &[8; 3], &[1; 6]].concat();
    for gpu in one_card() {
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
    for gpu in one_card() {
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

/// A prompt longer than a pass takes leaves the logits, all a sequence keeps and the drafts of passes that leave nothing out.
#[test]
fn a_long_prompt_is_read_in_even_passes() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in one_card() {
        let mut model = Model::load(&gguf, std::slice::from_ref(&*gpu), true, None).unwrap();
        let most = shorten(&mut model);
        for more in [40, 3] {
            let tokens = text(most + more + 1);
            let (&next, prompt) = tokens.split_last().unwrap();
            let (mut even, mut each) = (model.sequence(), model.sequence());
            let whole = model.forward(prompt, &mut even).unwrap();
            let (first, last) = prompt.split_at(prompt.len().div_ceil(2));
            model.forward(first, &mut each).unwrap();
            let cut = model.forward(last, &mut each).unwrap();
            assert!(bits(&whole) == bits(&cut), "the same logits");
            assert_eq!(each.next(), position(prompt.len()));
            let [(kept, drafts), (want, wanted)] = [&mut even, &mut each].map(|sequence| {
                let saved = sequence.save(Some(model.gpu())).unwrap();
                let (drafts, _) = model.draft(sequence, next, FEW - 1, &WHOLE).unwrap();
                (parts(&saved).to_vec(), drafted(&drafts))
            });
            let differ = (0..want.len()).filter(|&part| kept.get(part) != want.get(part));
            assert_eq!(differ.collect::<Vec<_>>(), [0; 0], "the parts that differ");
            assert_eq!(drafts, wanted, "the drafts");
        }
    }
}

/// Without a next-token layer, a prompt's passes before the last leave out the last layer's experts,
/// and the logits are those of passes that run them.
#[test]
fn passes_before_a_prompts_last_leave_out_the_last_layers_experts() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in one_card() {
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
    for gpu in one_card() {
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
    on_one(|model| {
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
                .draft(&mut drafting, tokens[at], reads, &WHOLE)
                .unwrap();
            let (same, _) = model
                .draft(&mut kept_only, tokens[at], reads, &WHOLE)
                .unwrap();
            assert_eq!(drafts.len(), reads, "{what}");
            assert_eq!(drafted(&drafts), drafted(&same), "{what}");
            // The text's tokens as far as they are kept, then drafts that the text passes over.
            let mut fed = tokens[at..=at + kept].to_vec();
            let passed = drafts[kept..]
                .iter()
                .map(|d| id((d.token.0 as usize + 1) % VOCAB));
            fed.extend(passed);
            let rows = model.forward_each(&fed, &mut drafting, Needs::All).unwrap();
            got.extend(rows.into_iter().take(1 + kept).flat_map(Logits::into_all));
            at += 1 + kept;
            assert!(model.cut(&mut drafting, position(at)).unwrap(), "{what}");
            assert_eq!(drafting.next(), position(at), "{what}");
            model
                .forward_each(&tokens[at - 1 - kept..at], &mut kept_only, Needs::All)
                .unwrap();
        }
        assert!(at > prompt + 30, "steps through most of the text");
        assert!(bits(&got) == bits(&want[..got.len()]), "the same logits");
    });
}

/// Decoded with the layer's drafts, some of which the sampler picks, each token gets the logits it gets without
/// drafts.
#[test]
fn decoding_with_drafts_gives_the_logits_of_plain_decoding() {
    on_one(|model| {
        let tokens = text(TOKENS);
        let (mut plain, mut sequence) = (model.sequence(), model.sequence());
        let mut drafting =
            Drafting::new(NextToken, Chooser::Always(Plan::Count(3)), model.context());
        let want = model.forward(&tokens[..11], &mut plain).unwrap();
        let got = drafting.read(model, &mut sequence, &tokens[..11]).unwrap();
        assert_eq!(bits(&got), bits(&want));
        for (step, token) in tokens[11..].iter().enumerate() {
            let ahead = drafting.ahead().first().filter(|_| step % 3 != 0);
            let token = *ahead.unwrap_or(token);
            let want = model.forward(&[token], &mut plain).unwrap();
            let got = drafting.next(model, &mut sequence, token, Phase::Answer, Needs::All, None);
            assert!(bits(got.unwrap().all()) == bits(&want), "step {step}");
        }
        let counts = drafting.counts();
        assert!(
            counts.kept > 0 && counts.kept < counts.drafted,
            "{counts:?}"
        );
    });
}

/// Passes of a few tokens taken back one after another, without a draft in between, leave the
/// next-token layer drafting as after the tokens kept alone.
#[test]
fn passes_taken_back_without_drafts_leave_the_drafts_of_the_tokens_kept() {
    on_one(|model| {
        let tokens = text(TOKENS);
        let drafts = |sequence: &mut Sequence, token| {
            let (drafts, _) = model.draft(sequence, token, FEW - 1, &WHOLE).unwrap();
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

/// A sequence marked where its last pass was cut goes back there, and reads on as one that read the
/// tokens kept alone.
#[test]
fn a_mark_after_a_cut_holds_the_tokens_kept_alone() {
    on_one(|model| {
        let tokens = text(30);
        let (mut marked, mut straight) = (model.sequence(), model.sequence());
        read(model, &mut marked, &tokens[..5], &[5]);
        assert!(model.cut(&mut marked, position(2)).unwrap());
        model.settle_states(&mut marked).unwrap();
        marked.mark(Some(model.gpu())).unwrap();
        read(model, &mut marked, &tokens[2..20], &[3, 15]);
        let back = marked.rewind(Some(model.gpu()), position(2)).unwrap();
        assert_eq!(back, Some(position(2)));
        read(model, &mut straight, &tokens[..2], &[2]);
        let rest =
            |sequence: &mut Sequence| bits(&read(model, sequence, &tokens[2..], &[4, 1, 23]));
        assert!(rest(&mut marked) == rest(&mut straight), "the same logits");
    });
}

/// A sequence is cut only after a token of its last pass of a few, or where it ends, and else stays
/// as it is.
#[test]
fn a_sequence_is_cut_inside_its_last_pass_alone() {
    on_one(|model| {
        let tokens = text(9);
        let mut sequence = model.sequence();
        read(model, &mut sequence, &tokens[..4], &[4]);
        model.draft(&mut sequence, tokens[4], 1, &WHOLE).unwrap();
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
    on_one(|model| {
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
    let check = |model: &Model| {
        let tokens = text(TOKENS);
        let detour: Vec<TokenId> = (tokens.iter().rev().copied()).take(30).collect();
        let rest = |sequence: &mut Sequence| {
            let at = sequence.next().0 as usize;
            let logits = read(model, sequence, &tokens[at..at + 20], &[12, 1, 3, 4]);
            let (drafts, _) = model
                .draft(sequence, tokens[at + 20], FEW - 1, &WHOLE)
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
            while (marked
                .save_piece(Some(model.gpu()), Bytes(1 << 12))
                .unwrap())
            .is_some()
            {}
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
    };
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in one_card() {
        for kept in [Precision::Halves, Precision::Bytes] {
            check(&keeping(&gguf, &gpu, kept));
        }
    }
}

/// Keys and values kept in 8 bits give nearly all tokens logits near those of f16, and a token among
/// a few those it gets alone, bit for bit, past a sequence's first room for rows too.
#[test]
fn keys_and_values_in_8_bits_give_logits_near_those_of_f16() {
    let (gguf, tokens) = (tiny(LEVELS, VOCAB), text(1036));
    let few = [1000, 20, 8, 8];
    let alone: Vec<usize> = few[..2].iter().copied().chain([1; 16]).collect();
    for gpu in own_of_each_architecture() {
        let [halves, bytes] =
            [Precision::Halves, Precision::Bytes].map(|kept| keeping(&gguf, &gpu, kept));
        let (want, got) = (each(&halves, &tokens, &few), each(&bytes, &tokens, &few));
        let what = format!("{:?}", gpu.architecture());
        assert!(
            bits(&got) == bits(&each(&bytes, &tokens, &alone)),
            "{what}: alone"
        );
        assert!(got != want, "{what}: in 8 bits");
        // Other rounding may turn a token's picks of experts, which moves its logits further.
        let near = |(got, want): &(&[f32], &[f32])| {
            let mut pairs = got.iter().zip(*want);
            pairs.all(|(g, w)| (g - w).abs() <= STEPS * w.abs().max(1.0))
        };
        let rows = got.chunks(VOCAB).zip(want.chunks(VOCAB));
        let count = rows.filter(near).count();
        assert!(
            count * 20 >= tokens.len() * 19,
            "{what}: {count} tokens near"
        );
    }
}

/// Reading a prompt runs experts of every layer but the next-token layer, which keeps what its later reads
/// need of the tokens.
#[test]
fn a_prompt_runs_no_experts_of_the_next_token_layer() {
    on_one(|model| {
        let _ = model.places().take_picks();
        (model.forward(&text(TOKENS), &mut model.sequence())).unwrap();
        let picks = model.places().take_picks();
        let ran = |layer: &Vec<Picks>| layer.iter().any(|picks| picks.0 > 0);
        let (next, trunk) = picks.split_last().unwrap();
        assert!(trunk.iter().all(ran), "{picks:?}");
        assert!(!ran(next), "{next:?}");
    });
}

/// However few tokens passed since the last draft, the next is that of a layer that read each of them
/// for a draft of its own, but for the rounding of the products of more rows.
#[test]
fn a_draft_after_several_tokens_is_the_one_after_each_alone() {
    on_one(|model| {
        let tokens = text(TOKENS + 1);
        let drafts = |chunks: &[usize]| {
            let (mut sequence, mut at) = (model.sequence(), 0);
            let after = |&chunk: &usize| {
                read(model, &mut sequence, &tokens[at..at + chunk], &[chunk]);
                at += chunk;
                let drafts = model.draft(&mut sequence, tokens[at], 1, &WHOLE);
                (at, drafts.unwrap().0[0])
            };
            chunks.iter().map(after).collect::<Vec<_>>()
        };
        let alone = drafts(&[1; TOKENS]);
        for chunks in [
            &[8, 8, 8, 8, 8, 8, 8, 2, 2][..],
            &[3, 5, 2, 7, 8, 6, 4, 8, 8, 8, 1],
        ] {
            for (at, draft) in drafts(chunks) {
                let (_, want) = alone[at - 1];
                let what = format!("{chunks:?}, after {at}: {draft:?}, {want:?} alone");
                assert_eq!(draft.token, want.token, "{what}");
                assert!((draft.chance / want.chance - 1.0).abs() < HALVES, "{what}");
            }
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
                .draft(&mut sequence, tokens[3], FEW - 1, &WHOLE)
                .unwrap();
            drafted(&drafts)
        };
        let want = drafts(&[1; 44]);
        assert_eq!(drafts(&[8, 8, 8, 8, 8, 4]), want);
        let may = |token: TokenId| (token.0 as usize) < FIRST_IDS || later.contains(&token);
        assert!(want.iter().all(|(token, _)| may(*token)), "{want:?}");
    });
}

/// A LoRA that changes a tensor other than as a matrix to multiply with is refused by its name.
#[test]
fn a_lora_the_model_cannot_take_on_is_refused_by_the_tensor() {
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    for own in one_card() {
        let gpu: &Gpu = &own;
        for name in ["token_embd.weight", "blk.0.ffn_up_exps.weight"] {
            let (lora, _) = adapted(&gguf, 1, |tensor| tensor == name);
            let loras = Loras::open(&[lora], ARCHITECTURE).unwrap();
            let places = Places::new([gpu], Settings::default()).unwrap();
            let model = Model::load_among(&gguf, Some(&loras), config.clone(), Drafted::No, places);
            let error = model.map(drop).unwrap_err().to_string();
            let fault = format!("changes {name}, which yas cannot change");
            assert!(error.contains(&fault), "{error}, not {fault}");
        }
    }
}
