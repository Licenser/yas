use super::{FEW, Model, Sequence};
use crate::attention::kept::Precision;
use crate::experts::Picks;
use crate::experts::places::{Places, Settings};
use crate::fixture::assert_close;
use crate::gpu::{Bytes, Own, own_of_each_architecture, several_of_each_architecture};
use crate::logits::{Logits, Needs};
use crate::lora::Loras;
use crate::lora::fixture::adapted;
use crate::model_files::ModelFiles;
use crate::nemochonk::config::{ARCHITECTURE, Config};
use crate::nemochonk::fixture::{
    EXPERTS, FLOATING, FLOATING_LOGIT, LEVELLED, LEVELLED_LOGIT, VOCAB, among, configured, on_each,
    on_one,
};
use crate::pass::family::{Family, Runs};
use crate::pass::length::SLACK;
use crate::payoff::Plan;
use crate::rows::Likeliest;
use crate::sequence::fixture::parts;
use crate::tokens::{Position, TokenCount, TokenId};
use half::f16;
use std::slice;
use std::time::Instant;
use yas_plan::model::LayerType;

/// Tokens of most tests: enough for the attention layer to pick among their rows.
const TOKENS: usize = 40;

/// How many routed experts the made model has.
const EVERY: usize = 3 * EXPERTS;

/// How far logits lie apart, relative to the larger of 1 and their size, that another order of the
/// same sums gives: long calls of the delta nets round to f16.
const SUMS: f32 = 4e-3;

/// How far logits lie apart, so measured, where keys and values are rounded to 8 bits.
const ROUNDED: f32 = 0.25;

/// `n` tokens of a made-up text.
fn text(n: usize) -> Vec<TokenId> {
    let token = |i: usize| (i * i * 31 + i * 17 + i / 7) % VOCAB;
    (0..n)
        .map(|i| TokenId(u32::try_from(token(i)).unwrap()))
        .collect()
}

/// The logits after each of `tokens` that `sequence` reads in `chunks`.
fn read(model: &Model, sequence: &mut Sequence, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    let (mut logits, mut rest) = (Vec::new(), tokens);
    for &chunk in chunks {
        let (pass, after) = rest.split_at(chunk);
        let rows = model.forward_each(pass, sequence, Needs::All).unwrap();
        logits.extend(rows.into_iter().flat_map(Logits::into_all));
        rest = after;
    }
    assert!(rest.is_empty(), "chunks of all the tokens");
    logits
}

/// [`read`] by a new sequence.
fn each(model: &Model, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    read(model, &mut model.sequence(), tokens, chunks)
}

/// The drafts after `token`, the next of `sequence`: as many as a step reads.
fn drafts_after(model: &Model, sequence: &mut Sequence, token: TokenId) -> Vec<Likeliest> {
    let whole = Plan::Count(usize::MAX);
    let (drafts, _) = model.draft(sequence, token, FEW - 1, &whole).unwrap();
    assert_eq!(drafts.len(), FEW - 1);
    drafts
}

/// The first card, as how layers run, what they keep and how steps go by a plan is the same on any card.
fn one_card() -> impl Iterator<Item = Own> {
    own_of_each_architecture().take(1)
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

/// The drafts that llama.cpp (f863e43, on the CPU) makes after 41 tokens, each with its chance, where
/// the routed experts of the next-token layer have a norm of their own and where they have none.
const DRAFTS: [[(u32, f32); 7]; 2] = [
    [
        (108, 2.550_503e-2),
        (9, 4.102_315e-2),
        (401, 3.074_303e-2),
        (267, 2.121_844e-2),
        (267, 4.250_54e-2),
        (14, 2.647_135e-2),
        (18, 2.594_829e-2),
    ],
    [
        (108, 2.889_918e-2),
        (267, 2.872_195e-2),
        (375, 3.523_583e-2),
        (262, 4.007_956e-2),
        (408, 3.844_174e-2),
        (83, 2.028_21e-2),
        (235, 2.516_746e-2),
    ],
];

/// The logits are those that llama.cpp (f863e43, on the CPU) gives for the same file, where its routers'
/// bias goes to the scores and where it goes to the logits: after one token, after as many as the
/// attention reads whole, and after some that pick among their rows; and so are the drafts after them.
#[test]
fn the_logits_and_drafts_are_those_of_llama_cpp() {
    const AFTER: [usize; 3] = [0, 14, 39];
    let stored = include_bytes!("../testdata/logits.f32");
    let stored: Vec<f32> = (stored.as_chunks().0.iter())
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    let tokens = text(TOKENS + 1);
    for (((space, gguf), want), drafts) in [("score", &*FLOATING), ("logit", &*FLOATING_LOGIT)]
        .into_iter()
        .zip(stored.chunks(AFTER.len() * VOCAB))
        .zip(DRAFTS)
    {
        for gpu in own_of_each_architecture() {
            let model = among(gguf, slice::from_ref(&gpu), true, EVERY, 0);
            let mut sequence = model.sequence();
            let got = read(&model, &mut sequence, &tokens[..TOKENS], &[TOKENS]);
            for (&at, want) in AFTER.iter().zip(want.chunks(VOCAB)) {
                let what = format!("{space}, token {at}");
                assert_close(&got[at * VOCAB..][..VOCAB], want, SUMS, &what);
            }
            let got = drafts_after(&model, &mut sequence, tokens[TOKENS]);
            for (got, (token, chance)) in got.iter().zip(drafts) {
                assert_eq!(got.token, TokenId(token), "{space}: {got:?}");
                assert!((got.chance / chance - 1.0).abs() < 0.01, "{space}: {got:?}");
            }
        }
    }
}

/// However few tokens a pass takes, each of them gets the logits it gets alone, bit for bit, also
/// where a sequence grows past its first room for rows; and a pass captured into graphs gives
/// those of its work queued directly.
#[test]
fn a_few_tokens_at_once_get_the_logits_each_gets_alone() {
    on_each(|model| {
        let tokens = text(TOKENS);
        let alone = each(model, &tokens, &[1; TOKENS]);
        let together = each(model, &tokens, &[3, 5, 2, 7, 8, 6, 8, 1]);
        assert!(bits(&together) == bits(&alone), "together");
        model.gpu.set_captures(false);
        let queued = each(model, &tokens, &[1, 3, 8, 8, 8, 8, 4]);
        assert!(bits(&queued) == bits(&alone), "without graphs");
        model.gpu.set_captures(true);
        // Rows past the first 1,024, which the two readings grow to at different tokens.
        let tokens = text(1036);
        let mut singles = [1; 17];
        singles[0] = 1020;
        let [alone, together] =
            [&singles[..], &[1020, 8, 8]].map(|chunks| bits(&each(model, &tokens, chunks)));
        assert!(alone == together, "growing");
    });
}

/// Ways for the experts to lie: on how many GPUs, with room for how many on each, and the count in
/// each place, those in memory last.
const LIES: [(usize, usize, [usize; 3]); 4] = [
    (1, EVERY, [EVERY, 0, 0]),
    (1, EVERY - 1, [EVERY - 1, 1, 0]),
    (2, EVERY / 3, [EVERY / 3; 3]),
    (1, 0, [0, EVERY, 0]),
];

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
                let drafts = model.draft(&mut sequence, tokens[at], 1, &Plan::Count(1));
                (at, drafts.unwrap().0[0])
            };
            chunks.iter().map(after).collect::<Vec<_>>()
        };
        let alone = drafts(&[1; TOKENS]);
        for chunks in [&[8, 8, 8, 8, 6, 2][..], &[3, 5, 2, 7, 8, 6, 8, 1]] {
            for (at, draft) in drafts(chunks) {
                let (_, want) = alone[at - 1];
                let what = format!("{chunks:?}, after {at}: {draft:?}, {want:?} alone");
                assert_eq!(draft.token, want.token, "{what}");
                assert!((draft.chance / want.chance - 1.0).abs() < SUMS, "{what}");
            }
        }
    });
}

/// How many of `model`'s experts lie in each of `places` places.
fn counts(model: &Model, places: usize) -> Vec<usize> {
    let lie = model.places().places();
    let at = |place| lie.iter().flatten().filter(|at| at.0 == place).count();
    (0..places).map(at).collect()
}

/// A prompt read in one pass and in several gives the logits of one read token by token within the
/// rounding of its sums, wherever its experts lie: on the GPU, on it but for one, on two GPUs and in
/// memory, or all in memory.
#[test]
fn a_prompt_gives_the_same_logits_in_any_passes_and_places() {
    // From the second token on no two rows score alike at the edge of what the attention picks.
    let (gguf, tokens) = (&*FLOATING, text(TOKENS + 1).split_off(1));
    for gpus in several_of_each_architecture::<2>() {
        let mut alone = None;
        for (cards, room, lie) in LIES {
            let model = among(gguf, &gpus[..cards], true, room, 0);
            assert_eq!(counts(&model, cards + 1), lie[..=cards]);
            let what = format!("{lie:?} experts in the places");
            let alone = alone.get_or_insert_with(|| each(&model, &tokens, &[1; TOKENS]));
            for chunks in [&[TOKENS][..], &[12, 1, 27]] {
                let got = each(&model, &tokens, chunks);
                assert_close(&got, alone, SUMS, &format!("{what}, {chunks:?}"));
            }
        }
    }
}

/// With matrices that the GPU multiplies in int8 and picks among by itself, a prompt's first token
/// gets the logits it gets with every expert on the GPU, within the order of the sums, and where the
/// host runs some within its own rounding to int8; the tokens after it grow these apart.
#[test]
fn a_token_gets_the_same_logits_wherever_its_experts_lie() {
    let (gguf, tokens) = (&*LEVELLED, text(FEW));
    for gpus in several_of_each_architecture::<2>() {
        let mut alone = None;
        for (cards, room, lie) in LIES {
            let model = among(gguf, &gpus[..cards], true, room, 0);
            for count in [1, FEW] {
                let mut got = each(&model, &tokens[..count], &[count]);
                got.truncate(VOCAB);
                let want = alone.get_or_insert_with(|| got.clone());
                let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
                let apart: Vec<f32> = got.iter().zip(&*want).map(|(g, w)| g - w).collect();
                let bound = if lie[cards] > 0 { 0.06 } else { 1e-6 };
                let off = norm(&apart) / norm(want);
                assert!(off <= bound, "{lie:?} {count} tokens: {off}");
            }
        }
    }
}

/// What the next-token layer of `model` keeps of the tokens `sequence` read, as numbers: its keys, its values, its index
/// keys and the trunk's rows it has yet to read.
fn kept_for_drafts(model: &Model, sequence: &mut Sequence) -> [Vec<f32>; 4] {
    let saved = sequence.save(Some(model.gpu())).unwrap();
    let halves = |bytes: &Vec<u8>| -> Vec<f32> {
        let values = bytes.as_chunks().0.iter();
        values
            .map(|&half| f16::from_le_bytes(half).to_f32())
            .collect()
    };
    let floats = |bytes: &Vec<u8>| -> Vec<f32> {
        let values = bytes.as_chunks().0.iter();
        values.map(|&float| f32::from_le_bytes(float)).collect()
    };
    let [.., keys, values, index, rows] = parts(&saved) else {
        panic!("the parts of a next-token layer")
    };
    [halves(keys), halves(values), floats(index), floats(rows)]
}

/// A prompt longer than a pass takes is read in even passes, those before the last without the work whose outputs nothing
/// reads, and gives the logits, the rows kept for drafts and the drafts of passes that do all of it.
#[test]
fn a_long_prompt_is_read_in_even_passes() {
    for gpu in one_card() {
        for drafts in [false, true] {
            let mut model = among(&LEVELLED_LOGIT, slice::from_ref(&gpu), drafts, EVERY, 0);
            model.pass = 256;
            let most = model.lengths().longest(0, model.config.context);
            for more in [40, 3] {
                let tokens = text(most + more + 1);
                let (&next, prompt) = tokens.split_last().unwrap();
                let (mut even, mut each) = (model.sequence(), model.sequence());
                let whole = model.forward(prompt, &mut even).unwrap();
                let (first, last) = prompt.split_at(prompt.len().div_ceil(2));
                (model.forward_each(first, &mut each, Needs::All)).unwrap();
                let cut = model.forward(last, &mut each).unwrap();
                assert!(bits(&whole) == bits(&cut), "{more} tokens more");
                assert_eq!(each.next().0 as usize, prompt.len());
                if drafts {
                    let kept = [&mut even, &mut each]
                        .map(|read| kept_for_drafts(&model, read).map(|part| bits(&part)));
                    let same: Vec<bool> = (kept[0].iter().zip(&kept[1]))
                        .map(|(a, b)| a == b)
                        .collect();
                    assert_eq!(same, [true; 4], "{more} tokens more: what the drafts read");
                    let drafts =
                        [&mut even, &mut each].map(|read| drafts_after(&model, read, next));
                    assert_eq!(drafts[0], drafts[1], "{more} tokens more: the drafts");
                }
            }
        }
    }
}

/// A prompt read in several passes gives the logits, the rows kept for drafts and the drafts of one read in a single pass,
/// within the rounding of the sums.
#[test]
fn a_prompt_in_several_passes_is_drafted_after_as_one_in_a_single_pass() {
    for gpu in one_card() {
        let mut config = Config::from_metadata(FLOATING.metadata()).unwrap();
        config.context = 1024;
        // All of them, as rounding decides which of nearly equal ones are picked.
        (config.moe.used, config.indexer.top_k) = (EXPERTS, config.context);
        let mut model = configured(&FLOATING, config, slice::from_ref(&gpu), true, EVERY, 0);
        let single = model.pass;
        let mut longest = |pass| {
            model.pass = pass;
            model.lengths().longest(0, model.config.context)
        };
        let (short, long) = (longest(128), longest(single));
        let tokens = text(2 * short + 41);
        let (&next, prompt) = tokens.split_last().unwrap();
        assert!(prompt.len() <= long, "{} tokens in {long}", prompt.len());
        let [one, several] = [single, 128].map(|pass| {
            model.pass = pass;
            let mut sequence = model.sequence();
            let logits = model.forward(prompt, &mut sequence).unwrap();
            let kept = kept_for_drafts(&model, &mut sequence);
            (logits, kept, drafts_after(&model, &mut sequence, next))
        });
        assert_close(&several.0, &one.0, SUMS, "the logits");
        let parts = ["keys", "values", "index keys", "rows yet to read"];
        for ((part, several), one) in parts.iter().zip(&several.1).zip(&one.1) {
            assert_close(several, one, SUMS, part);
        }
        for (several, one) in several.2.iter().zip(&one.2) {
            assert_eq!(several.token, one.token, "{several:?} for {one:?}");
            assert!(
                (several.chance / one.chance - 1.0).abs() < SUMS,
                "{several:?} for {one:?}"
            );
        }
    }
}

/// Where the GPU has less room, a prompt is read in as few passes as fit beside its rows, and gives the logits it gives where there is room for long ones.
#[test]
fn a_prompt_is_read_in_passes_that_fit_the_room() {
    let (gguf, tokens) = (&*FLOATING, text(TOKENS));
    for gpu in own_of_each_architecture() {
        let mut model = among(gguf, slice::from_ref(&gpu), true, EVERY, 0);
        let want = model.forward(&tokens, &mut model.sequence()).unwrap();
        let pass = model.lengths().pass_bytes(25).0 - SLACK.0;
        model.room = Bytes(pass + model.config.row_bytes(true).0 * 30);
        let first = model.lengths().longest(0, TOKENS);
        assert!((20..TOKENS).contains(&first), "{first} tokens");
        let got = model.forward(&tokens, &mut model.sequence()).unwrap();
        assert_close(&got, &want, SUMS, &format!("{:?}", gpu.architecture()));
        assert!(model.context().0 as usize >= TOKENS);
    }
}

/// A step runs the experts of the trunk's layers once and those of the next-token layer for each draft, and a
/// prompt runs as many of its last tokens through each as its passes do.
#[test]
fn the_layers_run_as_told() {
    for gpu in one_card() {
        for drafts in [false, true] {
            let model = among(&LEVELLED, slice::from_ref(&gpu), drafts, EVERY, 0);
            for tokens in [1, TOKENS] {
                let reaches = model.reaches(false, tokens, 0);
                for (row, block) in model.trunk.blocks.iter().enumerate() {
                    let Runs { steps, reads } = model.runs(row);
                    assert_eq!(steps, LayerType::Once);
                    let experts = reaches[block.mixed.number].experts;
                    assert_eq!(reads.min(TokenCount::of(tokens)), TokenCount::of(experts));
                }
            }
            if drafts {
                let next = model.runs(model.trunk.blocks.len());
                assert_eq!((next.steps, next.reads), (LayerType::Looped, TokenCount(0)));
            }
        }
    }
}

/// Steps that go by a plan give the logits of steps with every expert on the card but for rounding, which
/// tips a near tie among experts now and then.
#[test]
fn steps_by_a_plan_give_the_logits_of_steps_with_every_expert_on_the_card() {
    const STEPS: usize = 20;
    let tokens = text(STEPS);
    for gpu in one_card() {
        let one = slice::from_ref(&gpu);
        let whole = among(&LEVELLED, one, false, EVERY, 0);
        // Few experts on the card, or as many as let a layer start whole there.
        for experts in [4, EXPERTS] {
            let mut part = among(&LEVELLED, one, false, experts, 6);
            // Without memory lent, where every expert would lie.
            let pass = part.lengths().pass_bytes(1).0 - SLACK.0;
            part.room = Bytes(pass + part.config.row_bytes(false).0 * STEPS);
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
                let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
                let apart: Vec<f32> = got.iter().zip(&want).map(|(g, w)| g - w).collect();
                off.push(norm(&apart) / norm(&want));
            }
            off.sort_by(f32::total_cmp);
            let what = format!("{experts} on the card");
            assert_eq!(planned, STEPS, "{what}: steps by a plan");
            assert!(off[STEPS / 2] < 0.06, "{what}: off by {off:?}");
        }
    }
}

/// The model of [`LEVELLED_LOGIT`] on `gpu` alone, its keys and values kept in `kept`.
fn keeping(gpu: &Own, kept: Precision) -> Model<'_> {
    let mut config = Config::from_metadata(LEVELLED_LOGIT.metadata()).unwrap();
    config.kept = kept;
    configured(
        &LEVELLED_LOGIT,
        config,
        slice::from_ref(gpu),
        true,
        EVERY,
        0,
    )
}

/// Keys and values kept in 8 bits give nearly all tokens logits near those of f16, and a token among
/// a few those it gets alone, bit for bit.
#[test]
fn keys_and_values_in_8_bits_give_logits_near_those_of_f16() {
    let tokens = text(TOKENS + 12);
    let few = [TOKENS, FEW, 12 - FEW];
    let alone: Vec<usize> = [TOKENS].into_iter().chain([1; 12]).collect();
    for gpu in own_of_each_architecture() {
        let [want, got] = [Precision::Halves, Precision::Bytes].map(|kept| {
            let model = keeping(&gpu, kept);
            let logits = each(&model, &tokens, &few);
            assert!(
                bits(&logits) == bits(&each(&model, &tokens, &alone)),
                "alone"
            );
            logits
        });
        assert!(got != want, "in 8 bits");
        // Other rounding may turn a token's picks of rows or experts, which moves its logits further.
        let far = |(got, want): (&[f32], &[f32])| {
            let apart = got
                .iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs() / w.abs().max(1.0));
            apart.fold(0.0, f32::max)
        };
        let rows = got.chunks(VOCAB).zip(want.chunks(VOCAB));
        let mut apart: Vec<f32> = rows.map(far).collect();
        apart.sort_by(f32::total_cmp);
        assert!(apart[apart.len() * 3 / 4] <= ROUNDED, "{apart:?}");
    }
}

/// A sequence that went back to a mark, and one saved and restored, read on and draft as one that read
/// only the tokens up to there.
#[test]
fn a_sequence_goes_on_from_a_mark_or_a_copy_as_one_that_read_the_same_tokens() {
    let check = |model: &Model| {
        let tokens = text(TOKENS);
        let (before, after) = tokens.split_at(21);
        let rest = |sequence: &mut Sequence| {
            let logits = read(model, sequence, after, &[12, 1, 6]);
            let drafts = drafts_after(model, sequence, tokens[0]);
            let drafts = drafts.iter().map(|d| (d.token, d.chance.to_bits()));
            (bits(&logits), drafts.collect::<Vec<_>>())
        };
        let new = || {
            let mut sequence = model.sequence();
            read(model, &mut sequence, before, &[18, 3]);
            sequence
        };
        let want = rest(&mut new());
        let mut marked = new();
        marked.mark(Some(model.gpu())).unwrap();
        let saved = marked.save(Some(model.gpu())).unwrap();
        read(model, &mut marked, before, &[2, 19]);
        let at = Position::after(before.len());
        let to = Position::after(before.len() + 20);
        let back = marked.rewind(Some(model.gpu()), to).unwrap();
        assert_eq!(back, Some(at));
        assert!(rest(&mut marked) == want, "gone back");
        let mut copy = model.restore(saved).unwrap();
        assert!(rest(&mut copy) == want, "a copy");
    };
    on_each(check);
    for gpu in one_card() {
        check(&keeping(&gpu, Precision::Bytes));
    }
}

/// Whether the model multiplies with the matrix `name`, other than as a routed expert's.
fn multiplied(name: &str) -> bool {
    let others = ["token_embd", "_exps.", "norm", "conv1d", "hc_", "ssm_a."];
    name.ends_with(".weight") && !others.iter().any(|other| name.contains(other))
}

/// A model with a LoRA gives the logits and the drafts of the model with the LoRA merged into its
/// matrices, in passes of any length.
#[test]
fn a_model_with_a_lora_is_the_model_with_it_merged_in() {
    let (gguf, tokens) = (&*FLOATING, text(TOKENS + 1));
    let (lora, merged) = adapted(gguf, 1, multiplied);
    let loras = Loras::open(&[lora], ARCHITECTURE).unwrap();
    for gpu in own_of_each_architecture() {
        let run = |gguf: &ModelFiles, loras: Option<&Loras>| {
            let config = Config::from_metadata(gguf.metadata()).unwrap();
            let places = Places::new([&*gpu], Settings::default()).unwrap();
            let model = Model::load_among(gguf, loras, config, true, places).unwrap();
            let mut sequence = model.sequence();
            let logits = read(&model, &mut sequence, &tokens[..TOKENS], &[1, 8, 31]);
            let drafts = drafts_after(&model, &mut sequence, tokens[TOKENS]);
            (logits, drafts.iter().map(|d| d.token).collect::<Vec<_>>())
        };
        let (want, drafts) = run(&merged, None);
        let (got, drafted) = run(gguf, Some(&loras));
        let what = format!("{:?}", gpu.architecture());
        assert_close(&got, &want, SUMS, &what);
        assert_eq!(drafted, drafts, "{what}");
        let (plain, _) = run(gguf, None);
        let far = plain.iter().zip(&want).any(|(a, b)| (a - b).abs() > 0.1);
        assert!(far, "{what}: the LoRA changes the logits");
    }
}

/// A LoRA that changes a tensor other than as a matrix to multiply with is refused by its name.
#[test]
fn a_lora_the_model_cannot_take_on_is_refused_by_the_tensor() {
    for name in ["blk.1.ffn_up_exps.weight", "blk.0.hc_attn_mix.weight"] {
        let (lora, _) = adapted(&LEVELLED, 1, |tensor| tensor == name);
        let loras = Loras::open(&[lora], ARCHITECTURE).unwrap();
        for gpu in own_of_each_architecture() {
            let config = Config::from_metadata(LEVELLED.metadata()).unwrap();
            let places = Places::new([&*gpu], Settings::default()).unwrap();
            let model = Model::load_among(&LEVELLED, Some(&loras), config, true, places);
            let error = model.map(drop).unwrap_err().to_string();
            let fault = format!("changes {name}, which yas cannot change");
            assert!(error.contains(&fault), "{error}, not {fault}");
        }
    }
}
