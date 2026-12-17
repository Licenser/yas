use super::{FEW, FIRST_IDS, Model, PASS, Sequence};
use crate::drafting::{Drafting, Verify};
use crate::experts::PlaceId;
use crate::experts::limits::PREFETCH_TOKENS;
use crate::experts::places::{Places, Settings};
use crate::fixture::assert_close;
use crate::gguf::Gguf;
use crate::gpu::{Bytes, Gpu, MATRIX_ALIGN, own_of_each_architecture};
use crate::payoff::{Phase, Plan};
use crate::qwen4::draft::NextToken;
use crate::qwen4::fixture::{FLOATS, Kinds, LEVELS, LONG_VOCAB, VOCAB, tiny};
use crate::rows::Likeliest;
use crate::sequence::MARKS;
use crate::tokens::{Position, TokenId};
use std::slice;
use std::sync::{LazyLock, Mutex, PoisonError};

/// Tokens of most tests: enough for the attention layers to pick among their blocks of rows and
/// for a long call of the delta nets.
const TOKENS: usize = 60;

/// The experts of each of the made model's layers.
const EXPERTS: usize = 8;

/// How far logits lie apart, relative to the larger of 1 and their size, that another order of the
/// same sums gives: keys, values and long calls of the delta nets round to f16.
const HALVES: f32 = 2e-3;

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

/// A made model on a GPU of each architecture, all of it with its next-token layer.
type Models = Vec<Mutex<Model<'static>>>;

/// The models of [`tiny`] with `kinds` and `vocab` on GPUs of their own.
fn models(kinds: Kinds, vocab: usize) -> Models {
    let gguf = Box::leak(Box::new(tiny(kinds, vocab)));
    let load = |gpu| {
        let gpus = slice::from_ref(Box::leak(Box::new(gpu)));
        Mutex::new(Model::load(gguf, gpus, true, None).unwrap())
    };
    own_of_each_architecture().map(load).collect()
}

/// The models the tests share, one test at a time, as a model has its GPU for itself.
static SHORT: LazyLock<Models> = LazyLock::new(|| models(LEVELS, VOCAB));

/// Runs `check` with each of `models` in turn.
fn on_each(models: &Models, check: impl Fn(&Model)) {
    for model in models {
        let model = model.lock().unwrap_or_else(PoisonError::into_inner);
        println!("on {:?}", model.gpu.architecture());
        check(&model);
    }
}

/// However few tokens a pass takes, each of them gets the logits it gets alone, bit for bit, also
/// where a sequence grows past its first room for rows; and a pass captured into graphs gives
/// those of its work queued directly.
#[test]
fn a_few_tokens_at_once_get_the_logits_each_gets_alone() {
    on_each(&SHORT, |model| {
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

/// The trunk of the model of `gguf` among `gpus`, each with room for `experts` experts beside the
/// page tables of the others, `ram` of them in memory too.
fn among<'a>(gguf: &'a Gguf, gpus: &'a [Gpu], experts: usize, ram: usize) -> Model<'a> {
    let matrices = gguf.tensors().filter(|(name, _)| name.contains("_exps."));
    let sizes = matrices.map(|(_, tensor)| tensor.bytes.len() / EXPERTS);
    let expert = 3 * sizes.max().unwrap().next_multiple_of(MATRIX_ALIGN);
    let settings = Settings {
        card: Bytes(experts * expert + expert / 2),
        ram: Some(Bytes(ram * expert)),
        ..Settings::default()
    };
    Model::load_among(gguf, false, Places::new(gpus, settings).unwrap()).unwrap()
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

/// Passes of a few tokens whose experts are all on the GPU, in a type whose picks the host reads
/// first, give the logits they give where no pass is captured.
#[test]
fn passes_the_host_has_a_part_in_give_their_logits_where_others_are_captured() {
    on_each(&models(FLOATS, VOCAB), |model| {
        let (tokens, chunks) = (text(20), [1, 3, 8, 1, 7]);
        let got = each(model, &tokens, &chunks);
        model.gpu.set_captures(false);
        let queued = each(model, &tokens, &chunks);
        model.gpu.set_captures(true);
        assert!(bits(&got) == bits(&queued), "the same logits");
    });
}

/// A prompt read in one pass, in several and token by token gives the same logits within the
/// rounding of its sums, wherever its experts lie: on the GPU, on it but for one, on two GPUs and in
/// memory, or all in memory.
#[test]
fn a_prompt_gives_the_same_logits_in_any_passes_and_places() {
    let gguf = tiny(FLOATS, VOCAB);
    let tokens = text(TOKENS);
    for gpu in own_of_each_architecture() {
        let second = Gpu::new(gpu.ordinal()).unwrap();
        let gpus = [gpu, second];
        let mut alone = None;
        for (cards, room, lie) in LIES {
            let model = among(&gguf, &gpus[..cards], room, 0);
            assert_eq!(counts(&model, cards + 1), lie[..=cards]);
            let what = format!(
                "{:?}, {lie:?} experts in the places",
                gpus[0].architecture()
            );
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

/// With matrices that the GPU multiplies in int8 and picks among by itself, a prompt's first token
/// gets the logits it gets with every expert on the GPU, within the order of the sums, and where the
/// host runs some within its own rounding to int8; the tokens after it grow these apart.
#[test]
fn a_token_gets_the_same_logits_wherever_its_experts_lie() {
    let gguf = tiny(LEVELS, VOCAB);
    let tokens = text(FEW);
    for gpu in own_of_each_architecture() {
        let second = Gpu::new(gpu.ordinal()).unwrap();
        let gpus = [gpu, second];
        let mut alone = None;
        for (cards, room, lie) in LIES {
            for count in [1, FEW] {
                let model = among(&gguf, &gpus[..cards], room, 0);
                let mut got = each(&model, &tokens[..count], &[count]);
                got.truncate(VOCAB);
                let want = alone.get_or_insert_with(|| got.clone());
                let norm = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>().sqrt();
                let apart: Vec<f32> = got.iter().zip(&*want).map(|(g, w)| g - w).collect();
                let bound = if lie[cards] > 0 { 0.03 } else { 1e-6 };
                let off = norm(&apart) / norm(want);
                assert!(off <= bound, "{:?}, {lie:?} {count} tokens: {off}", gpus[0]);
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
    for gpu in own_of_each_architecture() {
        let second = Gpu::new(gpu.ordinal()).unwrap();
        let gpus = [gpu, second];
        let want = each(&among(&gguf, &gpus[..1], EVERY, 0), &tokens, &[10; 6]);
        let model = among(&gguf, &gpus, EVERY / 3, 4);
        let lie = model.places().places();
        for chunks in [&[1; TOKENS][..], &[8, 8, 8, 8, 8, 8, 8, 4]] {
            let got = each(&model, &tokens, chunks);
            assert_close(&got, &want, HALVES, &format!("{:?} {chunks:?}", gpus[0]));
        }
        assert_ne!(model.places().places(), lie, "the experts stayed");
        // The memory of long passes holds copies beside those in slots.
        assert!(counts(&model, 1)[0] >= EVERY / 3, "{:?}", gpus[0]);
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
    for gpu in own_of_each_architecture() {
        let gpus = [Gpu::new(gpu.ordinal()).unwrap(), gpu];
        for count in [1, 2] {
            let model = among(&gguf, &gpus[..count], EXPERTS + 1, 2);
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

/// A prompt longer than a pass takes is read in passes of [`PASS`].
#[test]
fn a_long_prompt_is_read_in_passes() {
    on_each(&SHORT, |model| {
        let tokens = text(PASS + 40);
        let whole = model.forward(&tokens, &mut model.sequence()).unwrap();
        let mut sequence = model.sequence();
        model.forward(&tokens[..PASS], &mut sequence).unwrap();
        let cut = model.forward(&tokens[PASS..], &mut sequence).unwrap();
        assert!(bits(&whole) == bits(&cut), "the same logits");
        assert_eq!(sequence.next(), position(tokens.len()));
        // The rest of a prompt may be as short as a step.
        let tokens = &tokens[..PASS + 3];
        let whole = model.forward(tokens, &mut model.sequence()).unwrap();
        let mut sequence = model.sequence();
        model.forward(&tokens[..PASS], &mut sequence).unwrap();
        let cut = model.forward(&tokens[PASS..], &mut sequence).unwrap();
        assert!(bits(&whole) == bits(&cut), "the same logits");
    });
}

/// Steps that read drafts after a token and take back those past the tokens kept give each token
/// the logits it gets without drafts, and draft as a sequence that never read what was taken back.
#[test]
fn a_sequence_that_takes_back_its_drafts_goes_on_as_one_that_never_read_them() {
    on_each(&SHORT, |model| {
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
    on_each(&SHORT, |model| {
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
    on_each(&SHORT, |model| {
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
    on_each(&SHORT, |model| {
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
    on_each(&SHORT, |model| {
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
    on_each(&SHORT, |model| {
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
    on_each(&models(LEVELS, LONG_VOCAB), |model| {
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
