use super::{DraftCounts, Drafting, LATEST, PROBE, Ring, Verify};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::draft::{Card, DraftMemory, Drafter};
use crate::deepseek41::model::{Model, Rows, Sequence};
use crate::gpu::Gpu;
use crate::payoff::{Phase, Plan, Rule, Step};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::time::Duration;

/// Room for a test's tokens and the drafts ahead of them.
const CONTEXT: TokenCount = TokenCount(64);

/// The tiny model and its drafter.
fn tiny<'a>(tiny: &'a Reference, draft: &'a Reference) -> (Model<'a>, Drafter<'a>) {
    let config = tiny.config();
    let model = Model::load(
        tiny.gguf(),
        config.clone(),
        &[],
        Readers::default(),
        CONTEXT,
        None,
    );
    let model = model.unwrap();
    let drafter = drafter(tiny, draft, &model);
    (model, drafter)
}

/// The drafter in `draft` for the tiny `model`.
fn drafter<'a>(tiny: &Reference, draft: &'a Reference, model: &Model) -> Drafter<'a> {
    let config = tiny.config();
    let drafter = Drafter::load(
        draft.gguf(),
        &config,
        model.vocab(),
        Readers::default(),
        None,
    );
    drafter.unwrap()
}

/// The reference's tokens.
fn tokens() -> Vec<TokenId> {
    let ids = Reference::open("model.gguf")
        .ints("model.tokens")
        .into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// A plan that reads a block to its end.
const WHOLE: Plan = Plan::Count(usize::MAX);

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().copied().map(f32::to_bits).collect()
}

/// The token of the highest logit, the first of equals.
fn best(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, logit) in logits.iter().enumerate() {
        if *logit > logits[best] {
            best = i;
        }
    }
    TokenId(u32::try_from(best).unwrap())
}

fn verify() -> impl Strategy<Value = Verify> {
    prop_oneof![
        (0..=6_usize).prop_map(Verify::Fixed),
        (0.0..1.0_f32).prop_map(Verify::Sure),
        (0.0..6.0_f32, 0.0..1.0_f32).prop_map(|(least, sure)| Verify::Gated { least, sure }),
    ]
}

/// Whatever tokens follow a prompt, the drafts among them or not, decoding with either kind of
/// drafts serves plain decoding's logits bit for bit, and settled it goes on as a sequence that
/// never read the drafts.
#[test]
fn decoding_with_drafts_serves_the_logits_of_plain_decoding() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(8), |(
        flies in any::<bool>(),
        verify in verify(),
        prompt in 1..8_usize,
        choices in vec((any::<bool>(), 0..vocab), 1..8),
        after in 0..vocab,
    )| {
        let (mut plain, mut sequence) = (model.sequence(), model.sequence());
        let drafter = if flies { &fly } else { &spark };
        let mut drafting = Drafting::new(drafter, verify, CONTEXT);
        let want = model.forward(&tokens[..prompt], &mut plain);
        let got = drafting.read(drafter, &model, &mut sequence, &tokens[..prompt]);
        prop_assert_eq!(bits(&got), bits(&want));
        // Each choice feeds the first draft ahead, when it takes one and there is one, or its token.
        for (take, token) in choices {
            let token = match drafting.ahead().first() {
                Some(draft) if take => *draft,
                _ => TokenId(token),
            };
            let want = model.forward(&[token], &mut plain);
            let got = drafting.next(drafter, &model, &mut sequence, token, Phase::Answer);
            prop_assert_eq!(bits(&got), bits(&want), "after {:?}", token);
        }
        drafting.settle(&model, &mut sequence);
        prop_assert_eq!(sequence.next(), plain.next());
        let want = model.forward(&[TokenId(after)], &mut plain);
        let got = model.forward(&[TokenId(after)], &mut sequence);
        prop_assert_eq!(bits(&got), bits(&want));
    });
}

/// Greedy answers decoded with drafts of either kind are plain greedy answers, whichever drafts
/// each step reads.
#[test]
fn greedy_answers_with_drafts_are_plain_greedy_answers() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let prompt = &tokens()[..5];
    let answer = |next: &mut dyn FnMut(TokenId) -> Vec<f32>, mut logits: Vec<f32>| {
        (0..16)
            .map(|_| {
                let token = best(&logits);
                logits = next(token);
                token
            })
            .collect::<Vec<_>>()
    };
    let mut plain = model.sequence();
    let first = model.forward(prompt, &mut plain);
    let want = answer(&mut |token| model.forward(&[token], &mut plain), first);
    let rules = [
        (&spark, Rule::Set(Verify::Fixed(5))),
        (&spark, Rule::Set(Verify::Sure(0.2))),
        (&spark, Rule::Tuned),
        (&fly, Rule::Set(Verify::Sure(0.2))),
        (&fly, Rule::Tuned),
    ];
    for (drafter, rule) in rules {
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(drafter, rule, CONTEXT);
        let first = drafting.read(drafter, &model, &mut sequence, prompt);
        let next = &mut |token| drafting.next(drafter, &model, &mut sequence, token, Phase::Answer);
        let kind = drafter.settings().kind;
        assert_eq!(answer(next, first), want, "{kind:?} {rule:?}");
    }
}

/// A step reads the token the sampler picked and the drafts the rule takes in one pass, serves
/// the logits after the drafts the sampler then picks from that pass, and counts them.
#[test]
fn a_step_serves_the_drafts_the_sampler_picks_from_its_pass() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
    drafting.next(&drafter, &model, &mut sequence, tokens[4], Phase::Answer);
    let drafts = drafting.ahead().to_vec();
    assert_eq!(drafts.len(), 3, "the drafts the rule takes");
    assert_eq!(sequence.next().0, 8, "read with the token in one pass");
    drafting.next(&drafter, &model, &mut sequence, drafts[0], Phase::Answer);
    assert_eq!(drafting.ahead(), &drafts[1..]);
    let counts = DraftCounts {
        steps: 1,
        read: 1,
        drafted: 3,
        kept: 1,
    };
    assert_eq!(drafting.counts(), counts);
    let other = TokenId((drafts[1].0 + 1) % u32::try_from(model.vocab()).unwrap());
    drafting.next(&drafter, &model, &mut sequence, other, Phase::Answer);
    assert_eq!(
        drafting.counts().steps,
        2,
        "a pick off the drafts starts a step"
    );
    assert_eq!(drafting.counts().kept, 1);
}

/// A step that read drafts adds one to the steps that read drafts, however many it read; under a
/// rule that reads none every step is counted and none of them read drafts.
#[test]
fn a_step_that_read_drafts_counts_once() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let (tokens, vocab) = (tokens(), u32::try_from(model.vocab()).unwrap());
    let block = drafter.settings().block;
    for (drafts, read) in [(0, 0), (block, 3)] {
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(&drafter, Verify::Fixed(drafts), CONTEXT);
        drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
        for token in &tokens[4..7] {
            // Every pick is off the drafts: each starts a step.
            let token = match drafting.ahead().first() {
                Some(draft) => TokenId((draft.0 + 1) % vocab),
                None => *token,
            };
            drafting.next(&drafter, &model, &mut sequence, token, Phase::Answer);
        }
        let counts = drafting.counts();
        let got = (counts.steps, counts.read, counts.drafted);
        assert_eq!(got, (3, read, read * drafts), "{drafts} drafts a step");
    }
}

/// Whatever the rule and the picks, the steps counted as reading drafts are those that left
/// drafts ahead, and the drafts counted are those they left: a step's drafts stay ahead until the
/// sampler picks them, so right after a step the drafts ahead are those its pass read.
#[test]
fn the_steps_that_read_drafts_are_those_that_left_drafts_ahead() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(4), |(
        verify in verify(),
        prompt in 1..8_usize,
        choices in vec((any::<bool>(), 0..vocab), 1..8),
    )| {
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(&drafter, verify, CONTEXT);
        drafting.read(&drafter, &model, &mut sequence, &tokens[..prompt]);
        let (mut read, mut drafts) = (0, 0);
        for (take, token) in choices {
            let token = match drafting.ahead().first() {
                Some(draft) if take => *draft,
                _ => TokenId(token),
            };
            let steps = drafting.counts().steps;
            drafting.next(&drafter, &model, &mut sequence, token, Phase::Answer);
            if drafting.counts().steps > steps {
                read += usize::from(!drafting.ahead().is_empty());
                drafts += drafting.ahead().len();
            }
        }
        let counts = drafting.counts();
        prop_assert_eq!((counts.read, counts.drafted), (read, drafts));
    });
}

/// Drafts stop short of the context's end.
#[test]
fn drafts_stay_within_the_context() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let context = TokenCount(7);
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(5), context);
    drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
    drafting.next(&drafter, &model, &mut sequence, tokens[4], Phase::Answer);
    assert_eq!(
        drafting.ahead().len(),
        2,
        "two drafts after the token at position 4"
    );
    assert_eq!(sequence.next().0, 7);
}

/// A rule reads as `fixed:<drafts>`, `sure:<chance from 0 to 1>` or `gated:<drafts kept>:<chance>`.
#[test]
fn rules_read_from_their_names() {
    assert_eq!("fixed:3".parse::<Verify>().unwrap(), Verify::Fixed(3));
    assert_eq!("sure:0.25".parse::<Verify>().unwrap(), Verify::Sure(0.25));
    let gated = Verify::Gated {
        least: 2.5,
        sure: 0.3,
    };
    assert_eq!("gated:2.5:0.3".parse::<Verify>().unwrap(), gated);
    let wrong = [
        "3",
        "fixed:-1",
        "sure:1.5",
        "sure:x",
        "most:2",
        "gated:2",
        "gated:-1:0.3",
    ];
    for wrong in wrong
        .into_iter()
        .chain(["gated:x:0.3", "gated:2:1.5", "gated:NaN:0.3"])
    {
        assert!(wrong.parse::<Verify>().is_err(), "{wrong}");
    }
}

/// Under a gated rule the drafter drafts while the latest steps that read drafts kept enough of
/// them, and while they did not, at one step in `PROBE`.
#[test]
fn a_gated_rule_drafts_while_drafts_were_kept_and_else_probes() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let (tokens, vocab) = (tokens(), u32::try_from(model.vocab()).unwrap());
    let mut sequence = model.sequence();
    let gated = Verify::Gated {
        least: 0.5,
        sure: 0.0,
    };
    let mut drafting = Drafting::new(&drafter, gated, CONTEXT);
    drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
    let mut steps = Vec::new();
    for step in 0..usize::from(LATEST) + 2 * PROBE {
        // Every pick is off the drafts: no step keeps one.
        let token = match drafting.ahead().first() {
            Some(draft) => TokenId((draft.0 + 1) % vocab),
            None => tokens[step % tokens.len()],
        };
        drafting.next(&drafter, &model, &mut sequence, token, Phase::Answer);
        steps.push(!drafting.ahead().is_empty());
    }
    let resting = [vec![false; PROBE - 1], vec![true]].concat();
    let want = [vec![true; usize::from(LATEST)], resting.clone(), resting].concat();
    assert_eq!(steps, want, "whether each step drafted");
}

/// The `DSpark` drafter in `draft` for the tiny `model`, its dense weights on `gpu`.
fn on_card<'a>(tiny: &Reference, draft: &'a Reference, model: &Model, gpu: &'a Gpu) -> Drafter<'a> {
    let hot = vec![Vec::new(); 3];
    let (card, readers) = (Card { gpu, hot }, Readers::default());
    let drafter = Drafter::load(
        draft.gguf(),
        &tiny.config(),
        model.vocab(),
        readers,
        Some(&card),
    );
    drafter.unwrap()
}

/// Taken back with the sequence to a mark, either kind of drafter drafts as after a read that
/// stopped there, in memory or on a card.
#[test]
fn what_the_drafter_keeps_goes_back_with_the_sequence() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let on_card = on_card(&tiny_model, &draft_model, &model, &gpu);
    for drafter in [&spark, &fly, &on_card] {
        goes_back_with_the_sequence(&model, drafter);
    }
}

/// A copy of a drafting on a card keeps its windows and their marks in host memory, as the copy of
/// a conversation that leaves the GPU, and drafts from them as the drafting did when copied.
#[test]
fn a_copy_of_a_drafting_drafts_from_host_memory_as_its_original() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, _) = tiny(&tiny_model, &draft_model);
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let drafter = on_card(&tiny_model, &draft_model, &model, &gpu);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(0), CONTEXT);
    drafting.read(&drafter, &model, &mut sequence, &tokens[..6]);
    drafting.mark(sequence.next());
    let block = |sequence: &Sequence, memory: &DraftMemory, anchor: usize| {
        let draft = drafter.draft_next(&model, sequence, tokens[anchor], memory, WHOLE);
        let draft = draft.expect("a block after a read");
        (draft.tokens.clone(), bits(&draft.logits()))
    };
    let marked = block(&sequence, &drafting.memory, 6);
    let at_mark = sequence.clone();
    for token in &tokens[6..9] {
        drafting.next(&drafter, &model, &mut sequence, *token, Phase::Answer);
    }
    let latest = block(&sequence, &drafting.memory, 9);
    let mut copy = drafting.clone();
    assert!(!copy.memory.on_gpu() && !copy.marks[0].1.on_gpu());
    assert_eq!(copy.bytes(), drafting.bytes(), "what the copy takes");
    let copied_at = sequence.clone();
    for token in &tokens[9..12] {
        drafting.next(&drafter, &model, &mut sequence, *token, Phase::Answer);
    }
    assert_eq!(block(&copied_at, &copy.memory, 9), latest);
    copy.rewind(&drafter, at_mark.next());
    assert_eq!(block(&at_mark, &copy.memory, 6), marked);
    // Its next step takes the windows back to the card.
    let mut sequence = at_mark;
    copy.next(&drafter, &model, &mut sequence, tokens[6], Phase::Answer);
    assert!(copy.memory.on_gpu());
}

/// Asserts `drafter` drafts after going back to a mark as after a read that stopped there.
fn goes_back_with_the_sequence(model: &Model, drafter: &Drafter) {
    let tokens = tokens();
    let mut straight = model.sequence();
    let mut want = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    want.read(drafter, model, &mut straight, &tokens[..6]);
    let logits = want.next(drafter, model, &mut straight, tokens[6], Phase::Answer);
    assert!(!want.ahead().is_empty(), "drafts after a read");
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    drafting.read(drafter, model, &mut sequence, &tokens[..6]);
    model.mark(&mut sequence).unwrap();
    let marked = sequence.next();
    drafting.mark(marked);
    for token in &tokens[6..10] {
        drafting.next(drafter, model, &mut sequence, *token, Phase::Answer);
    }
    drafting.settle(model, &mut sequence);
    let back = model.rewind(&mut sequence, marked).unwrap().unwrap();
    drafting.rewind(drafter, back);
    let got = drafting.next(drafter, model, &mut sequence, tokens[6], Phase::Answer);
    assert_eq!(drafting.ahead(), want.ahead(), "the same drafts");
    assert_eq!(bits(&got), bits(&logits));
}

/// The logits after each of `tokens` and the row a pass hands `drafter` for each, read at once.
fn passed(model: &Model, drafter: &Drafter, tokens: &[TokenId]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let taps = drafter.taps(tokens.len());
    let tapped = model.forward_tapped(tokens, &mut model.sequence(), Rows::Each, taps);
    let each = |all: &[f32]| match all.len() / tokens.len() {
        0 => vec![Vec::new(); tokens.len()],
        width => all.chunks_exact(width).map(<[f32]>::to_vec).collect(),
    };
    (each(&tapped.logits), each(&tapped.hidden))
}

/// A ring's tokens with their positions, and the bits of their rows.
fn kept(ring: &Ring) -> Vec<(u32, TokenId, Vec<u32>)> {
    let rows = ring.rows().iter();
    rows.map(|row| (row.at.0, row.token, bits(&row.hidden)))
        .collect()
}

/// Whenever a drafting goes to rest, before its prompt or after any step, it serves the model's
/// logits bit for bit, a pass a token, and reads no drafts, though its first pick is a draft read
/// ahead before the rest. Its ring holds the latest tokens read at rest, as many as it has room
/// for, each with the row a pass hands the drafter for it. The cases vary where the ring's
/// bookkeeping can slip: its room and the prompt's length against the window.
#[test]
fn a_resting_drafting_decodes_plainly_and_its_ring_keeps_the_latest_rows() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(8), |(
        flies in any::<bool>(),
        room in 0..9_u32,
        prompt in 1..8_usize,
        choices in vec((any::<bool>(), 0..vocab), 1..8),
        // How many steps draft before the rest begins: none rests before the prompt.
        live in 0..4_usize,
    )| {
        let mut sequence = model.sequence();
        let drafter = if flies { &fly } else { &spark };
        let mut drafting = Drafting::new(drafter, Verify::Fixed(3), CONTEXT);
        let live = live.min(choices.len() - 1);
        if live == 0 {
            drafting.rest(TokenCount(room));
        }
        let mut served = vec![drafting.read(drafter, &model, &mut sequence, &tokens[..prompt])];
        let mut fed = tokens[..prompt].to_vec();
        let (steps, mut before) = (choices.len(), DraftCounts::default());
        for (step, (take, token)) in choices.into_iter().enumerate() {
            if step == live && live > 0 {
                drafting.rest(TokenCount(room));
                before = drafting.counts();
            }
            // A rest's first pick is the draft ahead: a step that drafts serves it from its pass.
            let token = match drafting.ahead().first() {
                Some(draft) if take || step == live => *draft,
                _ => TokenId(token),
            };
            served.push(drafting.next(drafter, &model, &mut sequence, token, Phase::Answer));
            fed.push(token);
            if step >= live {
                prop_assert!(drafting.ahead().is_empty(), "no drafts at rest");
                let read = Position(u32::try_from(fed.len()).unwrap());
                prop_assert_eq!(sequence.next(), read, "a pass of the token alone");
            }
        }
        let (logits, rows) = passed(&model, drafter, &fed);
        for (at, served) in (prompt - 1..).zip(&served) {
            prop_assert_eq!(bits(served), bits(&logits[at]), "after the token at {}", at);
        }
        // The first token read at rest: of a prompt read at rest, the first the drafter reads.
        let first = if live == 0 { prompt - drafter.reads(prompt) } else { prompt + live };
        let holds = if flies { 0 } else { (fed.len() - first).min(room as usize) };
        let want: Vec<_> = (fed.len() - holds..fed.len())
            .map(|at| (u32::try_from(at).unwrap(), fed[at], bits(&rows[at])))
            .collect();
        let ring = drafting.ring().expect("a ring at rest");
        prop_assert_eq!(kept(ring), want);
        let counts = DraftCounts { steps: before.steps + steps - live, ..before };
        prop_assert_eq!(drafting.counts(), counts, "a pass a token at rest");
    });
}

/// A ring asks a pass for the rows of its last tokens, as many as the drafter reads of a chunk and
/// the ring has room for: for none without room, and for none of a drafter that reads no rows.
#[test]
fn a_ring_asks_a_pass_for_the_rows_it_has_room_for() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let window = spark.reads(usize::MAX);
    let asked = |drafter: &Drafter, room: usize, tokens: usize| {
        let mut drafting = Drafting::new(drafter, Verify::Fixed(3), CONTEXT);
        drafting.rest(TokenCount(u32::try_from(room).unwrap()));
        let taps = drafting.ring().unwrap().taps(drafter, tokens);
        (taps.tokens, taps.layers.len(), taps.picks.len())
    };
    let layers = spark.taps(1).layers.len();
    assert_eq!(asked(&spark, 0, 1), (0, layers, 0), "no room");
    assert_eq!(asked(&spark, 1, 1), (1, layers, 0), "a step's token");
    assert_eq!(
        asked(&spark, window - 1, window + 2),
        (window - 1, layers, 0)
    );
    assert_eq!(asked(&spark, window + 4, window + 2), (window, layers, 0));
    assert_eq!(asked(&fly, 8, 1), (1, 0, 0), "a drafter that reads no rows");
}

/// Reads `prompt` with drafts, picks `rested` at rest in a ring of `room` tokens, wakes, and
/// asserts the block drafted after `anchor`, with the chance of each draft, is that of a drafting
/// that kept nothing of the tokens before the ring's and read the ring's as a prompt. Gives the
/// block's length.
fn wakes_as_read(
    model: &Model,
    drafter: &Drafter,
    (prompt, rested): (&[TokenId], &[TokenId]),
    room: usize,
    anchor: TokenId,
) -> Result<usize, TestCaseError> {
    let verify = Verify::Fixed(3);
    let mut sequence = model.sequence();
    let mut got = Drafting::new(drafter, verify, CONTEXT);
    got.read(drafter, model, &mut sequence, prompt);
    got.rest(TokenCount(u32::try_from(room).unwrap()));
    for token in rested {
        got.next(drafter, model, &mut sequence, *token, Phase::Answer);
    }
    let kept = got.ring().expect("a ring at rest").rows().len();
    got.wake(drafter);
    prop_assert!(got.ring().is_none());
    let read = [prompt, rested].concat();
    let (before, ring) = read.split_at(read.len() - kept);
    let mut straight = model.sequence();
    let mut want = Drafting::new(drafter, verify, CONTEXT);
    model.forward(before, &mut straight);
    if !ring.is_empty() {
        want.read(drafter, model, &mut straight, ring);
    }
    let block = |sequence: &Sequence, drafting: &Drafting| {
        let draft = drafter.draft_next(model, sequence, anchor, &drafting.memory, WHOLE);
        draft.map(|draft| (draft.tokens, bits(&draft.confidence)))
    };
    let (got, want) = (block(&sequence, &got), block(&straight, &want));
    prop_assert_eq!(&got, &want);
    Ok(got.map_or(0, |(tokens, _)| tokens.len()))
}

/// Whatever a rest's length and room, the windows of a woken drafting hold the ring's tokens and
/// nothing from before the rest: those of a drafting that never rested, when the ring kept the
/// window's tokens. The cases vary what the ring gives back and where in the windows it lies.
#[test]
fn a_woken_drafting_drafts_from_the_tokens_its_ring_kept() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    let window = drafter.reads(usize::MAX);
    proptest!(ProptestConfig::with_cases(6), |(
        prompt in 1..8_usize,
        rested in vec(0..vocab, 1..window + 3),
        room in 0..window + 4,
        anchor in 0..vocab,
    )| {
        let rested: Vec<TokenId> = rested.into_iter().map(TokenId).collect();
        let read = (&tokens[..prompt], &rested[..]);
        let block = wakes_as_read(&model, &drafter, read, room, TokenId(anchor))?;
        prop_assert!(block > 0, "a block from the first step awake");
    });
}

/// A rest shorter than the window leaves the windows of a woken drafting the ring's tokens alone,
/// and a drafter that reads what the pass before handed out has nothing to draft from.
#[test]
fn a_woken_drafting_keeps_nothing_from_before_its_rest() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let tokens = tokens();
    let read = (&tokens[..6], &tokens[6..9]);
    let room = spark.reads(usize::MAX) - 2;
    let block = wakes_as_read(&model, &spark, read, room, tokens[9]);
    assert!(block.unwrap() > 0, "a block from the first step awake");
    let block = wakes_as_read(&model, &fly, read, room, tokens[9]);
    assert_eq!(block.unwrap(), 0, "nothing handed out since the rest");
}

/// A ring goes back with its sequence: it drops the tokens from the place gone back to on, takes
/// those read from there, and a new sequence empties it. A smaller room keeps its latest tokens.
#[test]
fn a_ring_goes_back_with_its_sequence() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    drafting.rest(TokenCount(8));
    drafting.read(&drafter, &model, &mut sequence, &tokens[..3]);
    model.mark(&mut sequence).unwrap();
    let marked = sequence.next();
    drafting.mark(marked);
    for token in &tokens[3..6] {
        drafting.next(&drafter, &model, &mut sequence, *token, Phase::Answer);
    }
    let at = |ring: &Ring| ring.rows().iter().map(|row| row.at.0).collect::<Vec<_>>();
    assert_eq!(at(drafting.ring().unwrap()), [0, 1, 2, 3, 4, 5]);
    let back = model.rewind(&mut sequence, marked).unwrap().unwrap();
    drafting.rewind(&drafter, back);
    assert_eq!(at(drafting.ring().unwrap()), [0, 1, 2]);
    let other = [tokens[7], tokens[6], tokens[8]];
    for token in other {
        drafting.next(&drafter, &model, &mut sequence, token, Phase::Answer);
    }
    let fed = [&tokens[..3], &other[..]].concat();
    let (_, rows) = passed(&model, &drafter, &fed);
    let want: Vec<_> = (0..6)
        .map(|at| (u32::try_from(at).unwrap(), fed[at], bits(&rows[at])))
        .collect();
    assert_eq!(kept(drafting.ring().unwrap()), want);
    drafting.rest(TokenCount(2));
    assert_eq!(at(drafting.ring().unwrap()), [4, 5]);
    drafting.restart(&drafter);
    assert!(drafting.ring().unwrap().rows().is_empty());
}

/// A rest keeps no windows to go back to: gone back to a place marked before the rest or during
/// it, a woken drafting drafts from the windows a drafter starts with.
#[test]
fn a_rest_keeps_no_windows_to_go_back_to() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    // Marks at 3 and at 6, before the rest.
    for chunk in [&tokens[..3], &tokens[3..6]] {
        drafting.read(&drafter, &model, &mut sequence, chunk);
        model.mark(&mut sequence).unwrap();
        drafting.mark(sequence.next());
    }
    drafting.rest(TokenCount(8));
    let back = model.rewind(&mut sequence, Position(3)).unwrap().unwrap();
    drafting.rewind(&drafter, back);
    // Other tokens lead to a mark at 6 again, made during the rest.
    let other = [tokens[8], tokens[7], tokens[6]];
    drafting.read(&drafter, &model, &mut sequence, &other);
    model.mark(&mut sequence).unwrap();
    drafting.mark(sequence.next());
    drafting.next(&drafter, &model, &mut sequence, tokens[9], Phase::Answer);
    drafting.wake(&drafter);
    let back = model.rewind(&mut sequence, Position(6)).unwrap().unwrap();
    assert_eq!(back, Position(6));
    drafting.rewind(&drafter, back);
    drafting.next(&drafter, &model, &mut sequence, tokens[10], Phase::Answer);
    // A drafting that read none of the tokens drafts from the windows a drafter starts with.
    let mut straight = model.sequence();
    model.forward(&[&tokens[..3], &other[..]].concat(), &mut straight);
    let mut fresh = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    fresh.next(&drafter, &model, &mut straight, tokens[10], Phase::Answer);
    assert!(!fresh.ahead().is_empty(), "drafts from empty windows");
    assert_eq!(drafting.ahead(), fresh.ahead());
}

/// A chunk longer than the drafter reads leaves its own latest tokens in the ring: those before
/// them are out of any window, and so are the ring's older tokens.
#[test]
fn a_ring_holds_tokens_at_positions_one_after_another() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let window = drafter.reads(usize::MAX);
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    drafting.rest(TokenCount(16));
    drafting.read(&drafter, &model, &mut sequence, &tokens[..2]);
    drafting.next(&drafter, &model, &mut sequence, tokens[2], Phase::Answer);
    let chunk = &tokens[3..3 + window + 2];
    drafting.read(&drafter, &model, &mut sequence, chunk);
    let fed = &tokens[..3 + chunk.len()];
    let (_, rows) = passed(&model, &drafter, fed);
    let want: Vec<_> = (fed.len() - window..fed.len())
        .map(|at| (u32::try_from(at).unwrap(), fed[at], bits(&rows[at])))
        .collect();
    assert_eq!(kept(drafting.ring().unwrap()), want);
}

/// The tuned rule learns from the steps of one drafting what the next one, a clone, starts with:
/// after enough steps without drafts both draft.
#[test]
fn a_tuned_rule_is_learned_from_the_steps_of_every_clone() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let first = Drafting::new(&drafter, Rule::Tuned, CONTEXT);
    let next = first.clone();
    let mut reads = Vec::new();
    for mut drafting in [first, next] {
        let mut sequence = model.sequence();
        drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
        for token in &tokens[4..8] {
            drafting.next(&drafter, &model, &mut sequence, *token, Phase::Answer);
            reads.push(!drafting.ahead().is_empty());
        }
    }
    assert_eq!(
        reads[..4],
        [false; 4],
        "the costs of steps without drafts first"
    );
    assert!(reads[4..].contains(&true), "{reads:?}");
}

/// Waking starts a gated rule anew: a drafter whose drafts were not kept drafts again after a rest.
#[test]
fn a_woken_drafting_weighs_its_drafts_anew() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let mut sequence = model.sequence();
    let gated = Verify::Gated {
        least: 0.5,
        sure: 0.0,
    };
    let mut drafting = Drafting::new(&drafter, gated, CONTEXT);
    drafting.read(&drafter, &model, &mut sequence, &tokens[..4]);
    // The latest steps kept none of their drafts, so the rule stops the drafter.
    for _ in 0..LATEST {
        let step = Step {
            chances: Some(&[0.5]),
            read: 1,
            kept: 0,
            time: Duration::ZERO,
            further: Duration::ZERO,
        };
        drafting.chooser.push(Phase::Answer, step);
    }
    drafting.next(&drafter, &model, &mut sequence, tokens[4], Phase::Answer);
    assert!(drafting.ahead().is_empty(), "no drafts kept, none read");
    drafting.rest(TokenCount(8));
    drafting.next(&drafter, &model, &mut sequence, tokens[5], Phase::Answer);
    drafting.wake(&drafter);
    drafting.next(&drafter, &model, &mut sequence, tokens[6], Phase::Answer);
    assert!(!drafting.ahead().is_empty(), "drafts again once awake");
}
