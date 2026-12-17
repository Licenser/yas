use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::draft::Drafting;
use crate::deepseek41::model::draft::{Card, DraftMemory, Drafter};
use crate::deepseek41::model::{Model, Sequence};
use crate::drafting::DraftCounts;
use crate::drafting::Verify;
use crate::gpu::Gpu;
use crate::payoff::{Phase, Plan, Rule};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;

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
        let got = drafting.read(&model, &mut sequence, &tokens[..prompt]).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
        // Each choice feeds the first draft ahead, when it takes one and there is one, or its token.
        for (take, token) in choices {
            let token = match drafting.ahead().first() {
                Some(draft) if take => *draft,
                _ => TokenId(token),
            };
            let want = model.forward(&[token], &mut plain);
            let got = drafting.next(&model, &mut sequence, token, Phase::Answer).unwrap();
            prop_assert_eq!(bits(&got), bits(&want), "after {:?}", token);
        }
        drafting.settle(&model, &mut sequence).unwrap();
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
        let first = drafting.read(&model, &mut sequence, prompt).unwrap();
        let next =
            &mut |token| (drafting.next(&model, &mut sequence, token, Phase::Answer)).unwrap();
        let kind = drafter.settings().kind;
        assert_eq!(answer(next, first), want, "{kind:?} {rule:?}");
    }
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

/// A drafting on a card drafts from its copy in host memory, as that of a conversation that left
/// the GPU, as it did when copied, where it stood and from its mark.
#[test]
fn a_copy_of_a_drafting_drafts_as_its_original() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, _) = tiny(&tiny_model, &draft_model);
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let drafter = on_card(&tiny_model, &draft_model, &model, &gpu);
    let tokens = tokens();
    // The plain sequence a block is drafted after, up to `read` tokens.
    let block = |read: usize, memory: &mut DraftMemory| {
        let mut sequence = model.sequence();
        model.forward(&tokens[..read], &mut sequence);
        let draft = drafter.draft_next(&model, &sequence, tokens[read], memory, WHOLE);
        let draft = draft.expect("a block after a read");
        (draft.tokens.clone(), bits(&draft.logits()))
    };
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(&drafter, Verify::Fixed(0), CONTEXT);
    drafting.read(&model, &mut sequence, &tokens[..6]).unwrap();
    drafting.mark().unwrap();
    let marked = block(6, drafting.memory.as_mut().unwrap());
    for token in &tokens[6..9] {
        drafting
            .next(&model, &mut sequence, *token, Phase::Answer)
            .unwrap();
    }
    let latest = block(9, drafting.memory.as_mut().unwrap());
    let saved = drafting.save().unwrap();
    assert!(saved.bytes().0 > 0, "what the copy takes");
    for token in &tokens[9..12] {
        drafting
            .next(&model, &mut sequence, *token, Phase::Answer)
            .unwrap();
    }
    let mut copy = saved.restore().unwrap();
    assert_eq!(block(9, copy.memory.as_mut().unwrap()), latest);
    copy.rewind(Position(6));
    assert_eq!(block(6, copy.memory.as_mut().unwrap()), marked);
}

/// Asserts `drafter` drafts after going back to a mark as after a read that stopped there.
fn goes_back_with_the_sequence(model: &Model, drafter: &Drafter) {
    let tokens = tokens();
    let mut straight = model.sequence();
    let mut want = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    want.read(model, &mut straight, &tokens[..6]).unwrap();
    let logits = want
        .next(model, &mut straight, tokens[6], Phase::Answer)
        .unwrap();
    assert!(!want.ahead().is_empty(), "drafts after a read");
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    drafting.read(model, &mut sequence, &tokens[..6]).unwrap();
    sequence.mark(model.gpu()).unwrap();
    let marked = sequence.next();
    drafting.mark().unwrap();
    for token in &tokens[6..10] {
        drafting
            .next(model, &mut sequence, *token, Phase::Answer)
            .unwrap();
    }
    drafting.settle(model, &mut sequence).unwrap();
    let back = sequence.rewind(model.gpu(), marked).unwrap().unwrap();
    drafting.rewind(back);
    let got = drafting
        .next(model, &mut sequence, tokens[6], Phase::Answer)
        .unwrap();
    assert_eq!(drafting.ahead(), want.ahead(), "the same drafts");
    assert_eq!(bits(&got), bits(&logits));
}

/// Whenever a drafting goes to rest, before its prompt or after any step, it serves the model's
/// logits bit for bit, a pass a token, and reads no drafts.
#[test]
fn a_resting_drafting_decodes_plainly() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(8), |(
        flies in any::<bool>(),
        prompt in 1..8_usize,
        choices in vec(0..vocab, 1..8),
        // How many steps draft before the rest begins: none rests before the prompt.
        live in 0..4_usize,
    )| {
        let (mut plain, mut sequence) = (model.sequence(), model.sequence());
        let drafter = if flies { &fly } else { &spark };
        let mut drafting = Drafting::new(drafter, Verify::Fixed(3), CONTEXT);
        drafting.rest(live == 0);
        let want = model.forward(&tokens[..prompt], &mut plain);
        let got = drafting.read(&model, &mut sequence, &tokens[..prompt]).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
        for (step, token) in choices.into_iter().map(TokenId).enumerate() {
            if step == live && live > 0 {
                drafting.settle(&model, &mut sequence).unwrap();
                drafting.rest(true);
            }
            let want = model.forward(&[token], &mut plain);
            let before = drafting.counts();
            let got = drafting.next(&model, &mut sequence, token, Phase::Answer).unwrap();
            prop_assert_eq!(bits(&got), bits(&want), "after {:?}", token);
            if step >= live {
                prop_assert_eq!(sequence.next(), plain.next(), "a pass of the token alone");
                let counts = DraftCounts { steps: before.steps + 1, ..before };
                prop_assert_eq!(drafting.counts(), counts, "a pass a token at rest");
            }
        }
    });
}

/// After a rest either kind of drafter drafts from the tokens read since alone, and has nothing of
/// the tokens before to go back to.
#[test]
fn a_drafter_drafts_after_a_rest_from_what_it_reads_since() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let tokens = tokens();
    let (before, since) = (&tokens[..6], &tokens[6..9]);
    for drafter in [&spark, &fly] {
        let block = |sequence: &Sequence, drafting: &mut Drafting| {
            let memory = drafting.memory.as_mut().expect("a drafter that drafts");
            let draft = drafter.draft_next(&model, sequence, tokens[9], memory, WHOLE);
            draft.map(|draft| (draft.tokens, bits(&draft.confidence)))
        };
        let mut sequence = model.sequence();
        let mut woken = Drafting::new(drafter, Verify::Fixed(3), CONTEXT);
        woken.read(&model, &mut sequence, before).unwrap();
        sequence.mark(model.gpu()).unwrap();
        woken.mark().unwrap();
        woken.rest(true);
        woken.mark().unwrap();
        woken.rest(false);
        woken.read(&model, &mut sequence, since).unwrap();

        let mut straight = model.sequence();
        let mut fresh = Drafting::new(drafter, Verify::Fixed(3), CONTEXT);
        model.forward(before, &mut straight);
        fresh.read(&model, &mut straight, since).unwrap();
        let want = block(&straight, &mut fresh);
        assert!(want.is_some(), "drafts after a read");
        assert_eq!(block(&sequence, &mut woken), want);

        let back = sequence.rewind(model.gpu(), Position(6)).unwrap().unwrap();
        woken.rewind(back);
        let mut straight = model.sequence();
        model.forward(before, &mut straight);
        let want = block(
            &straight,
            &mut Drafting::new(drafter, Verify::Fixed(3), CONTEXT),
        );
        assert_eq!(block(&sequence, &mut woken), want);
    }
}
