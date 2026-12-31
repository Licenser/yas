use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::model::draft::{DraftMemory, Drafter, Drafting};
use crate::deepseek41::model::tests::one_card;
use crate::gpu::Gpu;
use crate::logits::Needs;
use crate::payoff::{Chooser, Phase, Plan};
use crate::tokens::{Position, TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;

/// Room for a test's tokens and the drafts ahead of them.
const CONTEXT: TokenCount = TokenCount(64);

/// The tiny model and its drafter.
fn tiny<'a>(tiny: &'a Reference, draft: &'a Reference) -> (Model<'a>, Drafter<'a>) {
    let config = tiny.config();
    let model = Model::load(tiny.gguf(), config.clone(), &[], CONTEXT, None);
    let model = model.unwrap();
    let drafter = drafter(tiny, draft, &model);
    (model, drafter)
}

/// The drafter in `draft` for the tiny `model`.
fn drafter<'a>(tiny: &Reference, draft: &'a Reference, model: &Model) -> Drafter<'a> {
    let config = tiny.config();
    let drafter = Drafter::load(draft.gguf(), &config, model.vocab(), None);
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

fn plan() -> impl Strategy<Value = Plan> {
    prop_oneof![
        (0..=6_usize).prop_map(Plan::Count),
        (0.0..1.0_f32).prop_map(|read| Plan::Chances { read, make: 0.0 }),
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
        plan in plan(),
        prompt in 1..8_usize,
        choices in vec((any::<bool>(), 0..vocab), 1..8),
        after in 0..vocab,
    )| {
        let (mut plain, mut sequence) = (model.sequence(), model.sequence());
        let drafter = if flies { &fly } else { &spark };
        let mut drafting = Drafting::new(drafter, Chooser::Always(plan), CONTEXT);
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
            let got = drafting.next(&model, &mut sequence, token, Phase::Answer, Needs::All, None);
            let got = got.unwrap().into_all();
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
    let sure = Plan::Chances {
        read: 0.2,
        make: 0.0,
    };
    let choosers = [
        (&spark, Chooser::Always(Plan::Count(5))),
        (&spark, Chooser::Always(sure.clone())),
        (&spark, Chooser::default()),
        (&fly, Chooser::Always(sure)),
        (&fly, Chooser::default()),
    ];
    for (drafter, chooser) in choosers {
        let told = format!("{chooser:?}");
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(drafter, chooser, CONTEXT);
        let first = drafting.read(&model, &mut sequence, prompt).unwrap();
        let next = &mut |token| {
            let logits = drafting.next(
                &model,
                &mut sequence,
                token,
                Phase::Answer,
                Needs::All,
                None,
            );
            logits.unwrap().into_all()
        };
        let kind = drafter.settings().kind;
        assert_eq!(answer(next, first), want, "{kind:?} {told}");
    }
}

/// The `DSpark` drafter in `draft` for the tiny `model`, its dense weights on `gpu`.
fn on_card<'a>(tiny: &Reference, draft: &'a Reference, model: &Model, gpu: &'a Gpu) -> Drafter<'a> {
    let config = tiny.config();
    Drafter::load(draft.gguf(), &config, model.vocab(), Some(gpu)).unwrap()
}

/// Of steps with drafts kept and refused a drafter keeps what one keeps that read each token alone,
/// also once its windows' rings went round: their next blocks have the same bits.
#[test]
fn a_drafter_keeps_nothing_of_refused_drafts() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let vocab = u32::try_from(model.vocab()).unwrap();
    let mut read = tokens()[..5].to_vec();
    let started = |plan| {
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(&spark, Chooser::Always(plan), CONTEXT);
        drafting.read(&model, &mut sequence, &read).unwrap();
        (sequence, drafting)
    };
    let (mut sequence, mut drafting) = started(Plan::Count(5));
    let (mut plain, mut alone) = started(Plan::Count(0));
    let mut kept = 0;
    for step in 0..24 {
        // Three steps of five go on with the first draft.
        let draft = drafting.ahead().first().filter(|_| step % 5 < 3);
        kept += usize::from(draft.is_some());
        let token = draft.copied().unwrap_or(TokenId((31 * step + 3) % vocab));
        for (drafting, sequence) in [(&mut drafting, &mut sequence), (&mut alone, &mut plain)] {
            let next = drafting.next(&model, sequence, token, Phase::Answer, Needs::All, None);
            next.unwrap();
        }
        read.push(token);
        let mut straight = model.sequence();
        model.forward(&read, &mut straight);
        let block = |memory: &mut DraftMemory| {
            let draft = spark.draft_next(&model, &straight, TokenId(step), memory, &WHOLE);
            let draft = draft.expect("a block after a read");
            (draft.tokens.clone(), bits(&draft.logits()))
        };
        let got = block(&mut drafting.memory);
        assert_eq!(got, block(&mut alone.memory), "step {step}");
    }
    assert!((1..24).contains(&kept), "drafts kept and refused");
}

/// Taken back with the sequence to a mark, either kind of drafter drafts as after a read that
/// stopped there, in memory or on a card.
#[test]
fn what_the_drafter_keeps_goes_back_with_the_sequence() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    for drafter in [&spark, &fly] {
        goes_back_with_the_sequence(&model, drafter);
    }
    for gpu in one_card() {
        let on_card = on_card(&tiny_model, &draft_model, &model, &gpu);
        goes_back_with_the_sequence(&model, &on_card);
    }
}

/// A drafting on a card drafts from its copy in host memory, as that of a conversation that left
/// the GPU, as it did when copied, where it stood and from its mark.
#[test]
fn a_copy_of_a_drafting_drafts_as_its_original() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, _) = tiny(&tiny_model, &draft_model);
    for gpu in one_card() {
        let drafter = on_card(&tiny_model, &draft_model, &model, &gpu);
        let tokens = tokens();
        // The plain sequence a block is drafted after, up to `read` tokens.
        let block = |read: usize, memory: &mut DraftMemory| {
            let mut sequence = model.sequence();
            model.forward(&tokens[..read], &mut sequence);
            let draft = drafter.draft_next(&model, &sequence, tokens[read], memory, &WHOLE);
            let draft = draft.expect("a block after a read");
            (draft.tokens.clone(), bits(&draft.logits()))
        };
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(&drafter, Chooser::Always(Plan::Count(0)), CONTEXT);
        drafting.read(&model, &mut sequence, &tokens[..6]).unwrap();
        drafting.mark().unwrap();
        let marked = block(6, &mut drafting.memory);
        for token in &tokens[6..9] {
            drafting
                .next(
                    &model,
                    &mut sequence,
                    *token,
                    Phase::Answer,
                    Needs::All,
                    None,
                )
                .unwrap();
        }
        let latest = block(9, &mut drafting.memory);
        let saved = drafting.save().unwrap();
        assert!(saved.bytes().0 > 0, "what the copy takes");
        for token in &tokens[9..12] {
            drafting
                .next(
                    &model,
                    &mut sequence,
                    *token,
                    Phase::Answer,
                    Needs::All,
                    None,
                )
                .unwrap();
        }
        let mut copy = saved.restore().unwrap();
        assert_eq!(block(9, &mut copy.memory), latest);
        copy.rewind(Position(6));
        assert_eq!(block(6, &mut copy.memory), marked);
    }
}

/// Asserts `drafter` drafts after going back to a mark as after a read that stopped there.
fn goes_back_with_the_sequence(model: &Model, drafter: &Drafter) {
    let tokens = tokens();
    let mut straight = model.sequence();
    let mut want = Drafting::new(drafter, Chooser::Always(Plan::Count(5)), CONTEXT);
    want.read(model, &mut straight, &tokens[..6]).unwrap();
    let logits = want
        .next(
            model,
            &mut straight,
            tokens[6],
            Phase::Answer,
            Needs::All,
            None,
        )
        .unwrap();
    assert!(!want.ahead().is_empty(), "drafts after a read");
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, Chooser::Always(Plan::Count(5)), CONTEXT);
    drafting.read(model, &mut sequence, &tokens[..6]).unwrap();
    sequence.mark(model.gpu()).unwrap();
    let marked = sequence.next();
    drafting.mark().unwrap();
    for token in &tokens[6..10] {
        drafting
            .next(
                model,
                &mut sequence,
                *token,
                Phase::Answer,
                Needs::All,
                None,
            )
            .unwrap();
    }
    drafting.settle(model, &mut sequence).unwrap();
    let back = sequence.rewind(model.gpu(), marked).unwrap().unwrap();
    drafting.rewind(back);
    let got = drafting
        .next(
            model,
            &mut sequence,
            tokens[6],
            Phase::Answer,
            Needs::All,
            None,
        )
        .unwrap();
    assert_eq!(drafting.ahead(), want.ahead(), "the same drafts");
    assert_eq!(bits(got.all()), bits(logits.all()));
}
