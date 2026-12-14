use super::{DraftCounts, Drafting, LATEST, PROBE, Verify};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::model::draft::Drafter;
use crate::tokens::{TokenCount, TokenId};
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
            let got = drafting.next(drafter, &model, &mut sequence, token);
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
        (0..8)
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
        (&spark, Verify::Fixed(5)),
        (&spark, Verify::Sure(0.2)),
        (&fly, Verify::Sure(0.2)),
    ];
    for (drafter, verify) in rules {
        let mut sequence = model.sequence();
        let mut drafting = Drafting::new(drafter, verify, CONTEXT);
        let first = drafting.read(drafter, &model, &mut sequence, prompt);
        let next = &mut |token| drafting.next(drafter, &model, &mut sequence, token);
        let kind = drafter.settings().kind;
        assert_eq!(answer(next, first), want, "{kind:?} {verify:?}");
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
    drafting.next(&drafter, &model, &mut sequence, tokens[4]);
    let drafts = drafting.ahead().to_vec();
    assert_eq!(drafts.len(), 3, "the drafts the rule takes");
    assert_eq!(sequence.next().0, 8, "read with the token in one pass");
    drafting.next(&drafter, &model, &mut sequence, drafts[0]);
    assert_eq!(drafting.ahead(), &drafts[1..]);
    let counts = DraftCounts {
        steps: 1,
        drafted: 3,
        kept: 1,
    };
    assert_eq!(drafting.counts(), counts);
    let other = TokenId((drafts[1].0 + 1) % u32::try_from(model.vocab()).unwrap());
    drafting.next(&drafter, &model, &mut sequence, other);
    assert_eq!(
        drafting.counts().steps,
        2,
        "a pick off the drafts starts a step"
    );
    assert_eq!(drafting.counts().kept, 1);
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
    drafting.next(&drafter, &model, &mut sequence, tokens[4]);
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
        drafting.next(&drafter, &model, &mut sequence, token);
        steps.push(!drafting.ahead().is_empty());
    }
    let resting = [vec![false; PROBE - 1], vec![true]].concat();
    let want = [vec![true; usize::from(LATEST)], resting.clone(), resting].concat();
    assert_eq!(steps, want, "whether each step drafted");
}

/// Taken back with the sequence to a mark, either kind of drafter drafts as after a read that
/// stopped there.
#[test]
fn what_the_drafter_keeps_goes_back_with_the_sequence() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, spark) = tiny(&tiny_model, &draft_model);
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    for drafter in [&spark, &fly] {
        goes_back_with_the_sequence(&model, drafter);
    }
}

/// Asserts `drafter` drafts after going back to a mark as after a read that stopped there.
fn goes_back_with_the_sequence(model: &Model, drafter: &Drafter) {
    let tokens = tokens();
    let mut straight = model.sequence();
    let mut want = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    want.read(drafter, model, &mut straight, &tokens[..6]);
    let logits = want.next(drafter, model, &mut straight, tokens[6]);
    assert!(!want.ahead().is_empty(), "drafts after a read");
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, Verify::Fixed(5), CONTEXT);
    drafting.read(drafter, model, &mut sequence, &tokens[..6]);
    model.mark(&mut sequence).unwrap();
    let marked = sequence.next();
    drafting.mark(marked);
    for token in &tokens[6..10] {
        drafting.next(drafter, model, &mut sequence, *token);
    }
    drafting.settle(model, &mut sequence);
    let back = model.rewind(&mut sequence, marked).unwrap().unwrap();
    drafting.rewind(drafter, back);
    let got = drafting.next(drafter, model, &mut sequence, tokens[6]);
    assert_eq!(drafting.ahead(), want.ahead(), "the same drafts");
    assert_eq!(bits(&got), bits(&logits));
}
