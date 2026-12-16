use super::Trial;
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::model::draft::decode::Ring;
use crate::deepseek41::model::draft::{DraftCounts, Drafter, Drafting, Verify};
use crate::payoff::Phase;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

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

/// The position of the token after `tokens` tokens.
fn position(tokens: usize) -> Position {
    Position(u32::try_from(tokens).unwrap())
}

/// What a test's sampler picks for a place of an answer.
#[derive(Clone, Copy, Debug)]
enum Pick {
    /// The next draft read ahead, or without one the token.
    Draft(u32),
    /// The first draft a step read for the place, or without one the token.
    Late(u32),
    /// The token, or the one after it when it is the next draft read ahead.
    Other(u32),
    /// The token.
    Token(u32),
}

fn picks(vocab: u32) -> impl Strategy<Value = Vec<Pick>> {
    let pick = prop_oneof![
        3 => (0..vocab).prop_map(Pick::Draft),
        1 => (0..vocab).prop_map(Pick::Late),
        2 => (0..vocab).prop_map(Pick::Other),
    ];
    vec(pick, 1..7)
}

fn verify() -> impl Strategy<Value = Verify> {
    prop_oneof![
        (0..=5_usize).prop_map(Verify::Fixed),
        (0.0..1.0_f32).prop_map(Verify::Sure),
        // A gate that asks for no drafts kept stays open: decoding drafts at each step.
        (0.0..1.0_f32).prop_map(|sure| Verify::Gated { least: 0.0, sure }),
    ]
}

/// Decodes `picks` after `prompt` with `drafter`'s drafts as `verify` reads them; gives the tokens
/// picked and what the decoding counted.
fn decoded(
    model: &Model,
    drafter: &Drafter,
    verify: Verify,
    prompt: &[TokenId],
    picks: &[Pick],
) -> (Vec<TokenId>, DraftCounts) {
    let vocab = u32::try_from(model.vocab()).unwrap();
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, verify, CONTEXT);
    drafting.read(drafter, model, &mut sequence, prompt);
    let mut answer = Vec::new();
    // The first draft a step read for each place of the answer.
    let mut firsts: Vec<Option<TokenId>> = Vec::new();
    for (place, pick) in picks.iter().enumerate() {
        let ahead = drafting.ahead().first().copied();
        let first = firsts.get(place).copied().flatten();
        let token = match *pick {
            Pick::Draft(token) => ahead.unwrap_or(TokenId(token)),
            Pick::Late(token) => first.unwrap_or(TokenId(token)),
            Pick::Other(token) if ahead == Some(TokenId(token)) => TokenId((token + 1) % vocab),
            Pick::Other(token) | Pick::Token(token) => TokenId(token),
        };
        let before = drafting.counts().steps;
        drafting.next(drafter, model, &mut sequence, token, Phase::Answer);
        if drafting.counts().steps > before {
            for (i, draft) in drafting.ahead().iter().enumerate() {
                let at = place + 1 + i;
                firsts.resize(firsts.len().max(at + 1), None);
                firsts[at].get_or_insert(*draft);
            }
        }
        answer.push(token);
    }
    (answer, drafting.counts())
}

/// A drafting at rest that read `tokens`, in chunks its ring keeps whole, with room for `room`.
fn rested(model: &Model, drafter: &Drafter, tokens: &[TokenId], room: usize) -> Drafting {
    let mut sequence = model.sequence();
    let mut drafting = Drafting::new(drafter, Verify::Fixed(0), CONTEXT);
    drafting.rest(TokenCount(u32::try_from(room).unwrap()));
    for chunk in tokens.chunks(drafter.reads(usize::MAX)) {
        drafting.read(drafter, model, &mut sequence, chunk);
    }
    drafting
}

/// Runs `trial` over `ring` to its end; gives what it came to and the slices it took.
fn run(trial: &mut Trial, drafter: &Drafter, model: &Model, ring: &Ring) -> (DraftCounts, usize) {
    let mut slices = 1;
    while trial.slice(drafter, model, ring) {
        slices += 1;
    }
    (trial.counts(), slices)
}

/// Decodes `picks` after `prompt` with the drafts, reads the same tokens at rest, and asserts a
/// trial over that ring, from the prompt's end, comes to what the decoding counted in a slice a
/// step. Gives the counts.
fn counts_as_decoded(
    model: &Model,
    drafter: &Drafter,
    verify: Verify,
    prompt: &[TokenId],
    picks: &[Pick],
) -> Result<DraftCounts, TestCaseError> {
    let (answer, want) = decoded(model, drafter, verify, prompt, picks);
    let read = [prompt, &answer[..]].concat();
    let drafting = rested(model, drafter, &read, read.len());
    let ring = drafting.ring().expect("a ring at rest");
    let mut trial = Trial::new(drafter, verify, ring, position(prompt.len()));
    let (got, slices) = run(&mut trial, drafter, model, ring);
    prop_assert_eq!(got, want);
    prop_assert_eq!(slices, want.steps, "a step a slice");
    Ok(got)
}

/// Whatever the prompt's length, the rule and the tokens picked after the prompt, a trial over
/// the ring of a drafting at rest comes to what decoding the same tokens with the drafts counted:
/// its steps, the drafts read and those kept. The cases vary what moves a step on: drafts kept,
/// passed over or met again after a miss, under rules that read none, some or all of a block,
/// after prompts shorter and longer than a window.
#[test]
fn a_trial_counts_what_decoding_with_the_drafts_counted() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(4), |(
        verify in verify(),
        prompt in 1..8_usize,
        picks in picks(vocab),
    )| {
        counts_as_decoded(&model, &drafter, verify, &tokens[..prompt], &picks)?;
    });
}

/// A step keeps the drafts it read up to the first the tokens passed over: a draft met again
/// after a miss is not kept. A block the tokens followed is kept whole, and the step after it
/// takes one slice.
#[test]
fn a_step_keeps_its_drafts_up_to_the_first_passed_over() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let block = drafter.settings().block;
    // The first step's first draft is passed over and its second met after; the third step's
    // drafts are all kept, and the token after them starts a fourth.
    let picks = [Pick::Other(17), Pick::Other(6), Pick::Late(7)];
    let picks = [&picks[..], &[Pick::Draft(8); 5]].concat();
    let whole = Verify::Fixed(block);
    let counts = counts_as_decoded(&model, &drafter, whole, &tokens[..4], &picks).unwrap();
    let want = DraftCounts {
        steps: 4,
        read: 4,
        drafted: 4 * block,
        kept: block,
    };
    assert_eq!(counts, want);
}

/// A step keeps no draft past those its rule reads, though the tokens followed the block: the
/// tokens that follow a block read whole, decoded by a rule that reads two drafts of a block.
#[test]
fn a_step_keeps_no_draft_past_those_its_rule_reads() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let prompt = &tokens()[..2];
    let block = drafter.settings().block;
    let followed = [&[Pick::Other(5)][..], &vec![Pick::Draft(8); block]].concat();
    let (answer, whole) = decoded(&model, &drafter, Verify::Fixed(block), prompt, &followed);
    assert_eq!(whole.kept, block, "the block the tokens follow");
    let picks: Vec<Pick> = answer.iter().map(|token| Pick::Token(token.0)).collect();
    let counts = counts_as_decoded(&model, &drafter, Verify::Fixed(2), prompt, &picks).unwrap();
    assert!(
        counts.steps >= 2,
        "a step after the two drafts read: {counts:?}"
    );
}

/// Under a rule that reads no drafts a step drafts after each token in turn, the last too, and
/// reads none; a prompt longer than a window fills the windows with its last tokens.
#[test]
fn a_trial_drafts_after_each_token_no_draft_follows() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = tokens();
    let prompt = drafter.reads(usize::MAX) + 3;
    let picks = [Pick::Other(3), Pick::Other(4)];
    let none = Verify::Fixed(0);
    let counts = counts_as_decoded(&model, &drafter, none, &tokens[..prompt], &picks).unwrap();
    let want = DraftCounts {
        steps: 2,
        ..DraftCounts::default()
    };
    assert_eq!(counts, want);
}

/// A trial over a ring that lost the sequence's first tokens drafts from full windows alone: its
/// first step is after the first token with a window's tokens before it in the ring, and from
/// there it counts what a trial over the whole sequence counts. Over the whole sequence the first
/// step is after the first token that follows another.
#[test]
fn a_trial_begins_where_its_ring_fills_the_windows() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let tokens = &tokens()[..11];
    let window = drafter.reads(usize::MAX);
    let (lost, verify) = (3, Verify::Fixed(2));
    let mut drafting = rested(&model, &drafter, tokens, tokens.len());
    let ring = drafting.ring().unwrap();
    let [mut start, mut second] =
        [0, 1].map(|from| Trial::new(&drafter, verify, ring, position(from)));
    let second = run(&mut second, &drafter, &model, ring);
    assert_eq!(run(&mut start, &drafter, &model, ring), second);
    let mut whole = Trial::new(&drafter, verify, ring, position(lost + window));
    let whole = run(&mut whole, &drafter, &model, ring);
    assert!(
        second.0.steps > whole.0.steps,
        "steps from the sequence's start"
    );
    drafting.rest(TokenCount(u32::try_from(tokens.len() - lost).unwrap()));
    let ring = drafting.ring().unwrap();
    assert_eq!(ring.rows()[0].at, position(lost), "the ring's first token");
    let mut short = Trial::new(&drafter, verify, ring, position(2));
    assert_eq!(run(&mut short, &drafter, &model, ring), whole);
    assert!(whole.0.steps > 0, "steps after the windows filled");
}

/// A slice hands the windows a step's tokens at most, the token drafted after and a block: a
/// drafter whose block is shorter than its window takes the tokens before its first step in more
/// slices than one, and drafts in the slice that hands over the last of them.
#[test]
fn a_slice_hands_the_windows_a_steps_tokens_at_most() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, mut drafter) = tiny(&tiny_model, &draft_model);
    drafter.settings.block = 2;
    let window = drafter.reads(usize::MAX);
    assert!(window > drafter.settings.block + 1, "tokens for two slices");
    let tokens = &tokens()[..window + 2];
    let drafting = rested(&model, &drafter, tokens, tokens.len());
    let ring = drafting.ring().unwrap();
    let mut trial = Trial::new(&drafter, Verify::Fixed(0), ring, position(window));
    assert!(trial.slice(&drafter, &model, ring));
    assert_eq!(trial.counts().steps, 0, "the windows lack a token");
    assert!(trial.slice(&drafter, &model, ring));
    assert_eq!(trial.counts().steps, 1, "the first step");
    assert!(!trial.slice(&drafter, &model, ring));
    assert_eq!(
        trial.counts().steps,
        2,
        "the step after the ring's last token"
    );
    assert!(!trial.slice(&drafter, &model, ring));
    assert_eq!(trial.counts().steps, 2, "no token left");
}

/// A trial ends where its ring lacks a token it needs: a ring that lost tokens the windows have
/// yet to take, and the ring of a drafter that reads no rows, which holds none.
#[test]
fn a_trial_ends_where_its_ring_lacks_a_token() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, mut spark) = tiny(&tiny_model, &draft_model);
    spark.settings.block = 2;
    let window = spark.reads(usize::MAX);
    let tokens = tokens();
    let mut drafting = rested(&model, &spark, &tokens[..window + 2], window + 2);
    let ring = drafting.ring().unwrap();
    let mut trial = Trial::new(&spark, Verify::Fixed(0), ring, position(window));
    assert!(trial.slice(&spark, &model, ring));
    drafting.rest(TokenCount(2));
    let ring = drafting.ring().unwrap();
    assert!(!trial.slice(&spark, &model, ring));
    assert_eq!(trial.counts(), DraftCounts::default());
    let fly_model = Reference::open("dfly2-draft.gguf");
    let fly = drafter(&tiny_model, &fly_model, &model);
    let drafting = rested(&model, &fly, &tokens[..2], 2);
    let ring = drafting.ring().unwrap();
    assert!(ring.rows().is_empty(), "no rows handed out");
    let mut trial = Trial::new(&fly, Verify::Fixed(2), ring, position(1));
    assert!(!trial.slice(&fly, &model, ring));
    assert_eq!(trial.counts(), DraftCounts::default());
}
