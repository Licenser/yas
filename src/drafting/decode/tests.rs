use super::{Drafting, Drafts, Made};
use crate::fixture::needed;
use crate::gpu::{Gpu, GpuError};
use crate::grammar::Grammar;
use crate::grammar::fixture::WORDS;
use crate::logits::{Logits, Needs};
use crate::payoff::{Chooser, Phase, Plan, Step};
use crate::sequence::{Parts, Sequence, Walk};
use crate::tokens::{Position, TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;
use yas_plan::drafting::StepCosts;
use yas_plan::units::Seconds;

/// Positions a sequence holds at most.
const CONTEXT: TokenCount = TokenCount(48);

/// Tokens read, as a sequence of the toy model and as its drafter keep them.
struct Read(Vec<TokenId>);

impl Parts for Read {
    type Notes = Vec<TokenId>;

    const BACK: usize = 5;

    fn notes(&self) -> &Vec<TokenId> {
        &self.0
    }

    fn notes_mut(&mut self) -> &mut Vec<TokenId> {
        &mut self.0
    }

    fn walk(&mut self, _: usize, _: &mut Walk) -> Result<(), GpuError> {
        Ok(())
    }
}

/// A sequence that read nothing.
fn unread() -> Sequence<Read> {
    Sequence::new(Read(Vec::new()), CONTEXT)
}

/// The logits after `tokens`, which tell them all.
fn logits(tokens: &[TokenId]) -> Vec<f32> {
    let float = |token: &TokenId| f32::from(u16::try_from(token.0).unwrap());
    tokens.iter().map(float).collect()
}

/// Has `sequence` read `tokens`, and gives the logits after each.
fn pass(sequence: &mut Sequence<Read>, tokens: &[TokenId], back: bool) -> Vec<Vec<f32>> {
    sequence.begin(None, tokens, back).unwrap();
    let each = tokens.iter().map(|token| {
        let read = &mut sequence.parts_mut().0;
        read.push(*token);
        logits(read)
    });
    let each = each.collect();
    sequence.read_to(end(sequence.parts().0.len()));
    each
}

fn end(tokens: usize) -> Position {
    Position(u32::try_from(tokens).unwrap())
}

/// Drafts by the tokens before, this many at the most, and one less than the model reads of them.
#[derive(Clone, Copy, Debug)]
struct Toy {
    drafts: usize,
    /// Whether it is foreseen what steps take: each draft read a hundredth of a step more.
    foreseen: bool,
}

/// The draft after `tokens`, of which the first is the token drafted after.
fn guess(tokens: &[TokenId]) -> TokenId {
    TokenId(tokens.iter().map(|token| token.0).sum::<u32>() % 7)
}

impl Drafts for Toy {
    type Model<'m> = ();
    type Held = Read;
    type Kept = Read;
    type Pass = (Vec<TokenId>, Vec<Vec<f32>>, Needs);

    fn memory(&self) -> Sequence<Read> {
        unread()
    }

    fn gpu(&self) -> Option<&Gpu> {
        None
    }

    fn foreseen(&self, (): &()) -> Option<StepCosts> {
        let line = || StepCosts::line(Seconds(0.01), Seconds(0.0001), Read::BACK - 1);
        self.foreseen.then(line)
    }

    fn read(
        &self,
        (): &(),
        sequence: &mut Sequence<Read>,
        tokens: &[TokenId],
        memory: &mut Sequence<Read>,
    ) -> Result<Vec<f32>, GpuError> {
        memory.parts_mut().0.extend_from_slice(tokens);
        memory.read_to(end(sequence.next().0 as usize + tokens.len()));
        Ok(pass(sequence, tokens, false).pop().unwrap())
    }

    fn draft(
        &self,
        (): &(),
        sequence: &mut Sequence<Read>,
        token: TokenId,
        most: usize,
        plan: &Plan,
        memory: &mut Sequence<Read>,
    ) -> Result<Option<Made>, GpuError> {
        assert!(0 < most && most < Read::BACK, "{plan:?}");
        assert!(sequence.parts().0.ends_with(&memory.parts().0));
        let mut tokens = vec![token];
        for _ in 0..self.drafts {
            tokens.push(guess(&tokens));
        }
        let chances =
            (1..=self.drafts).map(|n| 1.0 / logits(&[TokenId(u32::try_from(n).unwrap())])[0]);
        Ok((self.drafts > 0).then(|| Made {
            chances: chances.collect(),
            tokens: tokens.split_off(1),
            further: Duration::ZERO,
        }))
    }

    fn pass(
        &self,
        (): &(),
        sequence: &mut Sequence<Read>,
        tokens: &[TokenId],
        needs: Needs,
    ) -> Result<Self::Pass, GpuError> {
        Ok((tokens.to_vec(), pass(sequence, tokens, true), needs))
    }

    fn take(
        &self,
        (tokens, logits, needs): &mut Self::Pass,
        row: usize,
        memory: &mut Sequence<Read>,
    ) -> Logits {
        memory.parts_mut().0.push(tokens[row]);
        memory.read_to(end(logits[row].len()));
        needed(&logits[row], *needs)
    }

    fn cut(&self, (): &(), sequence: &mut Sequence<Read>, to: Position) -> Result<bool, GpuError> {
        let Some(kept) = sequence.cut(None, to)? else {
            return Ok(to == sequence.next());
        };
        sequence.parts_mut().0.extend(kept);
        Ok(true)
    }
}

/// What comes over a conversation decoded with drafts.
#[derive(Clone, Debug)]
enum Event {
    /// Tokens of a prompt.
    Read(Vec<u32>),
    /// A token of the sampler: the next draft ahead where it `takes` one and there is one.
    Next {
        takes: bool,
        token: u32,
    },
    Mark,
    /// Back to the last mark within so many tokens.
    Rewind(usize),
    /// To host memory and back.
    Away,
}

/// Events whose few different tokens make texts that repeat themselves.
fn events() -> impl Strategy<Value = Vec<Event>> {
    let token = 0..3_u32;
    let next = (any::<bool>(), token.clone());
    let event = prop_oneof![
        2 => vec(token, 1..8).prop_map(Event::Read),
        9 => next.prop_map(|(takes, token)| Event::Next { takes, token }),
        2 => Just(Event::Mark),
        1 => (0..48_usize).prop_map(Event::Rewind),
        1 => Just(Event::Away),
    ];
    vec(event, 1..40)
}

fn chooser() -> impl Strategy<Value = Chooser> {
    prop_oneof![
        (0..8_usize).prop_map(|n| Chooser::Always(Plan::Count(n))),
        (0.0..1.0_f32).prop_map(|read| Chooser::Always(Plan::Chances { read, make: 0.0 })),
        any::<()>().prop_map(|()| Chooser::default()),
        any::<()>().prop_map(|()| knowing()),
    ]
}

/// The tuned rule once it knows what the drafter takes: a hundredth of a foreseen step.
fn knowing() -> Chooser {
    let mut chooser = Chooser::default();
    for _ in 0..5 {
        let step = Step {
            plan: None,
            chances: Some(&[0.5]),
            read: 1,
            kept: 0,
            copied: None,
            time: Duration::from_millis(10),
            first: Duration::from_micros(100),
            further: Duration::ZERO,
        };
        chooser.push(Phase::Answer, step);
    }
    chooser
}

fn needs() -> impl Strategy<Value = Needs> {
    prop_oneof![
        Just(Needs::All),
        Just(Needs::Greedy),
        (1..8_usize).prop_map(Needs::Likeliest)
    ]
}

/// Whatever a drafter drafts, a chooser reads and a sampler picks, each token gets the logits that the
/// tokens before it give alone, as far as the sampler needs them; once settled the sequence has read what was picked and no more, and
/// the drafter keeps the latest of it. Each token of the sampler starts a step or was a draft kept,
/// and the drafts counted as read are those that steps leave ahead.
#[test]
fn decoding_with_drafts_is_decoding_without() {
    let toy = (0..8_usize, any::<bool>()).prop_map(|(drafts, foreseen)| Toy { drafts, foreseen });
    proptest!(|(toy in toy, chooser in chooser(), needs in needs(), events in events())| {
        let mut read: Vec<TokenId> = Vec::new();
        let mut sequence = unread();
        let mut drafting = Drafting::new(toy, chooser, CONTEXT);
        let (mut picked, mut read_by, mut left) = (0, 0, 0);
        for event in events {
            if !matches!(event, Event::Next { .. }) {
                drafting.settle(&(), &mut sequence).unwrap();
                prop_assert_eq!(&sequence.parts().0, &read);
                prop_assert!(read.ends_with(&drafting.memory.parts().0));
            }
            match event {
                Event::Read(tokens) if read.len() + tokens.len() <= CONTEXT.0 as usize => {
                    let tokens: Vec<_> = tokens.into_iter().map(TokenId).collect();
                    read.extend_from_slice(&tokens);
                    let got = drafting.read(&(), &mut sequence, &tokens).unwrap();
                    prop_assert_eq!(got, logits(&read));
                }
                Event::Next { takes, token } if read.len() < CONTEXT.0 as usize => {
                    let ahead = drafting.ahead().first().filter(|_| takes);
                    let token = ahead.copied().unwrap_or(TokenId(token));
                    read.push(token);
                    picked += 1;
                    let before = drafting.counts();
                    let got = drafting.next(&(), &mut sequence, token, Phase::Answer, needs, None);
                    prop_assert_eq!(got.unwrap(), needed(&logits(&read), needs));
                    let counts = drafting.counts();
                    prop_assert_eq!(counts.steps + counts.kept, picked);
                    if counts.steps > before.steps {
                        read_by += usize::from(!drafting.ahead().is_empty());
                        left += drafting.ahead().len();
                    }
                    prop_assert_eq!((counts.read, counts.drafted), (read_by, left));
                    let pass = drafting.pass().unwrap();
                    prop_assert_eq!(pass.read, pass.kept + drafting.ahead().len());
                    prop_assert_eq!(pass.kept == 0, counts.steps > before.steps);
                    prop_assert!(pass.copied <= pass.read && pass.first + pass.further <= pass.time);
                    let ends = read.len() + drafting.ahead().len();
                    prop_assert_eq!(sequence.next(), end(ends));
                    prop_assert!(ends <= CONTEXT.0 as usize);
                }
                Event::Read(_) | Event::Next { .. } => {}
                Event::Mark => {
                    sequence.mark(None).unwrap();
                    drafting.mark().unwrap();
                }
                Event::Rewind(by) => {
                    let to = end(read.len().saturating_sub(by));
                    if let Some(to) = sequence.rewind(None, to).unwrap() {
                        drafting.rewind(to);
                        read.truncate(to.0 as usize);
                    }
                }
                Event::Away => {
                    let saved = sequence.save(None).unwrap();
                    sequence = unread();
                    sequence.load(None, saved).unwrap();
                    drafting = drafting.save().unwrap().restore().unwrap();
                }
            }
        }
    });
}

/// Has `drafting` start a step in `sequence` that keeps no draft of the one before, and gives
/// whether it read drafts.
fn fails(drafting: &mut Drafting<Toy>, sequence: &mut Sequence<Read>) -> bool {
    (drafting.next(&(), sequence, TokenId(8), Phase::Answer, Needs::All, None)).unwrap();
    !drafting.ahead().is_empty()
}

/// The tuned rule learns from the steps of one drafting what the next one by its rule starts with:
/// after enough steps without drafts both draft.
#[test]
fn a_tuned_rule_is_learned_from_the_steps_of_every_drafting() {
    let toy = Toy {
        drafts: 3,
        foreseen: false,
    };
    let first = Drafting::new(toy, Chooser::default(), CONTEXT);
    let next = first.fresh();
    let mut reads = Vec::new();
    for mut drafting in [first, next] {
        let mut sequence = unread();
        reads.extend((0..4).map(|_| fails(&mut drafting, &mut sequence)));
    }
    let plain = "the costs of steps without drafts first";
    assert_eq!(reads[..4], [false; 4], "{plain}");
    assert!(reads[4..].contains(&true), "{reads:?}");
}

/// The drafts left ahead by a step after `text` whose drafter makes `drafts`.
fn ahead(drafts: usize, text: &[u32]) -> Vec<u32> {
    ahead_within(drafts, text, None)
}

/// As [`ahead`], where the tokens after `text` are those of `grammar`.
fn ahead_within(drafts: usize, text: &[u32], grammar: Option<&mut Grammar>) -> Vec<u32> {
    let toy = Toy {
        drafts,
        foreseen: true,
    };
    let mut drafting = Drafting::new(toy, knowing(), CONTEXT);
    let mut sequence = unread();
    let text: Vec<_> = text.iter().copied().map(TokenId).collect();
    let (last, before) = text.split_last().unwrap();
    drafting.read(&(), &mut sequence, before).unwrap();
    let next = drafting.next(
        &(),
        &mut sequence,
        *last,
        Phase::Answer,
        Needs::All,
        grammar,
    );
    next.unwrap();
    drafting.ahead().iter().map(|token| token.0).collect()
}

/// The grammar of `source`, whose tokens are those of the test vocabulary: 3 to 6 are `!`, `"`, `#` and `$`.
fn grammar(source: &str) -> Grammar {
    WORDS.grammar(format!("start: {source}")).unwrap()
}

/// Drafts end in front of the first that may not follow, those of the drafter and those copied from the text.
#[test]
fn drafts_that_may_not_follow_are_not_read() {
    let (made, text) = ([8, 8, 3], [1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4]);
    for (source, drafted, copied) in [
        (r##"/[!"#$%&]*/"##, vec![3, 6, 5], vec![5, 6, 7, 8]),
        ("/[!$]*/", vec![3, 6], vec![]),
        ("/[#$]*/", vec![], vec![5, 6]),
    ] {
        assert_eq!(ahead_within(3, &made, Some(&mut grammar(source))), drafted);
        assert_eq!(ahead_within(0, &text, Some(&mut grammar(source))), copied);
    }
}

/// Tokens that must follow are read ahead whatever a drafter makes or the text held, as many as a step takes.
#[test]
fn tokens_that_must_follow_are_drafts() {
    let mut must = grammar(r#""the colour of the house is a good one""#).forced();
    must.truncate(Read::BACK - 1);
    let must: Vec<u32> = must.iter().map(|token| token.0).collect();
    assert_eq!(must.len(), Read::BACK - 1);
    for (drafts, text) in [
        (0, vec![8, 8]),
        (3, vec![8, 8, 3]),
        (0, vec![1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4]),
    ] {
        let mut grammar = grammar(r#""the colour of the house is a good one""#);
        assert_eq!(ahead_within(drafts, &text, Some(&mut grammar)), must);
    }
}

/// Drafts that hold the tokens which must follow go on after them.
#[test]
fn drafts_go_on_after_tokens_that_must_follow() {
    let made = [8, 8, 3];
    let source = r#""!$" /[#%]/"#;
    let must: Vec<u32> = (grammar(source).forced().iter())
        .map(|token| token.0)
        .collect();
    assert_eq!(must, [3, 6]);
    assert_eq!(
        ahead_within(3, &made, Some(&mut grammar(source))),
        [3, 6, 5]
    );
}

/// A step whose text ends as it did before reads what followed then, without a drafter's drafts.
#[test]
fn a_repeated_text_is_copied() {
    let text = [1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4];
    assert_eq!(ahead(0, &text), [5, 6, 7, 8]);
    assert_eq!(ahead(0, &text[..12]), [0; 0]);
}

/// Drafts of the drafter that lead into a text read before are followed by what followed there.
#[test]
fn drafts_that_lead_into_a_text_go_on_with_it() {
    let made = [3, 6, 5];
    assert_eq!(ahead(3, &[8, 8, 3]), made);
    assert_eq!(ahead(3, &[3, 3, 6, 5, 7, 8, 8, 8, 3]), [3, 6, 5, 7]);
}
