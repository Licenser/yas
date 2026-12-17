use super::{Drafting, Drafts, Made};
use crate::drafting::Verify;
use crate::drafting::verify::{LATEST, PROBE};
use crate::gpu::{Gpu, GpuError};
use crate::payoff::{Chooser, Phase, Plan, Rule};
use crate::sequence::{Parts, Sequence, Walk};
use crate::tokens::{Position, TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;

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
#[derive(Clone, Copy)]
struct Toy(usize);

/// The draft after `tokens`, of which the first is the token drafted after.
fn guess(tokens: &[TokenId]) -> TokenId {
    TokenId(tokens.iter().map(|token| token.0).sum::<u32>() % 7)
}

impl Drafts for Toy {
    type Model<'m> = ();
    type Held = Read;
    type Kept = Read;
    type Pass = (Vec<TokenId>, Vec<Vec<f32>>);

    fn memory(&self) -> Sequence<Read> {
        unread()
    }

    fn gpu(&self) -> Option<&Gpu> {
        None
    }

    fn read(
        &self,
        (): &(),
        sequence: &mut Sequence<Read>,
        tokens: &[TokenId],
        memory: Option<&mut Sequence<Read>>,
    ) -> Result<Vec<f32>, GpuError> {
        if let Some(memory) = memory {
            memory.parts_mut().0.extend_from_slice(tokens);
            memory.read_to(end(sequence.next().0 as usize + tokens.len()));
        }
        Ok(pass(sequence, tokens, false).pop().unwrap())
    }

    fn draft(
        &self,
        (): &(),
        sequence: &mut Sequence<Read>,
        token: TokenId,
        most: usize,
        plan: Plan,
        memory: &mut Sequence<Read>,
    ) -> Result<Option<Made>, GpuError> {
        assert!(0 < most && most < Read::BACK, "{plan:?}");
        assert!(sequence.parts().0.ends_with(&memory.parts().0));
        let mut tokens = vec![token];
        for _ in 0..self.0 {
            tokens.push(guess(&tokens));
        }
        let chances = (1..=self.0).map(|n| 1.0 / logits(&[TokenId(u32::try_from(n).unwrap())])[0]);
        Ok((self.0 > 0).then(|| Made {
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
    ) -> Result<Self::Pass, GpuError> {
        Ok((tokens.to_vec(), pass(sequence, tokens, true)))
    }

    fn take(
        &self,
        (tokens, logits): &mut Self::Pass,
        row: usize,
        memory: &mut Sequence<Read>,
    ) -> Vec<f32> {
        memory.parts_mut().0.push(tokens[row]);
        memory.read_to(end(logits[row].len()));
        std::mem::take(&mut logits[row])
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
    /// The drafter rests or drafts from here on.
    Rest(bool),
    Mark,
    /// Back to the last mark within so many tokens.
    Rewind(usize),
    /// To host memory and back.
    Away,
}

fn events() -> impl Strategy<Value = Vec<Event>> {
    let token = 0..9_u32;
    let next = (any::<bool>(), token.clone());
    let event = prop_oneof![
        2 => vec(token, 1..8).prop_map(Event::Read),
        9 => next.prop_map(|(takes, token)| Event::Next { takes, token }),
        1 => any::<bool>().prop_map(Event::Rest),
        2 => Just(Event::Mark),
        1 => (0..48_usize).prop_map(Event::Rewind),
        1 => Just(Event::Away),
    ];
    vec(event, 1..40)
}

fn rule() -> impl Strategy<Value = Rule> {
    prop_oneof![
        (0..8_usize).prop_map(|n| Rule::Set(Verify::Fixed(n))),
        (0.0..1.0_f32).prop_map(|sure| Rule::Set(Verify::Sure(sure))),
        (0.0..3.0_f32, 0.0..1.0_f32)
            .prop_map(|(least, sure)| Rule::Set(Verify::Gated { least, sure })),
        Just(Rule::Tuned),
    ]
}

/// Whatever a drafter drafts, a rule reads and a sampler picks, each token gets the logits that the
/// tokens before it give alone; once settled the sequence has read what was picked and no more, and
/// the drafter keeps the latest of it. Each token of the sampler starts a step or was a draft kept,
/// and the drafts counted as read are those that steps leave ahead.
#[test]
fn decoding_with_drafts_is_decoding_without() {
    proptest!(|(makes in 0..8_usize, rule in rule(), events in events())| {
        let mut read: Vec<TokenId> = Vec::new();
        let mut sequence = unread();
        let mut drafting = Drafting::new(Toy(makes), rule, CONTEXT);
        let (mut picked, mut read_by, mut left) = (0, 0, 0);
        for event in events {
            if !matches!(event, Event::Next { .. }) {
                drafting.settle(&(), &mut sequence).unwrap();
                prop_assert_eq!(&sequence.parts().0, &read);
                if let Some(memory) = &drafting.memory {
                    prop_assert!(read.ends_with(&memory.parts().0));
                }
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
                    let got = drafting.next(&(), &mut sequence, token, Phase::Answer).unwrap();
                    prop_assert_eq!(got, logits(&read));
                    let counts = drafting.counts();
                    prop_assert_eq!(counts.steps + counts.kept, picked);
                    if counts.steps > before.steps {
                        read_by += usize::from(!drafting.ahead().is_empty());
                        left += drafting.ahead().len();
                    }
                    prop_assert_eq!((counts.read, counts.drafted), (read_by, left));
                    let ends = read.len() + drafting.ahead().len();
                    prop_assert_eq!(sequence.next(), end(ends));
                    prop_assert!(ends <= CONTEXT.0 as usize);
                }
                Event::Read(_) | Event::Next { .. } => {}
                Event::Rest(rests) => drafting.rest(rests),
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

/// A drafting of a drafter that makes three drafts a step, by `rule`, beside its sequence.
fn three(rule: impl Into<Chooser>) -> (Drafting<Toy>, Sequence<Read>) {
    (Drafting::new(Toy(3), rule, CONTEXT), unread())
}

/// Has `drafting` start a step in `sequence` that keeps no draft of the one before, and gives
/// whether it read drafts.
fn fails(drafting: &mut Drafting<Toy>, sequence: &mut Sequence<Read>) -> bool {
    (drafting.next(&(), sequence, TokenId(8), Phase::Answer)).unwrap();
    !drafting.ahead().is_empty()
}

/// Under a gated rule the drafter drafts while the latest steps that read drafts kept enough of
/// them, and while they did not, at one step in `PROBE`; after a rest the rule weighs them anew.
#[test]
fn a_gated_rule_drafts_while_drafts_were_kept_and_else_probes() {
    let gated = Verify::Gated {
        least: 0.5,
        sure: 0.0,
    };
    let (mut drafting, mut sequence) = three(gated);
    let latest = usize::from(LATEST);
    let mut steps = |drafting: &mut Drafting<Toy>, count| {
        (0..count)
            .map(|_| fails(drafting, &mut sequence))
            .collect::<Vec<_>>()
    };
    assert_eq!(steps(&mut drafting, latest), vec![true; latest]);
    let probes = [vec![false; PROBE - 1], vec![true]].concat();
    assert_eq!(steps(&mut drafting, PROBE), probes);
    assert_eq!(steps(&mut drafting, 1), [false]);
    drafting.rest(true);
    assert_eq!(steps(&mut drafting, 1), [false]);
    drafting.rest(false);
    assert_eq!(steps(&mut drafting, 1), [true]);
}

/// The tuned rule learns from the steps of one drafting what the next one by its rule starts with:
/// after enough steps without drafts both draft.
#[test]
fn a_tuned_rule_is_learned_from_the_steps_of_every_drafting() {
    let (first, _) = three(Rule::Tuned);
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

/// A step asks a drafter that drafts for drafts, and none while it rests.
#[test]
fn a_drafter_at_rest_is_not_asked() {
    let (mut drafting, mut sequence) = three(Verify::Fixed(2));
    let mut ahead = |rests| {
        drafting.settle(&(), &mut sequence).unwrap();
        drafting.rest(rests);
        (drafting.next(&(), &mut sequence, TokenId(8), Phase::Answer)).unwrap();
        drafting.ahead().to_vec()
    };
    let drafts = [guess(&[TokenId(8)]), guess(&[TokenId(8), TokenId(1)])];
    assert_eq!(ahead(false), drafts);
    assert_eq!(ahead(true), []);
    assert_eq!(ahead(false), drafts);
}
