use super::{Chooser, Payoff, Phase, Rule, Step, Tuners};
use crate::deepseek41::model::draft::Verify;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::time::Duration;

/// The most drafts a made-up drafter makes a step.
const BLOCK: usize = 7;

/// The tokens an answer on a made-up machine has.
const ANSWER: usize = 2000;

/// What steps take on a made-up machine, in milliseconds.
#[derive(Clone, Copy, Debug)]
struct Machine {
    /// A step without the drafter.
    plain: f64,
    /// What running the drafter adds.
    run: f64,
    /// What each draft read adds.
    read: f64,
    /// What a step takes longer after one with the drafter.
    after: f64,
    /// How far times stray, as a share.
    noise: f64,
}

/// A text whose drafts hit the more often the higher `ease` is, from a drafter that gives a chance
/// of p as p to the power of `boast`.
#[derive(Clone, Copy, Debug)]
struct Text {
    ease: f64,
    boast: f64,
}

/// Who decides what a step reads.
enum Reader<'a> {
    Rule(Option<Verify>),
    Payoff(&'a mut Payoff),
}

impl Machine {
    /// What step `at` takes with `drafts` read, after one that drafted or not; every 97th takes
    /// four times as long.
    fn step(self, at: usize, drafts: Option<usize>, after: bool, rng: &mut StdRng) -> f64 {
        let reads = |n| self.run + self.read * f64::from(u32::try_from(n).unwrap());
        let stray = 1.0 + self.noise * (rng.random::<f64>() * 2.0 - 1.0);
        let spike = if at.is_multiple_of(97) { 4.0 } else { 1.0 };
        let after = if after { self.after } else { 0.0 };
        (self.plain + after + drafts.map_or(0.0, reads)) * stray * spike
    }
}

/// Milliseconds a token of `tokens` tokens of `text` on `machine`, read by `reader`.
fn decode(machine: Machine, text: Text, mut reader: Reader, tokens: usize, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut time, mut made) = (0.0, 0);
    let mut after = false;
    for at in 0.. {
        if made >= tokens {
            break;
        }
        let hits: [f64; BLOCK] = std::array::from_fn(|_| rng.random::<f64>().powf(1.0 / text.ease));
        let kept_at_most = hits.iter().take_while(|p| rng.random_bool(**p)).count();
        let mut all = 1.0;
        let chances = hits.map(|p| {
            all *= p.powf(text.boast);
            #[allow(clippy::cast_possible_truncation)]
            let chance = all as f32;
            chance
        });
        let plan = match &reader {
            Reader::Rule(rule) => *rule,
            Reader::Payoff(payoff) => payoff.plan(),
        };
        let drafts = plan.map(|verify| match verify {
            Verify::Fixed(n) => n.min(BLOCK),
            Verify::Sure(least) => chances.iter().take_while(|c| **c >= least).count(),
            Verify::Gated { .. } => unreachable!("no plan is gated"),
        });
        let kept = kept_at_most.min(drafts.unwrap_or(0));
        let took = machine.step(at, drafts, after, &mut rng);
        after = drafts.is_some();
        if let Reader::Payoff(payoff) = &mut reader {
            payoff.push(Step {
                chances: drafts.map(|n| &chances[..n]),
                kept,
                time: Duration::from_secs_f64(took / 1e3),
            });
        }
        time += took;
        made += 1 + kept;
    }
    time / f64::from(u32::try_from(made).unwrap())
}

/// The fastest of not drafting, each fixed count and a range of chances, told by trying them all.
fn best(machine: Machine, text: Text, seed: u64) -> f64 {
    let fixed = (1..=BLOCK).map(Verify::Fixed);
    let sure = (1..10_u8).map(|tenths| Verify::Sure(f32::from(tenths) / 10.0));
    let rules = fixed.chain(sure).map(Some).chain([None]);
    rules
        .map(|rule| decode(machine, text, Reader::Rule(rule), ANSWER, seed))
        .fold(f64::INFINITY, f64::min)
}

/// Milliseconds a token of `text` on `machine` by eight rules that start anew.
fn average(machine: Machine, text: Text) -> f64 {
    let one = |seed| {
        let mut payoff = Payoff::default();
        decode(machine, text, Reader::Payoff(&mut payoff), ANSWER, seed)
    };
    (0..8).map(one).sum::<f64>() / 8.0
}

/// The same without drafts.
fn without(machine: Machine, text: Text) -> f64 {
    let one = |seed| decode(machine, text, Reader::Rule(None), ANSWER, seed);
    (0..8).map(one).sum::<f64>() / 8.0
}

fn machines() -> impl Strategy<Value = Machine> {
    let costs = (0.0..1.8, 0.0..1.0, -1.5..0.0, 0.0..0.2, 0.02..0.25);
    costs.prop_map(|(plain, run, read, after, noise)| {
        let plain = 10_f64.powf(plain);
        Machine {
            plain,
            run: plain * run,
            read: plain * 10_f64.powf(read),
            after: plain * after,
            noise,
        }
    })
}

fn texts() -> impl Strategy<Value = Text> {
    (-0.5..1.0, 0.35..1.0).prop_map(|(ease, boast)| Text {
        ease: 10_f64.powf(ease),
        boast,
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// On a machine and a text it is told nothing of, it decodes about as fast as the best rule
    /// set by hand for that pair, and never much slower than without drafts.
    #[test]
    fn it_finds_the_best_rule_of_any_machine(
        machine in machines(),
        text in texts(),
        seed in any::<u64>(),
    ) {
        let found = decode(machine, text, Reader::Payoff(&mut Payoff::default()), ANSWER, seed);
        let best = best(machine, text, seed);
        prop_assert!(found < best * 1.25, "{found} ms a token, {best} by the best rule");
        let plain = decode(machine, text, Reader::Rule(None), ANSWER, seed);
        prop_assert!(found < plain * 1.15, "{found} ms a token, {plain} without drafts");
    }

    /// What it learned on one machine does not hold it back once steps cost something else, as
    /// when another program takes a share of the GPU.
    #[test]
    fn it_follows_a_machine_whose_costs_change(
        before in machines(),
        [plain, run, read] in [-0.5..0.5, -0.5..0.5, -0.5..0.5],
        text in texts(),
        seed in any::<u64>(),
    ) {
        let after = Machine {
            plain: before.plain * 10_f64.powf(plain),
            run: before.run * 10_f64.powf(run),
            read: before.read * 10_f64.powf(read),
            ..before
        };
        let mut payoff = Payoff::default();
        decode(before, text, Reader::Payoff(&mut payoff), ANSWER, seed);
        decode(after, text, Reader::Payoff(&mut payoff), ANSWER, seed);
        let found = decode(after, text, Reader::Payoff(&mut payoff), ANSWER, seed);
        let best = best(after, text, seed);
        prop_assert!(found < best * 1.4, "{found} ms a token, {best} by the best rule");
    }
}

/// A step takes longer after one with the drafter, whichever it is: that is a cost of drafting, and
/// text whose drafts do not make up for it is decoded without them.
#[test]
fn it_counts_what_a_drafted_step_costs_the_next() {
    let machine = Machine {
        plain: 1.0,
        run: 0.5,
        read: 0.45,
        after: 0.2,
        noise: 0.06,
    };
    let text = Text {
        ease: 2.5,
        boast: 1.0,
    };
    let (found, plain) = (average(machine, text), without(machine, text));
    assert!(
        found < plain * 1.04,
        "{found} ms a token, {plain} without drafts"
    );
}

/// A drafter that says 75% where 45% hit has its chances taken for what they are worth.
#[test]
fn it_learns_what_the_chances_are_worth() {
    let machine = Machine {
        plain: 6.6,
        run: 0.5,
        read: 2.15,
        after: 0.0,
        noise: 0.04,
    };
    let text = Text {
        ease: 2.5,
        boast: 0.36,
    };
    let found = average(machine, text);
    let best = (0..8).map(|seed| best(machine, text, seed)).sum::<f64>() / 8.0;
    assert!(
        found < best * 1.03,
        "{found} ms a token, {best} by the best rule"
    );
}

/// Where running the drafter seemed to cost nothing, a few tries show what it costs.
#[test]
fn it_learns_the_costs_from_its_tries() {
    let mut payoff = Payoff::default();
    let chances = [0.5; BLOCK];
    let mut drafted = |run: f64, steps: usize| {
        let mut step = || {
            let drafts = payoff.plan().map(|verify| match verify {
                Verify::Fixed(n) => n,
                Verify::Sure(least) => chances.iter().filter(|c| **c >= least).count(),
                Verify::Gated { .. } => unreachable!("no plan is gated"),
            });
            let reads = |n| run + f64::from(u32::try_from(n).unwrap());
            payoff.push(Step {
                chances: drafts.map(|n| &chances[..n]),
                kept: 0,
                time: Duration::from_secs_f64(drafts.map_or(1.0, reads) / 1e3),
            });
            drafts.is_some()
        };
        (0..steps).filter(|_| step()).count()
    };
    drafted(1.0, 1500);
    let tries = drafted(2.0, 400);
    assert!(tries < 40, "{tries} of 400 steps drafted for nothing");
}

/// Text that drafts well after a long stretch that did not is found again within a few hundred
/// tokens, though it drafts seldom in between.
#[test]
fn it_drafts_again_once_the_text_does() {
    let machine = Machine {
        plain: 1.0,
        run: 0.3,
        read: 0.3,
        after: 0.0,
        noise: 0.1,
    };
    let text = |ease| Text { ease, boast: 1.0 };
    let mut payoff = Payoff::default();
    decode(machine, text(0.3), Reader::Payoff(&mut payoff), ANSWER, 1);
    let slow = decode(machine, text(9.0), Reader::Payoff(&mut payoff), 300, 2);
    let found = decode(machine, text(9.0), Reader::Payoff(&mut payoff), 300, 3);
    let best = best(machine, text(9.0), 3);
    assert!(
        found < best * 1.15,
        "{slow}, then {found} ms a token, {best} by the best rule"
    );
}

/// Thinking that does not draft well leaves the answers' drafts alone, and the other way round.
#[test]
fn thinking_and_answers_are_tuned_apart() {
    let machine = Machine {
        plain: 22.0,
        run: 10.5,
        read: 10.0,
        after: 2.3,
        noise: 0.06,
    };
    let mut tuners = Tuners::default();
    for seed in 0..4 {
        for (phase, ease) in [(Phase::Thinking, 0.3), (Phase::Answer, 9.0)] {
            let text = Text { ease, boast: 1.0 };
            decode(machine, text, Reader::Payoff(tuners.of(phase)), 500, seed);
        }
    }
    let drafts = |phase| tuners.clone().of(phase).plan().is_some();
    assert!(!drafts(Phase::Thinking));
    assert!(drafts(Phase::Answer));
}

/// What one conversation's steps teach, the next conversation starts with: enough steps without
/// drafts in one have the next one's draft.
#[test]
fn conversations_share_what_the_tuned_rule_learns() {
    let mut first = Chooser::from(Rule::Tuned);
    let mut next = first.clone();
    for _ in 0..5 {
        assert_eq!(next.plan(Phase::Answer), None);
        let step = Step {
            chances: None,
            kept: 0,
            time: Duration::from_millis(1),
        };
        first.push(Phase::Answer, step);
    }
    assert!(next.plan(Phase::Answer).is_some());
    assert_eq!(next.plan(Phase::Thinking), None);
}

/// A rule is the tuned one by its name, or one set by hand by its form.
#[test]
fn a_rule_is_tuned_or_set_by_hand() {
    assert_eq!("tuned".parse::<Rule>().unwrap(), Rule::Tuned);
    let sure = Rule::Set(Verify::Sure(0.5));
    assert_eq!("sure:0.5".parse::<Rule>().unwrap(), sure);
    assert!("often".parse::<Rule>().is_err());
}

/// The first steps go without the drafter, then with few and more drafts in turn, so that each cost
/// is measured before one is weighed.
#[test]
fn its_first_steps_measure_each_cost() {
    let mut payoff = Payoff::default();
    let mut plans = Vec::new();
    for _ in 0..15 {
        let plan = payoff.plan();
        let chances = [0.5; 3];
        let drafts = plan.map(|verify| match verify {
            Verify::Fixed(n) => &chances[..n],
            rule => panic!("{rule:?} before the costs are known"),
        });
        payoff.push(Step {
            chances: drafts,
            kept: 0,
            time: Duration::from_millis(1 + drafts.map_or(0, <[f32]>::len) as u64),
        });
        plans.push(plan);
    }
    let (plain, drafted) = plans.split_at(5);
    assert!(plain.iter().all(Option::is_none), "{plain:?}");
    for n in [1, 3] {
        let reads = |plan: &&Option<Verify>| **plan == Some(Verify::Fixed(n));
        assert_eq!(drafted.iter().filter(reads).count(), 5, "{n} drafts");
    }
    assert!(!matches!(payoff.plan(), Some(Verify::Fixed(_))));
}
