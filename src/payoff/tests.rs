use super::{Payoff, Step};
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
    /// What step `at` takes with `drafts` read; every 97th takes four times as long.
    fn step(self, at: usize, drafts: Option<usize>, rng: &mut StdRng) -> f64 {
        let reads = |n| self.run + self.read * f64::from(u32::try_from(n).unwrap());
        let stray = 1.0 + self.noise * (rng.random::<f64>() * 2.0 - 1.0);
        let spike = if at.is_multiple_of(97) { 4.0 } else { 1.0 };
        (self.plain + drafts.map_or(0.0, reads)) * stray * spike
    }
}

/// Milliseconds a token of `tokens` tokens of `text` on `machine`, read by `reader`.
fn decode(machine: Machine, text: Text, mut reader: Reader, tokens: usize, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut time, mut made) = (0.0, 0);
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
        let took = machine.step(at, drafts, &mut rng);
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

fn machines() -> impl Strategy<Value = Machine> {
    (0.0..1.8, 0.0..1.0, -1.5..0.0, 0.02..0.25).prop_map(|(plain, run, read, noise)| {
        let plain = 10_f64.powf(plain);
        Machine {
            plain,
            run: plain * run,
            read: plain * 10_f64.powf(read),
            noise,
        }
    })
}

fn texts() -> impl Strategy<Value = Text> {
    (-0.5..1.0, 0.5..1.0).prop_map(|(ease, boast)| Text {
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
        prop_assert!(found < plain * 1.08, "{found} ms a token, {plain} without drafts");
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

/// Text that drafts well after a long stretch that did not is found again within a few hundred
/// tokens, though it drafts seldom in between.
#[test]
fn it_drafts_again_once_the_text_does() {
    let machine = Machine {
        plain: 1.0,
        run: 0.3,
        read: 0.3,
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

/// The first steps go without the drafter and with few and more drafts in turn, so that each cost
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
    for plan in [None, Some(Verify::Fixed(1)), Some(Verify::Fixed(3))] {
        assert_eq!(plans.iter().filter(|p| **p == plan).count(), 5, "{plan:?}");
    }
    assert!(!matches!(payoff.plan(), Some(Verify::Fixed(_))));
}
