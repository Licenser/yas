use super::{Chooser, Payoff, Phase, Plan, Rule, Step, Tuners};
use crate::drafting::{DraftCounts, Verify};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::time::Duration;

/// A number of drafts.
fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap())
}

/// The most drafts a made-up drafter makes a step.
const BLOCK: usize = 7;

/// The tokens an answer on a made-up machine has.
const ANSWER: usize = 2000;

/// What steps take on a made-up machine, in milliseconds.
#[derive(Clone, Copy, Debug)]
struct Machine {
    /// A step without the drafter.
    plain: f64,
    /// What running the drafter adds, with one draft made.
    run: f64,
    /// What each further draft made adds.
    make: f64,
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
    Rule(Option<Plan>),
    Payoff(&'a mut Payoff),
}

impl Machine {
    /// What step `at` takes with the first of `drafts` made and the second read, after one that
    /// drafted or not; every 97th takes four times as long.
    fn step(self, at: usize, drafts: Option<[usize; 2]>, after: bool, rng: &mut StdRng) -> f64 {
        let reads =
            |[made, read]: [usize; 2]| self.run + self.further(made) + self.read * count(read);
        let stray = 1.0 + self.noise * (rng.random::<f64>() * 2.0 - 1.0);
        let spike = if at.is_multiple_of(97) { 4.0 } else { 1.0 };
        let after = if after { self.after } else { 0.0 };
        (self.plain + after + drafts.map_or(0.0, reads)) * stray * spike
    }

    /// What the drafts after the first of `made` take.
    fn further(self, made: usize) -> f64 {
        self.make * count(made.saturating_sub(1))
    }
}

/// How many of the drafts with `chances` a step by `plan` makes, and how many it reads.
fn drafted(plan: Plan, chances: &[f32]) -> [usize; 2] {
    let (most, read, make) = match plan {
        Plan::Count(n) => (n.min(chances.len()), 0.0, 0.0),
        Plan::Chances { read, make } => (chances.len(), read, make),
    };
    let on = |c: &&f32| **c >= read.max(make);
    let first = &chances[..(chances[..most].iter().take_while(on).count() + 1).min(most)];
    let reads = first.iter().take_while(|c| **c >= read).count();
    [first.len(), reads]
}

/// Milliseconds a token of `tokens` tokens of `text` on `machine`, read by `reader`.
fn decode(machine: Machine, text: Text, mut reader: Reader, tokens: usize, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut time, mut given) = (0.0, 0);
    let mut after = false;
    for at in 0.. {
        if given >= tokens {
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
        let drafts = plan.map(|plan| drafted(plan, &chances));
        let [made, read] = drafts.unwrap_or([0, 0]);
        let kept = kept_at_most.min(read);
        let took = machine.step(at, drafts, after, &mut rng);
        after = drafts.is_some();
        if let Reader::Payoff(payoff) = &mut reader {
            payoff.push(Step {
                chances: drafts.map(|_| &chances[..made]),
                read,
                kept,
                time: Duration::from_secs_f64(took / 1e3),
                further: Duration::from_secs_f64(machine.further(made) / 1e3),
            });
        }
        time += took;
        given += 1 + kept;
    }
    time / count(given)
}

/// The fastest of not drafting, each fixed count and a range of chances to read drafts from and
/// to make further ones from, told by trying them all.
fn best(machine: Machine, text: Text, seed: u64) -> f64 {
    let tenths = |n: u8| f32::from(n) / 10.0;
    let pairs = (1..10).flat_map(|read| [0, read + 1, read + 2, 9].map(|make| (read, make)));
    let chances = pairs.map(|(read, make)| Plan::Chances {
        read: tenths(read),
        make: tenths(make),
    });
    let rules = (1..=BLOCK).map(Plan::Count).chain(chances);
    (rules.map(Some).chain([None]))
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
    let costs = (
        0.0..1.8,
        0.0..1.0,
        0.0..0.2,
        -1.5..0.0,
        0.0..0.2,
        0.02..0.25,
    );
    costs.prop_map(|(plain, run, make, read, after, noise)| {
        let plain = 10_f64.powf(plain);
        Machine {
            plain,
            run: plain * run,
            make: plain * make,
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
        make: 0.0,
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

/// Slow steps come in runs. Taken for what a step without drafts costs, a run would set off drafts
/// that do not pay, and the rule would fall behind the best count of drafts to read.
#[test]
fn a_run_of_slow_steps_does_not_mislead_it() {
    let chances = [0.7, 0.3, 0.1];
    let decode = |mut reader: Reader| {
        let mut rng = StdRng::seed_from_u64(1);
        let (mut time, mut tokens) = (0.0, 0);
        for at in 0..20_000_usize {
            let plan = match &reader {
                Reader::Rule(rule) => *rule,
                Reader::Payoff(payoff) => payoff.plan(),
            };
            let drafts = plan.map(|plan| drafted(plan, &chances)[1]);
            let slow = if at % 97 < 7 { 9.0 } else { 0.0 };
            let took = slow + drafts.map_or(22.0, |read| 36.0 + 8.0 * count(read));
            let hit: f32 = rng.random();
            let hits = chances.iter().filter(|chance| hit < **chance).count();
            let kept = hits.min(drafts.unwrap_or(0));
            if let Reader::Payoff(payoff) = &mut reader {
                payoff.push(Step {
                    chances: drafts.map(|_| &chances[..]),
                    read: drafts.unwrap_or(0),
                    kept,
                    time: Duration::from_secs_f64(took / 1e3),
                    further: Duration::ZERO,
                });
            }
            time += took;
            tokens += 1 + kept;
        }
        time / count(tokens)
    };
    let counts = (1..=chances.len()).map(|n| Some(Plan::Count(n)));
    let best = (counts.chain([None]))
        .map(|rule| decode(Reader::Rule(rule)))
        .fold(f64::INFINITY, f64::min);
    let found = decode(Reader::Payoff(&mut Payoff::default()));
    assert!(
        found < best * 1.05,
        "{found:.2} ms a token, {best:.2} by the best rule"
    );
}

/// A machine, and the same while its steps wait for experts to arrive.
const ARRIVING: [Machine; 2] = {
    let machine = Machine {
        plain: 21.0,
        run: 3.0,
        make: 0.0,
        read: 9.0,
        after: 1.0,
        noise: 0.1,
    };
    let arriving = Machine {
        plain: 40.0,
        read: 25.0,
        ..machine
    };
    [machine, arriving]
};

/// A text whose drafts mostly hit.
const EASY: Text = Text {
    ease: 4.0,
    boast: 0.8,
};

/// A server's first steps wait for experts to arrive, which misleads it for one answer at most.
#[test]
fn slow_first_steps_mislead_it_for_one_answer_at_most() {
    let [machine, arriving] = ARRIVING;
    let by_hand = Plan::Chances {
        read: 0.4,
        make: 0.0,
    };
    for seed in 0..32 {
        let mut payoff = Payoff::default();
        decode(arriving, EASY, Reader::Payoff(&mut payoff), 20, seed);
        decode(machine, EASY, Reader::Payoff(&mut payoff), 255, seed);
        let found = decode(machine, EASY, Reader::Payoff(&mut payoff), 1000, seed);
        let set = decode(machine, EASY, Reader::Rule(Some(by_hand)), 1000, seed);
        assert!(
            found < set * 1.1,
            "{found:.2} ms a token, {set:.2} by a rule set by hand"
        );
    }
}

/// Where every answer starts with steps that wait for experts, drafting still pays.
#[test]
fn slow_starts_of_answers_do_not_mislead_it() {
    let [machine, arriving] = ARRIVING;
    for seed in 0..32 {
        let mut payoff = Payoff::default();
        let answers = (0..8).map(|answer| {
            let seed = 8 * seed + answer;
            decode(arriving, EASY, Reader::Payoff(&mut payoff), 60, seed);
            let found = decode(machine, EASY, Reader::Payoff(&mut payoff), 255, seed);
            [found, decode(machine, EASY, Reader::Rule(None), 255, seed)]
        });
        let [found, plain] = answers.fold([0.0; 2], |[a, b], [c, d]| [a + c / 8.0, b + d / 8.0]);
        assert!(
            found < plain * 0.95,
            "{found:.2} ms a token, {plain:.2} without drafts"
        );
    }
}

/// A drafter that says 75% where 45% hit has its chances taken for what they are worth.
#[test]
fn it_learns_what_the_chances_are_worth() {
    let machine = Machine {
        plain: 6.6,
        run: 0.5,
        make: 0.0,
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
        found < best * 1.05,
        "{found} ms a token, {best} by the best rule"
    );
}

/// A draft that is made costs less to read than one yet to make, so it stops making drafts sooner
/// than it stops reading them, and is faster than any one chance for both.
#[test]
fn it_weighs_making_a_draft_apart_from_reading_it() {
    let machine = Machine {
        plain: 6.9,
        run: 0.6,
        make: 0.8,
        read: 1.8,
        after: 0.0,
        noise: 0.04,
    };
    let text = Text {
        ease: 2.5,
        boast: 0.6,
    };
    let one = |tenths: u8| {
        let read = f32::from(tenths) / 10.0;
        let rule = Plan::Chances { read, make: 0.0 };
        let time = |seed| decode(machine, text, Reader::Rule(Some(rule)), ANSWER, seed);
        (0..8).map(time).sum::<f64>() / 8.0
    };
    let single = (1..10).map(one).fold(f64::INFINITY, f64::min);
    let found = average(machine, text);
    assert!(found < single, "{found} ms a token, {single} by one chance");
}

/// Where running the drafter seemed to cost nothing, a few tries show what it costs.
#[test]
fn it_learns_the_costs_from_its_tries() {
    let mut payoff = Payoff::default();
    let chances = [0.5; BLOCK];
    let mut tries = |run: f64, steps: usize| {
        let mut step = || {
            let drafts = payoff.plan().map(|plan| drafted(plan, &chances));
            let reads = |[_, read]: [usize; 2]| run + count(read);
            payoff.push(Step {
                chances: drafts.map(|[made, _]| &chances[..made]),
                read: drafts.map_or(0, |[_, read]| read),
                kept: 0,
                time: Duration::from_secs_f64(drafts.map_or(1.0, reads) / 1e3),
                further: Duration::ZERO,
            });
            drafts.is_some()
        };
        (0..steps).filter(|_| step()).count()
    };
    tries(1.0, 1500);
    let tries = tries(2.0, 400);
    assert!(tries < 40, "{tries} of 400 steps drafted for nothing");
}

/// Text that drafts well after a long stretch that did not is found again within a few hundred
/// tokens, though it drafts seldom in between.
#[test]
fn it_drafts_again_once_the_text_does() {
    let machine = Machine {
        plain: 1.0,
        run: 0.3,
        make: 0.0,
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
        make: 0.0,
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
            read: 0,
            kept: 0,
            time: Duration::from_millis(1),
            further: Duration::ZERO,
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

/// The tuned rule tells that drafts pay exactly where one that drafts takes less time than one that
/// does not, once it measured both; measured anew it tells by the steps since alone, whatever the
/// drafts saved before.
#[test]
fn it_tells_whether_drafts_pay_by_the_time_they_save() {
    let machine = Machine {
        plain: 20.0,
        run: 6.0,
        make: 1.0,
        read: 2.0,
        after: 0.0,
        noise: 0.05,
    };
    let [hard, easy] = [0.05, 12.0].map(|ease| Text { ease, boast: 1.0 });
    let chooser = Chooser::from(Rule::Tuned);
    let Chooser::Tuned(tuners) = &chooser else {
        panic!("the tuned rule");
    };
    let pays = || chooser.pays(DraftCounts::default());
    let mut seed = 0;
    let mut answers = |text, tokens| {
        seed += 1;
        let mut tuners = tuners.borrow_mut();
        let reader = Reader::Payoff(tuners.of(Phase::Answer));
        decode(machine, text, reader, tokens, seed);
    };
    assert_eq!(pays(), None);
    answers(easy, ANSWER);
    assert_eq!(pays(), Some(true));
    for (text, paid) in [(hard, false), (easy, true), (hard, false)] {
        chooser.measure_anew();
        assert_eq!(pays(), None, "nothing measured");
        // As few tokens as an answer that is judged may have.
        answers(text, 64);
        assert_eq!(pays(), Some(paid), "{text:?}");
    }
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
        let drafts = plan.map(|plan| match plan {
            Plan::Count(n) => &chances[..n],
            plan @ Plan::Chances { .. } => panic!("{plan:?} before the costs are known"),
        });
        let read = drafts.map_or(0, <[f32]>::len);
        payoff.push(Step {
            chances: drafts,
            read,
            kept: 0,
            time: Duration::from_millis(1 + read as u64),
            further: Duration::ZERO,
        });
        plans.push(plan);
    }
    let (plain, drafted) = plans.split_at(5);
    assert!(plain.iter().all(Option::is_none), "{plain:?}");
    for n in [1, 3] {
        let reads = |plan: &&Option<Plan>| **plan == Some(Plan::Count(n));
        assert_eq!(drafted.iter().filter(reads).count(), 5, "{n} drafts");
    }
    assert!(!matches!(payoff.plan(), Some(Plan::Count(_))));
}
