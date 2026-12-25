use super::{Chooser, Copies, Payoff, Phase, Plan, Step, Tuners};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::time::Duration;
use yas_plan::drafting::StepCosts;
use yas_plan::units::{Seconds, Tokens};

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
fn drafted(plan: &Plan, chances: &[f32]) -> [usize; 2] {
    if matches!(plan, Plan::Count(0)) {
        return [0, 0];
    }
    let goes_on = |made: &usize| plan.goes_on(*made, chances[made - 1]);
    let made = 1 + (1..chances.len()).take_while(goes_on).count();
    [made, plan.reads(&chances[..made])]
}

/// A text being decoded on a machine: where it stands.
struct Decoding {
    machine: Machine,
    text: Text,
    rng: StdRng,
    /// The steps taken.
    at: usize,
    /// Whether the last step ran the drafter.
    after: bool,
}

impl Decoding {
    fn new(machine: Machine, text: Text, seed: u64) -> Self {
        Self {
            machine,
            text,
            rng: StdRng::seed_from_u64(seed),
            at: 0,
            after: false,
        }
    }

    /// Takes a step that `reader` decides and learns from: its plan, the tokens it gave and its milliseconds.
    fn step(&mut self, reader: &mut Reader) -> (Option<Plan>, usize, f64) {
        let rng = &mut self.rng;
        let ease = self.text.ease;
        let hits: [f64; BLOCK] = std::array::from_fn(|_| rng.random::<f64>().powf(1.0 / ease));
        let kept_at_most = hits.iter().take_while(|p| rng.random_bool(**p)).count();
        let mut all = 1.0;
        let chances = hits.map(|p| {
            all *= p.powf(self.text.boast);
            #[allow(clippy::cast_possible_truncation)]
            let chance = all as f32;
            chance
        });
        let plan = match &*reader {
            Reader::Rule(rule) => rule.clone(),
            Reader::Payoff(payoff) => payoff.plan(BLOCK, None),
        };
        let drafts = plan.as_ref().map(|plan| drafted(plan, &chances));
        let [made, read] = drafts.unwrap_or([0, 0]);
        let kept = kept_at_most.min(read);
        let took = self.machine.step(self.at, drafts, self.after, rng);
        self.after = drafts.is_some();
        self.at += 1;
        if let Reader::Payoff(payoff) = reader {
            payoff.push(Step {
                plan: plan.as_ref(),
                chances: drafts.map(|_| &chances[..made]),
                read,
                kept,
                copied: None,
                time: Duration::from_secs_f64(took / 1e3),
                first: Duration::ZERO,
                further: Duration::from_secs_f64(self.machine.further(made) / 1e3),
            });
        }
        (plan, 1 + kept, took)
    }
}

/// Milliseconds a token of `tokens` tokens of `text` on `machine`, read by `reader`.
fn decode(machine: Machine, text: Text, mut reader: Reader, tokens: usize, seed: u64) -> f64 {
    let mut decoding = Decoding::new(machine, text, seed);
    let (mut time, mut given) = (0.0, 0);
    while given < tokens {
        let (_, gave, took) = decoding.step(&mut reader);
        time += took;
        given += gave;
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

    /// Where drafts pay well and steps go on taking what they took, the costs are measured once: every later
    /// step without the drafter is one of the two of a check.
    #[test]
    fn costs_that_hold_are_measured_once(
        [plain, run, make, read] in [5.0..50.0, 0.0..0.15, 0.0..0.05, 0.1..0.3],
        noise in 0.0..0.05,
        seed in any::<u64>(),
    ) {
        let machine = Machine {
            plain,
            run: plain * run,
            make: plain * make,
            read: plain * read,
            after: 0.0,
            noise,
        };
        let plans = plans(machine, EASY, 400, seed);
        let later = &plans[FIRST..];
        prop_assert_eq!(fixed(later), 0);
        let rests = rests(later);
        prop_assert!(rests.iter().all(|run| *run == 2), "{:?} steps without the drafter in a row", rests);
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
                Reader::Rule(rule) => rule.clone(),
                Reader::Payoff(payoff) => payoff.plan(BLOCK, None),
            };
            let drafts = plan.as_ref().map(|plan| drafted(plan, &chances)[1]);
            let slow = if at % 97 < 7 { 9.0 } else { 0.0 };
            let took = slow + drafts.map_or(22.0, |read| 36.0 + 8.0 * count(read));
            let hit: f32 = rng.random();
            let hits = chances.iter().filter(|chance| hit < **chance).count();
            let kept = hits.min(drafts.unwrap_or(0));
            if let Reader::Payoff(payoff) = &mut reader {
                payoff.push(Step {
                    plan: plan.as_ref(),
                    chances: drafts.map(|_| &chances[..]),
                    read: drafts.unwrap_or(0),
                    kept,
                    copied: None,
                    time: Duration::from_secs_f64(took / 1e3),
                    first: Duration::ZERO,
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
        let set = decode(
            machine,
            EASY,
            Reader::Rule(Some(by_hand.clone())),
            1000,
            seed,
        );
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
        let time = |seed| {
            decode(
                machine,
                text,
                Reader::Rule(Some(rule.clone())),
                ANSWER,
                seed,
            )
        };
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
            let plan = payoff.plan(BLOCK, None);
            let drafts = plan.as_ref().map(|plan| drafted(plan, &chances));
            let reads = |[_, read]: [usize; 2]| run + count(read);
            payoff.push(Step {
                plan: plan.as_ref(),
                chances: drafts.map(|[made, _]| &chances[..made]),
                read: drafts.map_or(0, |[_, read]| read),
                kept: 0,
                copied: None,
                time: Duration::from_secs_f64(drafts.map_or(1.0, reads) / 1e3),
                first: Duration::ZERO,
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
    let drafts = |phase| tuners.clone().of(phase).plan(BLOCK, None).is_some();
    assert!(!drafts(Phase::Thinking));
    assert!(drafts(Phase::Answer));
}

/// What one conversation's steps teach, the next conversation starts with: enough steps without
/// drafts in one have the next one's draft.
#[test]
fn conversations_share_what_the_tuned_rule_learns() {
    let mut first = Chooser::default();
    let mut next = first.clone();
    for _ in 0..5 {
        assert_eq!(next.plan(Phase::Answer, BLOCK, None), None);
        let step = Step {
            plan: None,
            chances: None,
            read: 0,
            kept: 0,
            copied: None,
            time: Duration::from_millis(1),
            first: Duration::ZERO,
            further: Duration::ZERO,
        };
        first.push(Phase::Answer, step);
    }
    assert!(next.plan(Phase::Answer, BLOCK, None).is_some());
    assert_eq!(next.plan(Phase::Thinking, BLOCK, None), None);
}

/// The first steps go without the drafter, then with few and more drafts in turn, so that each cost
/// is measured before one is weighed.
#[test]
fn its_first_steps_measure_each_cost() {
    let mut payoff = Payoff::default();
    let mut plans = Vec::new();
    for _ in 0..15 {
        let plan = payoff.plan(BLOCK, None);
        let chances = [0.5; 3];
        let drafts = plan.as_ref().map(|plan| match plan {
            Plan::Count(n) => &chances[..*n],
            plan => panic!("{plan:?} before the costs are known"),
        });
        let read = drafts.map_or(0, <[f32]>::len);
        payoff.push(Step {
            plan: plan.as_ref(),
            chances: drafts,
            read,
            kept: 0,
            copied: None,
            time: Duration::from_millis(1 + read as u64),
            first: Duration::ZERO,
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
    assert!(!matches!(payoff.plan(BLOCK, None), Some(Plan::Count(_))));
}

/// The steps that first measure each cost.
const FIRST: usize = 15;

/// A machine on which drafts pay well.
const PAYING: Machine = Machine {
    plain: 7.1,
    run: 0.6,
    make: 0.4,
    read: 1.8,
    after: 0.0,
    noise: 0.02,
};

/// The plans of the first `steps` steps of `text` on `machine` by a rule that starts anew.
fn plans(machine: Machine, text: Text, steps: usize, seed: u64) -> Vec<Option<Plan>> {
    let mut payoff = Payoff::default();
    let mut reader = Reader::Payoff(&mut payoff);
    let mut decoding = Decoding::new(machine, text, seed);
    (0..steps).map(|_| decoding.step(&mut reader).0).collect()
}

/// How many steps by `plans` read a count of drafts whatever their chances, as steps that measure the costs do.
fn fixed(plans: &[Option<Plan>]) -> usize {
    let counted = |plan: &&Option<Plan>| matches!(plan, Some(Plan::Count(_)));
    plans.iter().filter(counted).count()
}

/// How many steps without the drafter each run of them among `plans` has, but for a run at their end.
fn rests(plans: &[Option<Plan>]) -> Vec<usize> {
    let whole = plans
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |last| last + 1);
    let runs = plans[..whole].chunk_by(|a, b| a.is_none() == b.is_none());
    (runs.filter(|run| run[0].is_none()).map(<[_]>::len)).collect()
}

/// Costs that stood their time are checked by a step without the drafter after another: where it takes longer than
/// a token of drafted steps they stand on, and the ten steps that first measured them stay the only ones.
#[test]
fn costs_that_hold_are_checked_and_stand_on() {
    let plans = plans(PAYING, EASY, 600, 1);
    let (first, later) = plans.split_at(FIRST);
    assert_eq!(fixed(first), 10);
    assert_eq!(fixed(later), 0);
    let rests = rests(later);
    let checks = rests.len();
    assert!((3..9).contains(&checks), "{checks} checks in 600 steps");
    assert!(
        rests.iter().all(|run| *run == 2),
        "{rests:?} steps without the drafter in a row"
    );
}

/// Costs that passed several checks are measured anew, as a check times only a step without the drafter.
#[test]
fn costs_are_measured_anew_after_several_checks() {
    let plans = plans(PAYING, EASY, 1500, 1);
    assert_eq!(fixed(&plans[FIRST..]), 10);
}

/// Costs that stood long while drafts paid are measured anew soon after drafts stopped paying.
#[test]
fn costs_stand_no_longer_once_drafts_do_not_pay() {
    let hard = Text {
        ease: 0.3,
        boast: 1.0,
    };
    for seed in 0..8 {
        let mut payoff = Payoff::default();
        let mut reader = Reader::Payoff(&mut payoff);
        let mut easy = Decoding::new(PAYING, EASY, seed);
        (0..600).for_each(|_| drop(easy.step(&mut reader)));
        let mut hard = Decoding::new(PAYING, hard, seed);
        let plans: Vec<_> = (0..550).map(|_| hard.step(&mut reader).0).collect();
        assert!(fixed(&plans) > 0, "no costs measured in 550 steps");
    }
}

/// A check whose step without the drafter is quicker than a token of drafted steps has every cost measured anew.
#[test]
fn a_check_that_fails_measures_every_cost_anew() {
    let mut payoff = Payoff::default();
    let chances = [0.9, 0.8, 0.7];
    let mut step = |plain: f64| {
        let plan = payoff.plan(BLOCK, None);
        let drafts = plan.as_ref().map(|plan| drafted(plan, &chances));
        let [made, read] = drafts.unwrap_or([0, 0]);
        let took = drafts.map_or(plain, |_| 20.0 + 4.0 * count(read));
        payoff.push(Step {
            plan: plan.as_ref(),
            chances: drafts.map(|_| &chances[..made]),
            read,
            kept: read,
            copied: None,
            time: Duration::from_secs_f64(took / 1e3),
            first: Duration::ZERO,
            further: Duration::ZERO,
        });
        plan
    };
    let first: Vec<_> = (0..FIRST).map(|_| step(30.0)).collect();
    assert_eq!(fixed(&first), 10);
    let later: Vec<_> = (0..40).map(|_| step(7.0)).collect();
    assert_eq!(fixed(&later), 10);
}

/// A step on copied drafts alone, which costs what reading them does, leaves a check to a later step without drafts.
#[test]
fn a_step_on_copied_drafts_ends_no_check() {
    let mut payoff = Payoff::default();
    let mut decoding = Decoding::new(PAYING, EASY, 1);
    let steps = (0..600).take_while(|_| {
        decoding.step(&mut Reader::Payoff(&mut payoff));
        !payoff.measured.checks()
    });
    assert!(steps.count() < 600, "costs that are to be checked");
    let copied = Copies {
        matched: Tokens(40),
        drafts: 2,
    };
    for copied in [None, Some(copied)] {
        let read = copied.map_or(0, |copied| copied.drafts);
        payoff.push(Step {
            plan: None,
            chances: None,
            read,
            kept: read,
            copied,
            time: Duration::from_micros(7_100),
            first: Duration::ZERO,
            further: Duration::ZERO,
        });
        assert!(payoff.measured.checks(), "after {read} copied drafts");
    }
}

/// Drafts that paid are left out once steps that read them are foreseen to take longer than they save, whatever
/// steps took before, and are read again once they are not.
#[test]
fn foreseen_steps_outweigh_those_measured() {
    let machine = Machine {
        plain: 20.0,
        run: 2.0,
        make: 0.5,
        read: 1.0,
        after: 0.0,
        noise: 0.0,
    };
    let mut payoff = Payoff::default();
    decode(machine, EASY, Reader::Payoff(&mut payoff), 300, 5);
    let reads = |each| {
        let steps = StepCosts::line(Seconds::ms(20.0), Seconds::ms(each), BLOCK);
        let plan = payoff.plan(BLOCK, Some(&steps));
        plan.map_or(0, |plan| plan.reads(&[0.9, 0.8]))
    };
    assert_eq!([1.0, 40.0, 1.0].map(reads), [2, 0, 2]);
}

/// Milliseconds a token of an answer on `machine` whose drafter hits by `text`, where every step may copy the `BLOCK`
/// tokens after a match of 40, each of which hits as often as `copies` says; `None` offers no copies.
fn copying(machine: Machine, text: Text, copies: Option<f64>, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut payoff = Payoff::default();
    let (mut time, mut given, mut after) = (0.0, 0, false);
    for at in 0.. {
        if given >= ANSWER {
            break;
        }
        let offer = |drafts| Copies {
            matched: Tokens(40),
            drafts,
        };
        let hit = copies.unwrap_or(0.0);
        let hits = (0..BLOCK).take_while(|_| rng.random_bool(hit)).count();
        let alone = copies.map_or(0, |_| payoff.alone(BLOCK, None, offer(BLOCK)));
        let ease: [f64; BLOCK] = std::array::from_fn(|_| rng.random::<f64>().powf(1.0 / text.ease));
        let kept_at_most = ease.iter().take_while(|p| rng.random_bool(**p)).count();
        let mut all = 1.0;
        let chances = ease.map(|p| {
            all *= p.powf(text.boast);
            #[allow(clippy::cast_possible_truncation)]
            let chance = all as f32;
            chance
        });
        let plan = (alone == 0).then(|| payoff.plan(BLOCK, None)).flatten();
        let drafts = plan.as_ref().map(|plan| drafted(plan, &chances));
        let [made, read] = drafts.unwrap_or([0, 0]);
        let on = match (&plan, copies) {
            (Some(plan), Some(_)) if read < BLOCK => {
                plan.reads_on(read, &chances[..made], offer(BLOCK - read))
            }
            _ => 0,
        };
        let kept = if alone > 0 {
            hits.min(alone)
        } else if kept_at_most >= read {
            read + hits.min(on)
        } else {
            kept_at_most
        };
        let took = if alone > 0 {
            let copying = Machine {
                run: 0.0,
                ..machine
            };
            copying.step(at, Some([0, alone]), after, &mut rng)
        } else {
            machine.step(at, drafts.map(|_| [made, read + on]), after, &mut rng)
        };
        after = drafts.is_some() || alone > 0;
        payoff.push(Step {
            plan: plan.as_ref(),
            chances: drafts.map(|_| &chances[..made]),
            read: read + on + alone,
            kept,
            copied: copies.map(|_| offer(on + alone)),
            time: Duration::from_secs_f64(took / 1e3),
            first: Duration::ZERO,
            further: Duration::from_secs_f64(machine.further(made) / 1e3),
        });
        time += took;
        given += 1 + kept;
    }
    time / count(given)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// On any machine and beside any drafter, copies that nearly always hit make tokens quicker by most of what
    /// reading only them would, as a drafter is taken to do better where they stand, and copies that never hit cost
    /// little, though every step offers them.
    #[test]
    fn copies_are_read_where_they_save_time(machine in machines(), text in texts(), seed in any::<u64>()) {
        let average = |copies| {
            let one = |seed: u64| copying(machine, text, copies, seed);
            (0..4).map(|more| one(seed.wrapping_add(more))).sum::<f64>() / 4.0
        };
        let without = average(None);
        let missing = average(Some(0.0));
        prop_assert!(missing <= 1.15 * without, "{} ms with copies that miss, {} without", missing, without);
        let hitting = average(Some(0.98));
        let block = count(BLOCK);
        let hits: f64 = (1..=BLOCK).map(|n| 0.98_f64.powf(count(n))).sum();
        let only = (machine.plain + machine.after + machine.read * block) / (1.0 + hits);
        let least = without.min(only);
        prop_assert!(hitting <= 1.45 * least, "{} ms with copies that hit, {} at least", hitting, least);
    }
}
