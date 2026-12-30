use super::{Busy, Draft, MoveRan, Part, PartRan, Program, Ran, Span, StepName, forecast};
use crate::drafting::StepCosts;
use crate::example::{Skew, model, one_card, repeating};
use crate::executor::{Executor, Holdings, Input};
use crate::heat::Heats;
use crate::plan::{Action, Entry, Expiry, Item, Moment, Plan, Target, Transition};
use crate::units::{
    Belief, Bytes, Cycle, ExpertId, LaneId, Layer, PoolId, Seconds, StepTokens, Time,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const READ: LaneId = LaneId(0);
const PLACE: Bytes = Bytes::mib(8);

fn span(from: f64, to: f64) -> Span {
    let at = |ms: f64| Time(ms / 1e3);
    Span {
        from: at(from),
        to: at(to),
    }
}

/// A step of two parts that reads an expert the second waits for.
fn small() -> Program {
    let (machine, model) = (one_card(), model(Skew::Even, 1));
    let expert = ExpertId::new(1, 5);
    let read = Action {
        target: Target::Held {
            pool: HOST,
            lane: READ,
            place: PLACE,
        },
        gate: Moment::end(Layer(0)),
        expiry: Expiry::next(Moment::start(Layer(1))),
    };
    let moves = vec![Entry {
        expert,
        steps: vec![read],
    }];
    let held = Holdings::cold(&machine, &model);
    let plan = Plan::new(model.layers, Vec::new());
    let executor = Executor::new(machine.clone(), &model, Transition { moves }, plan, held);
    let mut executor = executor.unwrap();
    let left = executor.left().collect();
    executor
        .handle(Input::Token(Cycle(0)), &mut Vec::new())
        .unwrap();
    let costs = StepCosts::line(Seconds::ms(10.0), Seconds::ms(2.0), 1);
    let part = |layer| Part {
        item: Item::Layer(Layer(layer)),
        lie: vec![(CARD, 40), (HOST, 24), (DISK, 0)],
        forecast: None,
    };
    Program {
        name: StepName { answer: 2, step: 7 },
        machine,
        rows: (3..27).collect(),
        cycle: Cycle(0),
        tokens: StepTokens(2),
        costs: Some(costs),
        draft: Some(Draft {
            most: 4,
            rule: "count(1)".to_owned(),
            chances: vec![Belief(0.75)],
            read: 1,
        }),
        parts: vec![part(0), part(1)],
        moves: left,
    }
}

#[test]
fn a_program_names_each_instruction_in_the_order_of_the_step() {
    let expected = "\
step 7 of answer 2: tokens=2
foreseen ms by tokens: 1=10.00 2=12.00
draft most=4 rule=count(1) made=1 chances=0.75 read=1
layer 3 lie card0=40 host=24 disk=0
copy disk>host 4.5 8.0 MiB gate=layer3.end due=layer4.start+1
layer 4 lie card0=40 host=24 disk=0
";
    assert_eq!(small().text(None), expected);
}

/// What ran stands behind the decision, which stays as it is.
#[test]
fn what_came_of_a_step_follows_each_instruction() {
    let program = small();
    let mut ran = Ran::idle(&program.machine);
    ran.took = Seconds::ms(10.0);
    ran.kept = Some(1);
    let picked = vec![1, 5];
    ran.parts = vec![
        PartRan {
            span: Some(span(1.0, 5.0)),
            picked,
            ..PartRan::default()
        },
        PartRan {
            span: Some(span(5.0, 9.0)),
            waited: Some((span(4.5, 5.0), Some(ExpertId::new(1, 5)))),
            ..PartRan::default()
        },
    ];
    ran.moves = vec![MoveRan {
        began: Some(Time(0.005)),
        ended: Some(Time(0.012)),
        taken: None,
    }];
    ran.devices = vec![
        Busy::of([span(2.0, 4.0)]),
        Busy::of([span(1.0, 2.5), span(5.0, 6.0)]),
    ];
    ran.lanes[0] = (Busy::of([span(5.0, 12.0)]), PLACE);
    let (text, decided) = (program.text(Some(&ran)), program.text(None));
    for line in decided.lines() {
        assert!(text.lines().any(|ran| ran.split(" |").next() == Some(line)));
    }
    for line in [
        " | at=1.000 took=4.000 cpu=2.000(1) card0=1.500(5) none=1.000 longest=cpu",
        "wait layer 4 for=none | at=4.500 waited=0.500 first=4.5",
        " | began=5.000 ended=later",
        "sum cpu busy=2.000 (20 %) idle=8.000 while-card0=2.000",
        "sum card0 busy=2.500 (25 %) idle=7.500 while-cpu=1.500",
        "sum no device busy=6.000 (60 %)",
        "sum lane read busy=5.000 (50 %) idle=5.000 began=8.0 MiB",
    ] {
        assert!(text.contains(line), "{line} in\n{text}");
    }
}

/// Busy and idle times fill a span between them, and what either of two has is what both and each alone have.
#[test]
fn busy_and_idle_times_add_up() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..200 {
        let mut busy = || {
            let spans = (0..rng.random_range(0..6)).map(|_| {
                let from = rng.random_range(0.0..10.0);
                span(from, from + rng.random_range(0.0..4.0))
            });
            Busy::of(spans.collect::<Vec<_>>())
        };
        let (one, two, all) = (busy(), busy(), span(2.0, 9.0));
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b} {one:?} {two:?}");
        let time = |busy: &Busy| busy.time().0;
        near(time(&one.within(all)) + time(&one.idle_in(all)), 7e-3);
        near(time(&one.within(all).and(&one.idle_in(all))), 0.0);
        let sum = time(&one) + time(&two);
        near(time(&one.or(&two)) + time(&one.and(&two)), sum);
    }
}

/// The parts of a forecast come to what the step is expected to take, whose drafts are chosen by it.
#[test]
fn the_parts_of_a_forecast_come_to_the_whole() {
    let (machine, model) = (one_card(), model(Skew::Zipf { exponent: 1.0 }, 1));
    let heats = Heats::steady(&model);
    let holds =
        |pool, expert: ExpertId| pool == CARD && expert.index.0.is_multiple_of(3) || pool == HOST;
    let most = StepTokens(4);
    let costs = StepCosts::expected(&machine, &model, &heats, most, holds);
    for tokens in (1..=most.0).map(StepTokens) {
        let parts = forecast(&machine, &model, &heats, tokens, holds);
        let parts = parts.iter().filter(|(item, _)| *item != Item::Sampling);
        let all: f64 = parts
            .map(|(_, part)| {
                let longest = part.devices.iter().map(|(_, takes)| takes.0);
                part.fixed.0 + part.read.0 + longest.fold(0.0, f64::max)
            })
            .sum();
        assert!((all - costs.of(tokens).0).abs() < 1e-9, "{all} {costs:?}");
    }
}

/// A layer that runs the experts of another once more is forecast as that one is.
#[test]
fn both_runs_of_a_layer_are_forecast_alike() {
    let (owner, again) = (Layer(2), Layer(6));
    let mut machine = one_card();
    machine.layer_fixed.fill(Seconds::ms(1.0));
    let model = repeating(model(Skew::Zipf { exponent: 1.0 }, 1), again, owner);
    let heats = Heats::steady(&model);
    let holds = |pool, expert: ExpertId| pool == CARD && expert.index.0 < 9 || pool == HOST;
    let parts = forecast(&machine, &model, &heats, StepTokens(3), holds);
    let of = |layer| {
        let part = parts.iter().find(|(item, _)| *item == Item::Layer(layer));
        format!("{:?}", part.unwrap().1)
    };
    assert_eq!(of(again), of(owner));
}
