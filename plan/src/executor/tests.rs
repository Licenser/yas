use super::{Copying, Executor, ExecutorError, Holdings, Input, Instance, Output, Wait};
use crate::machine::{Capacity, Device, Lane, Machine, Pool};
use crate::model::Model;
use crate::plan::{Action, Edge, Entry, Event, Expiry, Moment, Plan, Target};
use crate::units::{
    Bytes, Chance, Cycle, DeviceId, ExpertId, Experts, LaneId, Layer, Layers, Picks, PoolId, Rank,
    Rate, Rates, Seconds, Slot, Slots, Step,
};

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const CARD1: PoolId = PoolId(3);
const READ: LaneId = LaneId(0);
const UP: LaneId = LaneId(1);
const DOWN: LaneId = LaneId(2);
const UP1: LaneId = LaneId(3);

/// A machine with host memory and two cards that hold so many experts of one MiB each, and a read
/// lane with `reads` slots; the other lanes have one slot each.
fn machine(host: u64, card: u64, reads: u32) -> Machine {
    let memory = |name: &str, experts: u64| Pool {
        name: name.to_owned(),
        capacity: Capacity::Bytes(Bytes::mib(experts)),
    };
    let disk = Pool {
        name: "disk".to_owned(),
        capacity: Capacity::Everything,
    };
    let lane = |name: &str, from, to, slots| Lane {
        name: name.to_owned(),
        from,
        to,
        rates: Rates::flat(Rate::gb(1.0)),
        slots: Slots(slots),
        over: None,
    };
    let device = |name: &str, pool, ms| Device {
        name: name.to_owned(),
        pool,
        rates: Rates::flat(Rate(Bytes::mib(1).0 as f64 / Seconds::ms(ms).0)),
        times: 1,
    };
    Machine {
        name: "test".to_owned(),
        pools: vec![
            disk,
            memory("host", host),
            memory("card0", card),
            memory("card1", card),
        ],
        lanes: vec![
            lane("read", DISK, HOST, reads),
            lane("up0", HOST, CARD, 1),
            lane("down0", CARD, HOST, 1),
            lane("up1", HOST, CARD1, 1),
        ],
        devices: vec![
            device("cpu", HOST, 1.0),
            device("card0", CARD, 0.1),
            device("card1", CARD1, 0.2),
        ],
        layer_fixed: vec![Seconds::ms(0.1); 4],
    }
}

/// A model of 4 layers of 8 experts of one MiB, all as likely.
fn model() -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(4),
        experts: Experts(8),
        expert_bytes: vec![Bytes::mib(1); 4],
        picks: Picks(2),
        chances: vec![Chance(1.0); 32],
    }
}

fn expert(index: u32) -> ExpertId {
    ExpertId::new(0, index)
}

fn start(layer: u32) -> Moment {
    Moment::start(Layer(layer))
}

fn end(layer: u32) -> Moment {
    Moment::end(Layer(layer))
}

/// An action that copies into `pool` over `lane` after `gate`, due by the end of the cycle.
fn held(pool: PoolId, lane: LaneId, gate: Moment) -> Action {
    Action {
        target: Target::Held { pool, lane },
        gate,
        expiry: Expiry::within(end(3)),
    }
}

/// An action that drops from `pool` after `gate`, due by the end of the cycle.
fn dropped(pool: PoolId, gate: Moment) -> Action {
    Action {
        target: Target::Dropped { pool },
        gate,
        expiry: Expiry::within(end(3)),
    }
}

fn entry(index: u32, steps: Vec<Action>) -> Entry {
    Entry {
        expert: expert(index),
        steps,
    }
}

/// An executor of `entries` on `machine`, from the holdings `warm` adds to a cold start.
fn executor(machine: Machine, entries: Vec<Entry>, warm: &[(PoolId, u32)]) -> Executor {
    let model = model();
    let mut held = Holdings::cold(&machine, &model);
    for &(pool, index) in warm {
        held.set(pool, expert(index), true);
    }
    Executor::new(machine, &model, Plan { entries }, held).unwrap()
}

fn event(cycle: u32, moment: Moment) -> Input {
    Input::Event(Event {
        cycle: Cycle(cycle),
        moment,
    })
}

fn feed(executor: &mut Executor, input: Input) -> Vec<Output> {
    let mut out = Vec::new();
    executor.handle(input, &mut out).unwrap();
    out
}

fn copies(out: &[Output]) -> Vec<Copying> {
    let copy = |output: &Output| match output {
        Output::Copy(copy) => Some(*copy),
        _ => None,
    };
    out.iter().filter_map(copy).collect()
}

/// The experts copied in `out`, and where to.
fn copied(out: &[Output]) -> Vec<(u32, PoolId)> {
    let pairs = copies(out).into_iter();
    pairs.map(|copy| (copy.expert.index.0, copy.to)).collect()
}

/// The experts dropped in `out`, and from where.
fn drops(out: &[Output]) -> Vec<(u32, PoolId)> {
    let drop = |output: &Output| match output {
        Output::Drop(drop) => Some((drop.expert.index.0, drop.pool)),
        _ => None,
    };
    out.iter().filter_map(drop).collect()
}

/// What each expert in `out` waits for last.
fn waits(out: &[Output]) -> Vec<(u32, Option<Wait>)> {
    let mut last: Vec<(u32, Option<Wait>)> = Vec::new();
    for output in out {
        if let Output::Wait(waiting) = output {
            let index = waiting.expert.index.0;
            last.retain(|(other, _)| *other != index);
            last.push((index, waiting.wait));
        }
    }
    last.sort_by_key(|(index, _)| *index);
    last
}

fn expired(out: &[Output]) -> usize {
    let expired = out
        .iter()
        .filter(|output| matches!(output, Output::WouldExpire(_)));
    expired.count()
}

/// The event that happened in `out`, if any.
fn happened(out: &[Output]) -> Option<Event> {
    out.iter().find_map(|output| match output {
        Output::Happens(event) => Some(*event),
        _ => None,
    })
}

/// Tells `executor` that every copy in `out` is done, and returns what that brought.
fn finish(executor: &mut Executor, out: &[Output]) -> Vec<Output> {
    let mut brought = Vec::new();
    for copy in copies(out) {
        brought.extend(feed(executor, Input::Copied(copy.instance)));
    }
    brought
}

#[test]
fn a_target_that_holds_is_done_at_once() {
    let plan = vec![entry(0, vec![held(HOST, READ, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[(HOST, 0)]);
    let out = feed(&mut executor, event(0, start(0)));
    assert!(copies(&out).is_empty());
    assert_eq!(executor.counts().done_at_once, 1);
}

#[test]
fn a_copy_waits_for_its_gate() {
    let plan = vec![entry(0, vec![held(HOST, READ, end(1))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = feed(&mut executor, event(0, start(1)));
    assert!(copies(&out).is_empty());
    assert_eq!(waits(&out), vec![(0, Some(Wait::Gate))]);
    let out = feed(&mut executor, event(0, end(1)));
    assert_eq!(copied(&out), vec![(0, HOST)]);
}

#[test]
fn a_copy_waits_for_its_source() {
    let plan = vec![entry(0, vec![held(CARD, UP, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = feed(&mut executor, event(0, start(0)));
    assert!(copies(&out).is_empty());
    assert_eq!(waits(&out), vec![(0, Some(Wait::Source { pool: HOST }))]);
}

#[test]
fn an_entry_moves_on_once_its_copy_is_done() {
    let steps = vec![held(HOST, READ, start(0)), held(CARD, UP, start(0))];
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, steps)], &[]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), vec![(0, HOST)]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), vec![(0, CARD)]);
    let out = finish(&mut executor, &out);
    assert!(out.iter().all(|output| matches!(output, Output::Wait(_))));
    assert!(executor.holds(HOST, expert(0)) && executor.holds(CARD, expert(0)));
}

#[test]
fn each_expert_takes_the_space_of_its_layers_experts() {
    // The host has room for four experts of layer 0, or for one of layer 1 and one of layer 0.
    let mut model = model();
    model.expert_bytes[1] = Bytes::mib(3);
    let read = |layer, index| Entry {
        expert: ExpertId::new(layer, index),
        steps: vec![held(HOST, READ, start(0))],
    };
    let plan = Plan {
        entries: vec![read(1, 0), read(0, 0), read(0, 1)],
    };
    let machine = machine(4, 2, 3);
    let cold = Holdings::cold(&machine, &model);
    let mut executor = Executor::new(machine, &model, plan, cold).unwrap();
    feed(&mut executor, event(0, start(0)));
    assert_eq!(executor.used(HOST), Bytes::mib(4));
    assert_eq!(executor.running(READ), 2);
}

#[test]
fn freed_space_goes_to_the_earliest_waiting_copy() {
    // The host is full with expert 7; the entry that drops it is last in plan order.
    let plan = vec![
        entry(0, vec![held(HOST, READ, start(0))]),
        entry(1, vec![held(HOST, READ, start(0))]),
        entry(7, vec![dropped(HOST, end(0))]),
    ];
    let mut executor = executor(machine(1, 4, 4), plan, &[(HOST, 7)]);
    let out = feed(&mut executor, event(0, start(0)));
    assert!(copies(&out).is_empty());
    let space = Some(Wait::Space { pool: HOST });
    assert_eq!(
        waits(&out),
        vec![(0, space), (1, space), (7, Some(Wait::Gate))]
    );
    // The drop is later in plan order, yet its space goes to the first entry in the same event.
    let out = feed(&mut executor, event(0, end(0)));
    assert_eq!(drops(&out), vec![(7, HOST)]);
    assert_eq!(copied(&out), vec![(0, HOST)]);
    // Entry 7 moves on to the next cycle, where it waits for its gate again.
    assert_eq!(waits(&out), vec![(0, None), (7, Some(Wait::Gate))]);
}

#[test]
fn no_later_copy_takes_space_ahead_of_an_earlier_one() {
    // The host has room for two. Entry 0 reads and takes the one read slot; entry 1 waits for the
    // slot and so keeps the other place; entry 2 comes from the card on a free lane, but must
    // not take that place.
    let plan = vec![
        entry(0, vec![held(HOST, READ, start(0))]),
        entry(1, vec![held(HOST, READ, start(0))]),
        entry(2, vec![held(HOST, DOWN, start(0))]),
    ];
    let mut executor = executor(machine(2, 4, 1), plan, &[(CARD, 2)]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), vec![(0, HOST)]);
    let lane = Some(Wait::Lane { lane: READ });
    let space = Some(Wait::Space { pool: HOST });
    assert_eq!(waits(&out), vec![(1, lane), (2, space)]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), vec![(1, HOST)]);
    assert!(!waits(&out).iter().any(|(index, _)| *index == 2));
    assert_eq!(executor.used(HOST), Bytes::mib(2));
}

#[test]
fn a_wait_in_one_pool_holds_up_no_other() {
    let plan = vec![
        entry(0, vec![held(CARD, UP, start(0))]),
        entry(1, vec![held(CARD1, UP1, start(0))]),
    ];
    let warm = [(HOST, 0), (HOST, 1), (CARD, 5)];
    let mut executor = executor(machine(4, 1, 1), plan, &warm);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), vec![(1, CARD1)]);
    assert_eq!(waits(&out), vec![(0, Some(Wait::Space { pool: CARD }))]);
}

#[test]
fn a_read_and_a_copy_from_a_card_start_together_where_the_host_has_room() {
    let plan = vec![
        entry(0, vec![held(HOST, DOWN, start(0))]),
        entry(1, vec![held(HOST, READ, start(0))]),
    ];
    let mut executor = executor(machine(2, 4, 1), plan, &[(CARD, 0)]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), vec![(0, HOST), (1, HOST)]);
}

#[test]
fn a_lane_runs_no_more_copies_than_its_slots() {
    let plan = (0..3).map(|index| entry(index, vec![held(HOST, READ, start(0))]));
    let mut executor = executor(machine(8, 4, 2), plan.collect(), &[]);
    let out = feed(&mut executor, event(0, start(0)));
    let slots: Vec<Slot> = copies(&out).iter().map(|copy| copy.slot).collect();
    assert_eq!(slots, vec![Slot(0), Slot(1)]);
    assert_eq!(executor.running(READ), 2);
    assert_eq!(waits(&out), vec![(2, Some(Wait::Lane { lane: READ }))]);
    let first = copies(&out)[0].instance;
    let out = feed(&mut executor, Input::Copied(first));
    let copy = copies(&out);
    assert_eq!((copy[0].expert, copy[0].slot), (expert(2), Slot(0)));
}

/// Runs cycle `cycle` of a four-layer plan, finishing every copy at once, and returns everything
/// that came out.
fn cycle(executor: &mut Executor, cycle: u32) -> Vec<Output> {
    let mut all = Vec::new();
    for layer in 0..4 {
        for moment in [start(layer), end(layer)] {
            let mut out = feed(executor, event(cycle, moment));
            while !copies(&out).is_empty() {
                let brought = finish(executor, &out);
                all.append(&mut out);
                out = brought;
            }
            all.append(&mut out);
        }
    }
    all
}

#[test]
fn the_first_cycle_makes_every_move_and_later_ones_only_rotate() {
    let rotating = vec![
        held(HOST, READ, start(0)),
        held(CARD, UP, start(1)),
        dropped(CARD, end(2)),
    ];
    let plan = vec![
        entry(
            0,
            vec![held(HOST, READ, start(0)), held(CARD, UP, start(0))],
        ),
        entry(1, vec![held(HOST, READ, start(0))]),
        entry(2, rotating),
    ];
    let mut executor = executor(machine(4, 4, 2), plan, &[]);
    let first = cycle(&mut executor, 0);
    let moves = [(0, HOST), (1, HOST), (2, HOST), (0, CARD), (2, CARD)];
    let mut made = copied(&first);
    made.sort();
    let mut want = moves.to_vec();
    want.sort();
    assert_eq!(made, want);
    assert_eq!(drops(&first), vec![(2, CARD)]);
    for later in 1..4 {
        let out = cycle(&mut executor, later);
        assert_eq!(copied(&out), vec![(2, CARD)]);
        assert_eq!(drops(&out), vec![(2, CARD)]);
        let instances = copies(&out)
            .iter()
            .map(|copy| copy.instance.cycle)
            .collect::<Vec<_>>();
        assert_eq!(instances, vec![Cycle(later)]);
    }
}

#[test]
fn a_cycle_with_nothing_to_rotate_does_nothing() {
    let plan = vec![
        entry(
            0,
            vec![held(HOST, READ, start(0)), held(CARD, UP, start(2))],
        ),
        entry(1, vec![held(HOST, READ, end(1))]),
    ];
    let mut executor = executor(machine(4, 4, 2), plan, &[]);
    cycle(&mut executor, 0);
    let before = executor.counts();
    let out = cycle(&mut executor, 1);
    assert!(copied(&out).is_empty() && drops(&out).is_empty());
    let after = executor.counts();
    assert_eq!((after.copies, after.drops), (before.copies, before.drops));
    assert_eq!(after.done_at_once, before.done_at_once + 3);
}

#[test]
fn an_event_waits_for_the_steps_due_by_it() {
    // The copy is due by the start of layer 2, and the drop by the end of the cycle.
    let copy = Action {
        expiry: Expiry::within(start(2)),
        ..held(CARD, UP, start(1))
    };
    let steps = vec![copy, dropped(CARD, end(2))];
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, steps)], &[(HOST, 0)]);
    let out = feed(&mut executor, event(0, start(1)));
    let running = copies(&out)[0].instance;
    assert!(happened(&feed(&mut executor, event(0, end(1)))).is_some());
    // The start of layer 2 is due while the copy runs, so it waits, and that is counted.
    let out = feed(&mut executor, event(0, start(2)));
    assert_eq!((happened(&out), expired(&out)), (None, 1));
    assert_eq!(executor.missing().unwrap().instance, running);
    // No later event can come before it.
    let early = executor.handle(event(0, end(2)), &mut Vec::new());
    assert!(matches!(early, Err(ExecutorError::StillDue { .. })));
    // It happens once the copy is done, and the copy isn't counted again.
    let out = feed(&mut executor, Input::Copied(running));
    let due = Event {
        cycle: Cycle(0),
        moment: start(2),
    };
    assert_eq!((happened(&out), expired(&out)), (Some(due), 0));
    assert!(executor.holds(CARD, expert(0)) && executor.missing().is_none());
    assert_eq!(executor.counts().would_expire, 1);
    assert_eq!(
        drops(&feed(&mut executor, event(0, end(2)))),
        vec![(0, CARD)]
    );
}

#[test]
fn an_event_does_not_wait_for_steps_due_later() {
    let copy = Action {
        expiry: Expiry::next(start(1)),
        ..held(HOST, READ, start(0))
    };
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, vec![copy])], &[]);
    let running = copies(&feed(&mut executor, event(0, start(0))))[0].instance;
    for layer in 0..4 {
        for moment in [start(layer), end(layer)]
            .into_iter()
            .skip(usize::from(layer == 0))
        {
            let out = feed(&mut executor, event(0, moment));
            assert_eq!((happened(&out).is_some(), expired(&out)), (true, 0));
        }
    }
    feed(&mut executor, event(1, start(0)));
    feed(&mut executor, event(1, end(0)));
    let out = feed(&mut executor, event(1, start(1)));
    assert_eq!((happened(&out), expired(&out)), (None, 1));
    let out = feed(&mut executor, Input::Copied(running));
    assert!(happened(&out).is_some());
}

#[test]
fn an_event_waits_for_a_due_step_behind_one_that_is_not_due() {
    let due = Action {
        expiry: Expiry::within(start(1)),
        ..held(CARD, UP, start(0))
    };
    let plan = vec![entry(0, vec![held(HOST, READ, start(0)), due])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let read = feed(&mut executor, event(0, start(0)));
    feed(&mut executor, event(0, end(0)));
    let out = feed(&mut executor, event(0, start(1)));
    assert_eq!((happened(&out), expired(&out)), (None, 1));
    // The read alone isn't enough: the copy to the card that follows it is the step that is due.
    let copy = finish(&mut executor, &read);
    assert_eq!((happened(&copy), copied(&copy)), (None, vec![(0, CARD)]));
    assert!(happened(&finish(&mut executor, &copy)).is_some());
}

#[test]
fn a_picked_expert_runs_where_it_lies() {
    let plan = vec![entry(0, vec![held(HOST, READ, start(0))])];
    let warm = [(CARD, 1), (HOST, 2), (HOST, 3), (CARD, 3), (CARD1, 4)];
    let mut executor = executor(machine(4, 4, 1), plan, &warm);
    let (run, places) = executor.run(expert(1)).unwrap();
    assert_eq!((run.device, run.from, places.0), (DeviceId(1), CARD, 1));
    let (run, _) = executor.run(expert(2)).unwrap();
    assert_eq!((run.device, run.cost), (DeviceId(0), Seconds::ms(1.0)));
    let (run, _) = executor.run(expert(4)).unwrap();
    assert_eq!(run.device, DeviceId(2));
    assert_eq!(executor.counts().two_places, 0);
    // One on the host and a card runs on the card, the fastest, and counts as in two places.
    let (run, places) = executor.run(expert(3)).unwrap();
    assert_eq!((run.device, places.0), (DeviceId(1), 2));
    assert_eq!(executor.counts().two_places, 1);
    // One only on the disk is read into the host and run there.
    let (run, places) = executor.run(expert(6)).unwrap();
    assert_eq!((run.device, run.from, places.0), (DeviceId(0), DISK, 0));
    assert_eq!((run.read, run.cost), (Some(READ), Seconds::ms(1.0)));
    assert_eq!(executor.counts().runs, 5);
}

#[test]
fn a_picked_expert_is_not_copied_to_run() {
    let plan = vec![entry(0, vec![held(CARD, UP, start(1))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[(HOST, 0)]);
    feed(&mut executor, event(0, start(0)));
    let (run, _) = executor.run(expert(0)).unwrap();
    assert_eq!(run.from, HOST);
    assert_eq!(executor.running(UP), 0);
}

#[test]
fn events_go_forward() {
    let plan = Vec::new();
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    feed(&mut executor, event(1, start(0)));
    let mut out = Vec::new();
    let back = executor.handle(event(0, end(3)), &mut out);
    assert!(matches!(back, Err(ExecutorError::EventBack { .. })));
    let again = executor.handle(event(1, start(0)), &mut out);
    assert!(matches!(again, Err(ExecutorError::EventBack { .. })));
}

#[test]
fn only_a_running_copy_can_be_done() {
    let plan = vec![entry(0, vec![held(HOST, READ, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let stray = Instance {
        rank: Rank(0),
        cycle: Cycle(0),
        step: Step(0),
    };
    let mut out = Vec::new();
    let done = executor.handle(Input::Copied(stray), &mut out);
    assert_eq!(done, Err(ExecutorError::UnknownCopy(stray)));
    let elsewhere = Instance {
        rank: Rank(5),
        ..stray
    };
    let done = executor.handle(Input::Copied(elsewhere), &mut out);
    assert_eq!(done, Err(ExecutorError::UnknownCopy(elsewhere)));
}

#[test]
fn the_first_holdings_must_fit() {
    let model = model();
    let machine = machine(1, 4, 1);
    let mut held = Holdings::cold(&machine, &model);
    held.set(HOST, expert(0), true);
    held.set(HOST, expert(1), true);
    let plan = Plan::default();
    let made = Executor::new(machine, &model, plan, held);
    assert_eq!(made.err(), Some(ExecutorError::Overfull(HOST)));
}

#[test]
fn a_gate_opens_at_its_own_event() {
    let plan = vec![entry(0, vec![held(HOST, READ, end(2))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = feed(
        &mut executor,
        event(
            0,
            Moment {
                layer: Layer(2),
                edge: Edge::Start,
            },
        ),
    );
    assert!(copies(&out).is_empty());
    let out = feed(&mut executor, event(0, end(2)));
    assert_eq!(copies(&out)[0].instance.cycle, Cycle(0));
}

/// An action that brings an expert to the card by way of the host from the cycle's start on.
fn brought() -> Action {
    let target = Target::Brought {
        pool: CARD,
        by: READ,
        lane: UP,
    };
    Action {
        target,
        ..held(CARD, UP, start(0))
    }
}

/// The plan that brings the first `count` experts to the card.
fn bringing(count: u32) -> Vec<Entry> {
    let entries = (0..count).map(|index| entry(index, vec![brought()]));
    entries.collect()
}

#[test]
fn an_expert_brought_by_way_of_the_host_leaves_it_again() {
    let mut executor = executor(machine(1, 2, 2), bringing(2), &[]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), [(0, HOST)]);
    let space = Some(Wait::Space { pool: HOST });
    assert_eq!(waits(&out), [(1, space)]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), [(0, CARD)]);
    // Layer 0 runs, which may run the expert from the host until it ends.
    let out = finish(&mut executor, &out);
    assert!(drops(&out).is_empty() && copied(&out).is_empty());
    let out = feed(&mut executor, event(0, end(0)));
    assert_eq!(
        (drops(&out), copied(&out)),
        (vec![(0, HOST)], vec![(1, HOST)])
    );
    let out = finish(&mut executor, &out);
    let out = finish(&mut executor, &out);
    assert_eq!(drops(&out), [(1, HOST)]);
    assert_eq!(
        (executor.used(HOST), executor.used(CARD)),
        (Bytes(0), Bytes::mib(2))
    );
}

#[test]
fn an_expert_sets_out_only_once_it_has_room_where_it_goes() {
    let mut executor = executor(machine(4, 1, 2), bringing(2), &[]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), [(0, HOST)]);
    assert_eq!(waits(&out), [(1, Some(Wait::Space { pool: CARD }))]);
    assert_eq!(executor.used(HOST), Bytes::mib(1));
}

#[test]
fn an_expert_the_host_held_before_goes_straight_to_the_card_and_stays_there() {
    let mut executor = executor(machine(4, 1, 2), bringing(1), &[(HOST, 0)]);
    let out = feed(&mut executor, event(0, start(0)));
    assert_eq!(copied(&out), [(0, CARD)]);
    finish(&mut executor, &out);
    let out = feed(&mut executor, event(0, end(0)));
    assert!(drops(&out).is_empty() && executor.holds(HOST, expert(0)));
}

/// However little room the host has, every expert the card has room for arrives, in one cycle, and the
/// host is empty again; the next cycle finds them there.
#[test]
fn every_expert_brought_arrives_in_any_room() {
    for (host, card, reads) in (1..4).flat_map(|h| (1..5).map(move |c| (h, c, 1 + c as u32 % 3))) {
        let count = card as u32;
        let mut executor = executor(machine(host, card, reads), bringing(count), &[]);
        let mut running = feed(&mut executor, event(0, start(0)));
        running.extend(feed(&mut executor, event(0, end(0))));
        while !copies(&running).is_empty() {
            running = finish(&mut executor, &running);
            assert!(executor.used(HOST) <= Bytes::mib(host));
            assert!(executor.used(CARD) <= Bytes::mib(card));
        }
        let what = format!("{host} {card} {reads}");
        assert!(
            (0..count).all(|index| executor.holds(CARD, expert(index))),
            "{what}"
        );
        assert_eq!(executor.used(HOST), Bytes(0), "{what}");
        let copied = u64::from(2 * count);
        assert_eq!(executor.counts().copies, copied, "{what}");
        for moment in (1..4).flat_map(|layer| [start(layer), end(layer)]) {
            feed(&mut executor, event(0, moment));
        }
        feed(&mut executor, event(1, start(0)));
        assert_eq!(executor.counts().copies, copied, "{what}");
    }
}
