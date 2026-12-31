use super::{
    Computing, Copying, Executor, ExecutorError, Holdings, Input, Instance, List, Output, Updating,
    Wait, undone,
};
use crate::example::{self, Skew, repeating};
use crate::heat::Heats;
use crate::machine::{Alike, Capacity, Device, Lane, Machine, Pool};
use crate::model::{LayerType, Model};
use crate::plan::{
    Action, Edge, Entry, Event, Expiry, Item, Moment, Plan, PlanError, Target, Transition, ranked,
};
use crate::planner::Hottest;
use crate::units::{
    Bytes, Chance, Cycle, DeviceId, ExpertId, Experts, LaneId, Layer, Layers, Picks, PlaceCount,
    PoolId, Rank, Rate, Rates, Seconds, Slot, Slots, Step,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashSet;

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const CARD1: PoolId = PoolId(3);
const READ: LaneId = LaneId(0);
const UP: LaneId = LaneId(1);
const DOWN: LaneId = LaneId(2);
const UP1: LaneId = LaneId(3);

/// The size of an expert, and of a place for one.
const ONE: Bytes = Bytes::mib(1);

/// Places by their size in MiB, the smallest first, and how many there are of each.
fn places(places: &[(u64, u32)]) -> Capacity {
    let alike = |&(mib, count): &(u64, u32)| Alike {
        bytes: Bytes::mib(mib),
        count: PlaceCount(count),
    };
    Capacity::Places(places.iter().map(alike).collect())
}

/// A machine with host memory and two cards that hold so many experts of one MiB each, and a read
/// lane with `reads` slots; the other lanes have one slot each.
fn machine(host: u64, card: u64, reads: u32) -> Machine {
    let memory = |name: &str, experts: u64| Pool {
        name: name.to_owned(),
        capacity: places(&[(1, experts as u32)]),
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
        row: (pool != HOST).then_some(Seconds::ms(0.1)),
        trip: None,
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
        begin: Seconds(0.0),
        layer_fixed: vec![Seconds::ms(0.1); 4],
        head: Seconds(0.0),
        sampling: Seconds(0.0),
        sizes: Vec::new(),
        adds: None,
        drafter: None,
    }
}

/// A model of 4 layers of 8 experts of one MiB, all as likely.
fn model() -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(4),
        experts: Experts(8),
        expert_bytes: vec![Bytes::mib(1); 4],
        own_bytes: Vec::new(),
        picks: Picks(2),
        chances: vec![Chance(1.0); 32],
        types: Vec::new(),
        own: Vec::new(),
    }
}

/// The looped layer of [`looped`].
const LOOPED: Layer = Layer(3);

/// The test model, its last layer looped.
fn looped() -> Model {
    let types = [LayerType::Once; 3].into_iter().chain([LayerType::Looped]);
    Model {
        types: types.collect(),
        own: Vec::new(),
        ..model()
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
        target: Target::Held {
            pool,
            lane,
            place: ONE,
        },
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
    moving(machine, Vec::new(), entries, warm)
}

/// As [`executor`], with `moves` made once before.
fn moving(
    machine: Machine,
    moves: Vec<Entry>,
    entries: Vec<Entry>,
    warm: &[(PoolId, u32)],
) -> Executor {
    let model = model();
    let mut held = Holdings::cold(&machine, &model);
    for &(pool, index) in warm {
        held.put(pool, expert(index), ONE);
    }
    let plan = Plan::new(model.layers, entries);
    Executor::new(machine, &model, Transition { moves }, plan, held).unwrap()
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

/// The wait for one of the places in `pool` for an expert.
fn space(pool: PoolId) -> Option<Wait> {
    Some(Wait::Space { pool, place: ONE })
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

/// What each expert that waits, waits for now.
fn waiting(executor: &Executor) -> Vec<(u32, Option<Wait>)> {
    let entries = executor.plan.entries.iter();
    let entries = entries.zip(&executor.progress.cursors);
    let waits = entries.map(|(entry, cursor)| (entry.expert.index.0, cursor.wait));
    waits.filter(|(_, wait)| wait.is_some()).collect()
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

/// The item started in `out`, if any.
fn started(out: &[Output]) -> Option<Item> {
    out.iter().find_map(|output| match output {
        Output::Compute(computing) => Some(computing.item),
        _ => None,
    })
}

/// Tells `executor` that every copy and row in `out` is done, and what that brings as well; returns all.
fn finish_all(executor: &mut Executor, mut out: Vec<Output>) -> Vec<Output> {
    let mut all = Vec::new();
    while !(copies(&out).is_empty() && updates(&out).is_empty()) {
        let brought = finish(executor, &out);
        all.append(&mut out);
        out = brought;
    }
    all.append(&mut out);
    all
}

/// Goes on by an item: tells `executor` that the one computed is done, or that the next cycle's token is
/// there; gives what that brought.
fn go_on(executor: &mut Executor) -> Vec<Output> {
    let done = executor.computing().map(Input::Computed);
    let token = Input::Token(executor.place.cycle);
    feed(executor, done.unwrap_or(token))
}

/// Goes on until `moment` of `cycle` happens or is due; gives what that brought at last, the start of the
/// next item with the end of one.
fn reach(executor: &mut Executor, cycle: u32, moment: Moment) -> Vec<Output> {
    let cycle = Cycle(cycle);
    let want = Event { cycle, moment };
    loop {
        let out = go_on(executor);
        if executor.seen.max(executor.due) >= Some(want) {
            return out;
        }
    }
}

/// The rows that `out` has brought up to date: their cycles, layers and pools.
fn updates(out: &[Output]) -> Vec<(u32, u32, PoolId)> {
    let update = |output: &Output| match output {
        Output::Update(row) => Some((row.cycle.0, row.layer.0, row.pool)),
        _ => None,
    };
    out.iter().filter_map(update).collect()
}

/// Tells `executor` that every copy and row in `out` is done, and returns what that brought.
fn finish(executor: &mut Executor, out: &[Output]) -> Vec<Output> {
    let mut brought = Vec::new();
    for output in out {
        let done = match output {
            Output::Copy(copy) => Input::Copied(copy.instance),
            Output::Update(row) => Input::Updated(*row),
            _ => continue,
        };
        brought.extend(feed(executor, done));
    }
    brought
}

#[test]
fn a_target_that_holds_is_done_at_once() {
    let plan = vec![entry(0, vec![held(HOST, READ, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[(HOST, 0)]);
    let out = reach(&mut executor, 0, start(0));
    assert!(copies(&out).is_empty());
    assert_eq!(executor.counts().done_at_once, 1);
}

#[test]
fn a_copy_waits_for_its_gate() {
    let plan = vec![entry(0, vec![held(HOST, READ, end(1))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = reach(&mut executor, 0, start(1));
    assert!(copies(&out).is_empty());
    assert_eq!(waiting(&executor), vec![(0, Some(Wait::Gate))]);
    let out = reach(&mut executor, 0, end(1));
    assert_eq!(copied(&out), vec![(0, HOST)]);
}

#[test]
fn a_copy_waits_for_its_source() {
    let plan = vec![entry(0, vec![held(CARD, UP, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = reach(&mut executor, 0, start(0));
    assert!(copies(&out).is_empty());
    assert_eq!(
        waiting(&executor),
        vec![(0, Some(Wait::Source { pool: HOST }))]
    );
}

#[test]
fn an_entry_moves_on_once_its_copy_is_done() {
    let steps = vec![held(HOST, READ, start(0)), held(CARD, UP, start(0))];
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, steps)], &[]);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), vec![(0, HOST)]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), vec![(0, CARD)]);
    let out = finish(&mut executor, &out);
    assert!(out.iter().all(|output| matches!(output, Output::Wait(_))));
    assert!(executor.holds(HOST, expert(0)) && executor.holds(CARD, expert(0)));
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
    let out = reach(&mut executor, 0, start(0));
    assert!(copies(&out).is_empty());
    assert_eq!(
        waiting(&executor),
        vec![(0, space(HOST)), (1, space(HOST)), (7, Some(Wait::Gate))]
    );
    // The drop is later in plan order, yet its space goes to the first entry in the same event.
    let out = reach(&mut executor, 0, end(0));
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
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), vec![(0, HOST)]);
    let lane = Some(Wait::Lane { lane: READ });
    assert_eq!(waiting(&executor), vec![(1, lane), (2, space(HOST))]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), vec![(1, HOST)]);
    // Entry 0 is done, and waits for the next cycle.
    assert_eq!(
        waiting(&executor),
        vec![(0, Some(Wait::Gate)), (2, space(HOST))]
    );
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
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), vec![(1, CARD1)]);
    assert_eq!(waiting(&executor), vec![(0, space(CARD))]);
}

#[test]
fn a_read_and_a_copy_from_a_card_start_together_where_the_host_has_room() {
    let plan = vec![
        entry(0, vec![held(HOST, DOWN, start(0))]),
        entry(1, vec![held(HOST, READ, start(0))]),
    ];
    let mut executor = executor(machine(2, 4, 1), plan, &[(CARD, 0)]);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), vec![(0, HOST), (1, HOST)]);
}

#[test]
fn a_lane_runs_no_more_copies_than_its_slots() {
    let plan = (0..3).map(|index| entry(index, vec![held(HOST, READ, start(0))]));
    let mut executor = executor(machine(8, 4, 2), plan.collect(), &[]);
    let out = reach(&mut executor, 0, start(0));
    let slots: Vec<Slot> = copies(&out).iter().map(|copy| copy.slot).collect();
    assert_eq!(slots, vec![Slot(0), Slot(1)]);
    assert_eq!(executor.running(READ), 2);
    assert_eq!(
        waiting(&executor),
        vec![(2, Some(Wait::Lane { lane: READ }))]
    );
    let first = copies(&out)[0].instance;
    let out = feed(&mut executor, Input::Copied(first));
    let copy = copies(&out);
    assert_eq!((copy[0].expert, copy[0].slot), (expert(2), Slot(0)));
}

/// Runs a cycle, finishing every copy at once, and returns everything that came out.
fn cycle(executor: &mut Executor) -> Vec<Output> {
    let mut all = Vec::new();
    loop {
        let out = go_on(executor);
        all.extend(finish_all(executor, out));
        if executor.computing().is_none() {
            return all;
        }
    }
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
    let first = cycle(&mut executor);
    let moves = [(0, HOST), (1, HOST), (2, HOST), (0, CARD), (2, CARD)];
    let mut made = copied(&first);
    made.sort();
    let mut want = moves.to_vec();
    want.sort();
    assert_eq!(made, want);
    assert_eq!(drops(&first), vec![(2, CARD)]);
    for later in 1..4 {
        let out = cycle(&mut executor);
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
    cycle(&mut executor);
    let before = executor.counts();
    let out = cycle(&mut executor);
    assert!(copied(&out).is_empty() && drops(&out).is_empty());
    let after = executor.counts();
    assert_eq!((after.copies, after.drops), (before.copies, before.drops));
    assert_eq!(after.done_at_once, before.done_at_once + 3);
}

#[test]
fn an_item_waits_for_the_steps_due_by_its_start() {
    // The copy is due by the start of layer 2, and the drop by the end of the cycle.
    let copy = Action {
        expiry: Expiry::within(start(2)),
        ..held(CARD, UP, start(1))
    };
    let steps = vec![copy, dropped(CARD, end(2))];
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, steps)], &[(HOST, 0)]);
    let out = reach(&mut executor, 0, start(1));
    let running = copies(&out)[0].instance;
    // Layer 2 is next while the copy runs, so it waits, and that is counted.
    let out = reach(&mut executor, 0, start(2));
    assert_eq!((started(&out), expired(&out)), (None, 1));
    assert_eq!(executor.missing().unwrap().instance, running);
    assert_eq!(executor.action(running), Some(&copy));
    // It starts once the copy is done, and the copy isn't counted again.
    let out = feed(&mut executor, Input::Copied(running));
    let layer = Item::Layer(Layer(2));
    assert_eq!((started(&out), expired(&out)), (Some(layer), 0));
    assert!(executor.holds(CARD, expert(0)) && executor.missing().is_none());
    assert_eq!(executor.counts().would_expire, 1);
    assert_eq!(drops(&reach(&mut executor, 0, end(2))), vec![(0, CARD)]);
}

#[test]
fn an_item_does_not_wait_for_steps_due_later() {
    let copy = Action {
        expiry: Expiry::next(start(1)),
        ..held(HOST, READ, start(0))
    };
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, vec![copy])], &[]);
    let running = copies(&reach(&mut executor, 0, start(0)))[0].instance;
    // The rest of the cycle, and the next one's begin and layer 0.
    let mut items = Vec::new();
    while items.last() != Some(&(1, Item::Layer(Layer(0)))) {
        assert_eq!(expired(&go_on(&mut executor)), 0);
        items.extend(executor.computing().map(|now| (now.cycle.0, now.item)));
    }
    assert_eq!(items.len(), 3 + 2 + 2);
    let out = reach(&mut executor, 1, start(1));
    assert_eq!((started(&out), expired(&out)), (None, 1));
    let out = feed(&mut executor, Input::Copied(running));
    assert_eq!(started(&out), Some(Item::Layer(Layer(1))));
}

#[test]
fn an_item_waits_for_a_due_step_behind_one_that_is_not_due() {
    let due = Action {
        expiry: Expiry::within(start(1)),
        ..held(CARD, UP, start(0))
    };
    let plan = vec![entry(0, vec![held(HOST, READ, start(0)), due])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let read = reach(&mut executor, 0, start(0));
    let out = reach(&mut executor, 0, start(1));
    assert_eq!((started(&out), expired(&out)), (None, 1));
    // The read alone isn't enough: the copy to the card that follows it is the step that is due.
    let copy = finish(&mut executor, &read);
    assert_eq!((started(&copy), copied(&copy)), (None, vec![(0, CARD)]));
    assert!(started(&finish(&mut executor, &copy)).is_some());
}

/// Each item starts once the one before is done, and the first of a cycle once its token is there.
#[test]
fn the_items_go_round_with_the_tokens() {
    let mut executor = executor(machine(4, 4, 1), Vec::new(), &[]);
    for cycle in (0..3).map(Cycle) {
        assert_eq!(executor.computing(), None);
        let mut out = feed(&mut executor, Input::Token(cycle));
        for item in Item::cycle(Layers(4)) {
            let computing = Computing { cycle, item };
            assert_eq!(out, [Output::Compute(computing)]);
            assert_eq!(executor.computing(), Some(computing));
            out = feed(&mut executor, Input::Computed(computing));
        }
        assert_eq!(out, []);
    }
}

/// An action that copies an expert of `layer` from the host to the card after `gate`, due by the layer's
/// start.
fn raised(layer: u32, gate: Moment) -> Action {
    Action {
        expiry: Expiry::within(start(layer)),
        ..held(CARD, UP, gate)
    }
}

/// The entry of the expert `index` of `layer`.
fn of(layer: u32, index: u32, steps: Vec<Action>) -> Entry {
    Entry {
        expert: ExpertId::new(layer, index),
        steps,
    }
}

/// An executor of `entries` whose host holds every expert named.
fn hosted(entries: Vec<Entry>, card: u64) -> Executor {
    hosted_in(model(), entries, card)
}

/// As [`hosted`], of `model`.
fn hosted_in(model: Model, entries: Vec<Entry>, card: u64) -> Executor {
    let machine = machine(32, card, 1);
    let mut held = Holdings::cold(&machine, &model);
    for entry in &entries {
        held.put(HOST, entry.expert, ONE);
    }
    let plan = Plan::new(model.layers, entries);
    Executor::new(machine, &model, Transition::default(), plan, held).unwrap()
}

/// A layer's row is brought up to date once, when the last of the moves due before the layer runs is
/// done, however many there are, and the layer waits for it.
#[test]
fn a_row_is_brought_up_to_date_after_the_layers_last_move() {
    let moves = [(0, start(0)), (1, start(0)), (2, end(0)), (3, start(1))];
    let entries = moves.map(|(index, gate)| of(2, index, vec![raised(2, gate)]));
    let mut executor = hosted(entries.to_vec(), 8);
    // The lane takes one copy after another.
    let mut out = reach(&mut executor, 0, start(0));
    let mut running = copies(&out);
    out = reach(&mut executor, 0, start(2));
    assert_eq!((started(&out), updates(&out)), (None, vec![]));
    for left in (0..4).rev() {
        out = feed(&mut executor, Input::Copied(running[0].instance));
        assert_eq!(updates(&out).len(), usize::from(left == 0));
        assert_eq!(started(&out), None);
        running = copies(&out);
    }
    assert_eq!(updates(&out), [(0, 2, CARD)]);
    out = finish(&mut executor, &out);
    assert_eq!(started(&out), Some(Item::Layer(Layer(2))));
    let on_card = |index| {
        executor
            .clone()
            .run(ExpertId::new(2, index))
            .unwrap()
            .0
            .from
            == CARD
    };
    assert!((0..4).all(on_card));
}

/// An expert that arrives for a later run neither holds its layer up nor runs on the card before the
/// row has it, which is once the layer ran.
#[test]
fn an_expert_runs_on_the_card_once_the_row_has_it() {
    let copy = Action {
        expiry: Expiry::next(start(2)),
        ..held(CARD, UP, start(0))
    };
    let expert = ExpertId::new(2, 0);
    let mut executor = hosted(vec![of(2, 0, vec![copy])], 8);
    let out = reach(&mut executor, 0, start(0));
    let out = finish(&mut executor, &out);
    assert!(executor.holds(CARD, expert) && updates(&out).is_empty());
    let out = reach(&mut executor, 0, start(2));
    assert_eq!(started(&out), Some(Item::Layer(Layer(2))));
    assert_eq!(executor.run(expert).unwrap().0.from, HOST);
    let out = reach(&mut executor, 0, end(2));
    assert_eq!(updates(&out), [(1, 2, CARD)]);
    finish(&mut executor, &out);
    assert_eq!(executor.run(expert).unwrap().0.from, CARD);
}

/// Experts that take turns on the card change the row once a cycle, though one leaves and one comes; a
/// cycle in which none moves changes none.
#[test]
fn a_row_is_brought_up_to_date_once_a_cycle_at_most() {
    let turns = |index| of(2, index, vec![raised(2, start(1)), dropped(CARD, end(2))]);
    let stays = of(1, 0, vec![raised(1, start(0))]);
    let mut executor = hosted(vec![turns(0), turns(1), stays], 8);
    assert_eq!(updates(&cycle(&mut executor)), [(0, 1, CARD), (0, 2, CARD)]);
    for later in 1..4 {
        assert_eq!(updates(&cycle(&mut executor)), [(later, 2, CARD)]);
    }
}

/// A row that names an expert that left is brought up to date before its layer runs.
#[test]
fn no_layer_runs_on_a_row_that_names_an_expert_that_left() {
    let drop = Action {
        expiry: Expiry::within(start(2)),
        ..dropped(CARD, end(0))
    };
    let mut executor = hosted(vec![of(2, 0, vec![raised(2, start(0)), drop])], 8);
    cycle(&mut executor);
    assert!(!executor.holds(CARD, ExpertId::new(2, 0)));
    // The expert comes again in each cycle, and leaves before its layer runs.
    let mut out = cycle(&mut executor);
    out.retain(|output| matches!(output, Output::Update(_) | Output::Compute(_)));
    let layer = |output: &Output| matches!(output, Output::Compute(now) if now.item == Item::Layer(Layer(2)));
    let runs = out.iter().position(layer).unwrap();
    let row = out
        .iter()
        .rposition(|output| matches!(output, Output::Update(_)));
    assert!(row.is_none_or(|row| row < runs), "{out:?}");
    assert_ne!(executor.run(ExpertId::new(2, 0)).unwrap().0.from, CARD);
}

/// A layer's experts are still once the transition's moves of them are done and the row has them; those the
/// plan moves in every cycle never are.
#[test]
fn a_layer_is_still_once_nothing_of_it_moves() {
    let mut executor = both_kinds();
    let still = |executor: &Executor| [0, 1, 2].map(|layer| executor.still(Layer(layer)));
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(still(&executor), [true, false, false]);
    finish_all(&mut executor, out);
    assert!(executor.holds(CARD, ExpertId::new(2, 0)));
    assert_eq!(still(&executor), [true, false, false], "the row lacks it");
    let out = reach(&mut executor, 0, end(2));
    assert_eq!(updates(&out), [(1, 2, CARD)]);
    finish_all(&mut executor, out);
    assert_eq!(still(&executor), [true, false, true]);
}

#[test]
fn the_token_awaited_is_the_one_of_the_next_cycle() {
    let mut executor = executor(machine(4, 4, 1), Vec::new(), &[]);
    for cycle in 0..2 {
        assert_eq!(executor.awaits(), Some(Cycle(cycle)));
        feed(&mut executor, Input::Token(Cycle(cycle)));
        while executor.computing().is_some() {
            assert_eq!(executor.awaits(), None);
            go_on(&mut executor);
        }
    }
}

/// What the end of the last item lets go ahead does not wait for the next token.
#[test]
fn moves_go_on_while_no_token_is_there() {
    let copy = Action {
        gate: Moment {
            item: Item::Sampling,
            edge: Edge::End,
        },
        expiry: Expiry::next(start(0)),
        ..held(HOST, READ, start(0))
    };
    let mut executor = executor(machine(4, 4, 1), vec![entry(0, vec![copy])], &[]);
    let out = cycle(&mut executor);
    assert_eq!(copied(&out), [(0, HOST)]);
    assert!(executor.holds(HOST, expert(0)) && executor.computing().is_none());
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
    reach(&mut executor, 0, start(0));
    let (run, _) = executor.run(expert(0)).unwrap();
    assert_eq!(run.from, HOST);
    assert_eq!(executor.running(UP), 0);
}

#[test]
fn a_token_and_an_item_come_only_in_their_turn() {
    let mut executor = executor(machine(4, 4, 1), Vec::new(), &[]);
    let mut refused = |input| executor.handle(input, &mut Vec::new());
    let begin = |cycle| Computing {
        cycle: Cycle(cycle),
        item: Item::Begin,
    };
    let early = Err(ExecutorError::NotComputing(begin(0)));
    assert_eq!(refused(Input::Computed(begin(0))), early);
    let ahead = Err(ExecutorError::TokenOutOfTurn(Cycle(1)));
    assert_eq!(refused(Input::Token(Cycle(1))), ahead);
    assert_eq!(refused(Input::Token(Cycle(0))), Ok(()));
    let again = Err(ExecutorError::TokenOutOfTurn(Cycle(0)));
    assert_eq!(refused(Input::Token(Cycle(0))), again);
    let other = Err(ExecutorError::NotComputing(begin(1)));
    assert_eq!(refused(Input::Computed(begin(1))), other);
    assert_eq!(refused(Input::Computed(begin(0))), Ok(()));
    let done = Err(ExecutorError::NotComputing(begin(0)));
    assert_eq!(refused(Input::Computed(begin(0))), done);
}

#[test]
fn only_a_running_copy_can_be_done() {
    let plan = vec![entry(0, vec![held(HOST, READ, start(0))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let stray = Instance {
        list: List::Plan,
        rank: Rank(0),
        cycle: Cycle(0),
        step: Step(0),
    };
    let mut out = Vec::new();
    let done = executor.handle(Input::Copied(stray), &mut out);
    assert_eq!(done, Err(ExecutorError::UnknownCopy(stray)));
    let elsewhere = Instance {
        list: List::Plan,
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
    held.put(HOST, expert(0), ONE);
    held.put(HOST, expert(1), ONE);
    let plan = Plan::new(model.layers, Vec::new());
    let made = Executor::new(machine, &model, Transition::default(), plan, held);
    assert_eq!(made.err(), Some(ExecutorError::Overfull(HOST)));
}

#[test]
fn a_gate_opens_at_its_own_event() {
    let plan = vec![entry(0, vec![held(HOST, READ, end(2))])];
    let mut executor = executor(machine(4, 4, 1), plan, &[]);
    let out = reach(&mut executor, 0, start(2));
    assert!(copies(&out).is_empty());
    let out = reach(&mut executor, 0, end(2));
    assert_eq!(copies(&out)[0].instance.cycle, Cycle(0));
}

/// An action that brings an expert to the card by way of the host from the cycle's start on.
fn brought() -> Action {
    let target = Target::Brought {
        pool: CARD,
        by: READ,
        via: ONE,
        lane: UP,
        place: ONE,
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
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), [(0, HOST)]);
    assert_eq!(waiting(&executor), [(1, space(HOST))]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), [(0, CARD)]);
    // Layer 0 runs, which may run the expert from the host until it ends.
    let out = finish(&mut executor, &out);
    assert!(drops(&out).is_empty() && copied(&out).is_empty());
    let out = reach(&mut executor, 0, end(0));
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
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), [(0, HOST)]);
    assert_eq!(waiting(&executor), [(1, space(CARD))]);
    assert_eq!(executor.used(HOST), Bytes::mib(1));
}

#[test]
fn an_expert_the_host_held_before_goes_straight_to_the_card_and_stays_there() {
    let mut executor = executor(machine(4, 1, 2), bringing(1), &[(HOST, 0)]);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(copied(&out), [(0, CARD)]);
    finish(&mut executor, &out);
    let out = reach(&mut executor, 0, end(0));
    assert!(drops(&out).is_empty() && executor.holds(HOST, expert(0)));
}

/// However little room the host has, every expert the card has room for arrives, in one cycle, and the
/// host is empty again; the next cycle finds them there.
#[test]
fn every_expert_brought_arrives_in_any_room() {
    for (host, card, reads) in (1..4).flat_map(|h| (1..5).map(move |c| (h, c, 1 + c as u32 % 3))) {
        let count = card as u32;
        let mut executor = executor(machine(host, card, reads), bringing(count), &[]);
        let mut running = reach(&mut executor, 0, start(0));
        running.extend(reach(&mut executor, 0, end(0)));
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
        reach(&mut executor, 1, start(0));
        assert_eq!(executor.counts().copies, copied, "{what}");
    }
}

/// A step that puts an expert into `pool` over `lane` once, due by the start of the first layer.
fn at_first(pool: PoolId, lane: LaneId) -> Action {
    Action {
        target: Target::Held {
            pool,
            lane,
            place: ONE,
        },
        gate: Moment::FIRST,
        expiry: Expiry::within(start(0)),
    }
}

#[test]
fn a_transition_is_made_once_and_then_let_go() {
    let moves = vec![entry(0, vec![at_first(HOST, READ)])];
    let mut executor = moving(machine(4, 4, 1), moves.clone(), Vec::new(), &[]);
    let out = go_on(&mut executor);
    assert_eq!(copied(&out), vec![(0, HOST)]);
    assert_eq!(executor.transition(), Some(&Transition { moves }));
    finish(&mut executor, &out);
    assert_eq!(executor.transition(), None);
    for _ in 0..2 {
        let out = cycle(&mut executor);
        assert!(copies(&out).is_empty() && drops(&out).is_empty());
    }
    assert!(executor.holds(HOST, expert(0)));
}

#[test]
fn a_transition_goes_before_the_plan() {
    // Both want the read lane's one slot, the plan's expert to come and go in every cycle.
    let moves = vec![entry(1, vec![at_first(HOST, READ)])];
    let steps = vec![held(HOST, READ, Moment::FIRST), dropped(HOST, end(0))];
    let mut executor = moving(machine(4, 4, 1), moves, vec![entry(0, steps)], &[]);
    let out = go_on(&mut executor);
    assert_eq!(copied(&out), vec![(1, HOST)]);
    let out = finish(&mut executor, &out);
    assert_eq!(copied(&out), vec![(0, HOST)]);
}

#[test]
fn a_layer_waits_for_the_moves_of_a_transition_due_by_its_start() {
    let moves = vec![entry(0, vec![at_first(HOST, READ)])];
    let mut executor = moving(machine(4, 4, 1), moves, Vec::new(), &[]);
    let read = go_on(&mut executor);
    let out = go_on(&mut executor);
    assert_eq!((started(&out), expired(&out)), (None, 1));
    let out = finish(&mut executor, &read);
    assert_eq!(started(&out), Some(Item::Layer(Layer(0))));
}

/// However many cycles a copy is late, its layer runs the expert from the host meanwhile, and from the card
/// at its first start after the copy is there.
#[test]
fn a_layer_goes_on_without_a_late_copy_of_an_expert_the_host_holds() {
    for late in 1..4 {
        let moves = vec![entry(0, vec![at_first(CARD, UP)])];
        let mut executor = moving(machine(4, 4, 1), moves, Vec::new(), &[(HOST, 0)]);
        let copy = go_on(&mut executor);
        assert_eq!(copied(&copy), [(0, CARD)]);
        for cycle in 0..late {
            let out = reach(&mut executor, cycle, start(0));
            assert_eq!(
                (started(&out), expired(&out)),
                (Some(Item::Layer(Layer(0))), 0)
            );
            assert_eq!(executor.run(expert(0)).unwrap().0.from, HOST);
        }
        finish(&mut executor, &copy);
        let row = go_on(&mut executor);
        assert_eq!(updates(&row), [(late, 0, CARD)]);
        finish(&mut executor, &row);
        let out = reach(&mut executor, late, start(0));
        assert_eq!(started(&out), Some(Item::Layer(Layer(0))));
        assert_eq!(executor.run(expert(0)).unwrap().0.from, CARD);
        assert_eq!(executor.transition(), None);
    }
}

/// The entry of an expert of the first layer that goes to the card and leaves the host then, both due before its layer
/// runs.
fn goes_up() -> Entry {
    let leaves = Action {
        expiry: Expiry::within(start(0)),
        ..dropped(HOST, Moment::FIRST)
    };
    entry(0, vec![at_first(CARD, UP), leaves])
}

/// An expert whose late copy comes while its layer runs leaves the host only once the layer ran.
#[test]
fn an_expert_stays_where_its_layer_runs_it() {
    let mut executor = moving(machine(4, 4, 1), vec![goes_up()], Vec::new(), &[(HOST, 0)]);
    let copy = go_on(&mut executor);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(started(&out), Some(Item::Layer(Layer(0))));
    assert_eq!(drops(&finish(&mut executor, &copy)), []);
    assert_eq!(executor.run(expert(0)).unwrap().0.from, HOST);
    assert_eq!(drops(&go_on(&mut executor)), [(0, HOST)]);
}

/// A copy due by the end of that layer gets the place, as the expert leaves once the layer is computed.
#[test]
fn the_end_of_a_layer_waits_for_no_place_that_its_own_run_holds() {
    let due = Action {
        expiry: Expiry::within(end(0)),
        ..at_first(HOST, READ)
    };
    let moves = vec![goes_up(), entry(1, vec![due])];
    let mut executor = moving(machine(1, 4, 1), moves, Vec::new(), &[(HOST, 0)]);
    let copy = go_on(&mut executor);
    reach(&mut executor, 0, start(0));
    finish(&mut executor, &copy);
    let out = go_on(&mut executor);
    assert_eq!(
        (drops(&out), copied(&out)),
        (vec![(0, HOST)], vec![(1, HOST)])
    );
    let out = finish(&mut executor, &out);
    assert_eq!(started(&out), Some(Item::Layer(Layer(1))));
}

/// The plan finds an expert where the transition took it, so its layer waits for that however late it is.
#[test]
fn a_layer_waits_for_a_copy_that_the_plan_goes_on_from() {
    let moves = vec![entry(0, vec![at_first(CARD, UP)])];
    let steps = vec![dropped(CARD, end(0)), held(CARD, UP, end(1))];
    let plan = vec![entry(0, steps)];
    let mut executor = moving(machine(4, 4, 1), moves, plan, &[(HOST, 0)]);
    let copy = go_on(&mut executor);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!((started(&out), expired(&out)), (None, 1));
    let row = finish(&mut executor, &copy);
    assert_eq!(
        started(&finish(&mut executor, &row)),
        Some(Item::Layer(Layer(0)))
    );
}

#[test]
fn a_transition_goes_on_into_the_next_cycles() {
    let later = Action {
        expiry: Expiry::next(start(0)),
        ..at_first(HOST, READ)
    };
    let moves = vec![entry(0, vec![later])];
    let mut executor = moving(machine(4, 4, 1), moves, Vec::new(), &[]);
    let read = go_on(&mut executor);
    let out = reach(&mut executor, 1, start(0));
    assert_eq!((started(&out), expired(&out)), (None, 1));
    assert!(executor.transition().is_some());
    let out = finish(&mut executor, &read);
    assert_eq!(started(&out), Some(Item::Layer(Layer(0))));
    assert_eq!(executor.transition(), None);
}

#[test]
fn a_transition_is_done_with_an_expert_before_the_plan_moves_it() {
    let model = model();
    let late = Action {
        expiry: Expiry::within(end(1)),
        ..at_first(HOST, READ)
    };
    let steps = vec![held(CARD, UP, end(0)), dropped(CARD, end(1))];
    let plan = Plan::new(model.layers, vec![entry(0, steps)]);
    let made = |step| {
        let machine = machine(4, 4, 1);
        let held = Holdings::cold(&machine, &model);
        let moves = vec![entry(0, vec![step])];
        Executor::new(machine, &model, Transition { moves }, plan.clone(), held)
    };
    let refused = ExecutorError::Transition(PlanError::Late(Rank(0)));
    assert_eq!(made(late).err(), Some(refused));
    assert!(made(at_first(HOST, READ)).is_ok());
}

/// An executor whose transition takes an expert of layer 2 to the card, due only by the next cycle, and
/// whose plan has one of layer 1 come to the card for its layer and leave again; the host has both.
fn both_kinds() -> Executor {
    let later = Action {
        expiry: Expiry::next(start(2)),
        ..held(CARD, UP, start(0))
    };
    let model = model();
    let machine = machine(8, 8, 1);
    let mut first = Holdings::cold(&machine, &model);
    let turns = of(1, 0, vec![raised(1, start(0)), dropped(CARD, end(1))]);
    let moves = vec![of(2, 0, vec![later])];
    first.put(HOST, moves[0].expert, ONE);
    first.put(HOST, turns.expert, ONE);
    let plan = Plan::new(model.layers, vec![turns]);
    Executor::new(machine, &model, Transition { moves }, plan, first).unwrap()
}

/// The base has what the transition did, and nothing of what the plan does.
#[test]
fn the_base_is_where_every_cycle_starts_from() {
    let mut executor = both_kinds();
    let (once, turns) = (ExpertId::new(2, 0), ExpertId::new(1, 0));
    let lies = |executor: &Executor, expert| {
        let base = executor.base();
        [HOST, CARD].map(|pool| (base.holds(pool, expert), executor.holds(pool, expert)))
    };
    assert_eq!(lies(&executor, once), [(true, true), (false, false)]);
    let out = reach(&mut executor, 0, start(0));
    finish_all(&mut executor, out);
    assert_eq!(lies(&executor, once), [(true, true), (true, true)]);
    assert_eq!(lies(&executor, turns), [(true, true), (false, true)]);
    reach(&mut executor, 0, end(1));
    assert_eq!(lies(&executor, turns), [(true, true), (false, false)]);
}

/// An expert that only the transition moves is tracked until the row has it, as until then it runs where
/// the row says; from then on only those of the plan are.
#[test]
fn only_the_plans_experts_stay_tracked() {
    let mut executor = both_kinds();
    let tracked = |executor: &Executor| executor.state.layout.count();
    let once = ExpertId::new(2, 0);
    let from = |executor: &mut Executor| executor.run(once).unwrap().0.from;
    let out = reach(&mut executor, 0, start(0));
    finish_all(&mut executor, out);
    assert!(executor.holds(CARD, once));
    assert_eq!((tracked(&executor), from(&mut executor)), (2, HOST));
    assert!(executor.transition().is_some());
    cycle(&mut executor);
    assert_eq!((tracked(&executor), from(&mut executor)), (1, CARD));
    assert!(executor.transition().is_none() && executor.holds(CARD, once));
    let turns = executor.base().clone();
    cycle(&mut executor);
    assert_eq!(executor.base(), &turns);
}

/// Before the first layer of a cycle, with its copies done, the plan's experts are back where the base
/// has them: where the planner starts the next plan from.
#[test]
fn every_cycle_comes_back_to_the_base() {
    let model = example::model(example::Skew::Zipf { exponent: 1.0 }, 3);
    for machine in example::machines() {
        for lookahead in [1, 3] {
            let settings = example::Settings {
                lookahead: Layers(lookahead),
                ..example::Settings::default()
            };
            let (transition, plan) = example::example_plan(&machine, &model, settings).unwrap();
            let cold = Holdings::cold(&machine, &model);
            let mut executor =
                Executor::new(machine.clone(), &model, transition, plan, cold).unwrap();
            for _ in 0..3 {
                cycle(&mut executor);
            }
            assert!(executor.transition().is_none());
            let mut lies = model.every().flat_map(|expert| {
                let pools = machine.pool_ids().map(|(pool, _)| pool);
                pools.map(move |pool| (pool, expert))
            });
            let back = |(pool, expert)| {
                executor.base().holds(pool, expert) == executor.holds(pool, expert)
            };
            assert!(lies.all(back), "{} {lookahead}", machine.name);
        }
    }
}

/// A plan whose one expert, of layer 1, comes to the card for that layer and leaves again.
fn turns(index: u32) -> Plan {
    let steps = vec![raised(1, start(0)), dropped(CARD, end(1))];
    Plan::new(model().layers, vec![of(1, index, steps)])
}

/// The transition to it where only the disk has that expert.
fn read_first(index: u32) -> Transition {
    let read = Action {
        expiry: Expiry::within(start(0)),
        ..held(HOST, READ, Moment::FIRST)
    };
    Transition {
        moves: vec![of(1, index, vec![read])],
    }
}

/// An executor of the first of [`turns`], whose expert the host has.
fn turning() -> Executor {
    let (machine, model) = (machine(8, 8, 1), model());
    let mut first = Holdings::cold(&machine, &model);
    first.put(HOST, ExpertId::new(1, 0), ONE);
    let mut executor =
        Executor::new(machine, &model, Transition::default(), turns(0), first).unwrap();
    cycle(&mut executor);
    executor
}

fn swap(executor: &mut Executor, transition: Transition, plan: Plan) -> Vec<Output> {
    let mut out = Vec::new();
    executor.swap(transition, plan, &mut out).unwrap();
    out
}

fn swapped(out: &[Output]) -> Option<Cycle> {
    out.iter().find_map(|output| match output {
        Output::Swapped(cycle) => Some(*cycle),
        _ => None,
    })
}

/// A plan given within a cycle takes over before the next, and the base then has what its transition did.
#[test]
fn a_plan_takes_over_before_the_next_cycle() {
    let mut executor = turning();
    let copy = reach(&mut executor, 1, start(0));
    assert_eq!(swapped(&swap(&mut executor, read_first(1), turns(1))), None);
    assert_eq!(executor.plan(), &turns(0));
    finish_all(&mut executor, copy);
    assert_eq!(swapped(&cycle(&mut executor)), Some(Cycle(2)));
    assert_eq!((executor.plan(), executor.settled()), (&turns(1), false));
    let out = cycle(&mut executor);
    assert_eq!(copied(&out), [(1, HOST), (1, CARD)]);
    assert_eq!(drops(&out), [(1, CARD)]);
    assert!(executor.settled() && executor.base().holds(HOST, ExpertId::new(1, 1)));
    assert!(executor.base().holds(HOST, ExpertId::new(1, 0)));
    assert_eq!(copied(&cycle(&mut executor)), [(1, CARD)]);
}

/// The last copies of a cycle may be for the next: the plan after it waits for them, and so does the
/// cycle.
#[test]
fn a_swap_waits_for_the_copies_before_it() {
    let early = Action {
        expiry: Expiry::next(start(1)),
        ..held(CARD, UP, end(2))
    };
    let around = of(1, 0, vec![dropped(CARD, end(1)), early]);
    let (machine, model) = (machine(8, 8, 1), model());
    let mut first = Holdings::cold(&machine, &model);
    for pool in [HOST, CARD] {
        first.put(pool, around.expert, ONE);
    }
    let plan = Plan::new(model.layers, vec![around]);
    let nothing = Transition::default();
    let mut executor = Executor::new(machine, &model, nothing.clone(), plan, first).unwrap();
    let mut copy = reach(&mut executor, 0, end(2));
    assert_eq!(copied(&copy), [(0, CARD)]);
    let none = Plan::new(model.layers, Vec::new());
    assert!(swap(&mut executor, nothing, none.clone()).is_empty());
    while executor.computing().is_some() {
        copy.extend(go_on(&mut executor));
    }
    assert_eq!(started(&go_on(&mut executor)), None);
    let out = finish(&mut executor, &copy);
    assert_eq!(
        (swapped(&out), started(&out)),
        (Some(Cycle(1)), Some(Item::Begin))
    );
    assert!(executor.plan() == &none && executor.holds(CARD, ExpertId::new(1, 0)));
}

/// Between two answers no token comes, and the next plan takes over all the same.
#[test]
fn a_plan_takes_over_at_once_between_cycles() {
    let mut executor = turning();
    let out = swap(&mut executor, read_first(1), turns(1));
    assert_eq!(swapped(&out), Some(Cycle(1)));
    let next = executor.swap(Transition::default(), turns(0), &mut Vec::new());
    assert_eq!(next, Err(ExecutorError::Swapping));
}

/// Whatever the planner moves, from the first layout on and towards other heats in turn, `ahead` names one
/// place for each expert from the swap until the transition is let go, and the base then has them there.
#[test]
fn the_base_ends_where_ahead_said() {
    for machine in example::machines() {
        let model = example::model(Skew::Zipf { exponent: 1.0 }, 3);
        let planner = Hottest::new(&machine, &model).unwrap();
        let (transition, plan) = planner.first(&Heats::steady(&model));
        let cold = Holdings::cold(&machine, &model);
        let mut executor = Executor::new(machine.clone(), &model, transition, plan, cold).unwrap();
        let mut swaps = 0;
        for seed in 4..12 {
            let ahead = executor.ahead();
            while !executor.settled() {
                cycle(&mut executor);
                assert_eq!(executor.ahead(), ahead, "{} {seed}", machine.name);
            }
            assert_eq!(executor.base(), &ahead, "{} {seed}", machine.name);
            let heats = Heats::steady(&example::model(Skew::Zipf { exponent: 1.0 }, seed));
            if let Some((transition, plan)) = planner.next(executor.base(), &heats) {
                swap(&mut executor, transition, plan);
                swaps += 1;
            }
        }
        assert!(swaps > 0, "{}", machine.name);
    }
}

/// Whatever the planner moves, from the swap until the transition is let go every expert that `ahead` puts in a
/// pool the base lacks it in is named among the copies into that pool, and none is once it is let go.
#[test]
fn the_copies_to_come_name_what_ahead_puts_in_each_pool() {
    for machine in example::machines() {
        let model = example::model(Skew::Zipf { exponent: 1.0 }, 3);
        let planner = Hottest::new(&machine, &model).unwrap();
        let (transition, plan) = planner.first(&Heats::steady(&model));
        let cold = Holdings::cold(&machine, &model);
        let mut executor = Executor::new(machine.clone(), &model, transition, plan, cold).unwrap();
        let pools: Vec<PoolId> = machine.pool_ids().map(|(pool, _)| pool).collect();
        let mut named = 0;
        for seed in 4..12 {
            while !executor.settled() {
                let ahead = executor.ahead();
                for &pool in &pools {
                    let copies: HashSet<ExpertId> = executor.copies_to(pool).collect();
                    let comes = model.every().filter(|&expert| {
                        ahead.holds(pool, expert) && !executor.base().holds(pool, expert)
                    });
                    for expert in comes {
                        assert!(
                            copies.contains(&expert),
                            "{} {seed} {expert:?}",
                            machine.name
                        );
                    }
                    named += copies.len();
                }
                cycle(&mut executor);
            }
            for &pool in &pools {
                assert_eq!(
                    executor.copies_to(pool).count(),
                    0,
                    "{} {seed}",
                    machine.name
                );
            }
            let heats = Heats::steady(&example::model(Skew::Zipf { exponent: 1.0 }, seed));
            if let Some((transition, plan)) = planner.next(executor.base(), &heats) {
                swap(&mut executor, transition, plan);
            }
        }
        assert!(named > 0, "{}", machine.name);
    }
}

#[test]
fn a_plan_that_does_not_come_back_has_no_next() {
    let stays = of(1, 0, vec![raised(1, start(0))]);
    let mut executor = hosted(vec![stays], 8);
    cycle(&mut executor);
    let next = executor.swap(Transition::default(), turns(0), &mut Vec::new());
    assert_eq!(next, Err(ExecutorError::Astray(Rank(0))));
}

/// The row of an expert that left after its layer is brought up to date only before that runs again: also
/// where the next plan knows nothing of it.
#[test]
fn a_row_outlasts_the_plan_it_changed_by() {
    let mut executor = turning();
    let none = Plan::new(model().layers, Vec::new());
    let out = swap(&mut executor, Transition::default(), none);
    let mut out = finish_all(&mut executor, out);
    out.extend(cycle(&mut executor));
    assert_eq!(updates(&out), [(1, 1, CARD)]);
    assert_eq!(executor.run(ExpertId::new(1, 0)).unwrap().0.from, HOST);
    assert!(updates(&cycle(&mut executor)).is_empty());
}

/// An action that copies from the host to the card, into a place of `mib`, after `gate`.
fn into(mib: u64, gate: Moment) -> Action {
    let target = Target::Held {
        pool: CARD,
        lane: UP,
        place: Bytes::mib(mib),
    };
    Action {
        target,
        ..held(CARD, UP, gate)
    }
}

/// A card with a place of one MiB and one of three, beside a host for four experts.
fn mixed() -> Machine {
    let mut machine = machine(4, 1, 1);
    machine.pools[usize::from(CARD.0)].capacity = places(&[(1, 1), (3, 1)]);
    machine
}

/// A copy waits for a place of the size its step names though others are free, and holds up only those
/// that go to places of that size.
#[test]
fn a_copy_takes_a_place_of_the_size_its_step_names() {
    let plan = vec![
        entry(0, vec![into(1, start(0))]),
        entry(1, vec![into(1, start(0))]),
        entry(2, vec![into(3, start(0))]),
    ];
    let mut executor = executor(mixed(), plan, &[(HOST, 0), (HOST, 1), (HOST, 2)]);
    let out = reach(&mut executor, 0, start(0));
    assert_eq!(
        (copied(&out), copies(&out)[0].place),
        (vec![(0, CARD)], ONE)
    );
    let out = finish(&mut executor, &out);
    let large = Bytes::mib(3);
    assert_eq!(
        (copied(&out), copies(&out)[0].place),
        (vec![(2, CARD)], large)
    );
    assert!(waiting(&executor).contains(&(1, space(CARD))));
    let taken: Vec<_> = executor.taken(CARD).map(|(_, taken)| taken.0).collect();
    assert_eq!((taken, executor.used(CARD)), (vec![1, 1], Bytes::mib(4)));
}

/// The base knows the size of each place, and what a transition dropped frees a place of its size.
#[test]
fn the_base_knows_the_size_of_each_place() {
    let due = |action| Action {
        expiry: Expiry::within(start(0)),
        ..action
    };
    let moves = vec![
        entry(0, vec![due(into(3, Moment::FIRST))]),
        entry(5, vec![due(dropped(CARD, Moment::FIRST))]),
    ];
    let model = model();
    let mut held = Holdings::cold(&mixed(), &model);
    held.put(HOST, expert(0), ONE);
    held.put(CARD, expert(5), Bytes::mib(3));
    let plan = Plan::new(model.layers, Vec::new());
    let mut executor = Executor::new(mixed(), &model, Transition { moves }, plan, held).unwrap();
    assert_eq!(executor.base().place(CARD, expert(5)), Some(Bytes::mib(3)));
    let out = reach(&mut executor, 0, Moment::FIRST);
    assert_eq!(
        (drops(&out), copied(&out)),
        (vec![(5, CARD)], vec![(0, CARD)])
    );
    finish(&mut executor, &out);
    let base = executor.base();
    let lie = [0, 5].map(|index| base.place(CARD, expert(index)));
    assert_eq!(lie, [Some(Bytes::mib(3)), None]);
}

/// An expert that a plan brings back into a place of another size does not lie where it did.
#[test]
fn a_plan_brings_an_expert_back_to_a_place_of_the_same_size() {
    for (mib, back) in [(1, true), (3, false)] {
        let around = entry(0, vec![dropped(CARD, end(0)), into(mib, end(0))]);
        let mut executor = executor(mixed(), vec![around], &[(HOST, 0), (CARD, 0)]);
        cycle(&mut executor);
        let none = Plan::new(model().layers, Vec::new());
        let got = executor.swap(Transition::default(), none, &mut Vec::new());
        let want = if back {
            Ok(())
        } else {
            Err(ExecutorError::Astray(Rank(0)))
        };
        assert_eq!(got, want, "{mib} MiB");
    }
}

#[test]
fn nothing_starts_in_a_place_that_is_too_small_or_taken_twice() {
    let (machine, mut large) = (mixed(), model());
    large.expert_bytes.fill(Bytes::mib(2));
    let starts = |model: &Model, experts: &[(u32, u64)]| {
        let mut held = Holdings::cold(&machine, model);
        for &(index, mib) in experts {
            held.put(CARD, expert(index), Bytes::mib(mib));
        }
        let plan = Plan::new(model.layers, Vec::new());
        let nothing = Transition::default();
        Executor::new(machine.clone(), model, nothing, plan, held).map(|_| ())
    };
    assert_eq!(starts(&model(), &[(0, 1), (1, 3)]), Ok(()));
    let full = Err(ExecutorError::Overfull(CARD));
    assert_eq!(starts(&model(), &[(0, 1), (1, 1)]), full);
    assert_eq!(starts(&large, &[(0, 3)]), Ok(()));
    assert_eq!(starts(&large, &[(0, 1)]), Err(ExecutorError::Holdings));
}

/// Where `item` starts.
fn starts(item: Item) -> Moment {
    Moment {
        item,
        edge: Edge::Start,
    }
}

/// The run of the looped layer in `cycle`, once more.
fn once_more(cycle: u32) -> Computing {
    Computing {
        cycle: Cycle(cycle),
        item: Item::Layer(LOOPED),
    }
}

/// A looped layer runs once more beside the item computed, but not while it runs already, and only once
/// at a time.
#[test]
fn only_a_looped_layer_runs_once_more_and_never_twice_at_a_time() {
    let mut once = hosted(Vec::new(), 8);
    let refused = once.handle(Input::Again(LOOPED), &mut Vec::new());
    assert_eq!(refused, Err(ExecutorError::NotLooped(LOOPED)));
    let mut executor = hosted_in(looped(), Vec::new(), 8);
    let refused = executor.handle(Input::Again(Layer(2)), &mut Vec::new());
    assert_eq!(refused, Err(ExecutorError::NotLooped(Layer(2))));
    reach(&mut executor, 0, start(3));
    let refused = executor.handle(Input::Again(LOOPED), &mut Vec::new());
    assert_eq!(refused, Err(ExecutorError::AgainOutOfTurn(LOOPED)));
    go_on(&mut executor);
    let out = feed(&mut executor, Input::Again(LOOPED));
    assert_eq!(started(&out), Some(Item::Layer(LOOPED)));
    let head = executor.computing().map(|computing| computing.item);
    assert_eq!(head, Some(Item::Head));
    let refused = executor.handle(Input::Again(LOOPED), &mut Vec::new());
    assert_eq!(refused, Err(ExecutorError::AgainOutOfTurn(LOOPED)));
    feed(&mut executor, Input::Computed(once_more(0)));
    let done = executor.handle(Input::Computed(once_more(0)), &mut Vec::new());
    assert_eq!(done, Err(ExecutorError::NotComputing(once_more(0))));
}

/// A looped layer runs once more on a row that names no expert that left, brought up to date first where
/// it does.
#[test]
fn a_layer_runs_once_more_on_a_row_without_experts_that_left() {
    let drop = Action {
        expiry: Expiry::next(start(3)),
        ..dropped(CARD, end(3))
    };
    let entries = vec![of(3, 0, vec![raised(3, start(0)), drop])];
    let mut executor = hosted_in(looped(), entries, 8);
    let out = reach(&mut executor, 0, start(0));
    finish_all(&mut executor, out);
    let out = reach(&mut executor, 0, end(3));
    assert_eq!(drops(&out), [(0, CARD)]);
    let out = feed(&mut executor, Input::Again(LOOPED));
    assert_eq!((started(&out), updates(&out)), (None, vec![(1, 3, CARD)]));
    let out = finish(&mut executor, &out);
    assert_eq!(started(&out), Some(Item::Layer(LOOPED)));
    assert_eq!(executor.run(ExpertId::new(3, 0)).unwrap().0.from, HOST);
}

/// What leaves the pools of a layer that runs once more waits until that run is done.
#[test]
fn a_layer_keeps_its_experts_while_it_runs_once_more() {
    let drop = Action {
        expiry: Expiry::next(start(3)),
        ..dropped(CARD, starts(Item::Sampling))
    };
    let entries = vec![of(3, 0, vec![raised(3, start(0)), drop])];
    let mut executor = hosted_in(looped(), entries, 8);
    let out = reach(&mut executor, 0, start(0));
    finish_all(&mut executor, out);
    reach(&mut executor, 0, end(3));
    let out = feed(&mut executor, Input::Again(LOOPED));
    assert_eq!(started(&out), Some(Item::Layer(LOOPED)));
    let out = go_on(&mut executor);
    let sampling = executor.computing().map(|computing| computing.item);
    assert_eq!((sampling, drops(&out)), (Some(Item::Sampling), vec![]));
    assert_eq!(waiting(&executor), [(0, Some(Wait::Running))]);
    let out = feed(&mut executor, Input::Computed(once_more(0)));
    assert_eq!(drops(&out), [(0, CARD)]);
}

/// A card's row of the looped layer and what the card holds of it, as the outputs tell, in their order.
#[derive(Default)]
struct Card {
    row: HashSet<u32>,
    holds: HashSet<u32>,
    copying: Vec<Copying>,
    updating: Vec<(Updating, HashSet<u32>)>,
    /// The run once more that was asked for and whether it started.
    asked: Option<Option<Computing>>,
    /// Whether the layer's own run of the cycle is on.
    planned: bool,
}

impl Card {
    /// Takes in `out`, which `executor` gave, and fails where a run of the looped layer could read a row
    /// that names an expert the card does not hold, or two runs of it overlap.
    fn take(&mut self, executor: &Executor, out: Vec<Output>, round: u32) {
        for output in out {
            let runs = self.planned || matches!(self.asked, Some(Some(_)));
            match output {
                Output::Copy(copy) => self.copying.push(copy),
                Output::Drop(drop) if drop.pool == CARD => {
                    assert!(!runs, "{round}: {drop:?} while the layer runs");
                    self.holds.remove(&drop.expert.index.0);
                }
                Output::Update(row) if row.pool == CARD => {
                    assert!(!runs, "{round}: {row:?} while the layer runs");
                    self.updating.push((row, self.holds.clone()));
                }
                Output::Compute(computing) if computing.item == Item::Layer(LOOPED) => {
                    assert!(
                        self.row.is_subset(&self.holds),
                        "{round}: {:?} of {:?}",
                        self.row,
                        self.holds
                    );
                    assert!(!runs, "{round}: two runs at a time");
                    match self.asked {
                        Some(None) => self.asked = Some(Some(computing)),
                        _ => self.planned = true,
                    }
                }
                _ => {}
            }
        }
        let item = executor.computing().map(|computing| computing.item);
        assert_eq!(item == Some(Item::Layer(LOOPED)), self.planned, "{round}");
    }
}

/// Whatever the moves and whenever the looped layer runs once more, a run of it reads a row that names only
/// experts the card holds from its start to its end, and no two runs of it overlap.
#[test]
fn every_run_of_a_looped_layer_reads_a_row_of_experts_that_are_there() {
    let mut rng = StdRng::seed_from_u64(3);
    let (come, leave) = (
        [start(0), start(1), start(2)],
        [end(3), starts(Item::Head), starts(Item::Sampling)],
    );
    let mut ran = 0;
    for round in 0..300 {
        let mut entries = Vec::new();
        for index in 0..8 {
            let raise = raised(3, come[rng.random_range(0..3)]);
            let drop = Action {
                expiry: Expiry::next(start(3)),
                ..dropped(CARD, leave[rng.random_range(0..3)])
            };
            match rng.random_range(0..3) {
                0 => {}
                1 => entries.push(of(3, index, vec![raise])),
                _ => entries.push(of(3, index, vec![raise, drop])),
            }
        }
        let mut executor = hosted_in(looped(), entries, 8);
        let mut card = Card::default();
        for _ in 0..200 {
            let item = executor.computing().map(|computing| computing.item);
            let out = match rng.random_range(0..5) {
                0 if item.is_some() || executor.awaits().is_some() => {
                    card.planned &= item != Some(Item::Layer(LOOPED));
                    go_on(&mut executor)
                }
                1 if !card.copying.is_empty() => {
                    let copy = card.copying.remove(0);
                    if copy.to == CARD {
                        card.holds.insert(copy.expert.index.0);
                    }
                    feed(&mut executor, Input::Copied(copy.instance))
                }
                2 if !card.updating.is_empty() => {
                    let (row, names) = card.updating.remove(0);
                    if row.layer == LOOPED {
                        card.row = names;
                    }
                    feed(&mut executor, Input::Updated(row))
                }
                3 if card.asked.is_none() && item != Some(Item::Layer(LOOPED)) => {
                    card.asked = Some(None);
                    feed(&mut executor, Input::Again(LOOPED))
                }
                4 if matches!(card.asked, Some(Some(_))) => {
                    let Some(Some(run)) = card.asked.take() else {
                        unreachable!()
                    };
                    ran += 1;
                    feed(&mut executor, Input::Computed(run))
                }
                _ => continue,
            };
            card.take(&executor, out, round);
        }
    }
    assert!(ran > 1000, "{ran} runs once more");
}

/// Whether each list's bound comes no later than every step of it that is not done, over the next cycles.
fn bounded(executor: &Executor) -> bool {
    executor.lists().all(|(list, entries, progress)| {
        let mut cursors = ranked(entries).zip(&progress.cursors);
        cursors.all(|((rank, entry), cursor)| {
            let far = Event {
                cycle: Cycle(cursor.cycle.0 + 3),
                moment: Moment::FIRST,
            };
            let mut steps = undone((list, rank), entry, cursor, far);
            steps.all(|step| {
                progress
                    .soonest
                    .is_some_and(|soonest| soonest <= step.expiry)
            })
        })
    })
}

/// A list's bound comes no later than any of its steps that is not done, through cycles whose copies finish
/// late, so that a scan it spares would have found nothing.
#[test]
fn a_lists_bound_comes_before_its_steps_not_done() {
    // An expert that leaves the card by layer 2 and comes back by layer 3 of the next cycle: once it left,
    // the leaving of the next cycle is due before the coming back.
    let leaves = Action {
        expiry: Expiry::within(start(2)),
        ..dropped(CARD, end(1))
    };
    let back = Action {
        expiry: Expiry::next(start(3)),
        ..held(CARD, UP, end(2))
    };
    let around = of(1, 0, vec![leaves, back]);
    let (machine, model) = (machine(8, 8, 1), model());
    let mut first = Holdings::cold(&machine, &model);
    for pool in [HOST, CARD] {
        first.put(pool, around.expert, ONE);
    }
    let plan = Plan::new(model.layers, vec![around]);
    let turning = Executor::new(machine, &model, Transition::default(), plan, first).unwrap();
    for executor in [both_kinds(), turning] {
        runs_bounded(executor);
    }
}

/// Runs `executor` through cycles whose copies finish late, its bounds held after every event.
fn runs_bounded(mut executor: Executor) {
    let mut running = Vec::new();
    for at in 0..60 {
        let stuck = executor.computing().is_none() && executor.awaits().is_none();
        let out = if stuck || (at % 3 == 0 && !running.is_empty()) {
            let done: Output = running.remove(0);
            finish(&mut executor, &[done])
        } else {
            go_on(&mut executor)
        };
        let started = out
            .iter()
            .filter(|output| matches!(output, Output::Copy(_) | Output::Update(_)));
        running.extend(started.copied());
        assert!(bounded(&executor), "at event {at}");
    }
    assert!(executor.place.cycle >= Cycle(3));
}

/// An executor of a plan that moves nothing, between its first two cycles, from what `warm` adds to a cold start.
fn resting(machine: Machine, warm: &[(PoolId, ExpertId)]) -> Executor {
    let model = model();
    let mut held = Holdings::cold(&machine, &model);
    for &(pool, expert) in warm {
        held.put(pool, expert, ONE);
    }
    let plan = Plan::new(model.layers, Vec::new());
    let mut executor = Executor::new(machine, &model, Transition::default(), plan, held).unwrap();
    cycle(&mut executor);
    executor
}

/// The only place in memory is free once layer 1 ended, too late for layer 0 and in time for layer 2.
#[test]
fn a_transition_that_a_layer_would_wait_for_for_ever_is_refused() {
    let transition = |layer| {
        let read = Action {
            expiry: Expiry::within(start(layer)),
            ..held(HOST, READ, Moment::FIRST)
        };
        let leaves = Action {
            expiry: Expiry::next(start(1)),
            ..dropped(HOST, end(1))
        };
        let of = |layer, step| Entry {
            expert: ExpertId::new(layer, 0),
            steps: vec![step],
        };
        let moves = vec![of(layer, read), of(1, leaves)];
        Transition { moves }
    };
    let mut executor = resting(machine(1, 1, 1), &[(HOST, ExpertId::new(1, 0))]);
    let plan = executor.plan().clone();
    let late = executor.swap(transition(0), plan.clone(), &mut Vec::new());
    assert!(matches!(late, Err(ExecutorError::HoldsUp(Rank(0)))));
    cycle(&mut executor);
    swap(&mut executor, transition(2), plan);
    cycle(&mut executor);
    assert!(executor.holds(HOST, ExpertId::new(2, 0)));
}

/// The proof takes as given that copies get their places as it reckons, which this tries.
#[test]
fn no_layer_waits_for_ever_for_a_transition_that_is_taken() {
    let (mut taken, mut refused) = (0, 0);
    for round in 0..2000 {
        let mut rng = StdRng::seed_from_u64(round);
        let (host, card) = (rng.random_range(1..4), rng.random_range(1..4));
        let experts = || (0..4).flat_map(|layer| (0..2).map(move |index| (layer, index)));
        let mut left = [host, card];
        let mut warm = Vec::new();
        for (layer, index) in experts() {
            let at = rng.random_range(0..4);
            if at < 2 && left[at] > 0 {
                left[at] -= 1;
                warm.push(([HOST, CARD][at], ExpertId::new(layer, index)));
            }
        }
        let mut executor = resting(machine(host, card, 1), &warm);
        let mut moves = Vec::new();
        let some: Vec<_> = experts().filter(|_| rng.random_bool(0.4)).collect();
        for (layer, index) in some {
            let (runs, ended) = (start(layer), end(layer));
            let step = |rng: &mut StdRng| match rng.random_range(0..5) {
                0 | 1 => held(HOST, READ, Moment::FIRST),
                2 => held(CARD, UP, Moment::FIRST),
                3 => dropped(HOST, Moment::FIRST),
                _ => dropped(CARD, ended),
            };
            let steps = (0..rng.random_range(1..3)).map(|_| step(&mut rng));
            let due = |action: Action| Action {
                expiry: match action.gate {
                    Moment::FIRST => Expiry::within(runs),
                    _ => Expiry::next(runs),
                },
                ..action
            };
            let mut steps: Vec<Action> = steps.map(due).collect();
            steps.sort_by_key(|action| action.gate);
            let expert = ExpertId::new(layer, index);
            moves.push(Entry { expert, steps });
        }
        for at in (1..moves.len()).rev() {
            moves.swap(at, rng.random_range(0..=at));
        }
        let (mut out, plan) = (Vec::new(), executor.plan().clone());
        match executor.swap(Transition { moves }, plan, &mut out) {
            Ok(()) => taken += 1,
            Err(ExecutorError::HoldsUp(_)) => {
                refused += 1;
                continue;
            }
            Err(error) => panic!("{round}: {error}"),
        }
        let mut running = copies(&out);
        while executor.awaits().is_none_or(|cycle| cycle < Cycle(4)) {
            let computed = executor.computing().map(Input::Computed);
            let next = computed.or(executor.awaits().map(Input::Token));
            let input = if !running.is_empty() && (next.is_none() || rng.random_bool(0.3)) {
                let ended = running.swap_remove(rng.random_range(0..running.len()));
                Input::Copied(ended.instance)
            } else {
                next.unwrap_or_else(|| panic!("{round}: a layer waits for ever"))
            };
            let mut out = feed(&mut executor, input);
            while !out.is_empty() {
                running.extend(copies(&out));
                let rows = out.iter().filter_map(|output| match output {
                    Output::Update(row) => Some(Input::Updated(*row)),
                    _ => None,
                });
                let brought = rows.flat_map(|row| feed(&mut executor, row));
                out = brought.collect();
            }
        }
    }
    assert!(taken > 100 && refused > 100, "{taken} {refused}");
}

/// Whatever the moves and whenever they are done, each of two layers that run the same experts reads a row that names
/// only experts the card holds from its start to its end.
#[test]
fn an_expert_stays_while_either_of_its_layers_runs() {
    let mut rng = StdRng::seed_from_u64(5);
    let layers = [Layer(0), Layer(2)];
    let comes = [
        raised(0, start(0)),
        raised(0, Moment::FIRST),
        raised(2, end(0)),
    ];
    let mut left = [0, 0];
    for round in 0..300 {
        let entry = |index| {
            let between = rng.random_bool(0.5);
            let (gate, expiry) = if between {
                (end(0), Expiry::within(start(2)))
            } else {
                (end(2), Expiry::next(start(0)))
            };
            let drop = Action {
                expiry,
                ..dropped(CARD, gate)
            };
            let come = comes[rng.random_range(1..if between { 2 } else { 3 })];
            of(0, index, vec![come, drop])
        };
        let entries = (0..4).map(entry).collect();
        let mut executor = hosted_in(repeating(model(), layers[1], layers[0]), entries, 8);
        let (mut holds, mut row) = (HashSet::new(), HashSet::new());
        let (mut copying, mut updating) = (Vec::new(), Vec::new());
        let (mut running, mut ran) = (None, None);
        for _ in 0..200 {
            let out = match rng.random_range(0..3) {
                0 if executor.computing().is_some() || executor.awaits().is_some() => {
                    ran = running.take().or(ran);
                    go_on(&mut executor)
                }
                1 if !copying.is_empty() => {
                    let copy: Copying = copying.remove(0);
                    holds.insert(copy.expert.index.0);
                    feed(&mut executor, Input::Copied(copy.instance))
                }
                2 if !updating.is_empty() => {
                    let (update, names) = updating.remove(0);
                    row = names;
                    feed(&mut executor, Input::Updated(update))
                }
                _ => continue,
            };
            for output in out {
                match output {
                    Output::Copy(copy) => copying.push(copy),
                    Output::Drop(drop) if drop.pool == CARD => {
                        assert_eq!(running, None, "{round}: {drop:?}");
                        left[usize::from(ran == Some(layers[1]))] += 1;
                        holds.remove(&drop.expert.index.0);
                    }
                    Output::Update(update) => {
                        assert_eq!(running, None, "{round}: {update:?}");
                        updating.push((update, holds.clone()));
                    }
                    Output::Compute(Computing {
                        item: Item::Layer(layer),
                        ..
                    }) if layers.contains(&layer) => {
                        assert!(row.is_subset(&holds), "{round}: {row:?} of {holds:?}");
                        running = Some(layer);
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(left.iter().all(|&left| left > 100), "{left:?}");
}
