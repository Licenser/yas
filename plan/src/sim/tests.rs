use super::{SimError, Start, Workload, drafting_experts, simulate_by};
use crate::example::{self, Settings, Skew, example_plan, repeating};
use crate::executor::{ExecutorError, Holdings, Wait};
use crate::heat::Heats;
use crate::machine::{Alike, Capacity, Device, Drafter, Lane, Machine, Pool, StepTimes};
use crate::model::{LayerType, Model, ModelError};
use crate::plan::{Action, Edge, Entry, Expiry, Item, Moment, Plan, Target, Transition};
use crate::recording::Recording;
use crate::trace::{ItemSpan, Parts, Trace};
use crate::units::{
    Bytes, Chance, Cycle, ExpertId, Experts, LaneId, Layer, Layers, Measured, Picks, PlaceCount,
    PoolId, Rate, Rates, Seconds, Slots, StepTokens, Tokens,
};
use std::collections::{HashMap, HashSet};

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const READ: LaneId = LaneId(0);
const UP: LaneId = LaneId(1);

/// A megabyte, which the read lane moves in a millisecond.
const MB: Bytes = Bytes(1_000_000);

/// The rates of a device that runs each expert of a megabyte in `took`.
fn each_in(took: Seconds) -> Rates {
    Rates::flat(Rate(MB.0 as f64 / took.0))
}

/// So many places of `bytes`.
fn places(bytes: Bytes, count: u32) -> Capacity {
    let count = PlaceCount(count);
    Capacity::Places(vec![Alike { bytes, count }])
}

/// A machine whose host holds four experts and whose card two; the disk is read at a gigabyte a
/// second by `reads` readers, and the card is fed at ten.
fn machine(reads: u32) -> Machine {
    let memory = |name: &str, experts: u64| Pool {
        name: name.to_owned(),
        capacity: places(MB, experts as u32),
    };
    let lane = |name: &str, from, to, rate, slots| Lane {
        name: name.to_owned(),
        from,
        to,
        rates: Rates::flat(rate),
        slots: Slots(slots),
        over: None,
    };
    let device = |name: &str, pool, ms| Device {
        name: name.to_owned(),
        pool,
        rates: each_in(Seconds::ms(ms)),
        times: 1,
        row: None,
        trip: None,
    };
    Machine {
        name: "test".to_owned(),
        pools: vec![
            Pool {
                name: "disk".to_owned(),
                capacity: Capacity::Everything,
            },
            memory("host", 4),
            memory("card", 2),
        ],
        lanes: vec![
            lane("read", DISK, HOST, Rate::gb(1.0), reads),
            lane("up", HOST, CARD, Rate::gb(10.0), 1),
        ],
        devices: vec![device("cpu", HOST, 1.0), device("card", CARD, 0.1)],
        begin: Seconds(0.0),
        layer_fixed: vec![Seconds::ms(0.2); 2],
        head: Seconds(0.0),
        sampling: Seconds(0.0),
        sizes: Vec::new(),
        adds: None,
        drafter: None,
    }
}

/// A model of 2 layers of `experts` experts of a megabyte, of which each token picks `picks`. Where it
/// picks none, the copies have the lanes to themselves.
fn model(experts: u32, picks: u32) -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(experts),
        expert_bytes: vec![MB; 2],
        own_bytes: Vec::new(),
        picks: Picks(picks),
        chances: vec![Chance(1.0); 2 * experts as usize],
        types: Vec::new(),
        own: Vec::new(),
    }
}

fn held(pool: PoolId, lane: LaneId) -> Action {
    Action {
        target: Target::Held {
            pool,
            lane,
            place: MB,
        },
        gate: Moment::FIRST,
        expiry: Expiry::next(Moment::FIRST),
    }
}

/// As [`held`], in a place of `place` bytes.
fn held_in(place: Bytes, pool: PoolId, lane: LaneId) -> Action {
    Action {
        target: Target::Held { pool, lane, place },
        ..held(pool, lane)
    }
}

/// Simulates `plan` from a cold start, with nothing moved before.
fn simulate(
    machine: &Machine,
    model: &Model,
    plan: &Plan,
    workload: &Workload,
) -> Result<Trace, SimError> {
    super::simulate(machine, model, &Transition::default(), plan, workload)
}

/// A recording of an answer by `model` without drafts, whose tokens picked in each layer what `tokens` say.
fn recorded(tokens: &[Vec<Vec<u32>>], model: &Model) -> Recording {
    let mut text = "answer 1\n".to_owned();
    for (token, layers) in tokens.iter().enumerate() {
        text += &format!("token {token} 0\npass 1 {token}\n");
        for (layer, experts) in layers.iter().enumerate() {
            text += &format!("layer {layer} 1\n");
            let picks = experts
                .iter()
                .map(|expert| format!("{layer} {expert} 1 1\n"));
            text.extend(picks);
        }
    }
    Recording::parse(&text, model).unwrap()
}

/// As [`simulate`], with the picks of `recording`.
fn play(
    machine: &Machine,
    model: &Model,
    plan: &Plan,
    workload: &Workload,
    recording: &Recording,
) -> Result<Trace, SimError> {
    let nothing = Transition::default();
    super::play(machine, model, &nothing, plan, workload, recording)
}

/// A plan for [`model`] in which `entries` move.
fn plan(entries: Vec<Entry>) -> Plan {
    Plan::new(Layers(2), entries)
}

/// A plan that reads each of `experts` of layer 0 into the host.
fn reads(experts: u32) -> Plan {
    let entry = |index| Entry {
        expert: ExpertId::new(0, index),
        steps: vec![held(HOST, READ)],
    };
    plan((0..experts).map(entry).collect())
}

fn workload(tokens: u32, seed: u64) -> Workload {
    Workload {
        chooses: false,
        tokens: Tokens(tokens),
        drafts: Tokens(0),
        seed,
        jitter: Seconds(0.0),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// When each layer ran.
fn layers(trace: &Trace) -> Vec<ItemSpan> {
    let layers = trace.items.iter();
    let layers = layers.filter(|span| matches!(span.item, Item::Layer(_)));
    layers.copied().collect()
}

fn spans(trace: &Trace) -> Vec<(f64, f64)> {
    let copies = trace.copies.iter();
    copies.map(|copy| (copy.start.0, copy.end.0)).collect()
}

#[test]
fn a_copy_takes_its_bytes_over_the_rate() {
    let trace = simulate(&machine(1), &model(4, 0), &reads(1), &workload(1, 1)).unwrap();
    let [(start, end)] = spans(&trace)[..] else {
        panic!("one copy");
    };
    assert!(close(start, 0.0) && close(end, 1e-3));
}

/// The copies of a lane go together at the rate measured for as many of them, each with its share,
/// and faster or slower once one is done.
#[test]
fn copies_go_at_the_rate_measured_for_as_many() {
    let mut machine = machine(3);
    let rate = |(from, gb)| Measured {
        from,
        rate: Rate::gb(gb),
    };
    machine.lanes[READ.0 as usize].rates = Rates([(1, 1.0), (2, 4.0)].map(rate).to_vec());
    let model = Model {
        expert_bytes: vec![MB, Bytes(3 * MB.0)],
        own_bytes: Vec::new(),
        ..model(4, 0)
    };
    let place = model.expert_bytes[1];
    machine.pools[usize::from(HOST.0)].capacity = places(place, 2);
    let read = |expert| Entry {
        expert,
        steps: vec![held_in(place, HOST, READ)],
    };
    let entries = [ExpertId::new(0, 0), ExpertId::new(1, 0)]
        .map(read)
        .to_vec();
    let trace = simulate(&machine, &model, &plan(entries), &workload(1, 1)).unwrap();
    // Both move a megabyte in half a millisecond, then the larger its other two alone.
    let [(_, first), (_, second)] = spans(&trace)[..] else {
        panic!("two copies");
    };
    assert!(
        close(first, 0.5e-3) && close(second, 2.5e-3),
        "{first} {second}"
    );
}

/// Copies of two lanes over one queue of a slot go one after another.
#[test]
fn lanes_over_one_queue_take_turns() {
    let mut machine = machine(1);
    let again = Lane {
        over: Some(READ),
        ..machine.lanes[READ.0 as usize].clone()
    };
    machine.lanes.push(again);
    let read = |(index, lane)| Entry {
        expert: ExpertId::new(0, index),
        steps: vec![held(HOST, lane)],
    };
    let entries = [(0, READ), (1, LaneId(2))].map(read).to_vec();
    let trace = simulate(&machine, &model(4, 0), &plan(entries), &workload(1, 1)).unwrap();
    let [first, second] = spans(&trace)[..] else {
        panic!("two copies");
    };
    assert!(close(first.1, 1e-3) && close(second.0, 1e-3) && close(second.1, 2e-3));
}

/// What a layer's experts take on a device is what the device takes for all their bytes together, each
/// gone over as often as it says.
#[test]
fn a_devices_experts_go_at_the_rate_of_their_bytes_together() {
    let mut machine = machine(4);
    let rate = |(from, gb)| Measured {
        from,
        rate: Rate::gb(gb),
    };
    machine.devices[0].times = 2;
    machine.devices[0].rates = Rates([(1 << 20, 1.0), (4 << 20, 4.0)].map(rate).to_vec());
    let takes = |experts: u64| machine.devices[0].takes(Bytes(MB.0 * experts)).0;
    assert!(close(takes(1), 2e-3) && close(takes(3), 1.5e-3));
    let model = model(3, 3);
    let recording = recorded(&[vec![vec![0, 1, 2]; 2]], &model);
    let wait = Expiry::within(Moment::start(Layer(1)));
    let read = |index| Entry {
        expert: ExpertId::new(1, index),
        steps: vec![Action {
            expiry: wait,
            ..held(HOST, READ)
        }],
    };
    let plan = plan((0..3).map(read).collect());
    let trace = play(&machine, &model, &plan, &workload(1, 1), &recording).unwrap();
    let runs = trace.runs.iter().filter(|run| run.layer == Layer(1));
    let took: f64 = runs.map(|run| run.cost.0).sum();
    assert!(close(took, 1.5e-3), "{took}");
}

/// A machine that tells the fixed times of fewer layers than the model has runs nothing.
#[test]
fn a_machine_must_tell_each_layers_time() {
    let mut machine = machine(1);
    machine.layer_fixed.pop();
    let ran = simulate(&machine, &model(4, 0), &reads(1), &workload(1, 1));
    assert_eq!(ran.unwrap_err(), SimError::Layers { got: 1, want: 2 });
}

/// A copy takes as long as the bytes of its expert do, whatever the size of the place it goes to.
#[test]
fn a_copy_takes_the_bytes_of_its_layers_experts() {
    let (mut machine, mut model) = (machine(1), model(4, 0));
    let place = Bytes(2 * MB.0);
    machine.pools[usize::from(HOST.0)].capacity = places(place, 2);
    model.expert_bytes[1] = place;
    let read = |layer| Entry {
        expert: ExpertId::new(layer, 0),
        steps: vec![held_in(place, HOST, READ)],
    };
    let plan = plan(vec![read(0), read(1)]);
    let trace = simulate(&machine, &model, &plan, &workload(1, 1)).unwrap();
    let spans = spans(&trace);
    assert!(close(spans[0].1 - spans[0].0, 1e-3) && close(spans[1].1 - spans[1].0, 2e-3));
    assert_eq!(trace.summary.copied[READ.0 as usize], Bytes(3 * MB.0));
}

#[test]
fn a_model_gives_every_layer_a_size() {
    let mut model = model(4, 1);
    model.expert_bytes.pop();
    let refused = simulate(&machine(1), &model, &reads(1), &workload(1, 1));
    let sizes = ModelError::Sizes { got: 1, want: 2 };
    assert_eq!(
        refused,
        Err(SimError::Executor(ExecutorError::Model(sizes)))
    );
}

#[test]
fn copies_at_once_share_their_lane() {
    let trace = simulate(&machine(2), &model(4, 0), &reads(2), &workload(1, 1)).unwrap();
    for (start, end) in spans(&trace) {
        assert!(close(start, 0.0) && close(end, 2e-3));
    }
    // With one slot, the second waits for the lane and then has it to itself.
    let trace = simulate(&machine(1), &model(4, 0), &reads(2), &workload(1, 1)).unwrap();
    let spans = spans(&trace);
    assert!(close(spans[0].1, 1e-3) && close(spans[1].0, 1e-3) && close(spans[1].1, 2e-3));
    let wait = trace.waits[0];
    assert_eq!(wait.wait, Wait::Lane { lane: READ });
    assert!(close(wait.start.0, 0.0) && close(wait.end.0, 1e-3));
}

#[test]
fn a_layer_takes_its_fixed_part_and_then_its_slowest_device() {
    // Two experts go to the host and on to the card; the others stay on the disk.
    let card = |index| Entry {
        expert: ExpertId::new(0, index),
        steps: vec![held(HOST, READ), held(CARD, UP)],
    };
    let plan = plan(vec![card(0), card(1)]);
    let machine = machine(2);
    let trace = simulate(&machine, &model(4, 2), &plan, &workload(6, 2)).unwrap();
    assert_eq!(layers(&trace).len(), 12);
    // A device runs one expert after another.
    let mut ends: HashMap<(u32, Item, u16), f64> = HashMap::new();
    for run in &trace.runs {
        let key = (run.cycle.0, Item::Layer(run.layer), run.device.0);
        let end = ends.entry(key).or_default();
        assert!(run.start.0 >= *end);
        *end = (run.start + run.cost).0;
    }
    let mut previous = 0.0;
    for span in layers(&trace) {
        assert!(close(span.start.0, previous));
        assert!(close(
            (span.routed - span.start).0,
            machine.layer_fixed[0].0
        ));
        let devices = 0..machine.devices.len() as u16;
        let end = |device| ends.get(&(span.cycle.0, span.item, device)).copied();
        assert!(close(
            span.end.0,
            devices.filter_map(end).fold(0.0, f64::max)
        ));
        previous = span.end.0;
    }
    // Once on the card, those two run there.
    let late = trace
        .runs
        .iter()
        .filter(|run| run.cycle.0 >= 2 && run.layer == Layer(0));
    for run in late.filter(|run| run.expert.index.0 < 2) {
        assert_eq!((run.from, run.places.0), (CARD, 2));
    }
}

#[test]
fn the_same_seed_gives_the_same_trace() {
    let (machine, model, plan) = (machine(2), model(4, 2), reads(2));
    let once = simulate(&machine, &model, &plan, &workload(8, 9)).unwrap();
    let again = simulate(&machine, &model, &plan, &workload(8, 9)).unwrap();
    assert_eq!(once, again);
    let other = simulate(&machine, &model, &plan, &workload(8, 10)).unwrap();
    assert_ne!(once.runs, other.runs);
}

#[test]
fn picks_are_distinct_and_follow_the_chances() {
    let mut model = model(8, 3);
    for (index, chance) in model.chances.iter_mut().enumerate() {
        *chance = Chance(if index % 2 == 0 { 1.0 } else { 0.0 });
    }
    let trace = simulate(&machine(1), &model, &reads(1), &workload(20, 4)).unwrap();
    let mut picked: HashMap<(u32, u32), HashSet<u32>> = HashMap::new();
    for run in &trace.runs {
        assert_eq!(run.expert.index.0 % 2, 0);
        let fresh = picked.entry((run.cycle.0, run.layer.0)).or_default();
        assert!(fresh.insert(run.expert.index.0));
    }
    assert_eq!(picked.len(), 40);
    assert!(picked.values().all(|picks| picks.len() == 3));
}

#[test]
fn recorded_picks_are_played_back() {
    let model = model(4, 2);
    let tokens = [[vec![3, 1], vec![0, 2]], [vec![0, 2], vec![1, 3]]];
    let recording = recorded(&tokens.map(Vec::from), &model);
    let run = |tokens| {
        let workload = workload(tokens, 1);
        play(&machine(1), &model, &reads(1), &workload, &recording)
    };
    let trace = run(2).unwrap();
    let told = |run: &crate::trace::RunMark| (run.cycle.0, run.layer.0, run.expert.index.0);
    let ran: Vec<_> = trace.runs.iter().map(told).collect();
    let expected = [
        (0, 0, 3),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 2),
        (1, 0, 0),
        (1, 0, 2),
        (1, 1, 1),
        (1, 1, 3),
    ];
    assert_eq!(ran, expected);
    let short = SimError::Recorded {
        got: Tokens(2),
        want: Tokens(3),
    };
    assert_eq!(run(3), Err(short));
}

/// A drafted answer is played a token a cycle, each with its own picks: neither the drafts that missed nor
/// the drafter's layers pick anything.
#[test]
fn a_drafted_answer_is_played_as_without_drafts() {
    let model = Model {
        types: vec![LayerType::Once, LayerType::Looped],
        ..model(4, 1)
    };
    let text = "answer 1\ntoken 5 0\ndraft\nlayer 1 1\n1 0 1 1\ndrafted\nguess 6 900000\nguess 7 900000\n\
                pass 3 1\nlayer 0 3\n0 1 1 2\n0 2 1 1\n0 3 1 4\ntoken 6 0\ndone\n";
    let recording = Recording::parse(text, &model).unwrap();
    let trace = play(&machine(1), &model, &reads(1), &workload(2, 1), &recording).unwrap();
    let told = |run: &crate::trace::RunMark| (run.cycle.0, run.layer.0, run.expert.index.0);
    let ran: Vec<_> = trace.runs.iter().map(told).collect();
    assert_eq!(ran, [(0, 0, 2), (1, 0, 1)]);
}

#[test]
fn a_pick_read_from_the_disk_shares_the_lane_with_the_copies() {
    let model = model(3, 1);
    let recording = recorded(&[vec![vec![1], vec![2]]], &model);
    let plan = plan(vec![Entry {
        expert: ExpertId::new(1, 0),
        steps: vec![held(HOST, READ)],
    }]);
    let trace = play(&machine(1), &model, &plan, &workload(1, 1), &recording).unwrap();
    // The copy has 0.8 MB left as layer 0 picks an expert on the disk; both then get half the rate
    // until the copy is done, and the read moves its last 0.2 MB alone.
    let copy = trace.copies[0];
    assert!(close(copy.start.0, 0.0) && close(copy.end.0, 1.8e-3));
    assert!(close(trace.runs[0].start.0, 2.0e-3) && close(layers(&trace)[0].end.0, 3.0e-3));
    // Layer 1 has the lane to itself.
    assert!(close(trace.runs[1].start.0, 4.2e-3) && close(layers(&trace)[1].end.0, 5.2e-3));
    assert_eq!(trace.summary.picks_read.count, 2);
    assert!(close(trace.summary.picks_read.seconds.0, 1.8e-3 + 1.0e-3));
}

#[test]
fn jitter_only_delays_copies_and_by_no_more_than_its_length() {
    let jitter = Seconds::ms(5.0);
    let workload = Workload {
        jitter,
        ..workload(1, 6)
    };
    let trace = simulate(&machine(4), &model(4, 0), &reads(4), &workload).unwrap();
    let took: Vec<f64> = spans(&trace)
        .iter()
        .map(|(start, end)| end - start)
        .collect();
    // Four copies share the lane for 4 ms, then each waits a little more.
    assert!(
        took.iter()
            .all(|took| *took >= 4e-3 - 1e-9 && *took <= 4e-3 + jitter.0)
    );
    assert!(took.iter().any(|took| *took > 4e-3 + 1e-9));
}

/// Whenever a plan has an expert leave the host, which runs it for long while its copy to the card is
/// slow, the plan is refused or the expert stays until its layer ends.
#[test]
fn no_expert_leaves_where_it_runs() {
    let mut machine = machine(1);
    machine.lanes[READ.0 as usize].rates = Rates::flat(Rate::gb(10.0));
    machine.lanes[UP.0 as usize].rates = Rates::flat(Rate::gb(0.1));
    machine.devices[0].rates = each_in(Seconds::ms(20.0));
    let model = Model {
        experts: Experts(1),
        picks: Picks(1),
        chances: vec![Chance(1.0); 2],
        ..model(1, 1)
    };
    let edges = |item| [Edge::Start, Edge::End].map(|edge| Moment { item, edge });
    let items = || Item::cycle(model.layers).into_iter();
    let due = |moment| [Expiry::within(moment), Expiry::next(moment)];
    let (mut refused, mut ran) = (0, 0);
    for (layer, gate) in (0..2).flat_map(|layer| items().flat_map(edges).map(move |g| (layer, g))) {
        for expiry in items().flat_map(edges).flat_map(due) {
            let target = Target::Dropped { pool: HOST };
            let drop = Action {
                target,
                gate,
                expiry,
            };
            let steps = vec![held(HOST, READ), held(CARD, UP), drop];
            let expert = ExpertId::new(layer, 0);
            let plan = plan(vec![Entry { expert, steps }]);
            match simulate(&machine, &model, &plan, &workload(3, 1)) {
                Ok(trace) => {
                    assert_eq!(trace.broken, [], "{layer} {gate:?} {expiry:?}");
                    ran += usize::from(!trace.drops.is_empty());
                }
                Err(SimError::Executor(ExecutorError::Plan(_))) => refused += 1,
                Err(error) => panic!("{layer} {gate:?} {expiry:?}: {error}"),
            }
        }
    }
    assert!(refused > 0 && ran > 0, "{refused} {ran}");
}

/// A copy of an expert that was only on the way leaves once the layer that runs it from there ends.
#[test]
fn a_copy_on_the_way_stays_while_its_expert_runs_there() {
    let mut machine = machine(1);
    machine.lanes[READ.0 as usize].rates = Rates::flat(Rate::gb(10.0));
    machine.lanes[UP.0 as usize].rates = Rates::flat(Rate::gb(0.1));
    machine.devices[0].rates = each_in(Seconds::ms(20.0));
    let model = Model {
        experts: Experts(1),
        picks: Picks(1),
        chances: vec![Chance(1.0); 2],
        ..model(1, 1)
    };
    let mut action = held(CARD, UP);
    action.target = Target::Brought {
        pool: CARD,
        by: READ,
        via: MB,
        lane: UP,
        place: MB,
    };
    let expert = ExpertId::new(0, 0);
    let steps = vec![action];
    let plan = plan(vec![Entry { expert, steps }]);
    let trace = simulate(&machine, &model, &plan, &workload(1, 1)).unwrap();
    assert!(trace.broken.is_empty());
    let drops: Vec<_> = trace
        .drops
        .iter()
        .map(|drop| (drop.pool, drop.at))
        .collect();
    assert_eq!(drops, [(HOST, layers(&trace)[0].end)]);
}

#[test]
fn the_occupancy_follows_copies_and_drops() {
    let trace = simulate(&machine(1), &model(4, 0), &reads(3), &workload(2, 1)).unwrap();
    let host = &trace.occupancy[HOST.0 as usize];
    // Space is taken when a copy starts.
    let used: Vec<u64> = host.iter().map(|sample| sample.used.0 / MB.0).collect();
    assert_eq!(used, vec![1, 2, 3]);
    assert!(close(host[1].at.0, 1e-3) && close(host[2].at.0, 2e-3));
    assert_eq!(trace.summary.copied[READ.0 as usize], Bytes(3 * MB.0));
}

/// A layer whose row changes waits until it has, and runs the expert that arrived on the card.
#[test]
fn a_layer_waits_until_its_row_has_its_experts() {
    let mut machine = machine(1);
    machine.devices[1].row = Some(Seconds::ms(5.0));
    let recording = recorded(&vec![vec![vec![0]; 2]; 2], &model(1, 1));
    let expert = ExpertId::new(1, 0);
    let action = Action {
        target: Target::Brought {
            pool: CARD,
            by: READ,
            via: MB,
            lane: UP,
            place: MB,
        },
        expiry: Expiry::within(Moment::start(Layer(1))),
        ..held(CARD, UP)
    };
    let steps = vec![action];
    let plan = plan(vec![Entry { expert, steps }]);
    let trace = play(&machine, &model(1, 1), &plan, &workload(2, 1), &recording).unwrap();
    let ran = layers(&trace);
    let arrived = trace
        .copies
        .iter()
        .map(|copy| copy.end.0)
        .fold(0.0, f64::max);
    let [row] = trace.updates[..] else {
        panic!("{:?}", trace.updates);
    };
    assert!(close(row.start.0, arrived) && close(row.end.0, arrived + 5e-3));
    assert_eq!(ran[1].start, row.end);
    assert_eq!(
        (trace.summary.rows.count, trace.summary.rows.seconds),
        (1, row.end - row.start)
    );
    let of_it = trace.runs.iter().filter(|run| run.expert == expert);
    assert!(of_it.map(|run| run.from).eq([CARD, CARD]));
}

/// The layers of the board's test case in the order they run, from the start of layer 2.
const L3: u32 = 1;
const L4: u32 = 2;
const NEXT_L1: u32 = 3;

/// Runs the board's test case: layers of 2 ms, and one copy at a time of 2 ms each, for the layers
/// `due` names.
fn board(due: &[u32]) -> Trace {
    let ms = Seconds::ms(2.0);
    let expert_bytes = Bytes(40 * MB.0);
    let card = Pool {
        name: "card".to_owned(),
        capacity: places(expert_bytes, due.len() as u32),
    };
    let mut machine = machine(1);
    machine.pools = vec![machine.pools[0].clone(), card];
    machine.lanes = vec![Lane {
        from: DISK,
        to: PoolId(1),
        rates: Rates::flat(Rate::gb(20.0)),
        ..machine.lanes[0].clone()
    }];
    machine.devices.truncate(1);
    machine.layer_fixed = vec![ms; 4];
    let model = Model {
        layers: Layers(4),
        expert_bytes: vec![expert_bytes; 4],
        own_bytes: Vec::new(),
        chances: vec![Chance(1.0); 4 * due.len()],
        ..model(due.len() as u32, 0)
    };
    let copy = |(index, &layer): (usize, &u32)| Entry {
        expert: ExpertId::new(layer, index as u32),
        steps: vec![Action {
            expiry: Expiry::within(Moment::start(Layer(layer))),
            ..held_in(expert_bytes, PoolId(1), READ)
        }],
    };
    let entries = due.iter().enumerate().map(copy).collect();
    let plan = Plan::new(model.layers, entries);
    simulate(&machine, &model, &plan, &workload(1, 1)).unwrap()
}

/// When each layer starts, in whole milliseconds.
fn starts(trace: &Trace) -> Vec<u32> {
    let starts = layers(trace).into_iter().map(|layer| layer.start.0 * 1e3);
    starts.map(|ms| ms.round() as u32).collect()
}

#[test]
fn layers_wait_for_their_copies_as_in_the_boards_test_case() {
    // Case 1: A for layer 3, B for layer 4, C for the next layer 1: every copy is in time.
    assert_eq!(starts(&board(&[L3, L4, NEXT_L1])), [0, 2, 4, 6]);
    // D, of layer 3, is picked and comes back before B; or E, of layer 1, after C. Both cost 2 ms,
    // and E is picked more often, so D is the one to drop.
    assert_eq!(starts(&board(&[L3, L3, L4, NEXT_L1])), [0, 4, 6, 8]);
    assert_eq!(starts(&board(&[L3, L4, NEXT_L1, NEXT_L1])), [0, 2, 4, 8]);
    // Case 2: B and C both for layer 4, which waits for C.
    assert_eq!(starts(&board(&[L3, L4, L4])), [0, 2, 6, 8]);
    // D costs 2 ms again, but E is back in time, so E is the one to drop.
    assert_eq!(starts(&board(&[L3, L3, L4, L4])), [0, 4, 8, 10]);
    assert_eq!(starts(&board(&[L3, L4, L4, NEXT_L1])), [0, 2, 6, 8]);
}

#[test]
fn a_layer_that_waits_shows_in_the_trace_and_the_summary() {
    // Layer 4 waits for C from 4 ms to 6 ms.
    let trace = board(&[L3, L4, L4]);
    let waited = trace.summary.waited;
    assert!(waited.count == 1 && close(waited.seconds.0, 2e-3));
    assert_eq!(trace.summary.counts.would_expire, 1);
    let late = trace.expiries[0];
    assert_eq!(late.expert, ExpertId::new(L4, 2));
    assert!(close(late.at.0, 4e-3));
}

#[test]
fn a_token_takes_its_first_layers_wait_in() {
    // Every read is due by the start of token 1, and takes longer than token 0.
    let trace = simulate(&machine(1), &model(4, 0), &reads(4), &workload(3, 1)).unwrap();
    let mut previous = 0.0;
    for token in &trace.tokens {
        assert!(close(token.start.0, previous));
        previous = token.end.0;
    }
    let first = trace.items.iter().find(|span| span.cycle.0 == 1).unwrap();
    let read = trace
        .copies
        .iter()
        .map(|copy| copy.end.0)
        .fold(0.0, f64::max);
    assert!(close(first.start.0, read) && first.start > trace.tokens[1].start);
}

/// A token's time is all told: what each item takes and what items waited add up to it, whatever waits.
#[test]
fn a_tokens_parts_add_up_to_its_time() {
    let model = example::model(Skew::Zipf { exponent: 1.0 }, 3);
    let mut waits = Vec::new();
    for (machine, jitter) in example::machines().into_iter().zip([0.0, 1.0, 40.0]) {
        let (transition, plan) = example_plan(&machine, &model, Settings::default()).unwrap();
        let workload = Workload {
            jitter: Seconds::ms(jitter),
            ..workload(9, 7)
        };
        let summary = super::simulate(&machine, &model, &transition, &plan, &workload)
            .unwrap()
            .summary;
        let Parts {
            begin,
            layers,
            head,
            sampling,
            drafting,
            waited,
        } = summary.parts;
        let sum = begin.0 + layers.0 + head.0 + sampling.0 + drafting.0 + waited.0;
        assert!(close(sum, summary.steady_per_token.0), "{summary:?}");
        let told = [machine.begin, machine.head, machine.sampling];
        let took = [begin, head, sampling];
        assert!(
            took.iter().zip(told).all(|(a, b)| close(a.0, b.0)),
            "{summary:?}"
        );
        waits.push(waited.0 > 0.0);
    }
    assert!(waits.contains(&true), "{waits:?}");
}

#[test]
fn a_plan_that_leaves_an_item_waiting_for_ever_fails() {
    // The host holds four; the fifth read is due by the next token, and nothing makes room.
    let stuck = simulate(&machine(1), &model(5, 1), &reads(5), &workload(2, 1));
    let Err(SimError::Stuck(step)) = stuck else {
        panic!("{stuck:?}");
    };
    assert_eq!(step.expert, ExpertId::new(0, 4));
}

/// The planner is asked before every cycle once the change before is done, and the cycles from then on go
/// by what it gave: here the host, full of four experts, gets another for the first of them.
#[test]
fn the_planner_changes_the_plan_between_tokens() {
    let (machine, model) = (machine(1), model(8, 0));
    let first = Transition {
        moves: reads(4).entries,
    };
    let gone = Action {
        target: Target::Dropped { pool: HOST },
        gate: Moment::FIRST,
        expiry: Expiry::within(Moment::start(Layer(0))),
    };
    let comes = Entry {
        expert: ExpertId::new(0, 4),
        steps: vec![held(HOST, READ)],
    };
    let goes = Entry {
        expert: ExpertId::new(0, 0),
        steps: vec![gone],
    };
    let mut asked = Vec::new();
    let mut planner = |cycle: Cycle, base: &Holdings, _: &Heats| {
        let held: Vec<_> = (model.experts_of(Layer(0)))
            .filter(|expert| base.holds(HOST, *expert))
            .map(|expert| expert.index.0)
            .collect();
        asked.push((cycle.0, held.clone()));
        let moves = vec![goes.clone(), comes.clone()];
        (held[0] == 0).then(|| (Transition { moves }, plan(Vec::new())))
    };
    let first = Start::cold(&machine, &model, (first, plan(Vec::new())));
    let trace = simulate_by(
        &machine,
        &model,
        first,
        &mut planner,
        &workload(40, 1),
        None,
    )
    .unwrap();
    assert!(trace.broken.is_empty() && trace.tokens.len() == 40);
    let froms: Vec<u32> = trace.plans.iter().map(|planned| planned.from.0).collect();
    assert_eq!(froms, [0, asked[0].0]);
    assert_eq!(asked[0].1, [0, 1, 2, 3]);
    // While the new expert is on its way the planner is not asked.
    assert!(asked[1].0 > asked[0].0 + 1);
    assert!(asked[1..].iter().all(|(_, held)| held == &[1, 2, 3, 4]));
    let last = trace.copies.last().unwrap();
    assert_eq!((last.expert.index.0, last.instance.cycle.0), (4, froms[1]));
}

/// Before each cycle the planner is told of the picks of all cycles before it, so that the rate of an
/// expert that every token picks rises from what its chance said to one.
#[test]
fn the_planner_is_told_how_hot_the_picks_made_the_experts() {
    let (machine, model) = (machine(1), model(4, 1));
    let picks: Vec<_> = (0..50)
        .map(|token| vec![vec![2], vec![token % 2]])
        .collect();
    let recording = recorded(&picks, &model);
    let (always, never) = (ExpertId::new(0, 2), ExpertId::new(0, 3));
    let mut told = Vec::new();
    let mut planner = |cycle: Cycle, _: &Holdings, heats: &Heats| {
        told.push((cycle, heats.rate(always), heats.rate(never)));
        None
    };
    let first = (Transition::default(), plan(Vec::new()));
    let first = Start::cold(&machine, &model, first);
    let played = Some(&recording);
    simulate_by(
        &machine,
        &model,
        first,
        &mut planner,
        &workload(50, 1),
        played,
    )
    .unwrap();
    assert_eq!(told.len(), 49);
    for (cycle, always, never) in told {
        let left = 0.5_f64.powf(f64::from(cycle.0) / 32.0);
        assert!((always - (1.0 - 0.75 * left)).abs() < 1e-9, "{cycle:?}");
        assert!((never - 0.25 * left).abs() < 1e-9, "{cycle:?}");
    }
}

/// An answer of three tokens: two drafts after the first, of which the first hit, and a step without drafts
/// for the last. The drafter is layer 1.
const DRAFTED: &str = "answer 1\ntoken 5 0\ndraft\nlayer 1 1\n1 0 1 1\nguess 6 900000\nlayer 1 1\n1 0 1 1\nguess 7 900000\ndrafted\n\
                       pass 3 1\nlayer 0 3\n0 2 3 7\ntoken 6 0\ntoken 8 0\npass 1 3\nlayer 0 1\n0 1 1 1\ndone\n";

/// The machine and the model of [`DRAFTED`], where a drafter takes 2 ms for its first draft and 1 ms for each other.
fn drafting() -> (Machine, Model) {
    let sizes = [(1, 0.2), (3, 0.5)].map(|(tokens, ms)| StepTimes {
        tokens: StepTokens(tokens),
        begin: Seconds(0.0),
        layer_fixed: vec![Seconds::ms(ms), Seconds(0.0)],
        head: Seconds(0.0),
    });
    let drafter = Drafter {
        first: Seconds::ms(2.0),
        further: Seconds::ms(1.0),
    };
    let machine = Machine {
        sizes: sizes.to_vec(),
        adds: None,
        drafter: Some(drafter),
        ..machine(1)
    };
    let model = Model {
        types: vec![LayerType::Once, LayerType::Looped],
        ..model(4, 1)
    };
    (machine, model)
}

/// A step takes what its drafts, its fixed parts for so many tokens and its experts take, each expert read
/// once and run for every token that picked it, and the next step goes on after the last draft that hit.
#[test]
fn a_step_reads_drafts_and_goes_on_after_those_that_hit() {
    let (machine, model) = drafting();
    let recording = Recording::parse(DRAFTED, &model).unwrap();
    let run = |drafts| {
        let workload = Workload {
            drafts: Tokens(drafts),
            ..workload(3, 1)
        };
        play(&machine, &model, &plan(Vec::new()), &workload, &recording).unwrap()
    };
    let trace = run(2);
    let steps: Vec<_> = trace
        .tokens
        .iter()
        .map(|step| (step.kept.0, step.drafts.0))
        .collect();
    assert_eq!(steps, [(2, 2), (1, 0)]);
    // Drafting: 3 ms, and twice a read and a run of 1 ms each.
    let took = trace
        .tokens
        .iter()
        .map(|step| (step.end - step.start).0 * 1e3);
    let want = [7.0 + 0.5 + 1.0 + 3.0, 0.2 + 1.0 + 1.0];
    assert!(
        took.zip(want).all(|(took, want)| close(took, want)),
        "{:?}",
        trace.tokens
    );
    let summary = &trace.summary;
    assert_eq!((summary.tokens, summary.steps), (Tokens(3), 2));
    assert_eq!((summary.drafts_read, summary.drafts_kept), (2, 1));
    assert!(close(summary.per_token.0 * 1e3, 13.7 / 3.0));
    // One draft fewer takes its own time away and the third token's run.
    let one = run(1).tokens[0].end.0 * 1e3;
    assert!(close(one, (2.0 + 2.0) + 0.5 + 1.0 + 2.0), "{one}");
    let none = run(0);
    assert_eq!((none.tokens.len(), none.summary.drafts_read), (3, 0));
}

/// A step that chooses reads no draft without a chance, and still takes the time its first one was made in.
#[test]
fn a_step_that_chooses_leaves_drafts_without_a_chance_unread() {
    let (machine, model) = drafting();
    let hopeless = DRAFTED.replace("900000", "0");
    let recording = Recording::parse(&hopeless, &model).unwrap();
    let workload = Workload {
        drafts: Tokens(2),
        chooses: true,
        ..workload(3, 1)
    };
    let trace = play(&machine, &model, &plan(Vec::new()), &workload, &recording).unwrap();
    let steps: Vec<_> = (trace.tokens.iter())
        .map(|step| (step.kept.0, step.drafts.0))
        .collect();
    assert_eq!(steps, [(1, 0); 3]);
    // One draft made: 2 ms, and a read and a run of 1 ms each.
    assert!(close(trace.tokens[0].drafting.0 * 1e3, 4.0));
}

/// What a step with drafts spent its time on adds up to it, the drafting apart from the waits.
#[test]
fn drafting_is_a_part_of_its_own() {
    let (machine, model) = drafting();
    let recording = Recording::parse(DRAFTED, &model).unwrap();
    let workload = Workload {
        drafts: Tokens(2),
        ..workload(2, 1)
    };
    let trace = play(&machine, &model, &plan(Vec::new()), &workload, &recording).unwrap();
    let parts = trace.summary.parts;
    // Only one draft is left to read before the second token, the last wanted.
    assert!(close(parts.drafting.0 * 1e3, 4.0 / 2.0), "{parts:?}");
    assert!(close(parts.waited.0, 0.0), "{parts:?}");
}

/// Drafts need a recording that tells which hit, and a machine that tells what making them takes.
#[test]
fn drafts_without_a_recording_or_a_drafter_are_refused() {
    let (machine, model) = drafting();
    let workload = Workload {
        drafts: Tokens(1),
        ..workload(2, 1)
    };
    let drawn = simulate(&machine, &model, &plan(Vec::new()), &workload);
    assert_eq!(drawn, Err(SimError::Unrecorded));
    let recording = Recording::parse(DRAFTED, &model).unwrap();
    let untold = Machine {
        adds: None,
        drafter: None,
        ..machine
    };
    let played = play(&untold, &model, &plan(Vec::new()), &workload, &recording);
    assert_eq!(played, Err(SimError::Drafter));
}

/// A drafter's experts stay as hot over the steps that leave it out.
#[test]
fn a_drafter_left_out_does_not_cool() {
    let (machine, model) = drafting();
    let recording = Recording::parse(DRAFTED, &model).unwrap();
    let mut rates = Vec::new();
    let mut planner = |_: Cycle, _: &Holdings, heats: &Heats| {
        rates.push([ExpertId::new(1, 0), ExpertId::new(0, 0)].map(|expert| heats.rate(expert)));
        None
    };
    let first = (Transition::default(), plan(Vec::new()));
    let first = Start::cold(&machine, &model, first);
    simulate_by(
        &machine,
        &model,
        first,
        &mut planner,
        &workload(3, 1),
        Some(&recording),
    )
    .unwrap();
    let steady = model.heat(ExpertId::new(1, 0));
    assert!(
        rates.iter().all(|[drafter, _]| close(*drafter, steady)),
        "{rates:?}"
    );
    assert!(
        rates.iter().all(|[_, unpicked]| *unpicked < steady),
        "{rates:?}"
    );
}

/// What a drafter's experts take is of the places they lie in: read and run from the disk at first, only run
/// from memory, and each further draft's apart from the first's.
#[test]
fn a_drafters_experts_take_what_the_places_they_lie_in_say() {
    let (machine, model) = drafting();
    let recording = Recording::parse(DRAFTED, &model).unwrap();
    let mut held = Holdings::cold(&machine, &model);
    let told = |held: &Holdings| {
        let Drafter { first, further } = drafting_experts(&machine, &model, held, &recording);
        [first, further].map(|took| took.0 * 1e3)
    };
    // A read and a run of 1 ms each.
    assert!(
        told(&held).iter().all(|&took| close(took, 2.0)),
        "{:?}",
        told(&held)
    );
    let place = machine.pools[1].places()[0].bytes;
    held.put(PoolId(1), ExpertId::new(1, 0), place);
    assert!(
        told(&held).iter().all(|&took| close(took, 1.0)),
        "{:?}",
        told(&held)
    );
}

/// An answer starts with the experts where they are said to lie, which are not read again.
#[test]
fn a_run_starts_from_where_the_experts_lie() {
    let (mut machine, model) = (machine(1), model(4, 2));
    let place = machine.pools[1].places()[0].bytes;
    machine.pools[1].capacity = places(place, model.count() as u32);
    let mut held = Holdings::cold(&machine, &model);
    model
        .every()
        .for_each(|expert| held.put(PoolId(1), expert, place));
    let start = Start {
        held,
        transition: Transition::default(),
        plan: plan(Vec::new()),
    };
    let mut goes_on = |_: Cycle, _: &Holdings, _: &Heats| None;
    let trace = simulate_by(&machine, &model, start, &mut goes_on, &workload(3, 1), None).unwrap();
    assert_eq!((trace.summary.picks_read.count, trace.copies.len()), (0, 0));
}

/// A layer that repeats another runs that one's experts, as its own share of the cycle.
#[test]
fn a_layer_runs_the_experts_of_the_one_it_repeats() {
    let model = repeating(model(4, 2), Layer(1), Layer(0));
    let trace = simulate(&machine(1), &model, &reads(4), &workload(3, 1)).unwrap();
    assert!(trace.broken.is_empty());
    assert!(trace.runs.iter().all(|run| run.expert.layer == Layer(0)));
    for layer in [0, 1].map(Layer) {
        let runs = trace.runs.iter().filter(|run| run.layer == layer);
        assert_eq!(runs.count(), 3 * 2, "{layer:?}");
    }
}
