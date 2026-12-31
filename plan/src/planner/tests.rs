use super::{Hottest, Near};
use crate::example::{Skew, machines, model as example_model, repeating};
use crate::executor::Holdings;
use crate::heat::{HalvedOver, Heats};
use crate::machine::{Adds, Alike, Capacity, Device, Lane, Machine, Pool, StepTimes};
use crate::model::Model;
use crate::plan::{Entry, Expiry, Moment, Plan, Target, Transition};
use crate::sim::{Start, Workload, simulate_by};
use crate::trace::Trace;
use crate::units::{
    Bytes, Chance, ExpertId, ExpertSet, Experts, LaneId, Layer, Layers, Picks, PlaceCount, PoolId,
    Rate, Rates, Seconds, Slots, StepTokens, Tokens,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::ops::Range;

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const LATER: PoolId = PoolId(3);
const READ: LaneId = LaneId(0);

/// Places of so many megabytes, each with their count.
fn places(sizes: &[(u64, u32)]) -> Vec<Alike> {
    let alike = |&(mb, count): &(u64, u32)| Alike {
        bytes: Bytes(mb * 1_000_000),
        count: PlaceCount(count),
    };
    sizes.iter().map(alike).collect()
}

fn mb(mb: u64) -> Bytes {
    Bytes(mb * 1_000_000)
}

/// A machine with `host` places and the places of each of `cards`. Each card has a lane up and one down,
/// of `up` gigabytes a second, and a cycle takes 3 ms without its experts.
fn machine(host: &[(u64, u32)], cards: &[&[(u64, u32)]], up: f64) -> Machine {
    let pool = |name: String, capacity| Pool { name, capacity };
    let lane = |name: String, from, to, gb| Lane {
        name,
        from,
        to,
        rates: Rates::flat(Rate::gb(gb)),
        slots: Slots(1),
        over: None,
    };
    let device = |name: String, pool, ms: f64| Device {
        name,
        pool,
        rates: Rates::flat(Rate(1e6 / (ms / 1e3))),
        times: 1,
        row: None,
        trip: None,
    };
    let mut pools = vec![
        pool("disk".to_owned(), Capacity::Everything),
        pool("host".to_owned(), Capacity::Places(places(host))),
    ];
    let mut lanes = vec![lane("read".to_owned(), DISK, HOST, 1.0)];
    let mut devices = vec![device("cpu".to_owned(), HOST, 1.0)];
    for (n, sizes) in (2u16..).zip(cards) {
        pools.push(pool(format!("card{n}"), Capacity::Places(places(sizes))));
        lanes.push(lane(format!("up{n}"), HOST, PoolId(n), up));
        lanes.push(lane(format!("down{n}"), PoolId(n), HOST, up));
        devices.push(device(format!("card{n}"), PoolId(n), 0.1));
    }
    Machine {
        name: "test".to_owned(),
        pools,
        lanes,
        devices,
        begin: Seconds::ms(1.0),
        layer_fixed: vec![Seconds::ms(1.0); 2],
        head: Seconds(0.0),
        sampling: Seconds(0.0),
        sizes: Vec::new(),
        adds: None,
        drafter: None,
    }
}

/// A model of two layers, whose experts are of as many megabytes each as `sizes` says for the layer and of
/// which a token picks one.
fn model<const N: usize>(sizes: [u64; 2], chances: [f64; N]) -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(N as u32 / 2),
        expert_bytes: sizes.map(mb).to_vec(),
        own_bytes: Vec::new(),
        picks: Picks(1),
        chances: chances.map(Chance).to_vec(),
        types: Vec::new(),
        own: Vec::new(),
    }
}

/// What lies where, by pool, layer, expert and the megabytes of its place.
fn holdings(machine: &Machine, model: &Model, held: &[(PoolId, u32, u32, u64)]) -> Holdings {
    let mut holdings = Holdings::cold(machine, model);
    for &(pool, layer, index, place) in held {
        holdings.put(pool, ExpertId::new(layer, index), mb(place));
    }
    holdings
}

/// An expert's layer and number, and its moves.
type Told = (u32, u32, Vec<(PoolId, Option<u64>)>);

/// What happens to each expert, in the plan's order: the pools it is dropped from and copied to, the
/// latter with the megabytes of its place.
fn told(moves: &[Entry]) -> Vec<Told> {
    let step = |target: Target| {
        let place = target.place_in(target.pool());
        (target.pool(), place.map(|place| place.0 / 1_000_000))
    };
    let told = moves.iter().map(|entry| {
        let steps = entry.steps.iter().map(|action| step(action.target));
        let ExpertId { layer, index } = entry.expert;
        (layer.0, index.0, steps.collect())
    });
    told.collect()
}

fn next(machine: &Machine, model: &Model, base: &Holdings) -> Option<(Transition, Plan)> {
    let planner = Hottest::new(machine, model).unwrap();
    let next = planner.next(base, &Heats::steady(model))?;
    assert_eq!(next.1.check(machine, model), Ok(()));
    assert_eq!(next.0.check(&next.1, machine, model), Ok(()));
    Some(next)
}

/// The hottest expert off the card takes the place of the coldest there that memory holds too; one hotter
/// than that one stays, and the next cycle changes nothing.
#[test]
fn a_hotter_expert_takes_the_coldest_place_on_the_card() {
    let machine = machine(&[(1, 6)], &[&[(1, 2)]], 10.0);
    let model = model([1, 1], [5.0, 4.0, 1.0, 1.0, 8.0, 1.0]);
    let all = (0..2).flat_map(|layer| (0..3).map(move |index| (HOST, layer, index, 1)));
    let mut held: Vec<_> = all.collect();
    held.extend([(CARD, 0, 0, 1), (CARD, 0, 1, 1)]);
    let mut base = holdings(&machine, &model, &held);
    let (transition, plan) = next(&machine, &model, &base).unwrap();
    assert!(plan.entries.is_empty());
    let want = [(0, 1, vec![(CARD, None)]), (1, 1, vec![(CARD, Some(1))])];
    assert_eq!(told(&transition.moves), want);
    base.clear(CARD, ExpertId::new(0, 1));
    base.put(CARD, ExpertId::new(1, 1), mb(1));
    assert_eq!(next(&machine, &model, &base), None);
}

/// `machine`, where a megabyte copied adds `copied` milliseconds to a step and one run by the CPU 1 ms.
fn adding(machine: Machine, copied: f64) -> Machine {
    let adds = Some(Adds {
        copied: Seconds(copied * 1e-9),
        on_cpu: Seconds(1e-9),
    });
    Machine { adds, ..machine }
}

/// What the hotter expert of [`a_hotter_expert_takes_the_coldest_place_on_the_card`] and a colder one on the card do
/// beside steps, whose heats halve over 64 tokens, where a megabyte copied adds `copied` and one run by the CPU 1 ms.
fn beside_steps(machine: &Machine, copied: f64, memory: bool, rates: [f64; 2]) -> Vec<Told> {
    let machine = adding(machine.clone(), copied);
    let model = model([1, 1], [0.0; 4]);
    let mut held = vec![(HOST, 1, 0, 1), (HOST, 1, 1, 1), (CARD, 0, 0, 1)];
    held.extend(memory.then_some((HOST, 0, 0, 1)));
    let base = holdings(&machine, &model, &held);
    let heats = Heats::at_rates(Experts(2), [rates[0], 0.0, rates[1], 0.0]);
    let heats = heats.fading(vec![HalvedOver(64.0); 2]);
    let planner = Hottest::new(&machine, &model).unwrap().beside_steps();
    let next = planner.next(&base, &heats);
    next.map_or_else(Vec::new, |(transition, _)| told(&transition.moves))
}

/// A hotter expert takes a colder one's place beside steps just where the picks it gets more until its heat halved
/// cost the CPU more than its copy adds, or both copies where the colder one has to come back first, which it does
/// just there.
#[test]
fn an_expert_moves_beside_steps_where_that_pays() {
    let mut rng = StdRng::seed_from_u64(91);
    let machine = machine(&[(1, 4)], &[&[(1, 1)]], 10.0);
    let mut paid = [0; 2];
    for _ in 0..400 {
        let (colder, more) = (rng.random_range(0.0..0.5), rng.random_range(0.01..0.5));
        let (copied, memory) = (rng.random_range(0.0..40.0), rng.random());
        let moves = beside_steps(&machine, copied, memory, [colder, colder + more]);
        let copies = if memory { 1.0 } else { 2.0 };
        let pays = more * 64.0 > copied * copies;
        // Where memory lacks the colder one, that one comes back first and the hotter one goes up later.
        let up = moves.contains(&(1, 0, vec![(CARD, Some(1))]));
        assert_eq!(
            up,
            memory && pays,
            "{copied} for {more}, {memory}: {moves:?}"
        );
        let back = moves.contains(&(0, 0, vec![(HOST, Some(1))]));
        assert_eq!(back, !memory && pays, "{copied} for {more}: {moves:?}");
        paid[usize::from(pays)] += 1;
    }
    assert!(paid.iter().all(|&cases| cases > 50), "{paid:?}");
}

/// An expert takes even a free place beside steps only where that pays, and any place while nothing tells what
/// copies add.
#[test]
fn a_free_place_on_a_card_waits_for_an_expert_that_pays() {
    let machine = machine(&[(1, 4)], &[&[(1, 2)]], 10.0);
    let up = |copied, rate| {
        let moves = beside_steps(&machine, copied, true, [0.5, rate]);
        moves.contains(&(1, 0, vec![(CARD, Some(1))]))
    };
    assert!(up(10.0, 0.2));
    assert!(!up(10.0, 0.1));
    let model = model([1, 1], [0.5, 0.0, 0.1, 0.0]);
    let base = holdings(
        &machine,
        &model,
        &[(CARD, 0, 0, 1), (HOST, 0, 0, 1), (HOST, 1, 0, 1)],
    );
    let heats = Heats::at_rates(Experts(2), [0.5, 0.0, 0.001, 0.0]);
    let planner = Hottest::new(&machine, &model).unwrap().beside_steps();
    let (transition, _) = planner.next(&base, &heats).unwrap();
    assert!(told(&transition.moves).contains(&(1, 0, vec![(CARD, Some(1))])));
}

/// Where memory lacks the coldest on the card, that one is brought back first, for the place of a hotter
/// one that the card holds too, and nothing leaves the card yet.
#[test]
fn an_expert_is_back_in_memory_before_it_leaves_the_card() {
    let machine = machine(&[(1, 4)], &[&[(1, 3)]], 10.0);
    let model = model([1, 1], [9.0, 0.6, 0.4, 1.0, 2.0, 1.0]);
    let mut held = vec![(CARD, 0, 0, 1), (CARD, 0, 1, 1), (CARD, 0, 2, 1)];
    held.extend([(HOST, 1, 0, 1), (HOST, 1, 1, 1), (HOST, 1, 2, 1)]);
    held.push((HOST, 0, 0, 1));
    let base = holdings(&machine, &model, &held);
    let (transition, _) = next(&machine, &model, &base).unwrap();
    let moves = told(&transition.moves);
    assert!(moves.contains(&(0, 0, vec![(HOST, None)])), "{moves:?}");
    assert!(moves.contains(&(0, 2, vec![(HOST, Some(1))])), "{moves:?}");
    assert_eq!(moves.len(), 2);
}

/// An expert that goes to a card leaves memory once it is there, and its place goes on to the next in the
/// same transition. Where its copy takes more than a cycle, it keeps the place.
#[test]
fn a_place_in_memory_goes_on_once_its_expert_is_on_the_card() {
    let model = model([1, 1], [0.6, 0.15, 0.25, 0.1, 0.8, 0.1]);
    let held = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)];
    let held = held.map(|(layer, index)| (HOST, layer, index, 1));
    let held = [&held[..], &[(CARD, 0, 1, 1), (CARD, 0, 2, 1)]].concat();
    let [quick, slow] = [10.0, 0.1].map(|gb| machine(&[(1, 5)], &[&[(1, 2)]], gb));
    let (leaves, comes) = (vec![(CARD, None)], (CARD, Some(1)));
    let base = holdings(&quick, &model, &held);
    let (transition, _) = next(&quick, &model, &base).unwrap();
    let want = [
        (0, 1, leaves.clone()),
        (1, 1, vec![comes, (HOST, None)]),
        (0, 2, vec![(HOST, Some(1))]),
    ];
    assert_eq!(told(&transition.moves), want);
    let (transition, _) = next(&slow, &model, &base).unwrap();
    let want = [(0, 1, leaves), (1, 1, vec![comes])];
    assert_eq!(told(&transition.moves), want);
}

/// An expert goes only where it fits: a large one passes over a small place, however cold its expert, and
/// a small one may take a large place.
#[test]
fn an_expert_takes_a_place_that_holds_it() {
    let machine = machine(&[(1, 3), (2, 3)], &[&[(1, 1), (2, 1)]], 10.0);
    let all = [(HOST, 0, 0, 1), (HOST, 0, 1, 1), (HOST, 0, 2, 1)];
    let all = all
        .into_iter()
        .chain((0..3).map(|index| (HOST, 1, index, 2)));
    let held: Vec<_> = all.chain([(CARD, 0, 0, 1), (CARD, 1, 0, 2)]).collect();
    let large = model([1, 2], [1.0, 1.0, 1.0, 2.0, 8.0, 1.0]);
    let base = holdings(&machine, &large, &held);
    let (transition, _) = next(&machine, &large, &base).unwrap();
    let want = [(1, 0, vec![(CARD, None)]), (1, 1, vec![(CARD, Some(2))])];
    assert_eq!(told(&transition.moves)[..2], want);
    let small = model([1, 2], [4.0, 8.0, 1.0, 1.0, 4.0, 4.0]);
    let base = holdings(&machine, &small, &held);
    let (transition, _) = next(&machine, &small, &base).unwrap();
    let want = [(1, 0, vec![(CARD, None)]), (0, 1, vec![(CARD, Some(2))])];
    assert_eq!(told(&transition.moves), want);
}

/// What leaves the first card goes on to the later one, over an expert that came from there.
#[test]
fn an_expert_that_leaves_a_card_goes_on_to_the_next() {
    let machine = machine(&[(1, 6)], &[&[(1, 1)], &[(1, 1)]], 10.0);
    let model = model([1, 1], [5.0, 8.0, 1.0, 1.0, 1.0, 1.0]);
    let all = (0..2).flat_map(|layer| (0..3).map(move |index| (HOST, layer, index, 1)));
    let held: Vec<_> = all.chain([(CARD, 0, 0, 1), (LATER, 0, 1, 1)]).collect();
    let base = holdings(&machine, &model, &held);
    let (transition, _) = next(&machine, &model, &base).unwrap();
    let want = [
        (0, 0, vec![(CARD, None), (LATER, Some(1))]),
        (0, 1, vec![(LATER, None), (CARD, Some(1))]),
    ];
    assert_eq!(told(&transition.moves), want);
}

/// Beside steps a hot expert that only a later card holds goes to memory first, as does the colder one whose place on
/// the first card it gets, and both change cards from there.
#[test]
fn a_hotter_expert_comes_from_a_later_card_by_way_of_memory() {
    let mut machine = machine(&[(1, 6)], &[&[(1, 1)], &[(1, 2)]], 10.0);
    machine.devices[2].rates = Rates::flat(Rate(1e9));
    let machine = adding(machine, 0.01);
    let model = model([1, 1], [0.0; 6]);
    let in_memory = [(HOST, 1, 0, 1), (HOST, 1, 1, 1), (HOST, 1, 2, 1)];
    let on_cards = [(CARD, 0, 0, 1), (LATER, 0, 1, 1), (LATER, 0, 2, 1)];
    let mut base = holdings(&machine, &model, &[in_memory, on_cards].concat());
    let heats = Heats::at_rates(Experts(3), [0.3, 0.5, 0.1, 0.0, 0.0, 0.0]);
    let planner = Hottest::new(&machine, &model).unwrap().beside_steps();
    let next = |base: &Holdings| {
        let (transition, _) = planner.next(base, &heats).unwrap();
        let mut moves = told(&transition.moves);
        moves.sort_unstable();
        moves
    };
    let back = |index| (0, index, vec![(HOST, Some(1))]);
    assert_eq!(next(&base), [back(0), back(1)]);
    for index in [0, 1] {
        base.put(HOST, ExpertId::new(0, index), mb(1));
    }
    let want = [
        (0, 0, vec![(CARD, None), (LATER, Some(1))]),
        (0, 1, vec![(LATER, None), (CARD, Some(1))]),
    ];
    assert_eq!(next(&base), want);
}

/// Beside steps an expert on a later card goes to the first just where that saves more, until its heat halved, than its
/// copies add: the trip where the layer has no other pick there, and nothing where it waits for the CPU anyway.
#[test]
fn the_trip_to_a_later_card_counts_as_likely_as_a_layer_needs_it() {
    let mut rng = StdRng::seed_from_u64(17);
    let mut machine = machine(&[(1, 6)], &[&[(1, 1)], &[(1, 3)]], 10.0);
    let model = model([1, 1], [0.0; 6]);
    let on_cards = [(LATER, 0, 0, 1), (HOST, 0, 0, 1), (LATER, 0, 1, 1)];
    let base = holdings(
        &machine,
        &model,
        &[&on_cards[..], &[(HOST, 0, 2, 1)]].concat(),
    );
    let mut went = [0; 2];
    for _ in 0..400 {
        let [own, beside, on_cpu] = [(); 3].map(|()| rng.random_range(0.0..0.6));
        let (trip, copied) = (rng.random_range(0.0..5.0), rng.random_range(0.0..60.0));
        let tokens = rng.random_range(1..4);
        machine.devices[2].trip = Some(Seconds::ms(trip));
        machine.devices[2].rates = Rates::flat(Rate(1e6 / 3e-4));
        let machine = adding(machine.clone(), copied);
        let heats = Heats::at_rates(Experts(3), [own, beside, on_cpu, 0.0, 0.0, 0.0]);
        let heats = heats.fading(vec![HalvedOver(64.0); 2]);
        let planner = Hottest::new(&machine, &model).unwrap().beside_steps();
        let next = planner.for_steps_of(StepTokens(tokens)).next(&base, &heats);
        let moves = next.map_or_else(Vec::new, |(transition, _)| told(&transition.moves));
        let goes = moves.contains(&(0, 0, vec![(CARD, Some(1))]));
        let none = |picked: f64| (1.0 - picked).powi(tokens as i32);
        let saves = none(on_cpu) * (trip * none(beside) + 0.3 - 0.1);
        // The hottest gets the only place.
        let pays = own * saves * 64.0 > copied && own > on_cpu && own > beside;
        if own > on_cpu && own > beside {
            assert_eq!(
                goes, pays,
                "{own} {beside} {on_cpu} {trip} {copied} {tokens}"
            );
            went[usize::from(pays)] += 1;
        }
    }
    assert!(went.iter().all(|&cases| cases > 20), "{went:?}");
}

/// An expert that lies on the disk alone takes the place in memory of the coldest that no card holds,
/// once it is hotter.
#[test]
fn a_hotter_expert_comes_from_the_disk() {
    let machine = machine(&[(1, 3)], &[&[(1, 2)]], 10.0);
    let model = model([1, 1], [9.0, 8.0, 4.0, 3.0, 2.0, 1.0]);
    let held = [(CARD, 0, 0, 1), (CARD, 1, 0, 1), (HOST, 0, 1, 1)];
    let held: Vec<_> = held
        .into_iter()
        .chain([(HOST, 1, 2, 1), (HOST, 1, 1, 1)])
        .collect();
    let base = holdings(&machine, &model, &held);
    let (transition, _) = next(&machine, &model, &base).unwrap();
    let moves = told(&transition.moves);
    assert!(moves.contains(&(1, 2, vec![(HOST, None)])), "{moves:?}");
    let reads = transition
        .moves
        .iter()
        .filter(|entry| entry.expert == ExpertId::new(0, 2));
    let reads: Vec<_> = reads
        .flat_map(|entry| &entry.steps)
        .map(|step| step.target)
        .collect();
    assert_eq!(
        reads,
        [Target::Held {
            pool: HOST,
            lane: READ,
            place: mb(1)
        }]
    );
}

/// Where memory has no place for the coldest on the card, the coldest that only memory holds makes way, but
/// not beyond the bytes that memory may hold of the card's experts.
#[test]
fn the_coldest_make_way_within_what_memory_may_hold_twice() {
    let machine = machine(&[(1, 3)], &[&[(1, 2)]], 10.0);
    let model = model([1, 1], [9.0, 0.3, 0.0, 8.0, 0.0, 0.1]);
    let held = [(CARD, 0, 0, 1), (CARD, 0, 1, 1), (HOST, 1, 0, 1)];
    let held = [&held[..], &[(HOST, 1, 1, 1), (HOST, 1, 2, 1)]].concat();
    let base = holdings(&machine, &model, &held);
    let heats = Heats::steady(&model);
    let moves = |twice| {
        let planner = Hottest::new(&machine, &model).unwrap().within(twice);
        let next = planner.next(&base, &heats);
        next.map_or_else(Vec::new, |(transition, _)| told(&transition.moves))
    };
    let way = (1, 1, vec![(HOST, None)]);
    for twice in [None, Some(mb(1))] {
        assert!(moves(twice).contains(&way), "{:?}", moves(twice));
    }
    assert!(!moves(Some(Bytes(0))).contains(&way));
}

/// `experts` of `model` as a set.
fn set(model: &Model, experts: impl IntoIterator<Item = ExpertId>) -> ExpertSet {
    let mut set = ExpertSet::none(model.experts);
    experts.into_iter().for_each(|expert| set.insert(expert));
    set
}

/// Memory keeps the experts that cards run from memory lent to them: the next coldest that only memory holds
/// makes way in their stead, and none where no other is left.
#[test]
fn memory_keeps_the_experts_that_lent_memory_runs() {
    let machine = machine(&[(1, 3)], &[&[(1, 2)]], 10.0);
    let model = model([1, 1], [9.0, 0.3, 0.0, 8.0, 0.0, 0.1]);
    let held = [(CARD, 0, 0, 1), (CARD, 0, 1, 1), (HOST, 1, 0, 1)];
    let held = [&held[..], &[(HOST, 1, 1, 1), (HOST, 1, 2, 1)]].concat();
    let base = holdings(&machine, &model, &held);
    let heats = Heats::steady(&model);
    let leave = |lent: &[u32]| {
        let lent = lent.iter().map(|&index| ExpertId::new(1, index));
        let lent = set(&model, lent);
        let planner = Hottest::new(&machine, &model).unwrap().lent(lent);
        let next = planner.next(&base, &heats);
        let moves = next.map_or_else(Vec::new, |(transition, _)| told(&transition.moves));
        let leave = moves
            .into_iter()
            .filter(|(.., steps)| steps.contains(&(HOST, None)));
        leave
            .map(|(layer, index, _)| (layer, index))
            .collect::<Vec<_>>()
    };
    assert_eq!(leave(&[]), [(1, 1)]);
    assert_eq!(leave(&[1]), [(1, 2)]);
    assert_eq!(leave(&[1, 2]), []);
}

/// Where cards run experts from lent memory, an expert copied to a card keeps its place in memory for the
/// transition, as the place it goes to may be lent.
#[test]
fn memory_keeps_an_expert_copied_up_beside_lent_memory() {
    let machine = machine(&[(1, 5)], &[&[(1, 2)]], 10.0);
    let model = model([1, 1], [0.6, 0.15, 0.25, 0.1, 0.8, 0.1]);
    let held = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)];
    let held = held.map(|(layer, index)| (HOST, layer, index, 1));
    let held = [&held[..], &[(CARD, 0, 1, 1), (CARD, 0, 2, 1)]].concat();
    let base = holdings(&machine, &model, &held);
    let planner = Hottest::new(&machine, &model).unwrap();
    let planner = planner.lent(set(&model, [ExpertId::new(0, 1)]));
    let (transition, _) = planner.next(&base, &Heats::steady(&model)).unwrap();
    let moves = told(&transition.moves);
    assert!(moves.contains(&(1, 1, vec![(CARD, Some(1))])), "{moves:?}");
}

/// A layer next to another takes no free place that the other's read needs for an expert only the disk holds,
/// and the coldest of a layer further away makes way instead.
#[test]
fn a_near_layer_takes_no_place_that_a_read_needs() {
    let mut machine = machine(&[(1, 4), (2, 3)], &[], 10.0);
    machine.layer_fixed = vec![Seconds::ms(1.0); 3];
    let mut model = model([1, 1], [1.0, 1.0, 0.2, 1.0, 5.0, 0.1, 1.0, 1.0, 0.1]);
    (model.layers, model.experts) = (Layers(3), Experts(3));
    model.expert_bytes.push(mb(2));
    let held = [
        (0, 0, 1),
        (0, 1, 1),
        (0, 2, 1),
        (1, 0, 1),
        (2, 0, 2),
        (2, 1, 2),
    ];
    let held = held.map(|(layer, index, place)| (HOST, layer, index, place));
    let base = holdings(&machine, &model, &held);
    let heats = Heats::steady(&model);
    let moves = |planner: Hottest| told(&planner.next(&base, &heats).unwrap().0.moves);
    let planner = || Hottest::new(&machine, &model).unwrap();
    assert_eq!(moves(planner()), [(1, 1, vec![(HOST, Some(2))])]);
    let moves = moves(planner().near(Near::new(&model, 0..3, 1)));
    assert!(moves.contains(&(1, 1, vec![(HOST, Some(1))])), "{moves:?}");
    assert!(moves.contains(&(0, 2, vec![(HOST, None)])), "{moves:?}");
    assert_eq!(moves.len(), 2, "{moves:?}");
}

/// An expert back from a card takes the place of a colder one of its layer only where a read then finds that
/// one a place: here that of an expert of another layer, which a read may take.
#[test]
fn an_expert_back_from_a_card_leaves_none_of_its_layer_without_a_place() {
    let model = model([2, 1], [2.0, 8.0, 0.5, 1.0, 1.0, 1.0]);
    let moves = |host: &[(u64, u32)], other: u64| {
        let machine = machine(host, &[&[(2, 1)]], 10.0);
        let held = [
            (CARD, 0, 0, 2),
            (HOST, 0, 1, 2),
            (HOST, 0, 2, 2),
            (HOST, 1, 0, 1),
        ];
        let held = [&held[..], &[(HOST, 1, 1, 1), (HOST, 1, 2, other)]].concat();
        let base = holdings(&machine, &model, &held);
        let next = next(&machine, &model, &base);
        next.map_or_else(Vec::new, |(transition, _)| told(&transition.moves))
    };
    let (way, back) = ((0, 2, vec![(HOST, None)]), (0, 0, vec![(HOST, Some(2))]));
    let moves_over_large = moves(&[(1, 2), (2, 3)], 2);
    assert!(moves_over_large.contains(&way), "{moves_over_large:?}");
    assert!(moves_over_large.contains(&back), "{moves_over_large:?}");
    assert_eq!(moves(&[(1, 3), (2, 2)], 1), []);
}

/// Whatever the places, sizes, layout, heats, rows and reach, and wherever a transition is broken off, each layer has as
/// many places for a prompt's read of its experts that only the disk holds as it has of them, or no fewer than before.
#[test]
fn a_read_finds_each_layer_its_places_wherever_a_transition_ends() {
    let mut rng = StdRng::seed_from_u64(17);
    let mut changed = 0;
    for round in 0..400 {
        let layers = rng.random_range(2..=4u32);
        let mut model = Model {
            name: "test".to_owned(),
            layers: Layers(layers),
            experts: Experts(4),
            expert_bytes: (0..layers).map(|_| mb(rng.random_range(1..=3))).collect(),
            own_bytes: Vec::new(),
            picks: Picks(1),
            chances: (0..4 * layers).map(|_| Chance(rng.random())).collect(),
            types: Vec::new(),
            own: Vec::new(),
        };
        // In every other round the experts of a layer are of several sizes.
        if round % 2 == 1 {
            let own = |expert| Bytes(model.bytes(expert).0 / rng.random_range(1..=2));
            model.own_bytes = model.every().map(own).collect();
        }
        let mut counts = || [1, 2, 3].map(|mb| (mb, rng.random_range(0..6u32)));
        let (host, card) = (counts(), counts());
        let mut machine = machine(&host, &[&card], rng.random_range(0.2..5.0));
        machine.layer_fixed = vec![Seconds::ms(1.0); layers as usize];
        let mut left = [host, card];
        let mut base = Holdings::cold(&machine, &model);
        for expert in model.every() {
            let bytes = model.bytes(expert);
            let wants = rng.random_range(0..4);
            for (n, pool) in [(1, HOST), (2, CARD)] {
                let fits = left[n - 1]
                    .iter_mut()
                    .find(|(mb_, count)| mb(*mb_) >= bytes && *count > 0);
                if let Some((place, count)) = fits.filter(|_| wants & n != 0) {
                    *count -= 1;
                    base.put(pool, expert, mb(*place));
                }
            }
        }
        let mut rows = vec![0usize];
        for _ in 1..layers {
            rows.push(rows[rows.len() - 1] + rng.random_range(1..=2));
        }
        let reach = rng.random_range(0..=2);
        let planner = Hottest::new(&machine, &model).unwrap();
        let planner = planner.near(Near::new(&model, rows.iter().copied(), reach));
        let Some((transition, plan)) = planner.next(&base, &Heats::steady(&model)) else {
            continue;
        };
        assert_eq!(transition.check(&plan, &machine, &model), Ok(()), "{round}");
        let short = |held: &Holdings, layer: u32| {
            let bytes = model.expert_bytes[layer as usize];
            let alone = model.experts_of(Layer(layer)).filter(|&expert| {
                held.place(HOST, expert).is_none() && held.place(CARD, expert).is_none()
            });
            let fitting = host.iter().filter(|(mb_, _)| mb(*mb_) >= bytes);
            let fitting: i64 = fitting.map(|(_, count)| i64::from(*count)).sum();
            let near = (0..layers)
                .filter(|&other| rows[layer as usize].abs_diff(rows[other as usize]) <= reach);
            let near = near.flat_map(|other| model.experts_of(Layer(other)));
            let taken =
                near.filter(|&expert| held.place(HOST, expert).is_some_and(|place| place >= bytes));
            alone.count() as i64 - (fitting - taken.count() as i64)
        };
        let mut after = base.clone();
        let mut left: Vec<(&Entry, usize)> =
            transition.moves.iter().map(|entry| (entry, 0)).collect();
        // The drops that wait for nothing come first, then all moves in any order that their places allow.
        while !left.is_empty() {
            let free = |place| {
                let sizes = host.iter().find(|(mb_, _)| mb(*mb_) == place);
                let taken = (model.every()).filter(|&one| after.place(HOST, one) == Some(place));
                sizes.is_some_and(|(_, count)| taken.count() < *count as usize)
            };
            let target = |at: usize| left[at].0.steps[left[at].1].target;
            let drops =
                |&at: &usize| left[at].1 == 0 && matches!(target(at), Target::Dropped { .. });
            let can = |&at: &usize| target(at).place_in(HOST).is_none_or(free);
            let ready: Vec<usize> = (0..left.len()).filter(can).collect();
            assert!(
                !ready.is_empty(),
                "{round}: every move left waits for a place"
            );
            let first = ready.iter().copied().find(drops);
            let at = first.unwrap_or_else(|| ready[rng.random_range(0..ready.len())]);
            let (target, expert) = (target(at), left[at].0.expert);
            left[at].1 += 1;
            if left[at].1 == left[at].0.steps.len() {
                left.swap_remove(at);
            }
            match target.place_in(target.pool()) {
                Some(place) => after.put(target.pool(), expert, place),
                None => after.clear(target.pool(), expert),
            }
            for layer in 0..layers {
                let (before, now) = (short(&base, layer), short(&after, layer));
                assert!(
                    now <= before.max(0),
                    "{round}: layer {layer} {before} -> {now}"
                );
            }
        }
        changed += usize::from(after != base);
    }
    assert!(changed > 100, "{changed}");
}

/// The copies of a transition are no more than their lane does in a cycle, but one where none is as quick,
/// and then no layer waits for it before it can be done.
#[test]
fn a_transition_is_what_the_lanes_do_in_a_cycle() {
    for (gb, want, cycles) in [(10.0, 3, 1), (0.7, 2, 1), (0.1, 1, 3)] {
        let machine = machine(&[(1, 12)], &[&[(1, 3)]], gb);
        let text = [1.0, 1.0, 1.0, 8.0, 7.0, 6.0];
        let model = model([1, 1], std::array::from_fn::<_, 12, _>(|at| text[at % 6]));
        let all = (0..2).flat_map(|layer| (0..6).map(move |index| (HOST, layer, index, 1)));
        let held: Vec<_> = all.chain((0..3).map(|index| (CARD, 0, index, 1))).collect();
        let base = holdings(&machine, &model, &held);
        let (transition, _) = next(&machine, &model, &base).unwrap();
        let steps = transition.moves.iter().flat_map(|entry| &entry.steps);
        let copies = steps.filter(|step| matches!(step.target, Target::Held { .. }));
        let due: Vec<u32> = copies.map(|step| step.expiry.cycles.0).collect();
        assert_eq!(due.len(), want, "{gb}");
        assert!(due.iter().all(|due| *due <= cycles), "{gb} {due:?}");
        assert!(gb > 0.5 || due == [cycles], "{gb} {due:?}");
    }
}

/// `machine` with its places in thirds of 5, 8 and 11 MiB.
fn in_thirds(mut machine: Machine) -> Machine {
    for pool in &mut machine.pools {
        if let Capacity::Places(places) = &mut pool.capacity {
            let alike = |mib| Alike {
                bytes: Bytes::mib(mib),
                count: PlaceCount(places[0].count.0 / 3),
            };
            *places = [5, 8, 11].map(alike).to_vec();
        }
    }
    machine
}

/// The example model with as many megabytes an expert as `sizes` says in turn.
fn sized(sizes: &[u64], seed: u64) -> Model {
    let mut model = example_model(Skew::Zipf { exponent: 1.0 }, seed);
    for (bytes, mib) in model.expert_bytes.iter_mut().zip(sizes.iter().cycle()) {
        *bytes = Bytes::mib(*mib);
    }
    model
}

/// `tokens` tokens on `machine` that pick as `text` says, whose plans this planner makes, told at first that
/// they pick as `told` says.
fn planned(machine: &Machine, [told, text]: [&Model; 2], tokens: u32) -> Trace {
    let planner = Hottest::new(machine, told).unwrap();
    let first = planner.first(&Heats::steady(told));
    planned_by(machine, first, &planner, text, tokens)
}

/// `tokens` tokens on `machine` that pick as `text` says, from `first` on by the plans of `planner`.
fn planned_by(
    machine: &Machine,
    first: (Transition, Plan),
    planner: &Hottest,
    text: &Model,
    tokens: u32,
) -> Trace {
    let first = Start::cold(machine, text, first);
    let mut next = |_, base: &Holdings, heats: &Heats| planner.next(base, heats);
    let workload = Workload {
        tokens: Tokens(tokens),
        drafts: Tokens(0),
        chooses: false,
        seed: 5,
        jitter: Seconds(0.0),
    };
    simulate_by(machine, text, first, &mut next, &workload, None).unwrap()
}

/// Whatever the sizes, the first layout has every expert in memory or on a card where they have the places
/// for all of them, and those on a card are hotter than any other that would fit there in their stead.
#[test]
fn no_expert_stays_on_disk_that_there_is_a_place_for() {
    let mut rng = StdRng::seed_from_u64(11);
    for round in 0..200 {
        let sizes = [1, 2, 3].map(|_| rng.random_range(1..=3u64));
        let mut model = model([1, 1], [1.0; 6]);
        model.layers = Layers(3);
        model.expert_bytes = sizes.map(mb).to_vec();
        model.chances = (0..9).map(|_| Chance(rng.random())).collect();
        let mut counts = || [1, 2, 3].map(|mb| (mb, rng.random_range(0..4u32)));
        let (host, cards) = (counts(), [counts(), counts()]);
        let mut machine = machine(&host, &[&cards[0], &cards[1]], 10.0);
        machine.layer_fixed = vec![Seconds::ms(1.0); 3];
        let room = |least: u64| {
            let all = host.iter().chain(&cards[0]).chain(&cards[1]);
            all.filter(|(mb, _)| *mb >= least)
                .map(|(_, count)| count)
                .sum::<u32>()
        };
        let wanted = |least: u64| 3 * sizes.iter().filter(|mb| **mb >= least).count() as u32;
        // So many experts of each size and above find no place, whoever gets one.
        let left_out = (1..=3).map(|mb| wanted(mb).saturating_sub(room(mb))).max();
        let planner = Hottest::new(&machine, &model).unwrap();
        let (transition, plan) = planner.first(&Heats::steady(&model));
        assert_eq!(transition.check(&plan, &machine, &model), Ok(()), "{round}");
        let placed = transition.moves.len() as u32;
        // An expert gets to a card by way of memory, which has to have a place that large.
        let via = host
            .iter()
            .filter(|(_, count)| *count > 0)
            .map(|(mb, _)| *mb)
            .max();
        if via == Some(3) {
            assert_eq!(
                Some(9 - placed),
                left_out,
                "{round} {sizes:?} {host:?} {cards:?}"
            );
        }
    }
}

/// Whatever the sizes, the places and the speeds of the lanes, each plan made hangs together, no copy waits
/// for ever and nothing breaks a limit.
#[test]
fn runs_on_any_machine_come_to_their_end() {
    let mut rng = StdRng::seed_from_u64(7);
    for round in 0..300 {
        let mut counts = || [1, 2, 3].map(|mb| (mb, rng.random_range(0..4u32)));
        let (host, cards) = (counts(), [counts(), counts()]);
        let cards = [&cards[0][..], &cards[1][..]];
        let many = rng.random_range(0..=2);
        let machine = machine(&host, &cards[..many], rng.random_range(0.2..5.0));
        let sizes = [0, 1].map(|_| rng.random_range(1..=3));
        let mut text = || model(sizes, std::array::from_fn::<_, 12, _>(|_| rng.random()));
        let (told, text) = (text(), text());
        let trace = planned(&machine, [&told, &text], 40);
        assert!(trace.broken.is_empty(), "{round}");
        assert_eq!(trace.tokens.len(), 40, "{round}");
    }
}

/// Over whole runs, of a text that picks other experts than the chances told of, nothing breaks a limit, no
/// expert that there is a place for is read from the disk again, and no layer waits for a copy once the
/// first layout is there.
#[test]
fn runs_keep_every_expert_at_hand_and_wait_for_nothing() {
    let alike = machines().into_iter().map(|machine| (machine, &[8][..]));
    let mixed = machines()
        .into_iter()
        .map(|machine| (in_thirds(machine), &[8, 5, 11][..]));
    for (machine, sizes) in alike.chain(mixed) {
        let name = &machine.name;
        let [told, text] = [3, 4].map(|seed| sized(sizes, seed));
        let trace = planned(&machine, [&told, &text], 60);
        assert!(trace.broken.is_empty(), "{name}");
        assert!(trace.plans.len() > 20, "{name}: {}", trace.plans.len());
        let late = trace.expiries.iter().filter(|mark| mark.expiry.cycle.0 > 2);
        assert_eq!(late.count(), 0, "{name} {sizes:?}");
        let places = machine.pools.iter().flat_map(Pool::places);
        let places: u32 = places.map(|alike| alike.count.0).sum();
        if places as usize >= told.count() {
            let begun = trace.tokens[2].start;
            let reads = trace.copies.iter().filter(|copy| copy.lane == READ);
            assert_eq!(reads.filter(|copy| copy.start > begun).count(), 0, "{name}");
        }
    }
}

/// The share of the picks in `cycles` that the first card ran.
fn on_card(trace: &Trace, cycles: Range<u32>) -> f64 {
    let runs = (trace.runs.iter()).filter(|run| cycles.contains(&run.cycle.0));
    let (all, card) = runs.fold((0, 0), |(all, card), run| {
        (all + 1, card + u32::from(run.from == CARD))
    });
    f64::from(card) / f64::from(all)
}

/// Where the text picks other experts than the chances told of, the card comes to run about as many of the
/// picks as where they told of the text.
#[test]
fn the_card_follows_the_text() {
    let machine = crate::example::one_card();
    let [told, text] = [3, 4].map(|seed| sized(&[8], seed));
    let trace = planned(&machine, [&told, &text], 120);
    let (early, late) = (on_card(&trace, 2..12), on_card(&trace, 80..120));
    let known = on_card(&planned(&machine, [&text, &text], 120), 80..120);
    assert!(
        early < 0.6 * known && late > 0.9 * known,
        "{early} {late} {known}"
    );
}

/// The same of the first of two cards beside steps, where the second begins with all others and memory with none.
#[test]
fn the_first_of_two_cards_follows_the_text() {
    let mut machine = adding(crate::example::two_cards(), 0.01);
    machine.devices[1].rates = Rates::flat(Rate(1e12));
    if let Capacity::Places(places) = &mut machine.pools[3].capacity {
        places[0].count = PlaceCount(10_000);
    }
    let [told, text] = [3, 4].map(|seed| sized(&[8], seed));
    let late = |told| {
        let planner = |told| Hottest::new(&machine, told).unwrap();
        let first = planner(told).first(&Heats::steady(told));
        on_card(
            &planned_by(&machine, first, &planner(told).beside_steps(), &text, 160),
            120..160,
        )
    };
    let (late, known) = (late(&told), late(&text));
    assert!(late > 0.95 * known, "{late} {known}");
}

/// A step of more tokens takes longer, so a transition for it has the lanes copy more.
#[test]
fn a_longer_step_has_more_copies() {
    let model = model([1, 1], [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]);
    let mut machine = machine(&[(1, 8)], &[&[(1, 8)]], 0.5);
    let sizes = [(1, 1.0), (4, 4.0)].map(|(tokens, ms)| StepTimes {
        tokens: StepTokens(tokens),
        begin: Seconds(0.0),
        layer_fixed: vec![Seconds::ms(ms); 2],
        head: Seconds(0.0),
    });
    machine.sizes = sizes.to_vec();
    let mut base = Holdings::cold(&machine, &model);
    model
        .every()
        .for_each(|expert| base.put(HOST, expert, mb(1)));
    let copies = |tokens| {
        let planner = Hottest::new(&machine, &model)
            .unwrap()
            .for_steps_of(StepTokens(tokens));
        let next = planner.next(&base, &Heats::steady(&model));
        next.map_or(0, |(transition, _)| transition.moves.len())
    };
    assert!(
        copies(1) >= 1 && copies(4) > copies(1),
        "{} {}",
        copies(1),
        copies(4)
    );
}

/// `model` with its two layers once more, of which the first runs the experts of the first again.
fn with_repeat(mut model: Model) -> Model {
    model.layers = Layers(4);
    model.expert_bytes.extend_from_within(..);
    model.chances.extend_from_within(..);
    repeating(model, Layer(2), Layer(0))
}

/// Of experts picked alike each time their layer runs, those whose layer runs twice a cycle get a card's places.
#[test]
fn experts_that_run_twice_are_hotter() {
    let mut machine = machine(&[(1, 6)], &[&[(1, 2)]], 10.0);
    machine.layer_fixed = vec![Seconds::ms(1.0); 4];
    let model = with_repeat(model([1, 1], [1.0; 4]));
    let planner = Hottest::new(&machine, &model).unwrap();
    let (transition, _) = planner.first(&Heats::steady(&model));
    let on_card = told(&transition.moves).into_iter();
    let on_card = on_card.filter(|(_, _, steps)| steps.iter().any(|(pool, _)| *pool == CARD));
    let layers: Vec<u32> = on_card.map(|(layer, ..)| layer).collect();
    assert_eq!(layers, [0, 0]);
}

/// Each layer is near those that run within the reach of any run of it.
#[test]
fn a_layer_is_near_what_runs_beside_either_run() {
    let mut five = model([1, 1], [1.0; 10]);
    (five.layers, five.experts) = (Layers(5), Experts(2));
    five.expert_bytes = vec![mb(1); 5];
    let model = repeating(five, Layer(4), Layer(0));
    let near = Near::new(&model, 0..5, 1).0;
    assert_eq!(
        near[..4],
        [vec![0, 1, 3], vec![0, 1, 2], vec![1, 2, 3], vec![0, 2, 3]]
    );
}

/// On any machine nothing breaks a limit where a layer runs twice a cycle, and experts leave between its runs too.
#[test]
fn experts_leave_between_the_runs_of_their_layer() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut left = [0, 0];
    for round in 0..300 {
        let mut counts = || [1, 2, 3].map(|mb| (mb, rng.random_range(0..4u32)));
        let (host, cards) = (counts(), [counts(), counts()]);
        let cards = [&cards[0][..], &cards[1][..]];
        let many = rng.random_range(0..=2);
        let mut machine = machine(&host, &cards[..many], rng.random_range(0.2..5.0));
        machine.layer_fixed = vec![Seconds::ms(1.0); 4];
        let sizes = [0, 1].map(|_| rng.random_range(1..=3));
        let mut text = || {
            with_repeat(model(
                sizes,
                std::array::from_fn::<_, 12, _>(|_| rng.random()),
            ))
        };
        let (told, text) = (text(), text());
        let planner = Hottest::new(&machine, &told).unwrap();
        let first = Start::cold(&machine, &text, planner.first(&Heats::steady(&told)));
        let mut next = |_, base: &Holdings, heats: &Heats| {
            let next = planner.next(base, heats)?;
            assert_eq!(next.0.check(&next.1, &machine, &told), Ok(()), "{round}");
            let steps = next.0.moves.iter().flat_map(|entry| &entry.steps);
            for step in steps.filter(|step| matches!(step.target, Target::Dropped { .. })) {
                let ends = [0, 2].map(|layer| Moment::end(Layer(layer)));
                let gaps = [
                    Expiry::within(Moment::start(Layer(2))),
                    Expiry::next(Moment::start(Layer(0))),
                ];
                for (left, gap) in left.iter_mut().zip(ends.into_iter().zip(gaps)) {
                    *left += u32::from((step.gate, step.expiry) == gap);
                }
            }
            Some(next)
        };
        let workload = Workload {
            tokens: Tokens(40),
            drafts: Tokens(0),
            chooses: false,
            seed: 5,
            jitter: Seconds(0.0),
        };
        let trace = simulate_by(&machine, &text, first, &mut next, &workload, None).unwrap();
        assert!(trace.broken.is_empty(), "{round}");
        assert_eq!(trace.tokens.len(), 40, "{round}");
    }
    assert!(left.iter().all(|&left| left > 0), "{left:?}");
}
