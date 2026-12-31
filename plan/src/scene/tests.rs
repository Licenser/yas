use super::{ComponentId, Link, Linked, Names, SHADES, Scene, Shade, Source, What, scene};
use crate::example::two_cards;
use crate::flow::{By, Flows, Now};
use crate::live::{DISK, HOST, Told, Took, device_of, machine_of, machine_to_view, pool_of, up_of};
use crate::machine::{Alike, Capacity, Device, Lane, Machine, Pool};
use crate::plan::Item;
use crate::units::{
    Bytes, DeviceId, LaneId, Layer, MoveCount, PlaceCount, PoolId, Rate, Rates, Saturation,
    Seconds, Slots, TokenCount,
};
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, HashSet};

/// What a yas with `cards` cards tells: reads go at 1.5 GB/s alone and 3 GB/s four at once, copies to
/// a card at 20 GB/s and back at 10 GB/s.
fn told(cards: usize) -> Told {
    let speed = |by: &str, from: u64, gb: f64| json!({by: from, "bytes_per_second": gb * 1e9, "age_seconds": 1.0});
    let card = |ordinal: usize| {
        json!({
            "ordinal": ordinal,
            "places": [{"bytes": 1_000_000, "count": 4}],
            "copies_at_once": 1,
            "times_over": 1,
            "from_host": [speed("bytes", 1 << 20, 20.0)],
            "to_host": [speed("bytes", 1 << 20, 10.0)],
            "steps": [speed("bytes", 1 << 20, 300.0)],
            "tables": 0,
            "table_update": null,
        })
    };
    let took = |ms: f64| json!({"tokens": 1, "milliseconds": ms, "age_seconds": 1.0});
    let told = json!({
        "cards": (0..cards).map(card).collect::<Vec<_>>(),
        "host": {
            "places": [{"bytes": 1_000_000, "count": 8}],
            "reads_at_once": 8,
            "times_over": 1,
            "from_disk": [speed("experts", 1, 1.5), speed("experts", 4, 3.0)],
            "steps": [speed("bytes", 1 << 20, 40.0)],
        },
        "begins": [took(0.5)],
        "heads": [took(1.0)],
        "layers": [{"row": 0, "tokens": 1, "milliseconds": 0.25, "age_seconds": 1.0}],
        "experts": [{"row": 0, "experts": 4, "bytes": 1_000_000, "picks": 2}],
    });
    serde_json::from_value(told).unwrap()
}

/// The machine yas plans for with `cards` cards.
pub(super) fn live(cards: usize) -> Machine {
    let sampling = Took {
        milliseconds: 0.05,
        age_seconds: 1.0,
    };
    machine_of(&told(cards), Some(sampling)).unwrap()
}

/// Nothing held, copied or shown.
fn quiet() -> Now {
    Now {
        taken: Vec::new(),
        running: Vec::new(),
        reading: MoveCount(0),
    }
}

fn shown(machine: &Machine, flows: &Flows, now: &Now) -> Scene {
    scene(machine, &Names::of(machine), flows, now, false)
}

fn what(scene: &Scene, id: ComponentId) -> What {
    scene.components[id.0 as usize].what
}

/// The pool of a component that is one.
fn pool(scene: &Scene, id: ComponentId) -> PoolId {
    match what(scene, id) {
        What::Disk { pool, .. } | What::Memory { pool, .. } => pool,
        What::Device { .. } => panic!("{id:?} is a device"),
    }
}

/// The links between pools, each with the pools from and to of its ways.
fn queues(scene: &Scene) -> impl Iterator<Item = (&Link, Vec<[PoolId; 2]>)> {
    scene.links.iter().filter_map(|link| match &link.what {
        Linked::Queue { ways, .. } => {
            let ways = ways.iter().map(|way| [way.from, way.to]);
            Some((
                link,
                ways.map(|ends| ends.map(|id| pool(scene, id))).collect(),
            ))
        }
        Linked::Runs | Linked::Weights { .. } => None,
    })
}

fn sorted<T: Ord>(mut all: Vec<T>) -> Vec<T> {
    all.sort();
    all
}

/// RAM has one link to each card's memory, both ways, and one from the disk, the disk's only one; each
/// device has one link to the memory it runs from.
#[test]
fn a_live_machine_links_ram_to_each_card_and_the_disk_and_each_device_to_its_memory() {
    for cards in 0..=4 {
        let machine = live(cards);
        let scene = shown(&machine, &Flows::default(), &quiet());
        let links =
            queues(&scene).map(|(link, _)| sorted(link.ends.map(|id| pool(&scene, id)).to_vec()));
        let want = (0..cards).map(|card| vec![HOST, pool_of(card)]);
        let want = sorted(want.chain([vec![DISK, HOST]]).collect());
        assert_eq!(sorted(links.collect()), want, "{cards} cards");
        for (link, ways) in queues(&scene) {
            let ends = link.ends.map(|id| pool(&scene, id));
            let want = match ends {
                [DISK, HOST] => vec![[DISK, HOST]],
                [one, other] => sorted(vec![[one, other], [other, one]]),
            };
            assert_eq!(sorted(ways), want, "{cards} cards");
        }

        let runs: Vec<[ComponentId; 2]> = (scene.links.iter())
            .filter(|link| link.what == Linked::Runs)
            .map(|link| link.ends)
            .collect();
        assert_eq!(runs.len(), cards + 1);
        let mut from = Vec::new();
        for (at, component) in scene.components.iter().enumerate() {
            let What::Device { pool: its, .. } = component.what else {
                continue;
            };
            let id = ComponentId(at as u32);
            let to: Vec<PoolId> = (runs.iter())
                .filter(|ends| ends[0] == id)
                .map(|ends| pool(&scene, ends[1]))
                .collect();
            assert_eq!(to, [its]);
            from.push(its);
        }
        let want = [HOST].into_iter().chain((0..cards).map(pool_of));
        assert_eq!(sorted(from), sorted(want.collect()));
    }
}

/// Valid machines of two to six pools, each reached from the disk by its lanes, and one to four
/// devices.
pub(super) fn machines() -> impl Strategy<Value = Machine> {
    let sized = (2_u16..7).prop_flat_map(|pools| {
        let reach = (1..pools).map(move |to| (0..to).prop_map(move |from| (from, to)));
        let more = vec((0..pools, 1..pools), 0..6);
        let devices = vec(1..pools, 0..4);
        (Just(pools), reach.collect::<Vec<_>>(), more, devices)
    });
    sized.prop_map(|(pools, reach, more, devices)| {
        let rates = Rates::flat(Rate::gb(1.0));
        let place = Alike {
            bytes: Bytes(1),
            count: PlaceCount(1),
        };
        let pool = |at: u16| Pool {
            name: format!("pool{at}"),
            capacity: if at == 0 {
                Capacity::Everything
            } else {
                Capacity::Places(vec![place])
            },
        };
        let joins = reach.into_iter().chain(more);
        let lanes = joins
            .filter(|(from, to)| from != to)
            .map(|(from, to)| Lane {
                name: format!("{from}-{to}"),
                from: PoolId(from),
                to: PoolId(to),
                rates: rates.clone(),
                slots: Slots(1),
                over: None,
            });
        let device = |pool: u16| Device {
            name: format!("on{pool}"),
            pool: PoolId(pool),
            rates: rates.clone(),
            times: 1,
            row: None,
            trip: None,
        };
        Machine {
            name: "any".to_owned(),
            pools: (0..pools).map(pool).collect(),
            lanes: lanes.collect(),
            devices: [1].into_iter().chain(devices).map(device).collect(),
            begin: Seconds(0.0),
            layer_fixed: Vec::new(),
            head: Seconds(0.0),
            sampling: Seconds(0.0),
            sizes: Vec::new(),
            adds: None,
            drafter: None,
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Each component has a cell of its own on the grid; a device is under its pool with no other
    /// pool between; a pool is one column right of its nearest lane's other end towards the disk.
    #[test]
    fn the_layout_follows_the_lanes_from_the_disk(machine in machines()) {
        prop_assert_eq!(machine.check(), Ok(()));
        let scene = shown(&machine, &Flows::default(), &quiet());
        let cells: Vec<_> = scene.components.iter().map(|component| component.cell).collect();
        prop_assert_eq!(cells.iter().collect::<HashSet<_>>().len(), cells.len());
        for cell in &cells {
            prop_assert!(cell.column < scene.columns && cell.row < scene.rows, "{:?}", cell);
        }

        let column = |pool: PoolId| cells[usize::from(pool.0)].column.0;
        for (id, its) in machine.device_ids() {
            let (at, under) = (cells[usize::from(its.pool.0)], cells[machine.pools.len() + usize::from(id.0)]);
            prop_assert_eq!(under.column, at.column);
            prop_assert!(at.row < under.row);
            let between = (cells[..machine.pools.len()].iter())
                .filter(|cell| cell.column == at.column && (at.row..under.row).contains(&cell.row));
            prop_assert_eq!(between.count(), 1, "{:?}", id);
        }
        for (id, _) in machine.pool_ids() {
            prop_assert_eq!(column(id) == 0, machine.is_disk(id));
            let joined = machine.lanes.iter().filter_map(|lane| {
                if lane.from == id {
                    Some(lane.to)
                } else {
                    (lane.to == id).then_some(lane.from)
                }
            });
            let columns: Vec<u32> = joined.map(column).collect();
            prop_assert!(columns.iter().all(|other| other.abs_diff(column(id)) <= 1), "{:?}", columns);
            let nearer = columns.iter().any(|&other| other + 1 == column(id));
            prop_assert!(machine.is_disk(id) || nearer, "{:?} at {}", id, column(id));
        }
    }
}

/// A pool no lane reaches from the disk goes in a column after all the others.
#[test]
fn a_pool_no_lane_reaches_goes_after_the_farthest() {
    let mut machine = live(1);
    let pool = machine.pools[usize::from(HOST.0)].clone();
    machine.pools.push(pool);
    let scene = shown(&machine, &Flows::default(), &quiet());
    let columns: Vec<u32> = (scene.components.iter())
        .map(|component| component.cell.column.0)
        .collect();
    assert_eq!(columns, [0, 1, 2, 3, 1, 2]);
}

/// Moves over lanes by `(lane, by, bytes)`, each `times` over, in steps that took `time`.
fn flows(moves: &[(LaneId, By, Bytes)], times: u64, time: Seconds) -> Flows {
    let mut flows = Flows::default();
    for &(lane, by, Bytes(bytes)) in moves {
        flows.moved(lane, by, Bytes(bytes * times));
    }
    flows.stepped(time, Seconds(0.0));
    flows
}

/// The saturations of the links and of the components that are not of places held.
fn busy(scene: &Scene) -> Vec<Option<Saturation>> {
    let links = scene.links.iter().map(|link| link.saturation);
    let parts = scene
        .components
        .iter()
        .filter(|part| part.source != Source::Held);
    links.chain(parts.map(|part| part.saturation)).collect()
}

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-9 * got.abs().max(want.abs())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// So many times the bytes make every link and the disk so many times as busy; so many times the
    /// time makes them so many times less busy.
    #[test]
    fn saturation_goes_with_the_bytes_and_against_the_time(
        moves in vec((0_u16..3, any::<bool>(), 1_u64..1 << 30), 0..12),
        ticks in 1_u32..1 << 16,
        times in 2_u32..9,
    ) {
        let by = |planned: bool| if planned { By::Plan } else { By::Picks };
        let moves: Vec<_> = (moves.iter())
            .map(|&(lane, planned, bytes)| (LaneId(lane), by(planned), Bytes(bytes)))
            .collect();
        let machine = live(1);
        let time = Seconds(f64::from(ticks) / 1024.0);
        let longer = Seconds(time.0 * f64::from(times));
        let once = busy(&shown(&machine, &flows(&moves, 1, time), &quiet()));
        let more = busy(&shown(&machine, &flows(&moves, u64::from(times), time), &quiet()));
        let slower = busy(&shown(&machine, &flows(&moves, 1, longer), &quiet()));
        for ((once, more), slower) in once.iter().zip(&more).zip(&slower) {
            let (once, more, slower) = (once.unwrap().0, more.unwrap().0, slower.unwrap().0);
            prop_assert!(near(more, once * f64::from(times)), "{} for {}", more, once);
            prop_assert!(near(slower, once / f64::from(times)), "{} for {}", slower, once);
        }
    }
}

/// Without steps' time nothing is busy or flowing, whatever moved and ran; the places held show.
#[test]
fn without_time_there_is_no_saturation() {
    let machine = live(2);
    let mut flows = Flows::default();
    for lane in 0..5 {
        flows.moved(LaneId(lane), By::Plan, Bytes::mib(64));
        flows.waited_for_slot(LaneId(lane));
    }
    flows.ran(DeviceId(0), Bytes::mib(8), Some(Seconds(0.01)));
    flows.ran(DeviceId(1), Bytes::mib(8), None);
    flows.computed(DeviceId(1), Item::Head);
    flows.dropped(HOST);
    let mut now = quiet();
    let ram = machine.pools[usize::from(HOST.0)].places()[0];
    now.taken = vec![Vec::new(), vec![(ram, PlaceCount(2))]];
    let scene = shown(&machine, &flows, &now);

    assert_eq!((scene.steps_per_second, scene.waited), (None, None));
    for part in scene
        .components
        .iter()
        .filter(|part| part.source != Source::Held)
    {
        assert_eq!(
            (part.saturation, part.shade),
            (None, Shade(0)),
            "{}",
            part.name
        );
    }
    for link in &scene.links {
        assert_eq!(link.saturation, None);
        assert_eq!(SHADES[link.shade.0], "no saturation");
        if let Linked::Queue { ways, .. } = &link.what {
            for way in ways {
                assert_eq!((way.plan, way.picks, way.slot_waits), (None, None, None));
            }
        }
    }
    let ram = &scene.components[usize::from(HOST.0)];
    assert!(matches!(ram.what, What::Memory { drops: None, .. }));
    assert_eq!(
        (ram.saturation, ram.source),
        (Some(Saturation(0.25)), Source::Held)
    );
}

/// The summary tells an answer's tokens a second by its own time, a read of its prompt, or that there is no answer.
#[test]
fn the_summary_tells_how_fast_an_answer_goes() {
    let machine = live(1);
    let summary = |flows: &Flows, reading| {
        scene(&machine, &Names::of(&machine), flows, &quiet(), reading).summary
    };
    let mut flows = Flows::default();
    assert_eq!(summary(&flows, false), "idle");
    assert_eq!(summary(&flows, true), "reading the prompt");
    flows.passed(Seconds(3.0), Seconds(0.0));
    for _ in 0..20 {
        flows.stepped(Seconds(0.05), Seconds(0.05));
        flows.wrote(TokenCount(3), Seconds(0.05));
    }
    let waited = "waited for moves 25% of the time";
    assert_eq!(summary(&flows, false), format!("60 tok/s · {waited}"));
    assert_eq!(
        summary(&flows, true),
        format!("reading the prompt · {waited}")
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whatever the tokens and the times, the least there is included, the summary reads in figures.
    #[test]
    fn the_summary_is_never_a_figure_that_is_none(
        tokens in 0_u64..1 << 20,
        time in prop_oneof![Just(0.0), Just(f64::MIN_POSITIVE), 0.0..1e4],
        waited in 0.0..1.0,
    ) {
        let mut flows = Flows::default();
        flows.stepped(Seconds(time), Seconds(time * waited));
        flows.wrote(TokenCount(tokens), Seconds(time));
        let summary = shown(&live(1), &flows, &quiet()).summary;
        prop_assert!(!summary.contains("NaN") && !summary.contains("inf"), "{}", summary);
    }
}

/// Copies both ways over a card's link take its time at each way's own rate.
#[test]
fn a_link_adds_its_ways_each_at_its_own_rate() {
    let machine = live(1);
    let (up, down) = (LaneId(1), LaneId(2));
    let bytes = Bytes::gib(1);
    let queue = |moves: &[(LaneId, By, Bytes)]| {
        let scene = shown(&machine, &flows(moves, 1, Seconds(1.0)), &quiet());
        let link = queues(&scene)
            .find(|(_, ways)| ways.len() == 2)
            .unwrap()
            .0
            .clone();
        (link.saturation.unwrap().0, link)
    };
    let (ups, link) = queue(&[(up, By::Plan, bytes)]);
    let (downs, _) = queue(&[(down, By::Picks, bytes)]);
    let (both, _) = queue(&[(up, By::Plan, bytes), (down, By::Picks, bytes)]);
    assert!(near(both, ups + downs), "{both} for {ups} and {downs}");

    let Linked::Queue { ways, .. } = &link.what else {
        panic!("a queue");
    };
    let rate = |lane: LaneId| {
        ways.iter()
            .find(|way| way.lane == lane)
            .unwrap()
            .rate
            .unwrap()
            .0
    };
    assert!(rate(up) > rate(down));
    assert!(
        near(downs / ups, rate(up) / rate(down)),
        "{downs} for {ups}"
    );
}

/// Reading twice what the disk reads at its fastest shows a saturation of two, the top shade.
#[test]
fn moves_that_beat_the_model_show_above_one() {
    let machine = live(1);
    let read = LaneId(0);
    let most = machine.lane(read).most().unwrap();
    let bytes = Bytes((most.0 * 2.0) as u64);
    let scene = shown(
        &machine,
        &flows(&[(read, By::Picks, bytes)], 1, Seconds(1.0)),
        &quiet(),
    );
    for part in [
        &scene.components[usize::from(DISK.0)].saturation,
        &scene.links[0].saturation,
    ] {
        assert!(near(part.unwrap().0, 2.0), "{part:?}");
    }
    assert_eq!(SHADES[scene.links[0].shade.0], "100% and up");
}

/// A machine of which yas measured nothing yet is drawn: what did nothing in the time shown is idle, what worked is
/// not measured, and a memory without places for experts is unused.
#[test]
fn what_was_never_measured_is_drawn_as_such() {
    let mut told = told(1);
    told.host.places.clear();
    (told.host.from_disk, told.host.steps) = (Vec::new(), Vec::new());
    (told.begins, told.layers, told.heads) = (Vec::new(), Vec::new(), Vec::new());
    let card = &mut told.cards[0];
    (card.from_host, card.to_host, card.steps) = (Vec::new(), Vec::new(), Vec::new());
    assert!(machine_of(&told, None).is_err());
    let machine = machine_to_view(&told, None).unwrap();

    let labels = |flows: &Flows| {
        let scene = shown(&machine, flows, &quiet());
        let parts = scene
            .components
            .iter()
            .map(|part| part.label.lines[0].clone());
        let links = scene
            .links
            .iter()
            .filter_map(|link| Some(link.label.as_ref()?.lines[0].clone()));
        parts.chain(links).collect::<Vec<String>>()
    };
    let ends = |labels: &[String], ends: [&str; 7]| {
        assert_eq!(labels.len(), ends.len());
        for (label, end) in labels.iter().zip(ends) {
            assert!(label.ends_with(end), "{label:?} for {end:?}");
        }
    };
    let mut worked = flows(&[(up_of(0), By::Picks, Bytes(1 << 20))], 1, Seconds(1.0));
    ends(
        &labels(&flows(&[], 1, Seconds(1.0))),
        ["0%", "unused", "0%", "0%", "0%", "0%", "0%"],
    );
    worked.ran(device_of(0), Bytes(1 << 20), None);
    ends(
        &labels(&worked),
        [
            "0%",
            "unused",
            "0%",
            "0%",
            "not measured",
            "0%",
            "not measured",
        ],
    );
    worked = flows(&[], 1, Seconds(1.0));
    worked.computed(device_of(0), Item::Layer(Layer(0)));
    ends(
        &labels(&worked),
        ["0%", "unused", "0%", "0%", "not measured", "0%", "0%"],
    );
}

/// Runs with prices of their own take what they are priced at, beside those that go at the device's rates.
#[test]
fn a_device_is_as_busy_as_its_priced_runs_and_its_others_together() {
    let machine = live(1);
    let card = DeviceId(1);
    let busy = |priced: f64, over: u64| {
        let mut flows = Flows::default();
        flows.passed(Seconds(0.5), Seconds(0.0));
        flows.priced(card, Seconds(priced));
        if over > 0 {
            flows.ran(card, Bytes::mib(over), None);
        }
        let scene = shown(&machine, &flows, &quiet());
        let id = machine.pools.len() + usize::from(card.0);
        scene.components[id].saturation.unwrap().0
    };
    assert!(near(busy(0.2, 0), 0.4));
    assert!(near(busy(0.2, 64), 0.4 + busy(0.0, 64)));
}

/// A device that only timed its runs shows the time taken; one that also ran items is busier than its
/// runs alone, by GLADOS's model.
#[test]
fn a_device_is_timed_where_its_runs_were_and_busier_than_them_by_its_items() {
    let machine = live(1);
    let (cpu, card) = (DeviceId(0), DeviceId(1));
    let mut flows = Flows::default();
    flows.stepped(Seconds(0.5), Seconds(0.0));
    flows.ran(cpu, Bytes::mib(8), Some(Seconds(0.1)));
    flows.ran(card, Bytes::mib(64), None);
    flows.computed(card, Item::Layer(Layer(0)));
    let scene = shown(&machine, &flows, &quiet());
    let of = |device: DeviceId| {
        let id = ComponentId((machine.pools.len() + usize::from(device.0)) as u32);
        let part = &scene.components[id.0 as usize];
        let link = scene.links.iter().find(|link| link.ends[0] == id).unwrap();
        (
            part.source,
            part.saturation.unwrap().0,
            link.saturation.unwrap().0,
        )
    };
    let (source, part, runs) = of(cpu);
    assert_eq!(source, Source::Timed);
    assert!(near(part, 0.2) && near(runs, 0.2), "{part} {runs}");
    let (source, part, runs) = of(card);
    assert_eq!(source, Source::Modelled);
    assert!(part > runs && runs > 0.0, "{part} {runs}");
}

/// Links that join the same two components each get a track of their own, counted from 0.
#[test]
fn links_between_the_same_two_take_tracks_of_their_own() {
    let machine = two_cards();
    let scene = shown(&machine, &Flows::default(), &quiet());
    let mut tracks: BTreeMap<[ComponentId; 2], Vec<u32>> = BTreeMap::new();
    for link in &scene.links {
        let ends = sorted(link.ends.to_vec());
        tracks
            .entry([ends[0], ends[1]])
            .or_default()
            .push(link.track);
    }
    assert!(tracks.values().any(|tracks| tracks.len() > 1), "{tracks:?}");
    for tracks in tracks.values() {
        assert_eq!(
            sorted(tracks.clone()),
            Vec::from_iter(0..tracks.len() as u32)
        );
    }
}

proptest! {
    /// More saturation never shows a lighter shade, any shows more than none, and the rate reached
    /// shows the top one.
    #[test]
    fn shades_rise_with_saturation(one in 0.0..4.0_f64, other in 0.0..4.0_f64) {
        let (low, high) = (one.min(other), one.max(other));
        let shade = |saturation: f64| Shade::of(Some(Saturation(saturation)));
        prop_assert!(shade(low) <= shade(high));
        prop_assert!(Shade::of(None) < shade(low));
        prop_assert_eq!(SHADES[shade(high.max(1.0)).0], "100% and up");
    }
}
