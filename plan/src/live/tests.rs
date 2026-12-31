use super::{
    CPU, DISK, HOST, LiveError, READ, Setup, Told, Took, device_of, down_of, machine_of, names,
    pool_of, setup, up_of,
};
use crate::example::{Settings, example_plan};
use crate::executor::{Executor, Holdings};
use crate::heat::Heats;
use crate::machine::{Adds, Drafter};
use crate::model::LayerType;
use crate::plan::Item;
use crate::planner::Hottest;
use crate::sim::{Workload, simulate};
use crate::units::{Bytes, ExpertId, LaneId, Layer, Seconds, Slots, StepTokens, Tokens};
use serde_json::{Value, json};

/// What a yas with a card tells of a model of two layers of four experts, of which a token picks two.
fn stats() -> Value {
    let speed = |by: &str, from: u64, gb: f64, age: f64| json!({by: from, "bytes_per_second": gb * 1e9, "age_seconds": age});
    let time = |row: u32, tokens: u32, ms: f64| json!({"row": row, "tokens": tokens, "milliseconds": ms, "age_seconds": 2.0});
    let layer =
        |row: u32, bytes: u64| json!({"row": row, "experts": 4, "bytes": bytes, "picks": 2});
    let part =
        |tokens: u32, ms: f64| json!({"tokens": tokens, "milliseconds": ms, "age_seconds": 3.0});
    json!({
        "sampling": {"milliseconds": 0.05, "age_seconds": 4.0},
        "disk_reads": [speed("readers", 8, 3.0, 600.0)],
        "lanes": {
            "cards": [{
                "ordinal": 0,
                "places": [{"bytes": 1_000_000, "count": 2}, {"bytes": 2_000_000, "count": 1}],
                "copies_at_once": 1,
                "times_over": 1,
                "link": null,
                "from_host": [speed("bytes", 1 << 20, 20.0, 5.0), speed("bytes", 1 << 25, 10.0, 90.0)],
                "to_host": [speed("bytes", 1 << 20, 18.0, 5.0)],
                "passes": [],
                "steps": [speed("bytes", 1 << 21, 300.0, 1.0)],
                "tables": 2,
                "table_update": {"milliseconds": 0.015, "age_seconds": 6.0},
            }],
            "host": {
                "places": [{"bytes": 2_000_000, "count": 8}],
                "reads_at_once": 8,
                "times_over": 2,
                "one_from_disk": null,
                "from_disk": [speed("experts", 1, 1.5, 7.0), speed("experts", 4, 3.0, 7.0)],
                "passes": [],
                "steps": [speed("bytes", 1 << 21, 40.0, 1.0)],
            },
            "begins": [part(1, 0.5), part(2, 0.625)],
            "heads": [part(2, 1.5), part(1, 1.0)],
            "layers": [time(0, 1, 0.25), time(0, 2, 0.5), time(1, 1, 0.35)],
            "experts": [layer(0, 1_000_000), layer(1, 2_000_000)],
        },
    })
}

/// Each layer's experts in the card and in memory, hottest first, and their shares of the picks.
fn experts() -> Value {
    let row = |experts: &[u32], shares: &[u32]| json!({"experts": experts, "shares_ppm": shares, "steps": [], "share_ppm": 0});
    json!({"layers": [
        [row(&[2, 0], &[500_000, 300_000]), row(&[3, 1], &[200_000, 0])],
        [row(&[1], &[400_000]), row(&[0, 2, 3], &[200_000, 200_000, 200_000])],
    ]})
}

fn made(stats: &Value, experts: &Value) -> Result<super::Live, LiveError> {
    setup(&stats.to_string(), &experts.to_string())
}

/// The machine has the rooms, speeds and times told, and the model the sizes and picks, so that it runs.
#[test]
fn a_setup_is_what_yas_told() {
    let live = made(&stats(), &experts()).unwrap();
    let (machine, model) = (&live.setup.machine, &live.setup.model);
    assert_eq!(machine.check(), Ok(()));
    assert_eq!(model.check(), Ok(()));
    let chances: Vec<f64> = model.chances.iter().map(|chance| chance.0 / 1e5).collect();
    assert_eq!(chances, [3.0, 0.0, 5.0, 2.0, 2.0, 4.0, 2.0, 2.0]);
    assert_eq!(model.expert_bytes, [Bytes(1_000_000), Bytes(2_000_000)]);
    let places = |pool: usize| -> Vec<(u64, u32)> {
        let places = machine.pools[pool].places().iter();
        places.map(|alike| (alike.bytes.0, alike.count.0)).collect()
    };
    let told = [
        vec![],
        vec![(2_000_000, 8)],
        vec![(1_000_000, 2), (2_000_000, 1)],
    ];
    assert_eq!([0, 1, 2].map(places), told);
    assert_eq!(machine.layer_fixed, [Seconds::ms(0.25), Seconds::ms(0.35)]);
    let around = [machine.begin, machine.head, machine.sampling];
    assert_eq!(around, [0.5, 1.0, 0.05].map(Seconds::ms));
    assert_eq!(
        [0, 1].map(|device: usize| machine.devices[device].row),
        [None, Some(Seconds::ms(0.015))]
    );
    let rate = |lane: usize, copies| machine.lanes[lane].rates.at(copies).0 / 1e9;
    let rates = [rate(0, 1), rate(0, 2), rate(0, 8), rate(1, 1), rate(2, 1)];
    assert_eq!(rates, [1.5, 1.5, 3.0, 20.0, 18.0]);
    let slots: Vec<_> = machine
        .lanes
        .iter()
        .map(|lane| (lane.slots, lane.over))
        .collect();
    // Copies of 1.5 MB, one under way and as many as the longest layer of 0.35 ms has time for.
    let six = Slots(6);
    assert_eq!(
        slots,
        [(Slots(8), None), (six, None), (six, Some(LaneId(1)))]
    );
    // The host goes over each byte twice.
    let ms: Vec<f64> = (machine.devices.iter())
        .map(|device| device.takes(Bytes(1_000_000)).0 * 1e3)
        .collect();
    assert!(
        (ms[0] - 0.05).abs() < 1e-9 && (ms[1] - 1.0 / 300.0).abs() < 1e-9,
        "{ms:?}"
    );
    assert_eq!(live.oldest, ("copies to GPU 0".to_owned(), Seconds(90.0)));

    let settings = Settings {
        rotate: 0,
        ..Settings::default()
    };
    let (transition, plan) = example_plan(machine, model, settings).unwrap();
    let workload = Workload {
        chooses: false,
        tokens: Tokens(3),
        drafts: Tokens(0),
        seed: 1,
        jitter: Seconds(0.0),
    };
    let trace = simulate(machine, model, &transition, &plan, &workload).unwrap();
    assert_eq!((trace.tokens.len(), trace.summary.broken), (3, 0));
}

/// The machine tells what a byte copied and one run by the CPU add to a step once yas told both; until then either adds
/// what the CPU takes to go over a byte.
#[test]
fn a_byte_adds_to_steps_what_the_cpu_takes_for_it_until_both_are_told() {
    let adds = |stats: &Value| made(stats, &experts()).unwrap().setup.machine.adds;
    let near = |got: Option<Adds>, copied: f64, on_cpu: f64| {
        let near = |got: Seconds, want: f64| (got.0 - want).abs() < 1e-18;
        got.is_some_and(|got| near(got.copied, copied) && near(got.on_cpu, on_cpu))
    };
    // The host goes over 40 GB a second.
    let byte = 0.025e-9;
    let mut told = stats();
    assert!(near(adds(&told), byte, byte), "{:?}", adds(&told));
    let mib = |ms: f64| json!({"milliseconds": ms, "age_seconds": 1.0});
    told["lanes"]["mib_copied_adds"] = mib(1.048_576);
    assert!(near(adds(&told), byte, byte), "{:?}", adds(&told));
    told["lanes"]["mib_on_host_adds"] = mib(2.097_152);
    assert!(near(adds(&told), 1e-9, 2e-9), "{:?}", adds(&told));
}

/// The experts of a layer that no answer picked from yet are cold, and the planner plans with them.
#[test]
fn a_layer_that_no_answer_picked_from_is_cold() {
    let mut unpicked = experts();
    let row = |experts: &[u32]| json!({"experts": experts, "shares_ppm": vec![0; experts.len()], "steps": [], "share_ppm": 0});
    unpicked["layers"][1] = json!([row(&[1]), row(&[0, 2, 3])]);
    let live = made(&stats(), &unpicked).unwrap();
    let (machine, model) = (&live.setup.machine, &live.setup.model);
    let heats = Heats::steady(model);
    let cold: Vec<ExpertId> = model.experts_of(Layer(1)).collect();
    let rates: Vec<(f64, f64)> = (cold.iter())
        .map(|&expert| (model.heat(expert), heats.rate(expert)))
        .collect();
    assert_eq!(rates, [(0.0, 0.0); 4]);
    let (transition, plan) = Hottest::new(machine, model).unwrap().first(&heats);
    let held = Holdings::cold(machine, model);
    Executor::new(machine.clone(), model, transition, plan, held).unwrap();
}

/// A machine takes the times of passes of as many tokens as yas told that steps run, and names those it
/// lacks.
#[test]
fn a_machine_takes_the_times_of_steps_of_the_tokens_told() {
    let mut stats = stats();
    stats["lanes"]["step"] = json!(2);
    let lacks = made(&stats, &experts());
    let missing = "what layer 1 takes besides its experts in steps of 2 tokens";
    assert!(
        matches!(&lacks, Err(LiveError::Unmeasured(name)) if name == missing),
        "{lacks:?}"
    );
    let layers = stats["lanes"]["layers"].as_array_mut().unwrap();
    layers.push(json!({"row": 1, "tokens": 2, "milliseconds": 0.7, "age_seconds": 2.0}));
    let machine = made(&stats, &experts()).unwrap().setup.machine;
    assert_eq!(machine.layer_fixed, [Seconds::ms(0.5), Seconds::ms(0.7)]);
    assert_eq!([machine.begin, machine.head], [0.625, 1.5].map(Seconds::ms));
    stats["lanes"]["begins"] = json!([]);
    let lacks = made(&stats, &experts());
    let missing = "what a step of 2 tokens takes before its first layer";
    assert!(
        matches!(&lacks, Err(LiveError::Unmeasured(name)) if name == missing),
        "{lacks:?}"
    );
}

/// A model's layers are of the types told; a looped one that no step runs at its item takes no time there,
/// as a layer of the other type has to.
#[test]
fn a_looped_layer_takes_no_time_where_steps_do_not_run_it() {
    let mut stats = stats();
    stats["lanes"]["experts"][1]["layer_type"] = json!("looped");
    stats["lanes"]["layers"] =
        json!([{"row": 0, "tokens": 1, "milliseconds": 0.25, "age_seconds": 2.0}]);
    let live = made(&stats, &experts()).unwrap();
    assert_eq!(live.setup.model.types, [LayerType::Once, LayerType::Looped]);
    assert_eq!(
        live.setup.machine.layer_fixed,
        [Seconds::ms(0.25), Seconds(0.0)]
    );
    stats["lanes"]["experts"][1]["layer_type"] = json!("once");
    let missing = "what layer 1 takes besides its experts";
    let lacks = made(&stats, &experts());
    assert!(
        matches!(&lacks, Err(LiveError::Unmeasured(name)) if name == missing),
        "{lacks:?}"
    );
}

/// A value that yas has yet to measure is named.
#[test]
fn what_is_not_measured_is_named() {
    let cases = [
        ("/lanes/cards/0/from_host", "copies to GPU 0"),
        ("/lanes/cards/0/to_host", "copies from GPU 0"),
        ("/lanes/cards/0/steps", "experts run by GPU 0 in steps"),
        (
            "/lanes/host/from_disk",
            "reads of experts from disk while answering",
        ),
        ("/lanes/host/steps", "experts run by the host in steps"),
        ("/lanes/layers", "what layer 0 takes besides its experts"),
        ("/lanes/begins", "what a token takes before its first layer"),
        ("/lanes/heads", "what a token takes after its last layer"),
        ("/lanes/experts", "any layer's experts"),
    ];
    for (at, name) in cases {
        let mut stats = stats();
        *stats.pointer_mut(at).unwrap() = json!([]);
        match made(&stats, &experts()) {
            Err(LiveError::Unmeasured(missing)) => assert_eq!(missing, name),
            other => panic!("{at}: {other:?}"),
        }
    }
    let mut unsampled = stats();
    unsampled["sampling"] = Value::Null;
    let made_of = made(&unsampled, &experts());
    assert!(
        matches!(&made_of, Err(LiveError::Unmeasured(name)) if name == "what follows a step's head"),
        "{made_of:?}"
    );
    let mut unchanged = stats();
    unchanged["lanes"]["cards"][0]["table_update"] = Value::Null;
    let made_of = made(&unchanged, &experts());
    assert!(
        matches!(&made_of, Err(LiveError::Unmeasured(name)) if name == "updates of a layer's table on GPU 0"),
        "{made_of:?}"
    );
    let mut stats = stats();
    stats["lanes"] = Value::Null;
    assert!(matches!(
        made(&stats, &experts()),
        Err(LiveError::Unmeasured(_))
    ));
}

/// The host and a card have the trips that were timed, and none where a yas tells of none.
#[test]
fn places_have_the_trips_that_were_timed() {
    let trips = |stats: &Value| {
        let setup = made(stats, &experts()).unwrap().setup;
        [0, 1].map(|device: usize| setup.machine.devices[device].trip)
    };
    let mut stats = stats();
    assert_eq!(trips(&stats), [None; 2]);
    let took = |milliseconds: f64| json!({"milliseconds": milliseconds, "age_seconds": 1.0});
    stats["lanes"]["host"]["trip"] = took(0.06);
    stats["lanes"]["cards"][0]["trip"] = took(0.044);
    let timed = [0.06, 0.044].map(|ms| Some(Seconds::ms(ms)));
    assert_eq!(trips(&stats), timed);
}

/// On a card that picks by no tables a layer has no row to wait for.
#[test]
fn a_card_without_tables_has_no_rows() {
    let mut stats = stats();
    stats["lanes"]["cards"][0]["tables"] = json!(0);
    stats["lanes"]["cards"][0]["table_update"] = Value::Null;
    let live = made(&stats, &experts()).unwrap();
    assert_eq!(live.setup.machine.devices[1].row, None);
}

/// The places told of are the cards, then memory, then the disk.
#[test]
fn an_expert_in_the_place_behind_memory_lies_on_disk() {
    let mut experts = experts();
    experts["layers"][0] = json!([
        {"experts": [2, 0], "shares_ppm": [500_000, 300_000]},
        {"experts": [3], "shares_ppm": [200_000]},
        {"experts": [1], "shares_ppm": [0]},
    ]);
    let lies = made(&stats(), &experts).unwrap().setup.lies;
    assert_eq!(lies[..4], [pool_of(0), DISK, pool_of(0), HOST]);
}

/// Picks told of other experts than the layers hold make no setup.
#[test]
fn every_expert_must_be_told_of() {
    let mut experts = experts();
    experts["layers"][1][1]["experts"] = json!([0, 2]);
    let made = made(&stats(), &experts);
    assert!(
        matches!(
            made,
            Err(LiveError::Experts {
                row: 1,
                got: 3,
                want: 4
            })
        ),
        "{made:?}"
    );
}

/// The times of steps go by their tokens; a size of which a part is not measured is left out, and a step of a
/// size not told takes as long as the next larger, or the largest.
#[test]
fn a_machine_has_the_times_of_each_size_of_step() {
    let mut stats = stats();
    let times = |stats: &Value| made(stats, &experts()).unwrap().setup.machine;
    let sizes = |machine: &crate::machine::Machine| -> Vec<u32> {
        machine.sizes.iter().map(|times| times.tokens.0).collect()
    };
    assert_eq!(sizes(&times(&stats)), [1]);
    let layers = stats["lanes"]["layers"].as_array_mut().unwrap();
    layers.push(json!({"row": 1, "tokens": 2, "milliseconds": 0.7, "age_seconds": 2.0}));
    let machine = times(&stats);
    assert_eq!(machine.check(), Ok(()));
    assert_eq!(sizes(&machine), [1, 2]);
    let layer = |tokens| machine.fixed_in(Item::Layer(Layer(1)), StepTokens(tokens));
    assert_eq!([1, 2, 5].map(layer), [0.35, 0.7, 0.7].map(Seconds::ms));
}

/// Layers may differ in their experts and picks: a layer with fewer has no chance for those it lacks, and none
/// of them is one of its experts.
#[test]
fn layers_may_have_experts_of_their_own_number() {
    let (mut stats, mut experts) = (stats(), experts());
    stats["lanes"]["experts"][1]["experts"] = json!(3);
    stats["lanes"]["experts"][1]["picks"] = json!(1);
    experts["layers"][1] =
        json!([{"experts": [0, 2, 1], "shares_ppm": [5, 3, 2], "steps": [], "share_ppm": 0}]);
    let live = made(&stats, &experts).unwrap();
    let model = &live.setup.model;
    assert_eq!(model.check(), Ok(()));
    assert_eq!(
        [0, 1].map(|layer| model.experts_of(Layer(layer)).count()),
        [4, 3]
    );
    assert!(!model.has(ExpertId::new(1, 3)));
    let picks = |layer| -> f64 {
        model
            .experts_of(Layer(layer))
            .map(|expert| model.heat(expert))
            .sum()
    };
    assert!((picks(0) - 2.0).abs() < 1e-9 && (picks(1) - 1.0).abs() < 1e-9);
    let planner = Hottest::new(&live.setup.machine, model).unwrap();
    let (transition, plan) = planner.first(&Heats::steady(model));
    assert_eq!(transition.check(&plan, &live.setup.machine, model), Ok(()));
    assert!(transition.moves.iter().all(|entry| model.has(entry.expert)));
}

/// The experts lie where told, each in the smallest place that holds it, and one more than a pool has places
/// for is named.
#[test]
fn the_experts_lie_where_told() {
    let setup = made(&stats(), &experts()).unwrap().setup;
    let held = setup.held().unwrap().unwrap();
    let on_card = |expert| held.place(pool_of(0), expert).map(|place| place.0);
    let places: Vec<_> = setup.model.every().map(on_card).collect();
    let (small, large) = (Some(1_000_000), Some(2_000_000));
    assert_eq!(places, [small, None, small, None, None, large, None, None]);
    let in_memory = setup
        .model
        .every()
        .filter(|&expert| held.holds(HOST, expert));
    assert_eq!(in_memory.count(), 5);

    let mut full = setup.clone();
    full.lies[4] = pool_of(0);
    assert!(matches!(full.held(), Err(LiveError::Room { pool, .. }) if pool == pool_of(0)));
    let untold = Setup {
        lies: Vec::new(),
        ..setup
    };
    assert!(untold.held().unwrap().is_none());
}

/// A yas that drafted tells what making drafts takes, its drafter's experts included.
#[test]
fn a_setup_has_the_times_of_the_drafting_told() {
    let mut stats = stats();
    let drafter = |stats: &Value| made(stats, &experts()).unwrap().setup.drafting;
    assert_eq!(drafter(&stats), None);
    let took = |ms: f64| json!({"milliseconds": ms, "age_seconds": 1.0});
    stats["drafting"] = json!({"first": took(2.5), "further": took(0.5)});
    let told = drafter(&stats).unwrap();
    assert_eq!(
        [1, 3].map(|drafts| told.takes(Tokens(drafts))),
        [2.5, 3.5].map(Seconds::ms)
    );
    let experts = Drafter {
        first: Seconds::ms(0.5),
        further: Seconds::ms(0.75),
    };
    let left = told.without(experts);
    assert_eq!([left.first, left.further], [2.0, 0.0].map(Seconds::ms));
}

/// The view of GLADOS names each card's memory, link and device by the GPU's ordinal, in place order.
#[test]
fn names_tell_the_gpu_of_each_card() {
    let mut stats = stats();
    let card = |ordinal: u32| {
        let mut card = stats["lanes"]["cards"][0].clone();
        card["ordinal"] = json!(ordinal);
        card
    };
    stats["lanes"]["cards"] = json!([card(3), card(1)]);
    let told: Told = serde_json::from_value(stats["lanes"].clone()).unwrap();
    let sampling = Took {
        milliseconds: 0.05,
        age_seconds: 4.0,
    };
    let machine = machine_of(&told, Some(sampling)).unwrap();
    let names = names(&machine, &told);
    assert_eq!(names.pools, ["Disk", "RAM", "VRAM · GPU 3", "VRAM · GPU 1"]);
    assert_eq!(names.devices, ["CPU", "GPU 3", "GPU 1"]);
    let lanes: Vec<_> = machine
        .lanes
        .iter()
        .map(|lane| lane.name.as_str())
        .collect();
    assert_eq!(lanes, ["read", "up3", "down3", "up1", "down1"]);
    let pcie = ["PCIe · GPU 3", "PCIe · GPU 1"];
    let want = ["Read", pcie[0], pcie[0], pcie[1], pcie[1]];
    assert_eq!(names.lanes, want);
}

/// The engine counts a card's moves and runs by its place alone: the lanes and the device it names are that
/// card's, and the read and the host's device are the disk's way into memory and the host.
#[test]
fn each_place_names_the_lanes_and_device_of_its_card() {
    let mut stats = stats();
    let card = stats["lanes"]["cards"][0].clone();
    stats["lanes"]["cards"] = json!([card.clone(), card]);
    let told: Told = serde_json::from_value(stats["lanes"].clone()).unwrap();
    let sampling = Took {
        milliseconds: 0.05,
        age_seconds: 4.0,
    };
    let machine = machine_of(&told, Some(sampling)).unwrap();
    let read = machine.lane(READ);
    assert_eq!((read.from, read.to), (DISK, HOST));
    assert_eq!(machine.device(CPU).pool, HOST);
    for place in 0..2 {
        let (up, down) = (machine.lane(up_of(place)), machine.lane(down_of(place)));
        assert_eq!((up.from, up.to), (HOST, pool_of(place)));
        assert_eq!((down.from, down.to), (pool_of(place), HOST));
        assert_eq!(down.over, Some(up_of(place)));
        assert_eq!(machine.device(device_of(place)).pool, pool_of(place));
    }
}
