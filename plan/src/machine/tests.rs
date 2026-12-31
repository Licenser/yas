use super::{Alike, Capacity, Device, Lane, MOST_POOLS, MachineError};
use crate::example::one_card;
use crate::units::{Bytes, DeviceId, LaneId, Measured, PlaceCount, PoolId, Rate, Rates, Slots};
use proptest::collection::vec;
use proptest::prelude::*;

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);

#[test]
fn an_example_machine_hangs_together() {
    assert_eq!(one_card().check(), Ok(()));
}

#[test]
fn a_machine_needs_a_disk_it_can_read() {
    let mut machine = one_card();
    machine.pools[0].capacity = machine.pools[1].capacity.clone();
    assert_eq!(machine.check(), Err(MachineError::NoDisk));

    let mut machine = one_card();
    machine.lanes.retain(|lane| lane.from != DISK);
    assert_eq!(machine.check(), Err(MachineError::NoRead));
}

#[test]
fn places_come_by_size_the_smallest_first() {
    let mut machine = one_card();
    let mut sized = |sizes: &[u64]| {
        let alike = |&mib: &u64| Alike {
            bytes: Bytes::mib(mib),
            count: PlaceCount(1),
        };
        let places = sizes.iter().map(alike).collect();
        machine.pools[1].capacity = Capacity::Places(places);
        machine.check()
    };
    assert_eq!(sized(&[8, 9]), Ok(()));
    for sizes in [&[9, 8][..], &[8, 8], &Vec::from_iter(1..=256)] {
        assert_eq!(sized(sizes), Err(MachineError::Places(HOST)));
    }
}

#[test]
fn lanes_and_devices_must_name_fitting_pools() {
    let mut machine = one_card();
    machine.lanes[1].to = DISK;
    assert_eq!(machine.check(), Err(MachineError::LaneIntoDisk(LaneId(1))));

    let mut machine = one_card();
    machine.lanes[1].to = machine.lanes[1].from;
    assert_eq!(machine.check(), Err(MachineError::LaneLoop(LaneId(1))));

    let mut machine = one_card();
    machine.lanes[2].from = PoolId(9);
    assert_eq!(machine.check(), Err(MachineError::LanePool(LaneId(2))));

    let mut machine = one_card();
    machine.lanes[0].slots = Slots(0);
    assert_eq!(machine.check(), Err(MachineError::LaneIdle(LaneId(0))));

    // A lane goes over the queue of one that exists and has its own.
    for over in [LaneId(1), LaneId(9)] {
        let mut machine = one_card();
        machine.lanes[1].over = Some(over);
        assert_eq!(machine.check(), Err(MachineError::LaneQueue(LaneId(1))));
    }

    let mut machine = one_card();
    machine.devices[0].rates = Rates(Vec::new());
    assert_eq!(machine.check(), Err(MachineError::DeviceIdle(DeviceId(0))));

    let mut machine = one_card();
    machine.devices[1].pool = DISK;
    assert_eq!(machine.check(), Err(MachineError::DevicePool(DeviceId(1))));
}

#[test]
fn an_expert_runs_where_it_lies_even_where_a_read_would_be_quicker() {
    // A very quick lane from the disk to the card, and a very slow CPU.
    let mut machine = one_card();
    machine.devices[0].rates = Rates::flat(Rate(1.0));
    machine.lanes.push(Lane {
        name: "direct".to_owned(),
        from: DISK,
        to: CARD,
        rates: Rates::flat(Rate::gb(1e6)),
        slots: Slots(1),
        over: None,
    });
    let bytes = Bytes::mib(8);
    let run = machine.fastest(bytes, |pool| pool == HOST || pool == DISK);
    assert_eq!(
        run.map(|run| (run.device, run.read)),
        Some((DeviceId(0), None))
    );
    // Only what lies on the disk alone is read, and then by the quickest lane and device.
    let run = machine.fastest(bytes, |pool| pool == DISK).unwrap();
    assert_eq!((run.device, run.from), (DeviceId(1), DISK));
    assert_eq!(
        (run.read, run.cost),
        (Some(LaneId(3)), machine.devices[1].takes(bytes))
    );
}

#[test]
fn of_devices_as_quick_the_first_runs_it() {
    let mut machine = one_card();
    let quick = machine.devices[1].rates.clone();
    machine.devices[0].rates = quick.clone();
    machine.devices.push(Device {
        name: "again".to_owned(),
        pool: CARD,
        rates: quick,
        times: 1,
        row: None,
        trip: None,
    });
    let run = machine.fastest(Bytes::mib(8), |pool| pool != DISK);
    assert_eq!(run.map(|run| run.device), Some(DeviceId(0)));
}

#[test]
fn a_machine_has_no_more_pools_than_an_expert_can_tell() {
    let mut machine = one_card();
    let pool = machine.pools[1].clone();
    machine.pools.resize(MOST_POOLS, pool.clone());
    assert_eq!(machine.check(), Ok(()));
    machine.pools.push(pool);
    assert_eq!(machine.check(), Err(MachineError::Pools(MOST_POOLS + 1)));
}

/// Rates measured for counts of copies at once, up to a thousand, as a read lane's are.
fn rates_by_count() -> impl Strategy<Value = Rates> {
    let measured = (1_u64..1024, 1e6..1e11).prop_map(|(from, rate)| Measured {
        from,
        rate: Rate(rate),
    });
    vec(measured, 1..6).prop_map(Rates)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// No count of copies a lane may run at once goes faster than its most, and some count reaches it.
    #[test]
    fn a_lane_copies_at_most_what_its_fastest_count_of_copies_does(
        rates in rates_by_count(),
        slots in 1_u32..300,
    ) {
        let lane = Lane {
            name: "read".to_owned(),
            from: DISK,
            to: HOST,
            rates,
            slots: Slots(slots),
            over: None,
        };
        let most = lane.most().expect("rates that were measured");
        let each = (1..=u64::from(slots)).map(|count| lane.rates.at(count));
        let each: Vec<Rate> = each.collect();
        prop_assert!(each.iter().all(|&rate| rate <= most), "{:?} above {:?}", each, most);
        prop_assert!(each.contains(&most), "{:?} not in {:?}", most, each);
    }
}
