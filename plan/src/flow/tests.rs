use super::{By, Doublings, Flows, Recent, Shown};
use crate::machine::Device;
use crate::plan::Item;
use crate::scene::DOTS;
use crate::units::{
    Bytes, DeviceId, ExpertId, LaneId, Layer, Measured, PoolId, Rate, Rates, Seconds, TokenCount,
};
use proptest::collection::vec;
use proptest::prelude::*;

/// Something a step does that flows count.
#[derive(Clone, Debug)]
enum Event {
    Stepped(Seconds, Seconds),
    Passed(Seconds, Seconds),
    Wrote(TokenCount, Seconds),
    Moved(LaneId, By, Bytes),
    Arrived(Shown),
    WaitedForSlot(LaneId),
    Dropped(PoolId),
    Ran(DeviceId, Bytes, Option<Seconds>),
    Priced(DeviceId, Seconds),
    Computed(DeviceId, Item),
}

/// Counts `event` in `flows`.
fn record(flows: &mut Flows, event: &Event) {
    match *event {
        Event::Stepped(time, waited) => flows.stepped(time, waited),
        Event::Passed(time, waited) => flows.passed(time, waited),
        Event::Wrote(tokens, time) => flows.wrote(tokens, time),
        Event::Moved(lane, by, bytes) => flows.moved(lane, by, bytes),
        Event::Arrived(shown) => flows.arrived(shown),
        Event::WaitedForSlot(lane) => flows.waited_for_slot(lane),
        Event::Dropped(pool) => flows.dropped(pool),
        Event::Ran(device, over, took) => flows.ran(device, over, took),
        Event::Priced(device, takes) => flows.priced(device, takes),
        Event::Computed(device, item) => flows.computed(device, item),
    }
}

/// Spans in 1/1024 s, whose sums are exact in any order.
fn seconds() -> impl Strategy<Value = Seconds> {
    (0_u32..1 << 20).prop_map(|ticks| Seconds(f64::from(ticks) / 1024.0))
}

/// Up to 64 events over five lanes, four pools and three devices.
fn events() -> impl Strategy<Value = Vec<Event>> {
    let lane = (0_u16..5).prop_map(LaneId);
    let by = prop_oneof![Just(By::Plan), Just(By::Picks)];
    let bytes = (0_u64..1 << 36).prop_map(Bytes);
    let device = (0_u16..3).prop_map(DeviceId);
    let item = prop_oneof![
        Just(Item::Begin),
        (0_u32..8).prop_map(|layer| Item::Layer(Layer(layer))),
        Just(Item::Head),
    ];
    let arrived = (lane.clone(), by.clone(), bytes.clone(), any::<u32>()).prop_map(
        |(lane, by, bytes, index)| Shown {
            expert: ExpertId::new(0, index),
            lane,
            by,
            bytes,
        },
    );
    let event = prop_oneof![
        (seconds(), seconds()).prop_map(|(time, waited)| Event::Stepped(time, waited)),
        (seconds(), seconds()).prop_map(|(time, waited)| Event::Passed(time, waited)),
        (0_u64..64, seconds()).prop_map(|(tokens, time)| Event::Wrote(TokenCount(tokens), time)),
        (lane.clone(), by, bytes.clone()).prop_map(|(lane, by, b)| Event::Moved(lane, by, b)),
        arrived.prop_map(Event::Arrived),
        lane.prop_map(Event::WaitedForSlot),
        (0_u16..4).prop_map(|pool| Event::Dropped(PoolId(pool))),
        (device.clone(), bytes, proptest::option::of(seconds()))
            .prop_map(|(device, over, took)| Event::Ran(device, over, took)),
        (device.clone(), seconds()).prop_map(|(device, takes)| Event::Priced(device, takes)),
        (device, item).prop_map(|(device, item)| Event::Computed(device, item)),
    ];
    vec(event, 0..64)
}

/// Rates measured for one to five amounts of work.
fn rates() -> impl Strategy<Value = Rates> {
    let measured = (1_u64..1 << 40, 1e6..1e11).prop_map(|(from, rate)| Measured {
        from,
        rate: Rate(rate),
    });
    vec(measured, 1..6).prop_map(Rates)
}

proptest! {
    /// Flows counted in parts and added up in their order are those counted all at once; in the other
    /// order too, but for which moves are the latest.
    #[test]
    fn flows_counted_in_parts_add_up_to_the_whole(
        events in events(),
        cuts in vec(any::<prop::sample::Index>(), 0..6),
    ) {
        let mut whole = Flows::default();
        events.iter().for_each(|event| record(&mut whole, event));
        let mut cuts: Vec<usize> = cuts.iter().map(|cut| cut.index(events.len() + 1)).collect();
        cuts.sort_unstable();
        let bounds = [0].into_iter().chain(cuts).chain([events.len()]);
        let bounds: Vec<usize> = bounds.collect();
        let parts: Vec<Flows> = bounds
            .windows(2)
            .map(|span| {
                let mut part = Flows::default();
                events[span[0]..span[1]].iter().for_each(|event| record(&mut part, event));
                part
            })
            .collect();
        let mut forward = Flows::default();
        parts.iter().for_each(|part| forward += part);
        let mut backward = Flows::default();
        parts.iter().rev().for_each(|part| backward += part);
        prop_assert_eq!(&forward, &whole);
        backward.recent = whole.recent.clone();
        prop_assert_eq!(&backward, &whole);
    }

    /// Runs kept by their doublings take as long as the device takes for each run of them.
    #[test]
    fn runs_by_doubling_take_what_the_device_takes_for_each(
        rates in rates(),
        runs in vec(0_u64..1 << 36, 0..48),
    ) {
        let device = Device {
            name: "card".to_owned(),
            pool: PoolId(1),
            rates: rates.clone(),
            times: 1,
            row: None,
            trip: None,
        };
        let mut doublings = Doublings::default();
        runs.iter().for_each(|&over| doublings.add(Bytes(over)));
        let each = runs.iter().fold(0.0, |sum, &over| sum + device.takes(Bytes(over)).0);
        let took = doublings.takes(&rates).0;
        prop_assert!((took - each).abs() <= 1e-9 * each.max(took), "{} for {}", took, each);
    }

    /// Each lane keeps the latest of its own moves, the oldest first, as many as a link shows.
    #[test]
    fn each_lane_keeps_its_latest_moves(moves in vec(0_u16..4, 0..40)) {
        let shown = |(at, &lane): (usize, &u16)| Shown {
            expert: ExpertId::new(0, u32::try_from(at).unwrap()),
            lane: LaneId(lane),
            by: By::Plan,
            bytes: Bytes(1),
        };
        let shown: Vec<Shown> = moves.iter().enumerate().map(shown).collect();
        let mut recent = Recent::default();
        shown.iter().for_each(|&one| recent.push(one));
        for lane in (0..4).map(LaneId) {
            let its: Vec<Shown> = shown.iter().copied().filter(|one| one.lane == lane).collect();
            let latest = &its[its.len().saturating_sub(DOTS)..];
            let kept: Vec<Shown> = recent.of(lane).copied().collect();
            prop_assert_eq!(kept, latest);
        }
    }
}
