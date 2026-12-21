use super::{Glados, Watch};
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::example::one_card;
use yas_plan::flow::{By, Flows, Now, Shown};
use yas_plan::scene::{Linked, Names};
use yas_plan::units::{Bytes, ExpertId, LaneId, MoveCount, Seconds};

const EVERY: Duration = Duration::from_secs(1);

/// A watch that knows GLADOS's machine.
fn watch() -> Watch {
    let watch = Watch::default();
    let machine = one_card();
    let names = Names::of(&machine);
    watch.machine(Arc::new(machine), names);
    watch
}

/// Counts of `steps` steps of a millisecond each.
fn stepped(steps: u64) -> Flows {
    let mut flows = Flows::default();
    (0..steps).for_each(|_| flows.stepped(Seconds(0.001), Seconds(0.0)));
    flows
}

fn now() -> Now {
    Now {
        taken: Vec::new(),
        running: Vec::new(),
        reading: MoveCount(0),
    }
}

/// The steps a cut shows.
fn steps(glados: &Glados) -> u64 {
    glados.scene.as_ref().unwrap().steps.0
}

fn later(at: Instant, ms: u64) -> Instant {
    at + Duration::from_millis(ms)
}

/// An ask turns the watch on; it stays on for twice the gap between the latest asks, or the page's
/// period before a second ask.
#[test]
fn an_ask_turns_the_watch_on_for_twice_the_gap_between_asks() {
    let watch = watch();
    let start = Instant::now();
    assert!(!watch.watched());
    watch.asked(start, EVERY);
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_900));
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(start, 2_100));
    assert!(!watch.watched());

    let first = later(start, 3_000);
    watch.asked(first, EVERY);
    let second = later(first, 1_900);
    watch.asked(second, EVERY);
    watch.publish(&mut stepped(1), || Some(now()), later(second, 3_700));
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(second, 3_900));
    assert!(!watch.watched());
}

/// What is published while no page watches never reaches a page, nor what a lapsed watch held.
#[test]
fn counts_no_page_watched_are_never_shown() {
    let watch = watch();
    let start = Instant::now();
    let mut flows = stepped(2);
    watch.publish(&mut flows, || Some(now()), start);
    assert_eq!(flows, Flows::default());
    assert!(!watch.watched());
    assert_eq!(steps(&watch.asked(later(start, 10), EVERY)), 0);

    watch.publish(&mut stepped(3), || Some(now()), later(start, 500));
    assert_eq!(steps(&watch.asked(later(start, 10_000), EVERY)), 0);
}

/// Asks within half a gap of a cut share it; a later ask cuts what came since.
#[test]
fn asks_within_half_a_gap_share_a_cut() {
    let watch = watch();
    let start = Instant::now();
    watch.asked(start, EVERY);
    watch.publish(&mut stepped(2), || Some(now()), later(start, 100));
    let cut = watch.asked(later(start, 1_000), EVERY);
    assert_eq!(steps(&cut), 2);
    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_100));
    assert_eq!(watch.asked(later(start, 1_300), EVERY), cut);
    assert_eq!(steps(&watch.asked(later(start, 2_000), EVERY)), 1);
}

/// The moves over each lane that a cut shows.
fn shown(glados: &Glados) -> Vec<Vec<Shown>> {
    let links = &glados.scene.as_ref().unwrap().links;
    let ways = links.iter().flat_map(|link| match &link.what {
        Linked::Queue { ways, .. } => ways.as_slice(),
        Linked::Runs => &[],
    });
    ways.map(|way| way.recent.clone()).collect()
}

/// A cut shows the moves made since the cut before, and none over a lane that made none since.
#[test]
fn a_cut_shows_only_the_moves_within_it() {
    let watch = watch();
    let start = Instant::now();
    watch.asked(start, EVERY);
    let mut moved = stepped(1);
    let read = Shown {
        expert: ExpertId::new(0, 3),
        lane: LaneId(0),
        by: By::Plan,
        bytes: Bytes(1 << 20),
    };
    moved.arrived(read);
    watch.publish(&mut moved, || Some(now()), later(start, 100));
    let ways = shown(&watch.asked(later(start, 1_000), EVERY));
    assert!(ways.iter().flatten().eq([&read]), "{ways:?}");

    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_100));
    let ways = shown(&watch.asked(later(start, 2_000), EVERY));
    assert!(ways.iter().all(Vec::is_empty), "{ways:?}");
}

/// A watch that knows no machine yet shows no scene, though it records.
#[test]
fn without_a_machine_there_is_no_scene() {
    let watch = Watch::default();
    let glados = watch.asked(Instant::now(), EVERY);
    assert_eq!(glados.scene, None);
    assert!(watch.watched());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// However publishes, asks and publishes that find the watch held come, each cut shows what was
    /// published since the cut before, and the cuts add up to all that was counted.
    #[test]
    fn cuts_take_what_was_published_since_and_add_up(
        events in vec((0_u64..4, any::<bool>(), any::<bool>()), 1..40),
    ) {
        let watch = watch();
        let mut asked = Instant::now();
        watch.asked(asked, EVERY);
        let (mut flows, mut since, mut published, mut shown) = (Flows::default(), 0, 0, 0);
        for (after, &(more, held, ask)) in (1_u64..).zip(&events) {
            flows += &stepped(more);
            published += more;
            let guard = held.then(|| watch.shared.lock().unwrap());
            let mut told = false;
            let tell = || {
                told = true;
                Some(now())
            };
            watch.publish(&mut flows, tell, later(asked, after));
            prop_assert_eq!(told, !held);
            prop_assert_eq!(flows.steps.0, if held { published - shown - since } else { 0 });
            drop(guard);
            if !held {
                since = published - shown;
            }
            if ask {
                asked += EVERY;
                let cut = steps(&watch.asked(asked, EVERY));
                prop_assert_eq!(cut, since);
                shown += cut;
                since = 0;
            }
        }
        watch.publish(&mut flows, || Some(now()), later(asked, 100));
        let last = steps(&watch.asked(asked + EVERY, EVERY));
        prop_assert_eq!(shown + last, published);
    }
}
