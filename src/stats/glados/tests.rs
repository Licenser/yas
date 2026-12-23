use super::{SPAN, Watch};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::{Duration, Instant};
use yas_plan::flow::{By, Flows, Now, Recent, Shown};
use yas_plan::units::{Bytes, ExpertId, LaneId, MoveCount, Seconds};

const EVERY: Duration = Duration::from_secs(1);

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

/// The steps in the cut a page that asks at `at` is shown.
fn steps(watch: &Watch, at: Instant) -> u64 {
    watch.cut(at, EVERY).flows.steps.0
}

fn later(at: Instant, ms: u64) -> Instant {
    at + Duration::from_millis(ms)
}

/// An ask turns the watch on; it stays on for twice the gap between the latest asks, or the page's
/// period before a second ask.
#[test]
fn an_ask_turns_the_watch_on_for_twice_the_gap_between_asks() {
    let watch = Watch::default();
    let start = Instant::now();
    assert!(!watch.watched());
    watch.cut(start, EVERY);
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_900));
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(start, 2_100));
    assert!(!watch.watched());

    let first = later(start, 3_000);
    watch.cut(first, EVERY);
    let second = later(first, 1_900);
    watch.cut(second, EVERY);
    watch.publish(&mut stepped(1), || Some(now()), later(second, 3_700));
    assert!(watch.watched());
    watch.publish(&mut stepped(1), || Some(now()), later(second, 3_900));
    assert!(!watch.watched());
}

/// What is published while no page watches is in no cut, nor what a lapsed watch held.
#[test]
fn counts_no_page_watched_are_never_shown() {
    let watch = Watch::default();
    let start = Instant::now();
    let mut flows = stepped(2);
    watch.publish(&mut flows, || Some(now()), start);
    assert_eq!(flows, Flows::default());
    assert!(!watch.watched());
    assert_eq!(steps(&watch, later(start, 10)), 0);

    watch.publish(&mut stepped(3), || Some(now()), later(start, 500));
    assert_eq!(steps(&watch, later(start, 10_000)), 0);
}

/// A page opened between answers is shown where things came to rest, until a pass it watches tells anew; so is one
/// opened after the watch lapsed.
#[test]
fn a_page_opened_between_answers_is_shown_where_things_rest() {
    let at_rest = Now {
        reading: MoveCount(7),
        ..now()
    };
    let watch = Watch::default();
    let start = Instant::now();
    watch.rests(at_rest.clone());
    assert_eq!(watch.cut(start, EVERY).now, Some(at_rest.clone()));
    watch.publish(&mut stepped(1), || Some(now()), later(start, 500));
    assert_eq!(watch.cut(later(start, 1_000), EVERY).now, Some(now()));
    assert_eq!(watch.cut(later(start, 60_000), EVERY).now, Some(at_rest));
}

/// Asks within half a gap of a cut share it; a later ask cuts what came since.
#[test]
fn asks_within_half_a_gap_share_a_cut() {
    let watch = Watch::default();
    let start = Instant::now();
    watch.cut(start, EVERY);
    watch.publish(&mut stepped(2), || Some(now()), later(start, 100));
    let cut = watch.cut(later(start, 1_000), EVERY);
    assert_eq!(cut.flows.steps.0, 2);
    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_100));
    assert_eq!(watch.cut(later(start, 1_300), EVERY), cut);
    assert_eq!(steps(&watch, later(start, 2_000)), 1);
}

/// A page that asks more often than once a span is shown the whole span each time, and one that misses some asks is
/// still watching.
#[test]
fn each_cut_of_many_shows_the_whole_span() {
    let watch = Watch::default();
    let start = Instant::now();
    let often = SPAN / 4;
    let steps = |at: Instant| watch.cut(at, often).flows.steps.0;
    assert_eq!(steps(start), 0);
    for (ask, shown) in (1..).zip([1, 3, 7, 15, 30, 60, 120]) {
        let at = start + often * ask;
        watch.publish(&mut stepped(1 << (ask - 1)), || Some(now()), at);
        assert_eq!(steps(at), shown, "ask {ask}");
    }
    let late = start + often * 7 + SPAN * 2;
    watch.publish(&mut stepped(5), || Some(now()), late);
    assert_eq!(steps(late), 5);
}

/// A cut holds the latest moves made since the cut before, and none over a lane that made none since.
#[test]
fn a_cut_holds_only_the_moves_within_it() {
    let watch = Watch::default();
    let start = Instant::now();
    watch.cut(start, EVERY);
    let mut moved = stepped(1);
    let read = Shown {
        expert: ExpertId::new(0, 3),
        lane: LaneId(0),
        by: By::Plan,
        bytes: Bytes(1 << 20),
    };
    moved.arrived(read);
    watch.publish(&mut moved, || Some(now()), later(start, 100));
    let mut latest = Recent::default();
    latest.push(read);
    assert_eq!(watch.cut(later(start, 1_000), EVERY).flows.recent, latest);

    watch.publish(&mut stepped(1), || Some(now()), later(start, 1_100));
    let cut = watch.cut(later(start, 2_000), EVERY);
    assert_eq!(cut.flows.recent, Recent::default());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// However publishes, asks and publishes that find the watch held come, each cut holds what was
    /// published since the cut before, and the cuts add up to all that was counted.
    #[test]
    fn cuts_take_what_was_published_since_and_add_up(
        events in vec((0_u64..4, any::<bool>(), any::<bool>()), 1..40),
    ) {
        let watch = Watch::default();
        let mut asked = Instant::now();
        watch.cut(asked, EVERY);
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
                let cut = steps(&watch, asked);
                prop_assert_eq!(cut, since);
                shown += cut;
                since = 0;
            }
        }
        watch.publish(&mut flows, || Some(now()), later(asked, 100));
        let last = steps(&watch, asked + EVERY);
        prop_assert_eq!(shown + last, published);
    }
}
