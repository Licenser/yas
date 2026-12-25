use super::{Span, Watched, device_of};
use crate::gpu::Bytes;
use crate::stats::glados::Watch;
use crate::tokens::TokenCount;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::flow::{Doublings, Flows};
use yas_plan::live::HOST;
use yas_plan::units::{self, MoveCount, Seconds};

const EVERY: Duration = Duration::from_secs(1);

/// A recorder and the watch it tells.
fn watched() -> (Watched, Arc<Watch>) {
    let watch = Arc::new(Watch::default());
    let watched = Watched {
        watch: Some(Arc::clone(&watch)),
        ..Watched::default()
    };
    (watched, watch)
}

/// A pass that begins while no page watches counts nothing and tells the watch nothing.
#[test]
fn an_unwatched_pass_counts_and_tells_nothing() {
    let (mut watched, _watch) = watched();
    watched.begin();
    assert!(watched.counts().is_none());
    watched.waited(Duration::from_millis(3));
    let mut asked = false;
    watched.end(true, || {
        asked = true;
        None
    });
    assert!(!asked);
    assert_eq!(watched.flows, Flows::default());
    assert_eq!(watched.waited, Duration::ZERO);
}

/// The tokens of an answer count with their time while a page watches, and end the read of its prompt either way.
#[test]
fn an_answers_tokens_count_while_a_page_watches() {
    let (mut watched, watch) = watched();
    let took = Duration::from_millis(500);
    for (page, counted) in [(false, 0), (true, 3)] {
        if page {
            watch.cut(Instant::now(), EVERY);
        }
        watched.answers();
        assert!(watch.reading());
        watched.wrote(TokenCount(3), took);
        assert!(!watch.reading());
        assert_eq!(watched.flows.written, units::TokenCount(counted));
    }
    assert_eq!(watched.flows.writing, Seconds(0.5));
    watched.answers();
    watched.answered();
    assert!(!watch.reading());
}

/// A card's runs in a long pass count the time that its own times of such passes give them, and those in a step the
/// bytes they went over; a card without such times has none that is known.
#[test]
fn a_long_passs_runs_count_by_their_own_times() {
    let (mut watched, watch) = watched();
    watch.cut(Instant::now(), EVERY);
    watched.begin();
    let over = [Bytes(4000), Bytes(0), Bytes(500)];
    let takes = |card: usize, bytes: Bytes| {
        (card == 0).then(|| Duration::from_millis(bytes.0 as u64 / 1000))
    };
    watched.count_ran(&over, None, Some(&takes));
    let work =
        |watched: &Watched, card| watched.flows.devices[usize::from(device_of(card).0)].clone();
    assert_eq!(work(&watched, 0).priced, Seconds(0.004));
    assert_eq!(work(&watched, 1).priced, Seconds(0.0));
    assert!(work(&watched, 2).priced.0.is_nan());
    assert_eq!(work(&watched, 0).over, Doublings::default());
    watched.count_ran(&over, None, None);
    let mut stepped = Doublings::default();
    stepped.add(units::Bytes(4000));
    assert_eq!(work(&watched, 0).over, stepped);
    assert_eq!(work(&watched, 0).priced, Seconds(0.004));
}

/// Passes that begin while a page watches tell it their time and what they counted; a step counts as one,
/// another pass adds its time alone.
#[test]
fn watched_passes_tell_their_time_and_counts_and_steps_count_once() {
    let (mut watched, watch) = watched();
    let start = Instant::now();
    watch.cut(start, EVERY);
    watched.begin();
    watched
        .counts()
        .expect("a pass a page watches counts")
        .dropped(HOST);
    watched.end(true, || None);
    let stepped = watch.cut(start + EVERY, EVERY).flows;
    assert_eq!(stepped.steps.0, 1);
    assert!(stepped.time.0 > 0.0);
    assert_eq!(stepped.drops.get(usize::from(HOST.0)), Some(&MoveCount(1)));

    watched.begin();
    watched.end(false, || None);
    assert_eq!(watched.flows, Flows::default());
    let passed = watch.cut(start + 2 * EVERY, EVERY).flows;
    assert_eq!(passed.steps.0, 0);
    assert!(passed.time.0 > 0.0);
}

/// A pass counts from where the one before it ended, so that the wait for the cards between them counts; the first
/// of an answer counts from its own start.
#[test]
fn passes_of_an_answer_leave_no_time_between_them_uncounted() {
    let (mut watched, watch) = watched();
    watch.cut(Instant::now(), EVERY);
    watched.answers();
    watched.begin();
    watched.end(true, || None);
    let Span::Ended(ended) = watched.span else {
        panic!("a watched pass ends: {:?}", watched.span);
    };
    watched.begin();
    assert_eq!(watched.span, Span::Since(ended));
    watched.end(true, || None);
    let idle = Instant::now();
    watched.answers();
    watched.begin();
    let Span::Since(began) = watched.span else {
        panic!("a watched pass counts: {:?}", watched.span);
    };
    assert!(began >= idle);
}

/// Polls between answers count from where the last pass a page watched ended, each from where the one before
/// it ended while moves are on their way; once none is, the next counts from its own start. Unwatched, they
/// count nothing.
#[test]
fn polls_between_answers_go_on_from_the_last_end_while_moves_are_on_their_way() {
    let (mut watched, watch) = watched();
    watched.begin();
    assert!(watched.counts().is_none());
    watch.cut(Instant::now(), EVERY);
    watched.begin();
    watched.end(true, || None);
    for moving in [true, false] {
        let Span::Ended(ended) = watched.span else {
            panic!("a watched pass or poll ends: {:?}", watched.span);
        };
        watched.begin();
        assert_eq!(watched.span, Span::Since(ended));
        watched.end(false, || None);
        watched.polled(moving);
    }
    assert_eq!(watched.span, Span::Quiet);
    watched.begin();
    assert!(watched.counts().is_some());
}
