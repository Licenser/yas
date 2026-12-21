use super::Watched;
use crate::stats::glados::Watch;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::example::one_card;
use yas_plan::flow::Flows;
use yas_plan::live::HOST;
use yas_plan::scene::Names;

const EVERY: Duration = Duration::from_secs(1);

/// A recorder that tells a watch that knows GLADOS's machine.
fn watched() -> (Watched, Arc<Watch>) {
    let watch = Arc::new(Watch::default());
    let machine = one_card();
    let names = Names::of(&machine);
    watch.machine(Arc::new(machine), names);
    let watched = Watched {
        watch: Some(Arc::clone(&watch)),
        ..Watched::default()
    };
    (watched, watch)
}

/// The scene of the cut a page that asks at `at` is shown.
fn cut(watch: &Watch, at: Instant) -> Value {
    serde_json::to_value(watch.asked(at, EVERY)).unwrap()["scene"].take()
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

/// Passes that begin while a page watches tell it their time and what they counted; a step counts as one,
/// another pass adds its time alone.
#[test]
fn watched_passes_tell_their_time_and_counts_and_steps_count_once() {
    let (mut watched, watch) = watched();
    let start = Instant::now();
    watch.asked(start, EVERY);
    watched.begin();
    watched
        .counts()
        .expect("a pass a page watches counts")
        .dropped(HOST);
    watched.end(true, || None);
    watched.begin();
    watched.end(false, || None);
    assert_eq!(watched.flows, Flows::default());

    let scene = cut(&watch, start + EVERY);
    assert_eq!(scene["steps"], 1);
    assert!(
        scene["steps_per_second"]
            .as_f64()
            .is_some_and(|per| per > 0.0)
    );
    let ram = &scene["components"][usize::from(HOST.0)]["what"];
    assert!(ram["drops"].as_f64().is_some_and(|per| per > 0.0), "{ram}");
}
