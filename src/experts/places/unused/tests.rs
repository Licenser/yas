use super::{Part, Places, Reading, Unused, first_to_last, time};
use crate::experts::fixture::{Laid, MEMORY, layer_in};
use crate::experts::places::Settings;
use crate::experts::places::tests::{assert_near, layer, lend, loaded, one_card, span, tokens};
use crate::gpu::Bytes;
use crate::stats::ExpertCount;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

/// A job that comes during a read does not wait for it: the engine gets its thread back at once, however
/// long the read takes, which then stops and leaves no time.
#[test]
fn a_job_does_not_wait_for_a_read_under_way() {
    let places = Places::new(None, Settings::default()).unwrap();
    let (tell, took) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let mut unused = Unused {
        woken: true,
        reading: Some(Reading {
            experts: ExpertCount(1),
            bytes: Bytes(1),
            took,
            stop: Arc::clone(&stop),
        }),
        ..Unused::default()
    };
    assert!(unused.slice(&places).unwrap());
    unused.give_way();
    assert!(stop.load(Ordering::Relaxed));
    assert!(tell.send(Ok(Duration::ZERO)).is_err());
    assert!(!unused.slice(&places).unwrap());
    assert!(places.state().reads.held().is_empty());
}

/// Once told to stop, the threads read no further part: one past its file's end, which fails otherwise.
#[test]
fn reads_stop_between_parts() {
    let path = PathBuf::from(file!());
    let past = [Part {
        path,
        at: 1 << 40,
        len: 1,
    }];
    let read = time(&past, &AtomicBool::new(false));
    assert_eq!(read.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    assert!(time(&past, &AtomicBool::new(true)).is_ok());
}

/// Reads at once take from the first one's start to the last one's end, whichever threads those are.
#[test]
fn reads_at_once_take_from_the_first_start_to_the_last_end() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let reads = [(at(5), at(20)), (at(2), at(9)), (at(3), at(30))];
    assert_eq!(first_to_last(&reads), Duration::from_millis(28));
    assert_eq!(first_to_last(&[]), Duration::ZERO);
}

/// The ways of an expert to and from a card are timed by one in the memory lent to it, where it has no place of
/// its own for any, and the outputs stay the same.
#[test]
fn a_card_that_runs_lent_experts_alone_is_timed_both_ways() {
    let mut rng = StdRng::seed_from_u64(73);
    let (file, x) = (layer(74), tokens(2, &mut rng));
    let host = Laid::new(
        file,
        layer_in(file, 2, 0.0),
        [],
        Settings::default(),
        |_| MEMORY,
    );
    let want = host.run(&x);
    for [card, _] in one_card() {
        let laid = loaded(file, [card], 0, None);
        lend(&laid, card, Bytes(2 * span(file).0));
        let began = Instant::now();
        laid.places.state().made = began;
        laid.places.time_links().unwrap();
        {
            let link = &laid.places.state().cards[0].link;
            assert!(link.up.prices.timed_since(began) && link.down.prices.any());
        }
        assert_near(&laid.run(&x), &want, "a step after the copies");
    }
}
