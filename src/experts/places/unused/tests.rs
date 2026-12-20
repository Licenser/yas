use super::{Part, Places, Reading, Unused, time};
use crate::experts::places::Settings;
use crate::gpu::Bytes;
use crate::stats::ExpertCount;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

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
