use super::{Sums, Timings, Worked};
use crate::gpu::Bytes;
use crate::stats::Milliseconds;
use std::time::Duration;

/// Work of one name counts together, the name that took the longest comes first, and what was given is gone.
#[test]
fn work_is_summed_by_name_and_given_once() {
    let mut sums = Sums::default();
    for (name, bytes, micros) in [(c"add", 8, 500), (c"route", 0, 2000), (c"add", 24, 1000)] {
        sums.add(name, bytes, Duration::from_micros(micros));
    }
    let worked = |name: &str, count, bytes, milliseconds| Worked {
        name: name.to_owned(),
        count,
        bytes: Bytes(bytes),
        milliseconds: Milliseconds(milliseconds),
    };
    assert_eq!(
        sums.take(),
        [worked("route", 1, 0, 2.0), worked("add", 2, 32, 1.5)]
    );
    assert_eq!(sums.take(), []);
}

/// Work asked to be timed amid a capture is timed from the capture's end on.
#[test]
fn nothing_is_timed_within_a_capture() {
    let timings = Timings::default();
    timings.capture(true);
    timings.want(true);
    assert!(!timings.on());
    timings.capture(false);
    assert!(timings.on());
}
