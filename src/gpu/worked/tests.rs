use super::{Sums, Worked};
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
