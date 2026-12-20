use super::{LoadProgress, ReadSpeed};
use crate::stats::{BytesPerSecond, Speed};
use std::time::Instant;

/// The speeds of the load's reads are those the latest read found of each number of readers, the
/// fewest first.
#[test]
fn each_number_of_readers_has_the_latest_speed_found() {
    let timed = Instant::now();
    let read = |readers, bytes| ReadSpeed {
        readers,
        speed: Speed {
            bytes_per_second: BytesPerSecond(bytes),
            timed,
        },
    };
    let progress = LoadProgress::default();
    assert_eq!(progress.reads(), []);
    progress.read_at([read(4, 3.0), read(1, 1.0)]);
    progress.read_at([read(2, 2.0), read(4, 5.0)]);
    progress.read_at([]);
    assert_eq!(progress.reads(), [read(1, 1.0), read(2, 2.0), read(4, 5.0)]);
}
