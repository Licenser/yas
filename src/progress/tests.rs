use super::{LoadProgress, ReadSpeed};
use crate::stats::BytesPerSecond;

/// A read of `bytes` a second by `readers` at once.
fn read(readers: usize, bytes: f64) -> ReadSpeed {
    ReadSpeed {
        readers,
        speed: BytesPerSecond(bytes),
    }
}

/// The speeds of the load's reads are those the latest read found of each number of readers, the
/// fewest first.
#[test]
fn each_number_of_readers_has_the_latest_speed_found() {
    let progress = LoadProgress::default();
    assert_eq!(progress.reads(), []);
    progress.read_at([read(4, 3.0), read(1, 1.0)]);
    progress.read_at([read(2, 2.0), read(4, 5.0)]);
    progress.read_at([]);
    assert_eq!(progress.reads(), [read(1, 1.0), read(2, 2.0), read(4, 5.0)]);
}
