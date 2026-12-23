use super::{LoadProgress, Past};
use crate::gpu::{Bytes, Ordinal};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Speeds are those since the look a second ago, each side's its own, with the GPUs in the order asked for, and the
/// time left goes by all looks since what is to be read is known, once that is a second.
#[test]
fn a_look_tells_the_speeds_of_the_last_second() {
    let progress = Arc::new(LoadProgress::default());
    let mut past = Past::of(Arc::clone(&progress));
    let start = Instant::now();
    let after = |quarters| start + quarters * Duration::from_millis(250);
    assert_eq!(past.look(after(0)), None);
    let (one, other) = (Ordinal(1), Ordinal(0));
    progress.onto(vec![one, other]);
    let to = |bytes| [(one, Bytes(bytes))];
    progress.expect(Bytes(10_000), Bytes(2_000), to(8_000));
    let load = past.look(after(1)).unwrap();
    assert_eq!(
        load.cards
            .iter()
            .map(|(number, _)| *number)
            .collect::<Vec<_>>(),
        [1, 0]
    );
    let mut speeds = Vec::new();
    let mut left = Vec::new();
    for look in 2..10 {
        // Reads stop after the fifth look.
        if look < 6 {
            progress.read(Bytes(500));
            progress.in_memory(Bytes(100));
            progress.on_gpus(to(400));
        }
        let load = past.look(after(look)).unwrap();
        assert_eq!(load.cards[1].1.rate, None);
        left.push(load.left.map(|left| left.0));
        let sides = [load.read, load.memory, load.cards[0].1];
        speeds.push(sides.map(|side| side.rate.map_or(0.0, |rate| rate.0)));
    }
    assert_eq!(speeds[3], [2000.0, 400.0, 1600.0]);
    assert_eq!(speeds[5], [1000.0, 200.0, 800.0]);
    assert_eq!(speeds[7], [0.0; 3]);
    // 8000 bytes are left after the fifth look, 2000 having come since the first.
    assert_eq!(left[..3], [None; 3]);
    assert_eq!(left[3..], [4.0, 5.0, 6.0, 7.0, 8.0].map(Some));
}

/// What has all come has no speed any more, while the rest still comes.
#[test]
fn a_side_that_has_all_its_weights_has_no_speed() {
    let progress = Arc::new(LoadProgress::default());
    let mut past = Past::of(Arc::clone(&progress));
    let start = Instant::now();
    progress.onto(vec![Ordinal(0)]);
    progress.expect(Bytes(300), Bytes(100), [(Ordinal(0), Bytes(200))]);
    past.look(start);
    progress.read(Bytes(200));
    progress.in_memory(Bytes(100));
    progress.on_gpus([(Ordinal(0), Bytes(100))]);
    let load = past.look(start + Duration::from_millis(500)).unwrap();
    let rates = [load.read, load.memory, load.cards[0].1].map(|side| side.rate.map(|rate| rate.0));
    assert_eq!(rates, [Some(400.0), None, Some(200.0)]);
}
