use super::{Line, Rate, Timings};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::{Duration, Instant};

/// A speed is as old as the last time that went into it, so that one no work renews grows old.
#[test]
fn a_speed_is_as_old_as_its_last_time() {
    let mut rate = Rate::<1, 5>::default();
    assert!(rate.speed().is_none());
    rate.push(1e-9);
    let before = Instant::now().checked_sub(Duration::from_secs(60));
    rate.last = before;
    let old = rate.speed().unwrap();
    assert_eq!(Some(old.timed), before);
    rate.push(1e-9);
    let renewed = rate.speed().unwrap();
    assert_eq!(renewed.bytes_per_second, old.bytes_per_second);
    assert!(renewed.timed > old.timed);
}

proptest! {
    /// Slow times that are at most half of the latest leave what is typical within the usual ones.
    #[test]
    fn slow_times_up_to_half_do_not_show(
        times in (2_usize..4, 0_usize..2)
            .prop_flat_map(|(slow, more)| (vec(1.0..2.0_f64, slow + more), vec(5.0..100.0_f64, slow)))
            .prop_flat_map(|(usual, slow)| Just([usual, slow].concat()).prop_shuffle()),
    ) {
        let mut timings = Timings::<3, 7>::default();
        for time in &times {
            timings.push(*time);
        }
        let typical = timings.typical().unwrap();
        prop_assert!((1.0..2.0).contains(&typical), "{typical} of {times:?}");
    }

    /// Points on a line that does not fall give that line back.
    #[test]
    fn points_on_a_line_give_it(
        start in -5.0..5.0_f64,
        rise in 0.0..5.0_f64,
        counts in vec(0_u8..100, 2..8),
    ) {
        let points: Vec<_> = (counts.iter().map(|n| f64::from(*n)))
            .map(|n| (n, start + rise * n))
            .collect();
        let line = Line::through(&points);
        if counts.iter().all(|n| *n == counts[0]) {
            prop_assert_eq!(line, None);
        } else {
            let line = line.unwrap();
            prop_assert!((line.start - start).abs() < 1e-6 && (line.rise - rise).abs() < 1e-6, "{line:?}");
        }
    }
}

#[test]
fn only_the_latest_times_count_and_only_once_there_are_enough() {
    let mut timings = Timings::<3, 5>::default();
    let typical = [9.0, 9.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0].map(|time| {
        timings.push(time);
        timings.typical()
    });
    let want = [0.0, 0.0, 9.0, 1.0, 1.0, 1.0, 1.0, 4.0].map(|t| (t > 0.0).then_some(t));
    assert_eq!(typical, want);
}

#[test]
fn times_that_fall_with_the_count_give_a_level_line() {
    let line = Line::through(&[(1.0, 3.0), (3.0, 1.0)]);
    assert_eq!(
        line,
        Some(Line {
            start: 2.0,
            rise: 0.0
        })
    );
}
