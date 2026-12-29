use super::told_left;
use std::time::Duration;

/// The time left covers all runs, and is told in minutes, from an hour on in hours too.
#[test]
fn the_time_left_is_told_in_hours_and_minutes() {
    let told = |seconds, runs| told_left(Duration::from_secs(seconds), runs);
    assert_eq!(told(10, 1), "1 min");
    assert_eq!(told(83, 40), "56 min");
    assert_eq!(told(83, 52), "1 h 12 min");
}
