use super::DraftTimes;
use std::time::Duration;

/// The first draft takes what the others leave of the time, the others share theirs evenly, and a step that made
/// one draft tells nothing of further ones.
#[test]
fn the_first_draft_is_timed_apart_from_the_others() {
    let ms = Duration::from_millis;
    let mut times = DraftTimes::default();
    for _ in 0..3 {
        times.push(0, ms(9), ms(0));
        times.push(1, ms(4), ms(0));
    }
    assert_eq!(times.took(), None);
    for _ in 0..3 {
        times.push(4, ms(7), ms(3));
    }
    let took = times.took().unwrap();
    let told = [took.first, took.further].map(|took| took.milliseconds.0);
    assert!(
        (told[0] - 4.0).abs() < 1e-9 && (told[1] - 1.0).abs() < 1e-9,
        "{told:?}"
    );
}
