use super::{COPIED, median, speed};

#[test]
fn a_speed_is_of_the_time_in_the_middle() {
    let seconds = median(vec![0.5, 0.004, 0.003, 0.002, 0.001]);
    let bytes = f64::from(u32::try_from(COPIED).unwrap());
    assert!((speed(seconds).0 - bytes / 0.003).abs() < 1.0);
}
