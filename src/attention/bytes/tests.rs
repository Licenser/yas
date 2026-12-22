use super::{SCALED, head_bytes, read, write};
use proptest::prelude::*;

/// `head` written in 8 bits and read back.
fn kept(head: &[f32]) -> Vec<f32> {
    let mut bytes = vec![0; head_bytes(head.len())];
    write(head, &mut bytes);
    let mut out = vec![0.0; head.len()];
    read(&bytes, &mut out);
    out
}

proptest! {
    /// Attention's error comes from the rows it reads, so each value has to stay within half a level of its own
    /// group, whatever the groups beside it hold; a scale in f16 adds a 2,048th of the largest at most.
    #[test]
    fn a_value_stays_within_half_a_level_of_its_group(
        groups in prop::collection::vec((prop::collection::vec(-1.0_f32..1.0, SCALED), -6_i32..7), 1..9)
    ) {
        let head: Vec<f32> = (groups.iter())
            .flat_map(|(values, power)| values.iter().map(|v| v * 2.0_f32.powi(*power)))
            .collect();
        for (values, kept) in head.chunks(SCALED).zip(kept(&head).chunks(SCALED)) {
            let largest = values.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
            let most = largest * (0.5 / 127.0 + 1.0 / 2048.0) + 2.0_f32.powi(-18);
            for (value, kept) in values.iter().zip(kept) {
                prop_assert!((value - kept).abs() <= most, "{value} as {kept}, {most} apart at most");
            }
        }
    }

    /// A conversation saved and read again is written once more: that changes nothing further.
    #[test]
    fn a_head_read_back_is_written_the_same(head in prop::collection::vec(-8.0_f32..8.0, 2 * SCALED)) {
        let once = kept(&head);
        prop_assert_eq!(kept(&once), once);
    }
}

/// A group of zeros has no level to scale by, and stays zero beside one that has.
#[test]
fn zeros_stay_zero() {
    let head = [[0.0; SCALED], [3.0; SCALED]].concat();
    let kept = kept(&head);
    assert_eq!(kept[..SCALED], head[..SCALED]);
    assert!(kept[SCALED..].iter().all(|v| (v - 3.0).abs() < 2e-3));
}
