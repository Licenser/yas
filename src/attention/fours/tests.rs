use super::SCALED;
use super::fixture::kept;
use crate::deepseek41::fixture::Reference;
use proptest::prelude::*;

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|v| v.to_bits()).collect()
}

/// The model was trained on keys rounded so: every bit counts, a zero's sign too.
#[test]
fn rows_round_as_the_reference() {
    let reference = Reference::open("ops.gguf");
    let row = reference.floats("fp4_fine.input");
    assert_eq!(
        bits(&kept(&row)),
        bits(&reference.floats("fp4_fine.output"))
    );
}

proptest! {
    /// Each value becomes the nearest of its group's sixteen, whatever the group's size: within half a
    /// step of 2, the widest, of a scale that is itself within a sixteenth.
    #[test]
    fn values_stay_near_in_groups_of_every_size(
        groups in prop::collection::vec((prop::collection::vec(-1.0_f32..1.0, SCALED), -4_i32..11), 1..9)
    ) {
        let groups: Vec<Vec<f32>> = (groups.into_iter())
            .map(|(values, power)| values.iter().map(|v| v * 2.0_f32.powi(power)).collect())
            .collect();
        let mut row = groups.concat();
        row.resize(row.len().next_multiple_of(32), 0.0);
        for (values, kept) in row.chunks(SCALED).zip(kept(&row).chunks(SCALED)) {
            let largest = values.iter().fold(6.0_f32 / 512.0, |most, v| most.max(v.abs()));
            for (value, kept) in values.iter().zip(kept) {
                prop_assert!((value - kept).abs() <= largest * 0.34, "{value} as {kept} of {largest}");
                prop_assert!(kept.is_sign_negative() == value.is_sign_negative());
            }
        }
    }
}
