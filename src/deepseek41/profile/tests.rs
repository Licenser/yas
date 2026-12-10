use super::{Profile, ProfileError};
use crate::deepseek41::moe::ExpertId;
use proptest::collection::vec;
use proptest::prelude::*;

/// `picks` as a profile's bytes.
fn bytes(picks: &[u32]) -> Vec<u8> {
    picks.iter().flat_map(|picks| picks.to_le_bytes()).collect()
}

/// An expert's share is its picks over its layer's.
#[test]
fn shares_are_picks_over_the_layers() {
    let profile = Profile::from_bytes(&bytes(&[1, 3, 0, 0, 2, 6]), 2).unwrap();
    assert_eq!(profile.share(0, ExpertId(1)), 0.75);
    assert_eq!(profile.share(2, ExpertId(0)), 0.25);
    // A layer without picks, a layer past the profile and an expert past its layer share nothing.
    assert_eq!(profile.share(1, ExpertId(0)), 0.0);
    assert_eq!(profile.share(3, ExpertId(0)), 0.0);
    assert_eq!(profile.share(0, ExpertId(2)), 0.0);
}

#[test]
fn bytes_of_part_of_a_layer_are_refused() {
    for (len, experts) in [(7, 2), (12, 2), (8, 0)] {
        assert!(
            matches!(
                Profile::from_bytes(&vec![0; len], experts),
                Err(ProfileError::Shape { .. })
            ),
            "{len} bytes of {experts} experts"
        );
    }
}

/// Layers of `1..8` experts, each with picks, however many.
fn layers() -> impl Strategy<Value = (usize, Vec<u32>)> {
    (1_usize..8, 1_usize..4)
        .prop_flat_map(|(experts, layers)| (Just(experts), vec(1_u32..=u32::MAX, experts * layers)))
}

proptest! {
    /// The shares of a layer's experts add up to one.
    #[test]
    fn a_layers_shares_add_up_to_one((experts, picks) in layers()) {
        let profile = Profile::from_bytes(&bytes(&picks), experts).unwrap();
        for layer in 0..picks.len() / experts {
            let sum: f64 = (0..experts).map(|e| profile.share(layer, ExpertId(e))).sum();
            prop_assert!((sum - 1.0).abs() < 1e-9, "layer {layer}: {sum}");
        }
    }
}
