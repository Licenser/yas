use super::{Profile, ProfileError, Recording};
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

/// A recording writes the picks its file held when it was opened with the picks since added, so
/// a profile grows over the runs that record to it.
#[test]
fn a_recording_adds_to_the_profile_at_its_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile.bin");
    let read = || Profile::from_bytes(&std::fs::read(&path).unwrap(), 2).unwrap();
    let since = Profile::from_bytes(&bytes(&[1, 0, 2, 5]), 2).unwrap();
    Recording::open(&path, 2, 2).write(&since).unwrap();
    assert_eq!(read(), since);
    let again = Recording::open(&path, 2, 2);
    again.write(&since).unwrap();
    assert_eq!(read().to_bytes(), bytes(&[2, 0, 4, 10]));
    // Each write holds the picks before and the picks since, however often it is written.
    again.write(&since).unwrap();
    assert_eq!(read().to_bytes(), bytes(&[2, 0, 4, 10]));
}

/// A file that is no profile of the model's layers and experts is recorded over.
#[test]
fn a_recording_starts_anew_over_another_models_profile() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile.bin");
    let since = Profile::from_bytes(&bytes(&[1, 0, 2, 5]), 2).unwrap();
    for other in [bytes(&[9; 6]), vec![1, 2, 3]] {
        std::fs::write(&path, other).unwrap();
        Recording::open(&path, 2, 2).write(&since).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), since.to_bytes());
    }
}

/// Layers of `1..8` experts, each with picks, however many.
fn layers() -> impl Strategy<Value = (usize, Vec<u32>)> {
    (1_usize..8, 1_usize..4)
        .prop_flat_map(|(experts, layers)| (Just(experts), vec(1_u32..=u32::MAX, experts * layers)))
}

proptest! {
    /// A profile's bytes read back as the profile: what one run records, the next places by.
    #[test]
    fn bytes_read_back_as_the_profile((experts, picks) in layers()) {
        let profile = Profile::from_bytes(&bytes(&picks), experts).unwrap();
        prop_assert_eq!(Profile::from_bytes(&profile.to_bytes(), experts).unwrap(), profile);
    }

    /// Each pick counted adds one to its expert's count in its layer, whatever the order, and a
    /// layer or expert past the profile's counts nothing.
    #[test]
    fn counted_picks_add_up(
        experts in 1_usize..8,
        layers in 1_usize..4,
        picked in vec((0_usize..5, 0_usize..9), 0..64),
    ) {
        let mut profile = Profile::empty(layers, experts);
        let mut expected = vec![0_u32; layers * experts];
        for &(layer, expert) in &picked {
            profile.count(layer, ExpertId(expert));
            if layer < layers && expert < experts {
                expected[layer * experts + expert] += 1;
            }
        }
        prop_assert_eq!(profile.to_bytes(), bytes(&expected));
    }

    /// Adding a profile of the same layers and experts adds each count; one of another shape is
    /// refused and leaves the counts as they were.
    #[test]
    fn profiles_add_count_by_count((experts, picks) in layers(), more in vec(0_u32..1000, 0..32)) {
        let mut profile = Profile::from_bytes(&bytes(&picks), experts).unwrap();
        let other: Vec<u32> = (0..picks.len()).map(|i| more.get(i).copied().unwrap_or(7)).collect();
        prop_assert!(profile.add(&Profile::from_bytes(&bytes(&other), experts).unwrap()));
        let sums: Vec<u32> = picks.iter().zip(&other).map(|(a, b)| a.saturating_add(*b)).collect();
        prop_assert_eq!(profile.to_bytes(), bytes(&sums));
        prop_assert!(!profile.add(&Profile::empty(picks.len() / experts + 1, experts)));
        prop_assert_eq!(profile.to_bytes(), bytes(&sums));
    }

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
