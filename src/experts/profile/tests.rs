use super::{Profile, ProfileError, REMEMBERED};
use crate::experts::{ExpertId, Picks};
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

/// A profile fits a model whose layers it counts, alone or with those of the drafter beside it, and
/// while no drafter is known, with fewer more than the model has.
#[test]
fn a_profile_fits_the_layers_of_its_model() {
    let fits = |found: usize, beside| {
        let profile = Profile::from_bytes(&bytes(&vec![1; 2 * found]), 2).unwrap();
        profile.fits(4, beside).map_err(|unfit| unfit.to_string())
    };
    for found in 0..=9 {
        let known = fits(found, Some(2));
        assert_eq!(known.is_ok(), found == 4 || found == 6, "{found} layers");
        let unknown = fits(found, None);
        assert_eq!(unknown.is_ok(), (4..8).contains(&found), "{found} layers");
    }
    let alone = "it counts 3 layers where the model has 4, so it is of another model";
    assert_eq!(fits(3, Some(0)).unwrap_err(), alone);
    let beside =
        "it counts 5 layers where the model has 4 and its drafter 2, so it is of another model";
    assert_eq!(fits(5, Some(2)).unwrap_err(), beside);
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

/// Picks are added to their layer's experts, in a profile that grows to hold the layer.
#[test]
fn picks_are_added_to_their_layers_counts() {
    let mut profile = Profile::from_bytes(&bytes(&[1, 3]), 2).unwrap();
    profile.add(0, &[Picks(2), Picks(0)]);
    profile.add(2, &[Picks(1), Picks(4)]);
    let added = Profile::from_bytes(&bytes(&[3, 3, 0, 0, 1, 4]), 2).unwrap();
    assert_eq!(profile, added);
}

/// A layer of fewer experts than the model's, as a drafter's, fills the first counts of its row.
#[test]
fn a_layer_of_fewer_experts_fills_the_start_of_its_row() {
    let mut profile = Profile::from_bytes(&bytes(&[1, 2, 3, 4, 5, 6]), 3).unwrap();
    profile.add(2, &[Picks(7)]);
    profile.add(1, &[Picks(1), Picks(2)]);
    assert_eq!(profile.picks, [1, 2, 3, 5, 7, 6, 7, 0, 0]);
}

proptest! {
    /// A widened profile has every share it had, and counts the picks of a layer of as many experts whole.
    #[test]
    fn a_widened_profile_counts_a_layer_of_more_experts(
        (experts, picks) in layers(),
        wide in 1_usize..12,
        added in vec(1_u32..1000, 1..12),
    ) {
        let profile = Profile::from_bytes(&bytes(&picks), experts).unwrap();
        let mut widened = profile.clone().widened(wide);
        let layers = profile.layers();
        prop_assert_eq!(widened.layers(), layers);
        for (layer, id) in (0..layers).flat_map(|layer| (0..12).map(move |id| (layer, id))) {
            let share = |of: &Profile| of.share(layer, ExpertId(id)).to_bits();
            prop_assert_eq!(share(&widened), share(&profile));
        }
        let added = &added[..added.len().min(wide)];
        widened.add(layers, &added.iter().copied().map(Picks).collect::<Vec<_>>());
        let all: u32 = added.iter().sum();
        for (id, picks) in added.iter().enumerate() {
            let share = widened.share(layers, ExpertId(id));
            prop_assert!((share - f64::from(*picks) / f64::from(all)).abs() < 1e-12);
        }
    }
}

/// A count, small or as large as it gets.
fn count() -> impl Strategy<Value = u32> {
    prop_oneof![0_u32..1024, any::<u32>()]
}

/// The most picks a layer may keep: a few, or any count.
fn bound() -> impl Strategy<Value = u32> {
    prop_oneof![0_u32..8, count()]
}

/// Layers of `1..8` experts, each with a count.
fn counted_layers() -> impl Strategy<Value = (usize, Vec<u32>)> {
    (1_usize..8, 1_usize..4)
        .prop_flat_map(|(experts, layers)| (Just(experts), vec(count(), experts * layers)))
}

/// Fails unless `after` is `before` halved as often as it takes to sum to at most `most`: its
/// order kept, nothing lost within `most`, and more than half of `most` left past it.
fn halved_to(before: &[u64], after: &[u32], most: u64) -> Result<(), TestCaseError> {
    let after: Vec<u64> = after.iter().copied().map(u64::from).collect();
    let (was, is): (u64, u64) = (before.iter().sum(), after.iter().sum());
    prop_assert!(is <= most, "{is} picks left of at most {most}");
    if was <= most {
        prop_assert_eq!(&after[..], before);
    } else {
        let experts = before.len() as u64;
        prop_assert!(
            2 * is + experts > most,
            "{is} picks left of {was}, at most {most}"
        );
    }
    for (a, b) in (0..before.len()).flat_map(|a| (0..before.len()).map(move |b| (a, b))) {
        prop_assert!(
            before[a] < before[b] || after[a] >= after[b],
            "experts {a} and {b}"
        );
    }
    Ok(())
}

proptest! {
    /// A layer keeps the picks added to it while they sum to what it remembers and halves them
    /// past that; the other layers keep theirs.
    #[test]
    fn a_layer_halves_its_counts_past_what_it_remembers(
        (experts, counts) in counted_layers(),
        added in vec(count(), 8),
        layer in 0_usize..4,
    ) {
        let layer = layer % (counts.len() / experts);
        let mut profile = Profile::from_bytes(&bytes(&counts), experts).unwrap();
        let added: Vec<Picks> = added[..experts].iter().copied().map(Picks).collect();
        profile.add(layer, &added);
        let layers = counts.chunks_exact(experts).zip(profile.picks.chunks_exact(experts));
        for (l, (before, after)) in layers.enumerate() {
            if l == layer {
                let sum = |(count, added): (&u32, &Picks)| u64::from(*count) + u64::from(added.0);
                let sums: Vec<u64> = before.iter().zip(&added).map(sum).collect();
                halved_to(&sums, after, u64::from(REMEMBERED.0))?;
            } else {
                prop_assert_eq!(before, after, "layer {}", l);
            }
        }
    }

    /// Within a bound, each layer's counts are halved until they sum to at most it.
    #[test]
    fn layers_are_halved_to_within_a_bound((experts, counts) in counted_layers(), most in bound()) {
        let profile = Profile::from_bytes(&bytes(&counts), experts).unwrap().within(Picks(most));
        for (before, after) in counts.chunks_exact(experts).zip(profile.picks.chunks_exact(experts)) {
            let before: Vec<u64> = before.iter().copied().map(u64::from).collect();
            halved_to(&before, after, u64::from(most))?;
        }
    }
}
