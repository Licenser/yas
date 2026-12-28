use super::Pictured;
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// A pass's runs hold each of its tokens once, in order and as long as they can be, and tell the
    /// picture's tokens from the others, also of its last tokens alone.
    #[test]
    fn runs_tell_a_pictures_tokens_from_the_others(
        pictured in vec(any::<bool>(), 1..40),
        first in 0_usize..40,
    ) {
        let picture = TokenId(7);
        let tokens: Vec<TokenId> =
            (0..).zip(&pictured).map(|(i, &its)| if its { picture } else { TokenId(100 + i) }).collect();
        let all = Pictured::among(&tokens, Some(picture));
        let first = first % tokens.len();
        for (some, want) in [(all.clone(), &pictured[..]), (all.since(first), &pictured[first..])] {
            let runs: Vec<_> = some.runs(want.len()).collect();
            let told = runs.iter().flat_map(|(run, its)| run.clone().map(move |place| (place, *its)));
            prop_assert!(told.eq(want.iter().copied().enumerate()), "{:?}", runs);
            prop_assert!(runs.windows(2).all(|two| two[0].1 != two[1].1), "{:?}", runs);
            prop_assert!((0..want.len()).all(|place| some.holds(place) == want[place]));
            prop_assert_eq!(some.is_empty(), !want.contains(&true));
        }
        prop_assert!(Pictured::among(&tokens, None).is_empty());
    }
}
