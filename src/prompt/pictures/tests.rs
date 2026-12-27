use super::{PictureId, Pictures};
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::prelude::*;
use std::iter;

/// Where a picture starts and ends, and which it is.
type Standing = (usize, usize, u8);

/// The pictures of a prompt, each so many tokens after the one before and of so many tokens, and what
/// stands at each of its positions.
fn placed(runs: &[(usize, usize, u8)]) -> (Pictures, Vec<Option<Standing>>) {
    let (mut pictures, mut stands) = (Pictures::default(), Vec::new());
    for &(gap, len, picture) in runs {
        stands.extend(iter::repeat_n(None, gap));
        let (start, end) = (stands.len(), stands.len() + len);
        stands.extend(iter::repeat_n(Some((start, end, picture)), len));
        pictures.put(
            Position::after(start)..Position::after(end),
            PictureId([picture; 32]),
        );
    }
    stands.resize(40, None);
    (pictures, stands)
}

proptest! {
    /// Prompts whose first tokens are alike share those up to the first that stands for another picture in one
    /// of them, whichever is asked.
    #[test]
    fn prompts_share_tokens_up_to_where_their_pictures_differ(
        // Few pictures at few places, so that prompts often start with the same ones.
        [one, other] in [(); 2].map(|()| vec((0..3_usize, 1..3_usize, 0..2_u8), 0..5)),
        tokens in 0..40_usize,
    ) {
        let ((one, here), (other, there)) = (placed(&one), placed(&other));
        let alike = here.iter().zip(&there).take_while(|(here, there)| here == there).count();
        prop_assert_eq!(one.shared(&other, tokens), alike.min(tokens));
        prop_assert_eq!(other.shared(&one, tokens), alike.min(tokens));
        prop_assert_eq!(one.shared(&one, tokens), tokens);
    }
}
