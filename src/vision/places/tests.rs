use super::in_tokens;
use crate::vision::patches::{Patches, places};
use proptest::prelude::*;

/// A picture of `rows` by `columns` patches.
fn of(rows: usize, columns: usize) -> Patches {
    Patches {
        rows,
        columns,
        bytes: Vec::new(),
    }
}

proptest! {
    /// Every patch stands once, at its place within its token, and the places that lie beyond the picture hold none.
    #[test]
    fn patches_stand_at_their_places_in_tokens(rows in 1_usize..12, columns in 1_usize..12, merge in 1_usize..5) {
        let order: Vec<_> = places(rows, columns, merge).collect();
        let beyond = |side: usize| side.next_multiple_of(merge);
        let whole = places(beyond(rows), beyond(columns), merge);
        let want: Vec<Option<usize>> =
            whole.map(|place| order.iter().position(|&own| own == place)).collect();
        let held = in_tokens(&of(rows, columns), merge);
        prop_assert_eq!(held.is_none(), want.iter().all(Option::is_some));
        if let Some(held) = held {
            prop_assert_eq!(held, want);
        }
    }
}
