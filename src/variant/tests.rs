use super::{Variant, alternating};
use proptest::prelude::*;

proptest! {
    /// Each pair runs A once and B once, and starts with the version the pair before ended with.
    #[test]
    fn each_pair_runs_both_versions_starting_where_the_last_pair_ended(pairs in 0_usize..32) {
        let order: Vec<Variant> = alternating(pairs).collect();
        prop_assert_eq!(order.len(), 2 * pairs);
        for pair in order.chunks(2) {
            prop_assert_ne!(pair[0], pair[1]);
        }
        prop_assert_eq!(order.first().copied().unwrap_or(Variant::A), Variant::A);
        for between in order.chunks(2).collect::<Vec<_>>().windows(2) {
            prop_assert_eq!(between[0][1], between[1][0]);
        }
    }
}
