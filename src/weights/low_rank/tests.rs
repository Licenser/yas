use super::LowRank;
use crate::gpu::{TILE_COLS, each_architecture};
use proptest::prelude::*;
use proptest::sample::select;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// On a GPU a change of any rank has the fewest whole steps of the tiled kernels that hold it.
    #[test]
    fn a_placed_change_fills_the_steps_of_the_tiled_kernels(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        rank in 1_usize..100,
    ) {
        let (rows, cols) = (3, 32);
        let mut change = LowRank::new(rows, cols, &vec![1.0; rank * cols], &vec![1.0; rows * rank]).unwrap();
        change.place(gpu).unwrap();
        prop_assert!(change.is_on(gpu));
        prop_assert_eq!(change.shape(), (rows, cols));
        prop_assert_eq!(change.down.rows(), change.up.cols());
        prop_assert!(change.up.cols().is_multiple_of(TILE_COLS));
        prop_assert!((rank..rank + TILE_COLS).contains(&change.up.cols()));
    }
}
