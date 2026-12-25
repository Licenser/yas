use super::{TURNED, kernel, portable};
use proptest::array::{uniform4, uniform32};
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// Every kernel rotates to the same bits, so a model answers alike on every CPU.
    #[test]
    fn kernels_rotate_alike(runs in vec(uniform32(uniform4(-1e3_f32..1e3)), 1..4)) {
        let runs: Vec<[f32; TURNED]> = (runs.iter()).map(|run| *run.as_flattened().as_array().unwrap()).collect();
        let [want, got] = [portable, kernel()].map(|kernel| {
            let mut runs = runs.clone();
            kernel(&mut runs);
            runs.concat().into_iter().map(f32::to_bits).collect::<Vec<_>>()
        });
        prop_assert_eq!(got, want);
    }
}
