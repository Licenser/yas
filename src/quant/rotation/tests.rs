use super::{Kernel, TURNED, kernel_in, portable};
use crate::instructions::Runnable;
use proptest::array::{uniform4, uniform32};
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// Every kernel rotates to the same bits, so a model answers alike on every CPU.
    #[test]
    fn kernels_rotate_alike(runs in vec(uniform32(uniform4(-1e3_f32..1e3)), 1..4)) {
        let runs: Vec<[f32; TURNED]> = (runs.iter()).map(|run| *run.as_flattened().as_array().unwrap()).collect();
        let by = |kernel: Kernel| {
            let mut runs = runs.clone();
            kernel(&mut runs);
            runs.concat().into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        for on in Runnable::all() {
            if let Some(kernel) = kernel_in(*on) {
                prop_assert_eq!(by(kernel), by(portable), "{}", on.set());
            }
        }
    }
}
