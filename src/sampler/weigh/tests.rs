use super::{kernel_in, one};
use crate::instructions::Runnable;
use proptest::collection::vec;
use proptest::prelude::*;

/// Logits at most at the maximum 0, among them ones that weigh nothing and ones that are no number.
fn logits() -> impl Strategy<Value = Vec<f32>> {
    let logit = prop_oneof![
        8 => -120.0_f32..=0.0,
        2 => -1e-3_f32..=0.0,
        1 => Just(0.0),
        1 => Just(f32::NEG_INFINITY),
        1 => Just(f32::NAN),
        1 => Just(f32::MIN),
    ];
    vec(logit, 0..200)
}

proptest! {
    /// A seed draws the same token however many tokens are weighed at once, so each weight has the bits it has alone,
    /// and the ids stay.
    #[test]
    fn many_tokens_weigh_what_each_does_alone(logits in logits(), temperature in 0.05_f32..=2.0) {
        for on in Runnable::all() {
            let Some(kernel) = kernel_in(*on) else {
                continue;
            };
            let mut candidates: Vec<(f32, u32)> = logits.iter().copied().zip(0..).collect();
            kernel(&mut candidates, 0.0, temperature);
            let bits = candidates.iter().map(|&(weight, id)| (weight.to_bits(), id));
            let alone = logits.iter().map(|&logit| one(logit, 0.0, temperature).to_bits()).zip(0..);
            prop_assert!(bits.eq(alone), "{}", on.set());
        }
    }
}
