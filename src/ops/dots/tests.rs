use super::kernel_in;
use crate::instructions::Runnable;
use crate::ops::dot;
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// Every kernel gives each vector the bits of its product alone, whatever their length and their count.
    #[test]
    fn vectors_at_once_give_what_each_gives_alone(
        len in 0_usize..100,
        count in 0_usize..20,
        values in vec(-4.0_f32..4.0, 100 * 21),
    ) {
        let (x, others) = values[..len * (count + 1)].split_at(len);
        let bits = |products: &[f32]| products.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let alone: Vec<f32> = (0..count).map(|at| dot(x, &others[at * len..][..len])).collect();
        for on in Runnable::all() {
            if let Some(kernel) = kernel_in(*on) {
                let mut got = vec![f32::NAN; count];
                kernel(x, others, &mut got);
                prop_assert_eq!(bits(&got), bits(&alone), "{}", on.set());
            }
        }
    }
}
