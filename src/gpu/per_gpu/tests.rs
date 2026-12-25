use super::PerGpu;
use crate::gpu::Ordinal;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::convert::Infallible;

proptest! {
    /// Each GPU gets the value made for it, however the GPUs take turns to ask, and has one made for it once.
    #[test]
    fn each_gpu_has_its_own(asks in prop::collection::vec(0..5_usize, 1..40)) {
        let values = PerGpu::default();
        let mut made = Vec::new();
        for &gpu in &asks {
            let value = values.get(Ordinal(gpu), || {
                made.push(gpu);
                Ok::<_, Infallible>(gpu)
            });
            prop_assert_eq!(value, Ok(&gpu));
        }
        let asked: BTreeSet<usize> = asks.iter().copied().collect();
        prop_assert_eq!(made.len(), asked.len());
        prop_assert_eq!(made.into_iter().collect::<BTreeSet<_>>(), asked);
    }
}

/// A value that cannot be made leaves the GPU without one, and the next ask makes it.
#[test]
fn a_failure_is_not_kept() {
    let values = PerGpu::default();
    assert_eq!(values.get(Ordinal(1), || Err("full")), Err("full"));
    assert_eq!(values.get(Ordinal(1), || Ok::<_, &str>(7)), Ok(&7));
}
