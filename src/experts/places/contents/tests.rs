use super::{Contents, contents};
use crate::gpu::Bytes;
use crate::stats::ExpertCount;
use proptest::collection::vec;
use proptest::prelude::*;

/// What a place holds with `copies` copies among it and `bytes` bytes in all.
fn of(copies: usize, bytes: usize) -> Contents {
    Contents {
        copies: ExpertCount(copies),
        bytes: Bytes(bytes),
    }
}

/// An expert is a copy in every place but its fastest and takes its bytes in each, on disk only where no place holds it.
#[test]
fn an_expert_is_a_copy_behind_its_fastest_place() {
    let experts = [
        (1, [true, false, false]),
        (10, [true, false, true]),
        (100, [false, true, true]),
        (1000, [false, false, true]),
        (10_000, [false, false, false]),
    ];
    let experts = experts.map(|(bytes, lies)| (Bytes(bytes), lies.into_iter()));
    let want = [of(0, 11), of(0, 100), of(2, 1110), of(0, 10_000)];
    assert_eq!(contents(3, experts.into_iter()), want);
}

proptest! {
    /// Every expert has one fastest place, so the experts and the copies together are all that lies anywhere, and the
    /// bytes are those of all that lies there.
    #[test]
    fn copies_and_experts_are_all_that_lies_anywhere(
        experts in vec((1..1000usize, vec(any::<bool>(), 3)), 0..40),
    ) {
        let told = contents(3, experts.iter().map(|(bytes, lies)| (Bytes(*bytes), lies.iter().copied())));
        let lying = |lies: &[bool]| lies.iter().filter(|here| **here).count().max(1);
        let all: usize = experts.iter().map(|(_, lies)| lying(lies)).sum();
        let bytes: usize = experts.iter().map(|(bytes, lies)| bytes * lying(lies)).sum();
        prop_assert_eq!(told.iter().map(|held| held.copies.0).sum::<usize>() + experts.len(), all);
        prop_assert_eq!(told.iter().map(|held| held.bytes.0).sum::<usize>(), bytes);
    }
}
