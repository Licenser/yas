use super::Lying::{Fixed as Own, Lent as Loan};
use super::{Contents, Fixed, Lent, Lying, OnCard, SlotCount, Slots, contents};
use crate::gpu::Bytes;
use crate::stats::ExpertCount;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;

/// Two cards' slots.
const SLOTS: [Slots; 2] = [slots(3, 5000), slots(1, 2000)];

const fn slots(count: usize, bytes: usize) -> Slots {
    Slots {
        count: SlotCount(count),
        bytes: Bytes(bytes),
    }
}

/// A place with `copies` copies among it and `bytes` bytes in all.
fn of(copies: usize, bytes: usize) -> Contents {
    Contents {
        copies: ExpertCount(copies),
        bytes: Bytes(bytes),
        card: None,
    }
}

/// An expert is a copy in every place but its fastest and takes its bytes in each, on disk only where no place holds it;
/// a card tells those in its slots from those in memory lent to it.
#[test]
fn an_expert_is_a_copy_behind_its_fastest_place() {
    let experts = [
        (1, [Some(Own), None, None]),
        (10, [Some(Loan), None, Some(Own)]),
        (100, [None, Some(Own), Some(Own)]),
        (1000, [None, None, Some(Own)]),
        (10_000, [None, None, None]),
    ];
    let experts = experts.map(|(bytes, lies)| (Bytes(bytes), lies.into_iter()));
    let card = |slots, fixed, (lent, bytes)| {
        Some(OnCard {
            fixed: Fixed {
                slots,
                experts: ExpertCount(fixed),
            },
            lent: Lent {
                experts: ExpertCount(lent),
                bytes: Bytes(bytes),
            },
        })
    };
    let first = Contents {
        card: card(SLOTS[0], 1, (1, 10)),
        ..of(0, 11)
    };
    let second = Contents {
        card: card(SLOTS[1], 1, (0, 0)),
        ..of(0, 100)
    };
    let want = [first, second, of(2, 1110), of(0, 10_000)];
    assert_eq!(contents(SLOTS.into_iter(), experts.into_iter()), want);
}

proptest! {
    /// Every expert has one fastest place, so the experts and the copies together are all that lies anywhere, and the
    /// bytes are those of all that lies there; a card's experts lie in its slots or in memory lent to it.
    #[test]
    fn copies_and_experts_are_all_that_lies_anywhere(
        experts in vec((1..1000usize, vec(option::of(prop_oneof![Just(Own), Just(Loan)]), 3)), 0..40),
    ) {
        let lies = experts.iter().map(|(bytes, lies)| (Bytes(*bytes), lies.iter().copied()));
        let told = contents(SLOTS.into_iter(), lies);
        let lying = |lies: &[Option<Lying>]| lies.iter().flatten().count().max(1);
        let all: usize = experts.iter().map(|(_, lies)| lying(lies)).sum();
        let bytes: usize = experts.iter().map(|(bytes, lies)| bytes * lying(lies)).sum();
        prop_assert_eq!(told.iter().map(|place| place.copies.0).sum::<usize>() + experts.len(), all);
        prop_assert_eq!(told.iter().map(|place| place.bytes.0).sum::<usize>(), bytes);
        for (at, slots) in SLOTS.into_iter().enumerate() {
            let card = told[at].card.unwrap();
            let here = experts.iter().filter(|(_, lies)| lies[at].is_some()).count();
            prop_assert_eq!(card.fixed.experts.0 + card.lent.experts.0, here);
            prop_assert_eq!(card.fixed.slots, slots);
        }
    }
}
