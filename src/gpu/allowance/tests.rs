use super::Allowance;
use crate::gpu::{Bytes, Memory};
use proptest::prelude::*;
use std::cell::Cell;

/// The MiB of a GPU.
const TOTAL: usize = 11_000;

/// The GPU's memory with `taken` MiB of it taken.
fn memory(taken: usize) -> Memory {
    let [free, total] = [TOTAL - taken, TOTAL].map(Bytes::mib);
    Memory { free, total }
}

/// yas uses all but the set amount, its buffers and what CUDA takes for them together, whatever other programs use, as
/// long as the GPU has it.
#[test]
fn yas_uses_all_but_the_set_amount_whatever_others_use() {
    let allowance = Allowance::all_but(Bytes::mib(1_000));
    for (others, beside, held) in [
        (0, 300, 0),
        (400, 300, 0),
        (1_000, 300, 5_000),
        (400, 550, 5_000),
        (0, 550, 9_450),
    ] {
        let own = || Some(Bytes::mib(beside + held));
        let free = allowance.free(memory(others + beside + held), Bytes::mib(held), own);
        assert_eq!(
            free,
            Bytes::mib(TOTAL - 1_000 - beside - held),
            "{others}, {beside}, {held}"
        );
    }
}

/// Where nothing tells what yas uses in all, its buffers alone are held to the cap, whatever else is used.
#[test]
fn buffers_alone_count_where_yass_own_is_unknown() {
    let allowance = Allowance::all_but(Bytes::mib(1_000));
    for (used, held) in [(700, 100), (5_700, 5_100), (6_100, 5_100)] {
        let free = allowance.free(memory(used), Bytes::mib(held), || None);
        assert_eq!(free, Bytes::mib(TOTAL - 1_000 - held));
    }
}

/// What yas takes is asked again only once what is taken beside its buffers has changed.
#[test]
fn yass_own_is_asked_where_something_changed() {
    let allowance = Allowance::all_but(Bytes::mib(1_000));
    let asked = Cell::new(0);
    for (beside, held, times) in [
        (300, 0, 1),
        (300, 5_000, 1),
        (300, 100, 1),
        (550, 100, 2),
        (550, 200, 2),
    ] {
        let own = || {
            asked.set(asked.get() + 1);
            Some(Bytes::mib(beside + held))
        };
        allowance.free(memory(beside + held), Bytes::mib(held), own);
        assert_eq!(asked.get(), times, "{beside}, {held}");
    }
}

proptest! {
    /// Buffers get all up to the cap, or all that other programs left where that is less, and those beyond it are told.
    #[test]
    fn buffers_get_all_up_to_the_cap(unused in 0..12_000_usize, beside in 0..500_usize, others in 0..10_000_usize) {
        let allowance = Allowance::all_but(Bytes::mib(unused));
        let none = Bytes(0);
        let taken = allowance.free(memory(beside + others), none, || Some(Bytes::mib(beside)));
        let left = TOTAL.saturating_sub(beside + unused.max(others));
        prop_assert_eq!(taken, Bytes::mib(left));
        let own = || Some(Bytes::mib(beside + left));
        let full = memory(beside + others + left);
        prop_assert_eq!(allowance.free(full, taken, own), none);
        prop_assert_eq!(allowance.over(full, taken, none, own), none);
        if unused > 0 && beside + unused <= TOTAL {
            let more = TOTAL - beside - unused + 1;
            let own = || Some(Bytes::mib(beside + more));
            let used = memory(beside + more);
            let over = allowance.over(used, Bytes::mib(more), Bytes::mib(2), own);
            prop_assert_eq!(over, Bytes::mib(3));
        }
    }
}
