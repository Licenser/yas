use super::{Basics, Kernels, ring};
use crate::gpu::{Own, own_ada, own_with_stand_ins};
use proptest::prelude::*;
use std::collections::BTreeSet;

proptest! {
    /// A walk from the first place comes by every place once before it is back.
    #[test]
    fn a_ring_goes_round_all_places(places in 1_usize..200, apart in 1_usize..5) {
        let next = ring(places, apart);
        let mut seen = BTreeSet::new();
        let mut at = 0_usize;
        while seen.insert(at) {
            prop_assert!(at.is_multiple_of(apart), "a place's start");
            at = next[at * 4] as usize;
        }
        prop_assert_eq!((at, seen.len()), (0, places));
    }
}

/// Every speed is measured, each time as a number above zero, and no instruction is run more often than a multiprocessor
/// starts one, as it would seem where a compiler left some out.
#[test]
fn a_card_tells_its_speeds() {
    let measured = |gpu: &Own| Kernels::of(gpu.architecture()).is_ok();
    for gpu in own_with_stand_ins().filter(measured) {
        let mut speeds = Vec::new();
        let basics = Basics::new(&gpu).unwrap();
        basics.measure(4 << 20, |speed| speeds.push(speed)).unwrap();
        let of: BTreeSet<_> = speeds.iter().map(|speed| speed.of).collect();
        assert!(of.len() >= 8, "{of:?}");
        for speed in speeds {
            let real = |x: &f64| x.is_finite() && *x > 0.0;
            assert!(
                !speed.each.is_empty() && speed.each.iter().all(real),
                "{speed:?}"
            );
            let counted = speed.of == "instructions of a warp";
            assert!(
                !counted || speed.each.iter().all(|&x| x <= 4.0),
                "{speed:?}"
            );
        }
    }
}

/// Ada's products of 8-bit floats are counted beside the instructions that it shares with Ampere.
#[test]
fn ada_counts_its_own_products() {
    let Some(gpu) = own_ada() else {
        return;
    };
    let mut counted = BTreeSet::new();
    let basics = Basics::new(gpu).unwrap();
    basics
        .instructions(&mut |speed| {
            counted.insert(speed.by);
        })
        .unwrap();
    assert_eq!(counted.len(), basics.kernels.instructions.len());
    assert!(counted.contains("multiplies_fp8"), "{counted:?}");
}
