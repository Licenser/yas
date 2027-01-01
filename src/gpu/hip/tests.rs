use super::{Locked, TARGETS};
use crate::gpu::{Api, Architecture, GpuError, own_with_stand_ins};
use crate::kernels::{rdna3, rdna4};

/// Every target that the build has code for names its architecture, an RDNA 4 card's only where both modules have it;
/// other targets are refused by name.
#[test]
fn targets_name_the_architecture_that_was_built() {
    for (target, architecture) in TARGETS {
        let built = rdna3::TARGETS.contains(&target)
            && (architecture == Architecture::Rdna3 || rdna4::TARGETS.contains(&target));
        let found = Architecture::of_target(target).ok();
        assert_eq!(found, built.then_some((architecture, target)), "{target}");
    }
    for target in ["gfx1030", "gfx90a", ""] {
        let refused = Architecture::of_target(target);
        assert!(matches!(refused, Err(GpuError::Target(name)) if name == target));
    }
}

/// Memory counts as locked from its first byte to its last, until it is let go.
#[test]
fn memory_is_locked_between_its_ends() {
    let (at, bytes) = (1 << 60, 4096);
    let locked = Locked::of(at, bytes);
    let holds = |offsets: [usize; 2]| offsets.map(|offset| Locked::holds(at + offset));
    assert_eq!(holds([0, bytes - 1]), [true; 2]);
    assert_eq!(holds([bytes, 2 * bytes]), [false; 2]);
    assert!(!Locked::holds(at - 1));
    drop(locked);
    assert_eq!(holds([0, bytes - 1]), [false; 2]);
}

/// Work that reads what another queue writes, and work that writes what another reads, run after it: each of many copies
/// between two queues carries the values of the one before.
#[test]
fn queues_wait_for_each_others_memory() {
    for gpu in own_with_stand_ins().filter(|gpu| matches!(gpu.api, Api::Hip(_))) {
        let values: Vec<u32> = (0..1 << 20).collect();
        let mut here = gpu.upload(&values).unwrap();
        let mut there = gpu.upload(&vec![0; values.len()]).unwrap();
        for _ in 0..20 {
            (gpu.copies.copy(&here.slice(..), &mut there.slice_mut(..))).unwrap();
            (gpu.stream.copy(&there.slice(..), &mut here.slice_mut(..))).unwrap();
        }
        assert!(here.to_vec().unwrap() == values, "the values as they were");
    }
}
