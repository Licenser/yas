use super::held;
use crate::gpu::clocks::Reason;

/// The reasons that hold in `bits`, and those that the GPU tells of, where it knows those in `known`.
fn told(bits: Option<u64>, known: u64) -> (Vec<Reason>, usize) {
    let held = held(bits, known);
    let holding = Reason::ALL.into_iter().zip(held);
    let holding = holding.filter_map(|(reason, held)| (held == Some(true)).then_some(reason));
    (holding.collect(), held.iter().flatten().count())
}

/// The bits are those of `nvmlClocksEventReasons` in NVIDIA's `nvml.h`, and one that the GPU does not know, or that it
/// cannot tell at the moment, is unknown and not off.
#[test]
fn bits_tell_the_reasons_that_hold() {
    let all = Reason::ALL.len();
    assert_eq!(told(Some(0x4), u64::MAX), (vec![Reason::PowerLimit], all));
    assert_eq!(told(Some(0x20), u64::MAX), (vec![Reason::Heat], all));
    let slow = vec![Reason::HeatSlowdown, Reason::Slowdown];
    assert_eq!(told(Some(0x48), u64::MAX), (slow, all));
    let named = vec![Reason::PowerBrake, Reason::BoardLimit, Reason::Reliability];
    assert_eq!(told(Some(0x680), u64::MAX), (named, all));
    let rare = vec![
        Reason::ClocksSet,
        Reason::SyncBoost,
        Reason::Display,
        Reason::Idle,
    ];
    assert_eq!(told(Some(0x113), u64::MAX), (rare, all));
    assert_eq!(told(Some(0), u64::MAX), (vec![], all));
    assert_eq!(told(Some(0x24), 0x4), (vec![Reason::PowerLimit], 1));
    assert_eq!(told(None, u64::MAX), (vec![], 0));
}
