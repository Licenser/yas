use super::{
    Celsius, During, HeldBy, Megahertz, Ordinal, Reading, Reason, Share, Values, Watch, Watts,
    renewed,
};
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::ops::Range;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// What the tests' milliseconds count from.
static BEGAN: LazyLock<Instant> = LazyLock::new(Instant::now);

fn at(milliseconds: u64) -> Instant {
    *BEGAN + Duration::from_millis(milliseconds)
}

fn span(milliseconds: Range<u64>) -> Range<Instant> {
    at(milliseconds.start)..at(milliseconds.end)
}

/// What a GPU told at `milliseconds`, 5 after it was asked before, whose clocks its power limit holds down where it is
/// `limited`, and nothing else does.
fn reading(milliseconds: u64, sm: u32, watts: f64, limited: bool) -> Reading {
    Reading {
        after: at(milliseconds - 5),
        at: at(milliseconds),
        power: Some(Watts(watts)),
        values: Values {
            sm: Some(Megahertz(sm)),
            memory: Some(Megahertz(7251)),
            temperature: Some(Celsius(u32::try_from(milliseconds / 10).unwrap())),
            held: Reason::ALL.map(|reason| Some(limited && reason == Reason::PowerLimit)),
        },
    }
}

fn json_of(during: &During) -> Value {
    serde_json::to_value(during).unwrap()
}

/// A reading tells of the time since the one before it, so the first of a span only starts what the others tell, and
/// what was read before the span or after it counts for nothing.
#[test]
fn a_span_has_the_values_of_its_own_time() {
    let readings = [
        reading(100, 1000, 50.0, true),
        reading(200, 1100, 60.0, true),
        reading(300, 1740, 290.0, false),
        reading(400, 1500, 310.0, true),
        reading(500, 900, 20.0, true),
    ];
    let told = json!({
        "samples": 2, "sm_mhz": 1620, "least_sm_mhz": 1500, "memory_mhz": 7251, "watts": 300.0, "celsius": 40,
        "held_by": {"power_limit": 0.5},
    });
    assert_eq!(json_of(&During::of(&readings, span(150..450))), told);
    // At 190 the GPU may have renewed its values before the span began.
    let narrow = During::of(&readings, span(196..450));
    assert_eq!((narrow.samples, narrow.sm), (1, Some(Megahertz(1500))));
}

/// A span that ends before the GPU told twice of it has no values, and says so.
#[test]
fn a_short_span_has_no_values() {
    let none = json!({
        "samples": 0, "sm_mhz": null, "least_sm_mhz": null, "memory_mhz": null, "watts": null, "celsius": null,
        "held_by": null,
    });
    let readings = [100, 200, 300].map(|at| reading(at, 1740, 250.0, false));
    for short in [110..130, 110..210, 10..150, 400..900, 200..200] {
        assert_eq!(json_of(&During::of(&readings, span(short))), none);
    }
    assert_eq!(json_of(&During::of(&[], span(0..1000))), none);
}

/// What a GPU does not tell is null beside what it tells, and a reason that did not hold the clocks is left out.
#[test]
fn what_is_not_told_is_null_and_not_zero() {
    let mut readings = [100, 200].map(|at| reading(at, 1740, 250.0, false));
    assert_eq!(
        json_of(&During::of(&readings, span(0..300)))["held_by"],
        json!({})
    );
    for reading in &mut readings {
        reading.power = None;
        reading.values.held[Reason::Heat as usize] = None;
    }
    let told = json_of(&During::of(&readings, span(0..300)));
    assert_eq!(told["samples"], 1);
    assert_eq!(told["watts"], Value::Null);
    assert_eq!(told["held_by"], json!({"heat": null}));
    for reading in &mut readings {
        reading.values = Values::default();
    }
    let told = json_of(&During::of(&readings, span(0..300)));
    assert_eq!(
        (&told["sm_mhz"], &told["held_by"]),
        (&Value::Null, &Value::Null)
    );
}

/// The bounds of a GPU that nobody asks are null, and no thread is there to ask it.
#[test]
fn a_gpu_unasked_has_null_limits() {
    let watch = Watch::on(&[]);
    assert!(watch.asking.is_none());
    let none = json!({
        "most_sm_mhz": null, "most_memory_mhz": null, "power_limit_watts": null, "default_power_limit_watts": null,
    });
    assert_eq!(
        serde_json::to_value(watch.limits(Ordinal(0))).unwrap(),
        none
    );
}

/// The names of the reasons in the file.
#[test]
fn reasons_are_told_in_words() {
    let words = Reason::ALL.map(|reason| serde_json::to_value(reason).unwrap());
    let told = [
        "power_limit",
        "heat",
        "heat_slowdown",
        "power_brake",
        "slowdown",
        "board_limit",
        "reliability",
        "clocks_set",
        "sync_boost",
        "display",
        "idle",
    ];
    assert_eq!(words, told);
    assert!(
        (0..)
            .zip(Reason::ALL)
            .all(|(at, reason)| reason as usize == at)
    );
}

/// Values count as renewed once the power differs, or where a GPU tells none, once the drivers have surely renewed
/// them.
#[test]
fn values_are_renewed_with_the_power() {
    let (soon, late) = (Duration::from_millis(5), Duration::from_millis(100));
    let watts = |watts| Some(Watts(watts));
    assert!(renewed(watts(250.0), watts(250.1), soon));
    assert!(!renewed(watts(250.0), watts(250.0), late));
    assert!(!renewed(None, None, soon));
    assert!(renewed(None, None, late));
    assert!(renewed(None, watts(250.0), soon));
}

proptest! {
    /// Whatever a GPU tells, a span's values lie between those read in it, its shares are of a whole, and they are the
    /// same whatever was read outside of it.
    #[test]
    fn values_are_of_the_span_alone(
        told in vec((6_u64..200, 0_u32..3000, 0.0..600.0, any::<bool>()), 0..40),
        start in 0_u64..4000,
        length in 0_u64..4000,
    ) {
        let mut time = 5;
        let readings: Vec<_> = (told.into_iter())
            .map(|(pause, sm, watts, limited)| {
                time += pause;
                reading(time, sm, watts, limited)
            })
            .collect();
        let within = span(start..start + length);
        let during = During::of(&readings, within.clone());
        let inside: Vec<_> = (readings.iter().copied())
            .filter(|of| of.after >= within.start && of.at <= within.end)
            .collect();
        prop_assert_eq!(&during, &During::of(&inside, within));
        prop_assert_eq!(during.samples, inside.len().saturating_sub(1));
        prop_assert_eq!(during.sm.is_some(), during.samples > 0);
        let counted: Vec<_> = inside.iter().skip(1).filter_map(|of| of.values.sm).collect();
        prop_assert_eq!(during.least_sm, counted.iter().min().copied());
        prop_assert!(during.sm <= counted.iter().max().copied() && during.sm >= during.least_sm);
        for share in during.held_by.iter().flat_map(HeldBy::values) {
            prop_assert!(share.is_some_and(|Share(of)| of > 0.0 && of <= 1.0), "{share:?}");
        }
    }
}
