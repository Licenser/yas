use super::{Price, Product};
use crate::gpu::Bytes;
use crate::model_files::NumberFormat;
use proptest::prelude::*;
use std::time::Duration;

proptest! {
    /// A price through two times gives both back, and what lies between them takes a time between them.
    #[test]
    fn a_price_goes_through_both_times(start in 1_u64..100, more in 1_u64..10_000, half in 1_usize..1 << 30) {
        let (few, many) = (Bytes(1 << 20), Bytes((1 << 20) + 2 * half));
        let times = [start, start + more].map(Duration::from_micros);
        let price = Price::through([(few, times[0]), (many, times[1])]);
        let near = |one: Duration, other: Duration| one.abs_diff(other) < Duration::from_micros(1);
        // A time that grows faster than its bytes leaves nothing for the start.
        if price.start > 0.0 {
            prop_assert!(near(price.takes(1, few), times[0]));
            prop_assert!(near(price.takes(1, many), times[1]));
        }
        let between = price.takes(1, Bytes(few.0 + half));
        prop_assert!(between >= price.takes(1, few) && between <= price.takes(1, many));
        prop_assert!(price.takes(2, many) >= price.takes(1, many));
    }
}

/// A product goes by a name of its own in the settings.
#[test]
fn products_differ_by_name() {
    let picked = |hidden, dim| Product::Picked {
        kind: NumberFormat::Q4_K,
        hidden,
        dim,
    };
    let all = [
        Product::Dense(NumberFormat::Q4_K),
        Product::Dense(NumberFormat::Q5_K),
        picked(1536, 6144),
        picked(6144, 1536),
    ];
    let names: std::collections::BTreeSet<_> = all.iter().map(ToString::to_string).collect();
    assert_eq!(names.len(), all.len());
}
