use super::Shown;
use crate::gpu::{Bytes, Ordinal};
use crate::progress::{Phase, Snapshot, Tally};
use proptest::prelude::*;
use serde_json::Value;

/// A tally of up to a TiB, with no more done than its total, often at either end.
fn tally() -> impl Strategy<Value = Tally> {
    prop_oneof![Just(0), 1..=1usize << 40]
        .prop_flat_map(|total| (prop_oneof![Just(0), Just(total), 0..=total], Just(total)))
        .prop_map(|(done, total)| Tally {
            done: Bytes(done),
            total: Bytes(total),
        })
}

proptest! {
    /// A side shows once the load has bytes to place there; its bar is empty before the first
    /// byte, full only once every byte is placed, and never past either end.
    #[test]
    fn a_side_shows_the_share_placed(memory in tally(), gpus in tally(), tables in tally()) {
        let snapshot = Snapshot {
            phase: Phase::Reading,
            cards: Vec::new(),
            read: Tally::default(),
            memory,
            gpus: [(Ordinal(0), gpus)].into(),
            tables,
        };
        let shown = serde_json::to_value(Shown::from(snapshot)).unwrap();
        for (side, tally) in [("memory", memory), ("gpus", gpus), ("tables", tables)] {
            if tally.total.0 == 0 {
                prop_assert_eq!(&shown[side], &Value::Null);
                continue;
            }
            let fraction = shown[side]["fraction"].as_f64().unwrap();
            prop_assert!((0.0..=1.0).contains(&fraction), "{fraction}");
            prop_assert_eq!(fraction > 0.0, tally.done.0 > 0);
            prop_assert_eq!(fraction < 1.0, tally.done < tally.total);
        }
    }
}
