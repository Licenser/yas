use super::{Console, framed};
use crate::gpu::{Bytes, Ordinal};
use crate::progress::{Phase, Snapshot, Tally};
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget};
use proptest::prelude::*;
use std::collections::BTreeMap;

/// A console that draws nowhere.
fn hidden() -> Console {
    Console(MultiProgress::with_draw_target(ProgressDrawTarget::hidden()))
}

/// The snapshots of a load that places `memory` and `gpus` bytes: opening, reading at `steps`
/// thousandths of each side, then locking.
fn load(memory: usize, gpus: usize, steps: &[(u16, u16)]) -> Vec<Snapshot> {
    let at = |total: usize, step: u16| Tally {
        done: Bytes(total * usize::from(step) / 1000),
        total: Bytes(total),
    };
    let (mut to_memory, mut to_gpus): (Vec<u16>, Vec<u16>) = steps.iter().copied().unzip();
    to_memory.sort_unstable();
    to_gpus.sort_unstable();
    let reading = to_memory.into_iter().zip(to_gpus).map(|(m, g)| Snapshot {
        phase: Phase::Reading,
        cards: Vec::new(),
        read: Tally::default(),
        memory: at(memory, m),
        gpus: [(Ordinal(0), at(gpus, g))].into(),
        tables: Tally::default(),
    });
    let opening = Snapshot {
        phase: Phase::Opening,
        cards: Vec::new(),
        read: Tally::default(),
        memory: at(0, 0),
        gpus: BTreeMap::new(),
        tables: Tally::default(),
    };
    let locking = Snapshot {
        phase: Phase::Locking,
        cards: Vec::new(),
        read: Tally::default(),
        memory: at(memory, 1000),
        gpus: [(Ordinal(0), at(gpus, 1000))].into(),
        tables: Tally::default(),
    };
    [opening]
        .into_iter()
        .chain(reading)
        .chain([locking])
        .collect()
}

/// A bar's place and length, as drawn.
fn drawn(bar: Option<&ProgressBar>) -> Option<(u64, Option<u64>)> {
    bar.map(|bar| (bar.position(), bar.length()))
}

/// What a side's bar shows of `tally`: nothing until it has bytes to place.
fn shown(tally: Tally) -> Option<(u64, Option<u64>)> {
    (tally.total.0 > 0).then_some((tally.done.0 as u64, Some(tally.total.0 as u64)))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A frame holds its lines in order, each padded to the width of the frame's edges.
    #[test]
    fn a_frame_fits_its_lines(lines in prop::collection::vec("[ -~é]{0,80}", 1..5)) {
        let framed = framed(&lines);
        let rows: Vec<&str> = framed.lines().collect();
        prop_assert_eq!(rows.len(), lines.len() + 2);
        let width = rows[0].chars().count();
        prop_assert!(rows.iter().all(|row| row.chars().count() == width));
        for (row, line) in rows[1..].iter().zip(&lines) {
            let inside = row.strip_prefix("│  ").and_then(|row| row.strip_suffix("  │"));
            prop_assert_eq!(inside.map(str::trim_end), Some(line.trim_end()));
        }
    }

    /// Each side's bar appears once the load has bytes to place there and then shows how many are
    /// placed, memory's and the GPUs' each apart; the top line names the step the load is at.
    #[test]
    fn the_bars_follow_a_load(
        memory in prop_oneof![Just(0), 1..=1usize << 40],
        gpus in prop_oneof![Just(0), 1..=1usize << 40],
        steps in prop::collection::vec((0..=1000u16, 0..=1000u16), 0..6),
    ) {
        let console = hidden();
        let mut bars = console.load();
        for snapshot in load(memory, gpus, &steps) {
            bars.show(&snapshot);
            prop_assert_eq!(drawn(bars.memory.bar.as_ref()), shown(snapshot.memory));
            prop_assert_eq!(drawn(bars.gpus.bar.as_ref()), shown(snapshot.on_gpus()));
            prop_assert_eq!(bars.step.message(), snapshot.phase.words());
        }
    }
}
