use super::Holes;
use crate::gpu::{Bytes, SPAN_ALIGN};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;
use std::ops::Range;

/// What to do to the holes: take some bytes, give back a taken range, or cut a piece out of a
/// hole, the pieces chosen by index.
#[derive(Clone, Debug)]
enum Step {
    Take(usize),
    Give(Index),
    Cut(Index, Index, Index),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        (1..8 * SPAN_ALIGN).prop_map(Step::Take),
        any::<Index>().prop_map(Step::Give),
        (any::<Index>(), any::<Index>(), any::<Index>()).prop_map(|(h, a, b)| Step::Cut(h, a, b)),
    ]
}

/// The runs of free units in `free`, as byte ranges.
fn runs(free: &[bool]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (unit, _) in free.iter().enumerate().filter(|(_, free)| **free) {
        let at = unit * SPAN_ALIGN;
        match runs.last_mut() {
            Some(run) if run.end == at => run.end = at + SPAN_ALIGN,
            _ => runs.push(at..at + SPAN_ALIGN),
        }
    }
    runs
}

proptest! {
    /// Holes match a map of the arena's units free and taken through any steps: a take gets the
    /// shortest hole that holds its bytes rounded up to the alignment, from its start, or none when
    /// no hole does; a give frees its range and a cut takes its own; holes never touch, so all given
    /// back is one hole; the largest and the free bytes are those of the map.
    #[test]
    fn holes_follow_the_arenas_free_units(units in 1_usize..48, steps in vec(step(), 0..60)) {
        let mut holes = Holes::new(Bytes(units * SPAN_ALIGN));
        let mut free = vec![true; units];
        let mut taken: Vec<Range<usize>> = Vec::new();
        for step in steps {
            let before = runs(&free);
            match step {
                Step::Take(bytes) => {
                    let len = bytes.next_multiple_of(SPAN_ALIGN);
                    let shortest = before.iter().filter(|run| run.len() >= len).map(Range::len).min();
                    let got = holes.take(Bytes(bytes));
                    prop_assert_eq!(got.is_some(), shortest.is_some());
                    if let Some(range) = got {
                        prop_assert_eq!(range.len(), len);
                        prop_assert!(range.start.is_multiple_of(SPAN_ALIGN));
                        let hole = before.iter().find(|run| run.start == range.start);
                        prop_assert_eq!(hole.map(Range::len), shortest);
                        free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(false);
                        taken.push(range);
                    }
                }
                Step::Give(i) if !taken.is_empty() => {
                    let range = taken.swap_remove(i.index(taken.len()));
                    free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(true);
                    holes.give(range);
                }
                Step::Cut(h, a, b) if !before.is_empty() => {
                    let hole = &before[h.index(before.len())];
                    let units = hole.len() / SPAN_ALIGN;
                    let (a, b) = (a.index(units + 1), b.index(units + 1));
                    let range = hole.start + a.min(b) * SPAN_ALIGN..hole.start + a.max(b) * SPAN_ALIGN;
                    free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(false);
                    holes.cut(range.clone());
                    taken.push(range);
                }
                Step::Give(_) | Step::Cut(..) => {}
            }
            let after = runs(&free);
            let got: Vec<Range<usize>> = holes.ends.iter().map(|(&start, &end)| start..end).collect();
            prop_assert_eq!(&got, &after);
            let largest = after.iter().map(Range::len).max().unwrap_or(0);
            prop_assert_eq!(holes.largest(), Bytes(largest));
            prop_assert_eq!(holes.free(), Bytes(free.iter().filter(|f| **f).count() * SPAN_ALIGN));
        }
        for range in taken {
            holes.give(range);
        }
        let all: Vec<Range<usize>> = holes.ends.iter().map(|(&start, &end)| start..end).collect();
        prop_assert_eq!(all, vec![0..units * SPAN_ALIGN]);
    }
}
