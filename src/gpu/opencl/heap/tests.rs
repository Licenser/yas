use super::{ALONE, BLOCK, Heap, SPAN_ALIGN, span};
use proptest::prelude::*;

/// A step of a heap's use: a span of so many bytes, or the giving back of a live span.
#[derive(Clone, Debug)]
enum Step {
    Take(usize),
    Give(prop::sample::Index),
}

fn steps() -> impl Strategy<Value = Vec<Step>> {
    let step = prop_oneof![
        (1..ALONE).prop_map(Step::Take),
        (1..4 * SPAN_ALIGN).prop_map(Step::Take),
        any::<prop::sample::Index>().prop_map(Step::Give),
    ];
    prop::collection::vec(step, 1..200)
}

/// Spans or blocks, at their addresses and with their bytes.
type Spans = Vec<(u64, usize)>;

/// The heap after `steps`, with blocks taken as it needs them, its live spans and its released
/// blocks.
fn run(steps: &[Step]) -> (Heap, Spans, Spans) {
    let (mut heap, mut live, mut released) = (Heap::default(), Vec::new(), Vec::new());
    let mut next = 1_u64 << 40;
    for step in steps {
        match step {
            Step::Take(bytes) => {
                let at = heap.take(*bytes).unwrap_or_else(|| {
                    heap.add(next, BLOCK);
                    next += 2 * BLOCK as u64;
                    heap.take(*bytes).expect("a span of a whole block")
                });
                live.push((at, *bytes));
            }
            Step::Give(index) if !live.is_empty() => {
                let (at, bytes) = live.swap_remove(index.index(live.len()));
                released.extend(heap.give(at, bytes));
            }
            Step::Give(_) => {}
        }
    }
    (heap, live, released)
}

proptest! {
    /// Live spans lie apart from each other, aligned, within blocks the heap holds: memory goes
    /// to one buffer at a time.
    #[test]
    fn live_spans_lie_apart_within_held_blocks(steps in steps()) {
        let (heap, mut live, released) = run(&steps);
        live.sort_unstable();
        for pair in live.windows(2) {
            prop_assert!(pair[0].0 + span(pair[0].1) as u64 <= pair[1].0, "{pair:?}");
        }
        for &(at, bytes) in &live {
            prop_assert_eq!(at % SPAN_ALIGN as u64, 0);
            let held = heap.blocks().any(|(block, size)| {
                block <= at && at + span(bytes) as u64 <= block + size as u64
            });
            prop_assert!(held, "a span at {at:#x} outside the blocks held");
            let freed = released.iter().any(|&(block, size)| {
                block <= at && at < block + size as u64
            });
            prop_assert!(!freed, "a span at {at:#x} in a released block");
        }
    }

    /// Once every span is back, one whole block stays and the rest went back to OpenCL: the heap
    /// keeps one spare and no more.
    #[test]
    fn spans_given_back_leave_one_whole_block(steps in steps()) {
        let (mut heap, live, mut released) = run(&steps);
        for (at, bytes) in live {
            released.extend(heap.give(at, bytes));
        }
        let held: Vec<_> = heap.blocks().collect();
        prop_assert!(held.len() <= 1, "{held:?}");
        prop_assert_eq!(heap.unused(), held.iter().map(|&(_, size)| size).sum::<usize>());
    }
}
