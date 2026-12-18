use super::{ALONE, BLOCK, Heap, SLACK, SPAN_ALIGN, span};
use proptest::prelude::*;

/// A step of a heap's use: a span of so many bytes, or the giving back of a live span.
#[derive(Clone, Debug)]
enum Step {
    Take(usize),
    Give(prop::sample::Index),
}

fn steps() -> impl Strategy<Value = Vec<Step>> {
    let step = prop_oneof![
        (1..4 * ALONE).prop_map(Step::Take),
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
                    next += 2 * BLOCK as u64;
                    heap.grow(next, *bytes)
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

/// A heap that keeps large allocations of `sizes`, given back in turn, at their addresses and with
/// the bytes they hold.
fn given_back(sizes: impl IntoIterator<Item = usize>) -> (Heap, Spans) {
    let mut heap = Heap::default();
    let addresses = (1..).map(|n| n << 40);
    let given: Spans = (addresses.zip(sizes))
        .map(|(at, size)| (heap.grow(at, size), span(size)))
        .collect();
    for &(at, size) in &given {
        heap.give(at, size);
    }
    (heap, given)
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
            let held = heap.held().any(|(block, size)| {
                block <= at && at + span(bytes) as u64 <= block + size as u64
            });
            prop_assert!(held, "a span at {at:#x} outside the blocks held");
            let freed = released.iter().any(|&(block, size)| {
                block <= at && at < block + size as u64
            });
            prop_assert!(!freed, "a span at {at:#x} in a released block");
        }
    }

    /// Once every span is back and the large allocations are shed, one whole block stays and the rest
    /// went back to OpenCL: the heap keeps one spare and no more.
    #[test]
    fn spans_given_back_leave_one_whole_block(steps in steps()) {
        let (mut heap, live, mut released) = run(&steps);
        for (at, bytes) in live {
            released.extend(heap.give(at, bytes));
        }
        let total = |heap: &Heap| heap.held().map(|(_, size)| size).sum::<usize>();
        prop_assert_eq!(heap.unused(), total(&heap));
        heap.shed(usize::MAX);
        prop_assert!(heap.held().count() <= 1, "{:?}", heap);
        prop_assert_eq!(heap.unused(), total(&heap));
    }

    /// A large allocation given back serves the next of about its size, the smallest that fits, so
    /// that passes alike take none from the driver and little memory lies unused.
    #[test]
    fn large_allocations_serve_the_next_of_about_their_size(
        kept in prop::collection::btree_set(1..64_usize, 1..8),
        bytes in ALONE..8 * ALONE,
    ) {
        let sizes = kept.iter().map(|n| ALONE + n * (ALONE / 8));
        let (mut heap, _) = given_back(sizes.clone());
        let fitting = sizes.filter(|size| (size - size / SLACK..=*size).contains(&span(bytes)));
        let taken = heap.take(bytes).map(|at| heap.large[&at]);
        prop_assert_eq!(taken, fitting.min());
    }

    /// Large allocations make way for others the longest kept first, and only as many as needed.
    #[test]
    fn the_longest_kept_make_way_first(
        sizes in prop::collection::vec(ALONE..4 * ALONE, 1..8),
        bytes in 0..16 * ALONE,
    ) {
        let (mut heap, given) = given_back(sizes);
        let shed = heap.shed(bytes);
        prop_assert!(given.starts_with(&shed), "{shed:?} of {given:?}");
        let total = |of: &[(u64, usize)]| of.iter().map(|&(_, size)| size).sum::<usize>();
        prop_assert!(total(&shed) >= bytes || shed.len() == given.len());
        prop_assert!(shed.split_last().is_none_or(|(_, before)| total(before) < bytes));
    }
}
