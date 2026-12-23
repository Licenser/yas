use super::*;

const MEMORY: Lies = Lies::Memory(0);

/// Two places, and three layers of two experts, of which the first two and the last two are near each other; those of
/// the first lie on the disk alone, the others on a card.
fn layout() -> (Layout, Reads) {
    let layout = Layout {
        places: vec![(1, 2)],
        bytes: vec![1; 3],
        near: vec![vec![0, 1], vec![0, 1, 2], vec![1, 2]],
    };
    let lies = vec![
        vec![Lies::Disk; 2],
        vec![Lies::Card; 2],
        vec![Lies::Card; 2],
    ];
    let reads = Reads::new(&layout, lies);
    (layout, reads)
}

/// The expert `index` of `layer` coming to memory.
fn comes(layer: usize, index: usize) -> Change {
    let came = Goes {
        layer,
        index,
        to: MEMORY,
    };
    Change {
        came,
        went: None,
        first: false,
    }
}

/// A read of the first layer needs both places: no expert of the layer near it takes one, but one of its own does, or of
/// the layer further away, whose places the read may take.
#[test]
fn a_place_that_a_read_needs_goes_only_to_layers_it_may_take_it_from() {
    let (layout, reads) = layout();
    assert!(!reads.keeps(&layout, comes(1, 0)));
    assert!(reads.keeps(&layout, comes(0, 0)));
    assert!(reads.keeps(&layout, comes(2, 0)));
}

/// An expert that comes from the disk makes way for none of the layer near it, as the plan may end before it came.
#[test]
fn no_change_counts_on_another() {
    let (layout, mut reads) = layout();
    reads.take(&layout, comes(0, 0));
    assert!(!reads.keeps(&layout, comes(1, 0)));
}

/// Where memory is full, an expert of the first layer that leaves gives its place to one of the layer near it only where it
/// surely left before that comes.
#[test]
fn a_place_counts_once_its_expert_surely_left() {
    let (layout, _) = layout();
    let lies = vec![vec![MEMORY; 2], vec![Lies::Card; 2], vec![Lies::Card; 2]];
    let reads = Reads::new(&layout, lies);
    let went = Goes {
        layer: 0,
        index: 0,
        to: Lies::Card,
    };
    let change = |first| Change {
        went: Some(went),
        first,
        ..comes(1, 0)
    };
    assert!(reads.keeps(&layout, change(true)));
    assert!(!reads.keeps(&layout, change(false)));
}

/// An expert smaller than others of its layer leaves for the disk only where a read finds it a place that holds those:
/// none that comes from a layer further away takes its small one.
#[test]
fn a_small_place_is_none_for_a_layer_with_larger_experts() {
    let layout = Layout {
        places: vec![(1, 1), (2, 1)],
        bytes: vec![2, 1],
        near: vec![vec![0], vec![1]],
    };
    let reads = |lies| Reads::new(&layout, vec![lies, vec![Lies::Card]]);
    let change = Change {
        went: Some(Goes {
            layer: 0,
            index: 0,
            to: Lies::Disk,
        }),
        first: true,
        ..comes(1, 0)
    };
    assert!(!reads(vec![MEMORY, Lies::Disk]).keeps(&layout, change));
    assert!(reads(vec![MEMORY, Lies::Card]).keeps(&layout, change));
}
