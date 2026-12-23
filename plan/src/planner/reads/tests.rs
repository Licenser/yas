use super::*;

/// A read of the first layer needs the one free place for its expert on the disk: no expert of its own takes it, nor of the layer near it,
/// but one of the layer further away does, whose places the read may take.
#[test]
fn a_place_that_a_read_needs_goes_only_to_layers_it_may_take_it_from() {
    let layout = Layout {
        places: vec![(1, 2)],
        bytes: vec![1; 3],
        near: vec![vec![0, 1], vec![0, 1, 2], vec![1, 2]],
    };
    let (memory, card) = (Lies::Memory(0), Lies::Card);
    let lies = vec![vec![Lies::Disk; 2], vec![card; 2], vec![card; 2]];
    let mut reads = Reads::new(&layout, lies);
    let goes = |layer, index, to| Goes { layer, index, to };
    reads.note(goes(0, 0, memory));
    assert!(!reads.keeps(&layout, goes(1, 0, memory), None));
    assert!(reads.keeps(&layout, goes(2, 0, memory), None));
    assert!(reads.keeps(&layout, goes(0, 1, memory), None));
    let gone = goes(0, 0, Lies::Disk);
    assert!(!reads.keeps(&layout, goes(1, 0, memory), Some(gone)));
}
