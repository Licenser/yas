use super::*;

/// Places of sizes 1 and 2 that hold experts of these heats, the coldest last, each numbered by its heat.
fn places(free: [u32; 2], twice: [&[u64]; 2], alone: [&[u64]; 2]) -> Places {
    let held = |sizes: [&[u64]; 2]| {
        let held = |&heat: &u64| Held {
            heat: Some(heat),
            expert: heat as u32,
        };
        let held = sizes.map(|heats| heats.iter().map(held).collect());
        held.to_vec()
    };
    Places {
        bytes: vec![1, 2],
        free: free.to_vec(),
        twice: held(twice),
        alone: held(alone),
        alone_bytes: vec![1, 2],
    }
}

fn waiting(all: &[(u64, u64)]) -> Vec<Waiting> {
    let all = all.iter().map(|&(bytes, heat)| Waiting { bytes, heat });
    all.collect()
}

fn given(moves: &[Move]) -> Vec<(usize, Place)> {
    moves.iter().map(|one| (one.waiting, one.place)).collect()
}

#[test]
fn free_places_go_first_then_swaps_then_those_that_wait() {
    let places = places([1, 0], [&[4], &[]], [&[], &[6, 3]]);
    let waiting = waiting(&[(1, 9), (1, 8), (1, 7), (1, 5)]);
    let moves = moves(&places, &waiting, 8, |_, _| true, |_, _| true);
    let expected = [
        (0, Place::Free { size: 0 }),
        (1, Place::Swap { size: 0, at: 0 }),
        (2, Place::Wait { size: 1, at: 1 }),
    ];
    assert_eq!(given(&moves), expected);
}

#[test]
fn only_colder_experts_in_places_large_enough_make_way() {
    let places = places([0, 0], [&[1], &[5]], [&[], &[]]);
    let waiting = waiting(&[(2, 5), (2, 6)]);
    let moves = moves(&places, &waiting, 8, |_, _| true, |_, _| true);
    assert_eq!(given(&moves), [(1, Place::Swap { size: 1, at: 0 })]);
}

#[test]
fn what_does_not_pay_leaves_the_place_to_the_next() {
    let places = places([0, 0], [&[1], &[]], [&[], &[]]);
    let waiting = waiting(&[(1, 9), (1, 8)]);
    let pays = |one: usize, over: Option<u32>| one != 0 || over.is_none();
    let moves = moves(&places, &waiting, 8, pays, |_, _| true);
    assert_eq!(given(&moves), [(1, Place::Swap { size: 0, at: 0 })]);
}

#[test]
fn moves_end_where_the_time_does() {
    let places = places([3, 0], [&[], &[]], [&[], &[]]);
    let waiting = waiting(&[(1, 9), (1, 8), (1, 7)]);
    let moves = moves(
        &places,
        &waiting,
        8,
        |_, _| true,
        |moves, _| moves.len() < 2,
    );
    assert_eq!(moves.len(), 2);
}

#[test]
fn one_without_a_use_for_a_place_hides_no_other() {
    let places = places([0, 0], [&[1], &[8]], [&[], &[]]);
    let waiting = waiting(&[(2, 7), (1, 5)]);
    let moves = moves(&places, &waiting, 1, |_, _| true, |_, _| true);
    assert_eq!(given(&moves), [(1, Place::Swap { size: 0, at: 0 })]);
}

#[test]
fn those_that_wait_hide_none_that_goes_at_once() {
    let places = places([0, 0], [&[1], &[]], [&[], &[6]]);
    let waiting = waiting(&[(1, 5), (2, 9), (2, 7)]);
    let moves = moves(&places, &waiting, 1, |_, _| true, |_, _| true);
    let expected = [
        (1, Place::Wait { size: 1, at: 0 }),
        (0, Place::Swap { size: 0, at: 0 }),
    ];
    assert_eq!(given(&moves), expected);
}

#[test]
fn one_that_has_to_come_back_goes_where_it_pays_and_not_only_the_coldest() {
    let places = places([0, 0], [&[], &[]], [&[4], &[3]]);
    let waiting = waiting(&[(1, 9)]);
    let moves = moves(&places, &waiting, 8, |_, over| over != Some(3), |_, _| true);
    assert_eq!(given(&moves), [(0, Place::Wait { size: 0, at: 0 })]);
}
