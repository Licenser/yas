use super::order;

/// The runs of two tokens, three heads with two updates each.
#[test]
fn the_runs_of_an_update_come_together() {
    let runs: Vec<u32> = order(3, 2).take(12).collect();
    assert_eq!(runs, [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11]);
}
