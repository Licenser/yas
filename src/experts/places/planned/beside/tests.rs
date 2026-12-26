use super::{Beside, Unplanned};

/// A planner told to rest counts as planning, takes no ask, and then answers that no expert moves.
#[test]
fn a_planner_told_to_rest_answers_that_no_expert_moves() {
    let (mut planner, asks, _answers) = Beside::listening();
    planner.rest();
    planner.ask(|| unreachable!("it plans already"));
    assert!(planner.planning());
    assert!(planner.hear().is_none());
    assert!(planner.answer().is_none());
    assert!(!planner.planning());
    assert!(asks.try_recv().is_err());
}

/// A reason is news once while it lasts, and again once it changed or a plan came between.
#[test]
fn a_lasting_reason_is_told_once() {
    let mut unplanned = Unplanned::default();
    assert!(unplanned.changed(&"layer 0"));
    assert!(!unplanned.changed(&"layer 0"));
    assert!(unplanned.changed(&"layer 1"));
    assert!(!unplanned.changed(&"layer 1"));
    unplanned.ended();
    assert!(unplanned.changed(&"layer 1"));
}
