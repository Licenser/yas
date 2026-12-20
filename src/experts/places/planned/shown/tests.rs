use super::{Log, PlanCount, StepCount};
use crate::gpu::Ordinal;
use serde_json::json;
use std::time::Duration;
use yas_plan::live::{HOST, pool_of};
use yas_plan::plan::{Action, Entry, Expiry, Item, Moment, Plan, Target, Transition};
use yas_plan::units::{self, Bytes, ExpertIndex, LaneId, Layer, Layers};

/// The plan, the moves before it and the waits are told by the rows of the layers and the cards' ordinals.
#[test]
fn moves_and_waits_are_told_by_rows_and_ordinals() {
    let expert = |layer, index| units::ExpertId {
        layer: Layer(layer),
        index: ExpertIndex(index),
    };
    let comes = Action {
        target: Target::Held {
            pool: pool_of(1),
            lane: LaneId(0),
            place: Bytes(8),
        },
        gate: Moment::end(Layer(0)),
        expiry: Expiry::next(Moment::start(Layer(1))),
    };
    let leaves = |pool| Action {
        target: Target::Dropped { pool },
        gate: Moment::FIRST,
        expiry: Expiry::within(Moment::start(Layer(1))),
    };
    let entry = |expert, steps| Entry { expert, steps };
    let entries = vec![entry(expert(1, 7), vec![leaves(pool_of(1)), comes])];
    let plan = Plan::new(Layers(2), entries);
    let mut log = Log {
        steps: StepCount(5),
        plans: PlanCount(2),
        once: Transition {
            moves: vec![entry(expert(0, 4), vec![leaves(HOST)])],
        },
        ..Log::default()
    };
    let millis = Duration::from_millis;
    log.waited(Item::Head, millis(1), None);
    let first = Some((expert(0, 4), leaves(HOST)));
    log.waited(Item::Layer(Layer(1)), millis(2), first);
    log.waited(
        Item::Layer(Layer(1)),
        millis(3),
        Some((expert(1, 7), comes)),
    );

    let told = log.told(&plan, &[3, 6], &[Ordinal(1), Ordinal(0)]);
    let by = |cycles| json!({"cycles": cycles, "moment": {"item": {"layer": 6}, "edge": "start"}});
    let first = json!({"item": "begin", "edge": "start"});
    let came = json!({
        "row": 6, "expert": 7, "way": "to", "gpu": 0,
        "after": {"item": {"layer": 3}, "edge": "end"}, "by": by(1),
    });
    let expected = json!({
        "steps": 5,
        "plans": 2,
        "every_step": [
            {"row": 6, "expert": 7, "way": "from", "gpu": 0, "after": first, "by": by(0)},
            came,
        ],
        "once": [{"row": 3, "expert": 4, "way": "from", "gpu": null, "after": first, "by": by(0)}],
        "waits": [
            {"part": {"layer": 6}, "steps": 2, "milliseconds": 5.0, "for": came},
            {"part": "head", "steps": 1, "milliseconds": 1.0, "for": null},
        ],
    });
    assert_eq!(serde_json::to_value(told).unwrap(), expected);
}
