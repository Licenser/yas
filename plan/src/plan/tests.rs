use super::{Action, Edge, Entry, Expiry, Item, Moment, Plan, PlanError, Target};
use crate::example::{Settings, Skew, example_plan, model, one_card, repeating};
use crate::machine::{Alike, Capacity};
use crate::units::{Bytes, ExpertId, LaneId, Layer, Layers, PlaceCount, PoolId, Rank, Step};

const DISK: PoolId = PoolId(0);
const HOST: PoolId = PoolId(1);
const CARD: PoolId = PoolId(2);
const READ: LaneId = LaneId(0);
const UP: LaneId = LaneId(1);
/// The size of the example model's experts and of the example machine's places.
const PLACE: Bytes = Bytes::mib(8);

fn read(gate: Moment, expiry: Expiry) -> Action {
    Action {
        target: Target::Held {
            pool: HOST,
            lane: READ,
            place: PLACE,
        },
        gate,
        expiry,
    }
}

fn check(entries: Vec<Entry>) -> Result<(), PlanError> {
    let model = model(Skew::Even, 1);
    Plan::new(model.layers, entries).check(&one_card(), &model)
}

fn first(steps: Vec<Action>) -> Vec<Entry> {
    let expert = ExpertId::new(0, 0);
    vec![Entry { expert, steps }]
}

const AT_ONCE: Expiry = Expiry::within(Moment::end(Layer(0)));

#[test]
fn the_example_plan_hangs_together() {
    let model = model(Skew::Zipf { exponent: 1.0 }, 1);
    let machine = one_card();
    let (transition, plan) = example_plan(&machine, &model, Settings::default()).unwrap();
    assert_eq!(plan.check(&machine, &model), Ok(()));
    assert_eq!(transition.check(&plan, &machine, &model), Ok(()));
}

#[test]
fn an_entry_names_an_expert_of_the_model_once_and_has_steps() {
    assert_eq!(check(first(Vec::new())), Err(PlanError::NoSteps(Rank(0))));
    let steps = vec![read(Moment::FIRST, AT_ONCE)];
    let mut entries = first(steps.clone());
    entries[0].expert = ExpertId::new(99, 0);
    assert_eq!(check(entries), Err(PlanError::Expert(Rank(0))));
    let mut entries = first(steps.clone());
    entries.extend(first(steps));
    assert_eq!(check(entries), Err(PlanError::Repeated(Rank(1))));
}

#[test]
fn an_expert_is_brought_to_where_the_next_lane_starts() {
    let brought = |by, lane| {
        let mut action = read(Moment::FIRST, AT_ONCE);
        let pool = CARD;
        action.target = Target::Brought {
            pool,
            by,
            via: PLACE,
            lane,
            place: PLACE,
        };
        check(first(vec![action]))
    };
    assert_eq!(brought(READ, UP), Ok(()));
    let elsewhere = PlanError::LaneElsewhere(Rank(0), Step(0));
    assert_eq!(brought(UP, UP), Err(elsewhere));
    let missing = PlanError::Missing(Rank(0), Step(0));
    assert_eq!(brought(LaneId(99), UP), Err(missing));
}

#[test]
fn a_copy_goes_over_a_lane_into_its_pool() {
    let mut action = read(Moment::FIRST, AT_ONCE);
    action.target = Target::Held {
        pool: CARD,
        lane: READ,
        place: PLACE,
    };
    let error = Err(PlanError::LaneElsewhere(Rank(0), Step(0)));
    assert_eq!(check(first(vec![action])), error);
    action.target = Target::Held {
        pool: CARD,
        lane: LaneId(40),
        place: PLACE,
    };
    assert_eq!(
        check(first(vec![action])),
        Err(PlanError::Missing(Rank(0), Step(0)))
    );
    action.target = Target::Held {
        pool: CARD,
        lane: UP,
        place: PLACE,
    };
    assert_eq!(check(first(vec![action])), Ok(()));
}

/// A step names a place of a size that the pool has and that holds the expert, on the way too.
#[test]
fn a_copy_goes_to_a_place_that_holds_it() {
    let (mut machine, mut model) = (one_card(), model(Skew::Even, 1));
    model.expert_bytes.fill(Bytes::mib(7));
    let alike = |(mib, count)| Alike {
        bytes: Bytes::mib(mib),
        count: PlaceCount(count),
    };
    for pool in [HOST, CARD] {
        let places = [(5, 1), (7, 1), (9, 1), (11, 0)].map(alike).to_vec();
        machine.pools[usize::from(pool.0)].capacity = Capacity::Places(places);
    }
    let named = |via, place| {
        let mut action = read(Moment::FIRST, AT_ONCE);
        action.target = Target::Brought {
            pool: CARD,
            by: READ,
            via: Bytes::mib(via),
            lane: UP,
            place: Bytes::mib(place),
        };
        Plan::new(model.layers, first(vec![action])).check(&machine, &model)
    };
    assert_eq!((named(7, 9), named(9, 7)), (Ok(()), Ok(())));
    for (via, place) in [(5, 7), (7, 5), (8, 7), (7, 8), (11, 7), (7, 11)] {
        let wrong = Err(PlanError::Place(Rank(0), Step(0)));
        assert_eq!(named(via, place), wrong, "{via} {place}");
    }
}

#[test]
fn nothing_drops_from_the_disk() {
    let mut action = read(Moment::FIRST, AT_ONCE);
    action.target = Target::Dropped { pool: DISK };
    assert_eq!(
        check(first(vec![action])),
        Err(PlanError::DropsDisk(Rank(0), Step(0)))
    );
}

#[test]
fn gates_do_not_go_back_within_a_cycle() {
    let later = read(Moment::end(Layer(3)), Expiry::next(Moment::FIRST));
    let earlier = read(Moment::start(Layer(2)), Expiry::next(Moment::FIRST));
    assert_eq!(check(first(vec![later, later])), Ok(()));
    let back = Err(PlanError::GateBack(Rank(0), Step(1)));
    assert_eq!(check(first(vec![later, earlier])), back);
}

#[test]
fn an_action_expires_after_its_gate() {
    let gate = Moment::end(Layer(2));
    let same = Err(PlanError::ExpiresFirst(Rank(0), Step(0)));
    assert_eq!(check(first(vec![read(gate, Expiry::within(gate))])), same);
    let before = Expiry::within(Moment::start(Layer(2)));
    assert_eq!(check(first(vec![read(gate, before)])), same);
    // An expiry in a later cycle may name an earlier moment.
    assert_eq!(
        check(first(vec![read(gate, Expiry::next(Moment::FIRST))])),
        Ok(())
    );
    let beyond = Expiry::within(Moment::start(Layer(99)));
    assert_eq!(
        check(first(vec![read(gate, beyond)])),
        Err(PlanError::Item(Rank(0), Step(0)))
    );
}

/// The items of a cycle each read what the one before gives, and the first what the last one gives.
#[test]
fn the_items_go_round() {
    let model = model(Skew::Even, 1);
    let check = |items: Vec<Item>| {
        let entries = Vec::new();
        Plan { items, entries }.check(&one_card(), &model)
    };
    let items = Item::cycle(model.layers);
    assert_eq!(items.len() as u32, model.layers.0 + 3);
    assert_eq!(check(items.clone()), Ok(()));
    assert_eq!(check(Vec::new()), Err(PlanError::NoItems));
    // Wherever an item lacks, the one after it has nothing to read.
    for lacking in 0..items.len() {
        let mut fewer = items.clone();
        fewer.remove(lacking);
        let after = lacking % fewer.len();
        assert_eq!(check(fewer), Err(PlanError::Unread(after)));
    }
    let twice = [items.clone(), items.clone()].concat();
    assert_eq!(check(twice), Err(PlanError::Twice(items.len())));
    let beyond = Item::cycle(Layers(model.layers.0 + 1));
    let head = beyond.len() - 2;
    assert_eq!(check(beyond), Err(PlanError::Unread(head)));
}

/// The moments of a cycle come in the order of its items.
#[test]
fn moments_are_in_the_order_of_the_items() {
    let ends = |item| [Edge::Start, Edge::End].map(|edge| Moment { item, edge });
    let moments: Vec<Moment> = Item::cycle(Layers(3)).into_iter().flat_map(ends).collect();
    assert!(moments.is_sorted_by(|a, b| a < b));
    assert_eq!(moments[0], Moment::FIRST);
}

/// An expert leaves before its layer starts or after it ends, and is gone by the layer's next start.
#[test]
fn an_expert_does_not_leave_while_its_layer_may_run() {
    let drop = |gate, expiry| {
        let target = Target::Dropped { pool: HOST };
        let action = Action {
            target,
            gate,
            expiry,
        };
        let expert = ExpertId::new(2, 0);
        let steps = vec![action];
        check(vec![Entry { expert, steps }])
    };
    let [starts, ends] = [Moment::start(Layer(2)), Moment::end(Layer(2))];
    let (within, next) = (Expiry::within, Expiry::next);
    let early = Moment::start(Layer(1));
    for (gate, expiry) in [
        (early, within(starts)),
        (ends, next(early)),
        (ends, next(starts)),
    ] {
        assert_eq!(drop(gate, expiry), Ok(()), "{gate:?} {expiry:?}");
    }
    let refused = Err(PlanError::DropsWhileRunning(Rank(0), Step(0)));
    for (gate, expiry) in [
        (early, within(ends)),
        (early, next(early)),
        (starts, within(ends)),
        (starts, next(starts)),
        (ends, next(ends)),
    ] {
        assert_eq!(drop(gate, expiry), refused, "{gate:?} {expiry:?}");
    }
}

/// An expert that two layers run leaves before the first, between them or after the second, and is gone by the next run.
#[test]
fn an_expert_leaves_between_two_runs_of_it() {
    let model = repeating(model(Skew::Even, 1), Layer(6), Layer(2));
    let drop = |gate, expiry| {
        let target = Target::Dropped { pool: HOST };
        let action = Action {
            target,
            gate,
            expiry,
        };
        let (expert, steps) = (ExpertId::new(2, 0), vec![action]);
        Plan::new(model.layers, vec![Entry { expert, steps }]).check(&one_card(), &model)
    };
    let starts = |layer| Moment::start(Layer(layer));
    let ends = |layer| Moment::end(Layer(layer));
    let (within, next) = (Expiry::within, Expiry::next);
    for (gate, expiry) in [
        (starts(1), within(starts(2))),
        (ends(2), within(starts(6))),
        (starts(4), within(ends(5))),
        (ends(6), next(starts(2))),
    ] {
        assert_eq!(drop(gate, expiry), Ok(()), "{gate:?} {expiry:?}");
    }
    let refused = Err(PlanError::DropsWhileRunning(Rank(0), Step(0)));
    for (gate, expiry) in [
        (starts(1), within(starts(6))),
        (ends(2), within(ends(6))),
        (ends(2), next(starts(2))),
        (starts(6), next(starts(2))),
        (ends(6), next(starts(6))),
    ] {
        assert_eq!(drop(gate, expiry), refused, "{gate:?} {expiry:?}");
    }
}
