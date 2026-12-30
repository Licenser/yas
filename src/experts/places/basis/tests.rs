use super::{Basis, BasisError, Facts, Fits, Lies, Shape, Sizes};
use crate::experts::costs::told::counted;
use crate::experts::fixture::{DISK, MEMORY, both, drawn_alike, on};
use crate::experts::heat::{Heat, Heats, Weight};
use crate::experts::places::tests::{DIM, laid_by, layer, lend, loaded, one_card, span};
use crate::experts::places::{Places, State};
use crate::experts::{ExpertId, Moe, Owner, Picks};
use crate::gpu::{Bytes, Gpu, Slot};
use crate::model_files::{ModelFiles, NumberFormat};
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::json;
use std::sync::Arc;
use yas_plan::live::{HOST, LayerExperts, LayerTime, LiveError, Told, Took, pool_of};
use yas_plan::model::LayerType;
use yas_plan::plan::{Action, Entry};
use yas_plan::planner::Hottest;
use yas_plan::units;

/// How many experts each layer here picks among, two for a token.
pub(in crate::experts::places) const EXPERTS: usize = 8;

/// As many layers as memory needs to read one's experts from disk.
pub(in crate::experts::places) const LAYERS: usize = 8;

/// Layers on `gpu`, every other of larger experts: of each a few in every place and one on the card and in
/// memory.
fn laid(gpu: &'static Gpu) -> (Arc<Places<'static>>, Vec<Moe<'static>>) {
    let kinds = [NumberFormat::IQ1_M, NumberFormat::IQ4_NL]
        .into_iter()
        .cycle();
    let file = |(seed, kind)| drawn_alike(EXPERTS, seed, DIM, kind);
    let files: Vec<&ModelFiles> = (1100..).zip(kinds.take(LAYERS)).map(file).collect();
    laid_by(&files, Some(gpu), |(_, ExpertId(id))| match id {
        0 | 1 => on(0),
        2 => both(0),
        7 => DISK,
        _ => MEMORY,
    })
}

/// What yas tells of one card and memory, in a way that a planner can plan with.
fn told() -> Told {
    let speed =
        |by: &str, gb: f64| json!({by: 1, "bytes_per_second": gb * 1e9, "age_seconds": 1.0});
    let part = json!([{"tokens": 1, "milliseconds": 0.5, "age_seconds": 1.0}]);
    let layer = |row: usize, bytes: u64, sizes: &[u64]| json!({"row": row, "experts": 4, "bytes": bytes, "sizes": sizes, "picks": 2});
    let time =
        |row: usize| json!({"row": row, "tokens": 1, "milliseconds": 0.25, "age_seconds": 1.0});
    serde_json::from_value(json!({
        "cards": [{
            "ordinal": 0, "places": [], "copies_at_once": 1, "times_over": 1,
            "from_host": [speed("bytes", 20.0)], "to_host": [speed("bytes", 20.0)],
            "steps": [speed("bytes", 300.0)], "tables": 0, "table_update": null,
        }],
        "host": {
            "places": [], "reads_at_once": 1, "times_over": 1,
            "from_disk": [speed("experts", 3.0)], "steps": [speed("bytes", 40.0)],
        },
        "begins": part, "heads": part,
        "layers": [time(1), time(3)],
        "experts": [layer(1, 1000, &[]), layer(3, 2000, &[1000, 2000, 2000, 2000])],
    }))
    .unwrap()
}

/// Layers of rows 1 and 3, of four small experts and of a small one and three large ones, on the card, in memory, in both and in
/// neither, with places free in memory and on the card.
fn facts() -> Facts {
    let fits = |memory, card| Fits {
        memory: Bytes(memory),
        card: Bytes(card),
    };
    let (small, large) = (fits(1000, 1024), fits(2000, 2048));
    let lies = |row, id, card, room| Lies {
        row,
        id: ExpertId(id),
        card,
        room: Bytes(room),
    };
    Facts {
        layers: vec![
            Shape {
                row: 1,
                experts: vec![small; 4],
            },
            Shape {
                row: 3,
                experts: vec![small, large, large, large],
            },
        ],
        lies: vec![
            lies(1, 0, Some(0), 1024),
            lies(1, 1, Some(0), 1024),
            lies(1, 1, None, 1000),
            lies(1, 2, None, 1000),
            lies(3, 0, Some(0), 2048),
            lies(3, 1, None, 2000),
            lies(3, 2, None, 2000),
        ],
        free: [2000, 1000, 1500].map(Bytes).to_vec(),
        vacant: vec![[2048, 1024].map(Bytes).to_vec()],
    }
}

/// What a planner gets is where each expert lies, as many places of each size as there are, and how hot each
/// expert is, by the layers planned in their order; and by it the hottest expert moves from memory to the card.
#[test]
fn a_planner_gets_the_places_and_the_heats_as_they_are() {
    let mut heats = Heats::default();
    for row in [1, 3] {
        heats.join(row, vec![Heat::steady(0.5); 4]);
    }
    let hot = (3, ExpertId(2));
    heats.picked(hot, Picks(1000), Weight::of(1));
    let sampled = Some(Took {
        milliseconds: 0.05,
        age_seconds: 1.0,
    });
    let basis = Basis::of(facts(), told(), sampled, &heats).unwrap();
    let (machine, model) = (&basis.setup.machine, &basis.setup.model);
    let planned = |(row, id): Owner| units::ExpertId::new(u32::from(row == 3), counted(id.0));
    let lies = facts().lies;
    for row in [1, 3] {
        for expert in (0..4).map(|id| (row, ExpertId(id))) {
            let lies = [Some(0), None].map(|card| {
                (lies.iter()).any(|one| (one.row, one.id, one.card) == (row, expert.1, card))
            });
            let told = [pool_of(0), HOST].map(|pool| basis.held.holds(pool, planned(expert)));
            assert_eq!(told, lies, "{expert:?}");
            let (rate, told) = (heats.rate(expert), basis.heats.rate(planned(expert)));
            assert!((rate - told).abs() < 1e-9, "{expert:?}: {rate} {told}");
            let chance = model.chances(planned(expert).layer)[expert.1.0].0;
            assert!((chance - rate).abs() < 1e-9, "{expert:?}: {chance} {rate}");
        }
    }
    // Places of 1500 bytes hold the small experts alone.
    for (pool, counts) in [(pool_of(0), [3, 2]), (HOST, [4, 3])] {
        let places = machine.pool(pool).places().iter();
        let counts_of = places.map(|alike| (alike.bytes.0, alike.count.0));
        assert_eq!(
            counts_of.collect::<Vec<_>>(),
            [(1000, counts[0]), (2000, counts[1])]
        );
    }

    let hottest = Hottest::new(machine, model).unwrap();
    let (transition, _) = hottest.next(&basis.held, &basis.heats).unwrap();
    let brought = transition.moves.iter().any(|Entry { expert, steps }| {
        let to_card = |Action { target, .. }: &Action| target.place_in(pool_of(0)).is_some();
        *expert == planned(hot) && steps.iter().any(to_card)
    });
    assert!(
        brought,
        "the hottest expert stays off the card: {transition:?}"
    );
}

/// The memory lent to a card holds experts in places of the card's, and memory holds them too.
#[test]
fn experts_in_lent_memory_lie_on_the_card_and_in_memory() {
    let file = layer(1110);
    for cards in one_card() {
        let laid = loaded(file, cards.into_iter().take(1), 2, None);
        let slots = |state: &State| {
            let on_card = |&one: &Owner| state.slot(0, one).is_some();
            state.experts().filter(on_card).collect::<Vec<_>>()
        };
        let before = slots(&laid.places.state());
        lend(&laid, cards[0], Bytes(2 * span(file).0));
        let state = laid.places.state();
        let lent: Vec<Owner> = (state.experts())
            .filter(|&one| state.cards[0].runs(one) && !before.contains(&one))
            .collect();
        assert_ne!(lent, []);
        assert!(lent.iter().all(|&one| state.home(one).is_some()));
        assert_eq!(before.len(), 2);
        let mut both = [before, lent].concat();
        both.sort_unstable();
        assert_eq!(slots(&state), both);
    }
}

/// While something is still to be timed there is no basis, and what it is is named.
#[test]
fn what_is_still_to_be_timed_is_named() {
    for [gpu, _] in one_card() {
        let (places, layers) = laid(gpu);
        let basis = places.basis(0..layers.len());
        assert!(
            matches!(basis, Err(BasisError::Told(LiveError::Unmeasured(_)))),
            "{basis:?}"
        );
    }
}

proptest! {
    /// A place told as large as an expert holds it, and is told as large as the one it was made for where
    /// larger experts take no less of a card.
    #[test]
    fn a_place_holds_every_expert_it_is_told_for(
        sizes in vec([1_usize..90, 1..90, 1..90], 1..12),
        rooms in vec(0_usize..400, 1..20),
    ) {
        let fits = |sizes: [usize; 3]| Fits {
            memory: Bytes(sizes.iter().sum()),
            card: Slot::span(sizes.map(Bytes)),
        };
        let experts: Vec<Fits> = sizes.into_iter().map(fits).collect();
        let told = Sizes::of(experts.iter().copied());
        for room in rooms.into_iter().map(Bytes) {
            for expert in &experts {
                let takes = units::Bytes(expert.memory.0 as u64);
                let holds = [expert.card <= room, expert.memory <= room];
                for (told, holds) in [told.on_card(room), told.in_memory(room)].into_iter().zip(holds) {
                    prop_assert!(holds || told < Some(takes), "{room:?} {expert:?} {told:?}");
                }
                let smaller = experts.iter().filter(|other| other.memory <= expert.memory);
                let alike = smaller.clone().all(|other| other.card <= expert.card);
                if alike && holds[0] {
                    prop_assert!(told.on_card(room) >= Some(takes), "{room:?} {expert:?}");
                }
            }
        }
    }
}

/// One more run of a layer comes to a layer of the plan without experts, and its picks to the heats of that layer.
#[test]
fn a_planner_gets_a_run_as_a_layer_that_repeats_another() {
    let (mut facts, mut told, mut heats) = (facts(), told(), Heats::default());
    facts.layers.push(Shape {
        row: 5,
        experts: Vec::new(),
    });
    let owner = units::Layer(1);
    told.experts.push(LayerExperts {
        row: 5,
        experts: 0,
        sizes: Vec::new(),
        layer_type: LayerType::Repeats(owner),
        ..told.experts[1].clone()
    });
    told.layers.push(LayerTime {
        row: 5,
        ..told.layers[1]
    });
    for (row, experts) in [(1, 4), (3, 4), (5, 0)] {
        heats.join(row, vec![Heat::steady(0.5); experts]);
    }
    let sampled = Some(Took {
        milliseconds: 0.05,
        age_seconds: 1.0,
    });
    let Basis { setup, heats, .. } = Basis::of(facts, told, sampled, &heats).unwrap();
    let again = units::Layer(2);
    assert_eq!(
        (setup.model.owner(again), setup.model.runs(owner)),
        (owner, 2)
    );
    assert_eq!(setup.model.experts_of(again).count(), 0);
    assert_eq!(setup.machine.layer_fixed.len(), 3);
    for expert in setup.model.every() {
        assert!((heats.rate(expert) - 0.5).abs() < 1e-9, "{expert:?}");
    }
}
