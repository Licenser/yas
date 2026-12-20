use super::{Basis, BasisError, Fits, Sizes};
use crate::experts::fixture::{DISK, MEMORY, both, cards, drawn_alike, on, step, wait_for_copies};
use crate::experts::heat::Weight;
use crate::experts::places::tests::{DIM, laid_by, layer, lend, loaded, span, tokens};
use crate::experts::places::unused::Unused;
use crate::experts::places::{Places, State};
use crate::experts::{ExpertId, Moe, Owner, Picks};
use crate::gguf::{GgmlType, Gguf};
use crate::gpu::{Bytes, Gpu, Slot};
use proptest::collection::vec;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::Arc;
use std::time::Duration;
use yas_plan::executor::Holdings;
use yas_plan::live::{HOST, LiveError, pool_of};
use yas_plan::plan::{Action, Entry, Target};
use yas_plan::planner::Hottest;
use yas_plan::units;

/// How many experts each layer here picks among, two for a token.
pub(in crate::experts::places) const EXPERTS: usize = 8;

/// As many layers as memory needs to read one's experts from disk.
pub(in crate::experts::places) const LAYERS: usize = 8;

/// Layers on `gpu`, every other of larger experts: of each a few in every place and one on the card and in
/// memory.
fn laid(gpu: &'static Gpu) -> (Arc<Places<'static>>, Vec<Moe<'static>>) {
    let kinds = [GgmlType::IQ1_M, GgmlType::IQ4_NL].into_iter().cycle();
    let file = |(seed, kind)| drawn_alike(EXPERTS, seed, DIM, kind);
    let files: Vec<&Gguf> = (1100..).zip(kinds.take(LAYERS)).map(file).collect();
    laid_by(&files, Some(gpu), |(_, ExpertId(id))| match id {
        0 | 1 => on(0),
        2 => both(0),
        7 => DISK,
        _ => MEMORY,
    })
}

/// The basis of `places` once steps through `layers` and the time between them timed all that it takes, and
/// the experts they moved are there.
fn timed(places: &Places<'static>, layers: &[Moe<'static>]) -> Basis {
    let mut rng = StdRng::seed_from_u64(31);
    let mut unused = Unused::default();
    while unused.slice(places).unwrap() {}
    for _ in 0..200 {
        step(places, layers, &tokens(1, &mut rng));
        places.sampled(Duration::from_micros(60));
        wait_for_copies(places.first().unwrap());
        places.state().arrive().unwrap();
        if let Ok(basis) = places.basis(0..layers.len()) {
            return basis;
        }
    }
    panic!("{:?}", places.basis(0..layers.len()));
}

/// What a planner gets is where each expert lies, with as many places as there are, and how hot each is, in
/// the order yas has them; and by it the hottest expert moves from memory to the card.
#[test]
fn a_planner_gets_the_places_and_the_heats_as_they_are() {
    for [gpu, _] in cards() {
        let (places, layers) = laid(gpu);
        timed(&places, &layers);
        let hot = {
            let mut state = places.state();
            let mut experts = state.experts().collect::<Vec<_>>().into_iter();
            let hot = experts.find(|&one| !state.cards[0].runs(one) && state.home(one).is_some());
            let hot = hot.expect("an expert that memory alone holds");
            state.heats.picked(hot, Picks(1000), Weight::of(1));
            hot
        };
        let Basis {
            setup, held, heats, ..
        } = places.basis(0..layers.len()).unwrap();
        let (machine, model) = (&setup.machine, &setup.model);
        let state = places.state();
        let planned = |(row, id): Owner| {
            let [row, id] = [row, id.0].map(|n| u32::try_from(n).unwrap());
            units::ExpertId::new(row, id)
        };
        let mut experts: Vec<Owner> = state.experts().collect();
        for &expert in &experts {
            let lies = [state.cards[0].runs(expert), state.home(expert).is_some()];
            let told = [pool_of(0), HOST].map(|pool| held.holds(pool, planned(expert)));
            assert_eq!(told, lies, "{expert:?}");
            let (rate, told) = (state.heats.rate(expert), heats.rate(planned(expert)));
            assert!((rate - told).abs() < 1e-9, "{expert:?}: {rate} {told}");
        }
        experts.sort_by_key(|&expert| heats.of(planned(expert)));
        assert!(experts.is_sorted_by_key(|&expert| state.heats.of(expert)));
        for (pool, each) in [(pool_of(0), 3), (HOST, 5)] {
            let places = machine.pool(pool).places().iter();
            let counts: Vec<usize> = places.map(|alike| alike.count.0 as usize).collect();
            assert_eq!(counts, [each * LAYERS / 2; 2], "{pool:?}");
        }

        let hottest = Hottest::new(machine, model).unwrap();
        let (mut held, mut comes) = (held, false);
        // It waits a transition where memory first takes back the card's expert that it replaces.
        for _ in 0..3 {
            let Some((transition, _)) = hottest.next(&held, &heats) else {
                break;
            };
            for Entry { expert, steps } in &transition.moves {
                for Action { target, .. } in steps {
                    let to_card = target.place_in(pool_of(0)).is_some();
                    comes |= *expert == planned(hot) && to_card;
                    lay(&mut held, *expert, *target);
                }
            }
            if comes {
                break;
            }
        }
        assert!(comes, "the hottest expert stays off the card");
    }
}

/// Has `held` hold `expert` as `target` says.
fn lay(held: &mut Holdings, expert: units::ExpertId, target: Target) {
    match target {
        Target::Held { pool, place, .. } | Target::Brought { pool, place, .. } => {
            held.put(pool, expert, place);
        }
        Target::Dropped { pool } => held.clear(pool, expert),
    }
}

/// Memory lent to experts is no place of the basis: the experts copied there lie in memory.
#[test]
fn experts_in_lent_memory_lie_in_memory() {
    let file = layer(1110);
    for cards in cards() {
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
        assert_eq!((before.len(), slots(&state)), (2, before));
    }
}

/// While something is still to be timed there is no basis, and what it is is named.
#[test]
fn what_is_still_to_be_timed_is_named() {
    for [gpu, _] in cards() {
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
