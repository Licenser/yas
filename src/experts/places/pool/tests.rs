use super::{Pool, Taken};
use crate::experts::routed::Home;
use crate::experts::{ExpertId, Owner};
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;

/// A pool of the experts `held`, each of layer 0 and as hot as its id, and of `empty` places that hold none.
fn pool(held: &[usize], empty: usize) -> Pool {
    let held = held.iter().map(|&id| (0, ExpertId(id))).collect();
    Pool::new(held, (0..empty).map(Home).collect())
}

/// How hot an expert of [`pool`] is.
fn heat((_, ExpertId(id)): Owner) -> usize {
    id
}

proptest! {
    /// A miss takes a place that holds no expert first, else that of the coldest expert the running layer does
    /// not use, which leaves it; those it uses stay, so a step never reads over an expert it runs.
    #[test]
    fn a_miss_goes_over_the_coldest_expert_that_the_layer_does_not_use(
        held in btree_set(0_usize..64, 0..16),
        empty in 0_usize..3,
        used in btree_set(0_usize..64, 0..16),
    ) {
        let held: Vec<usize> = held.into_iter().collect();
        let mut pool = pool(&held, empty);
        let taken = pool.take(|(_, id)| used.contains(&id.0), heat);
        let coldest = held.iter().copied().filter(|id| !used.contains(id)).min();
        match taken {
            Some(Taken::Empty(_)) => prop_assert!(empty > 0),
            Some(Taken::Over(expert)) => {
                prop_assert_eq!(empty, 0);
                prop_assert_eq!(Some(expert), coldest.map(|id| (0, ExpertId(id))));
                prop_assert!(!pool.holds(expert));
            }
            None => prop_assert!(empty == 0 && coldest.is_none()),
        }
        for &id in held.iter().filter(|id| used.contains(id)) {
            prop_assert!(pool.holds((0, ExpertId(id))), "{} it uses", id);
        }
    }

    /// The pool keeps as many places through misses that are read, misses whose read fails and experts that
    /// leave for the plan, and holds just the experts that came and stayed.
    #[test]
    fn the_pool_keeps_its_places(
        held in btree_set(0_usize..32, 1..8),
        empty in 0_usize..3,
        steps in vec((32_usize..64, any::<bool>(), any::<bool>()), 1..24),
    ) {
        let held: Vec<usize> = held.into_iter().collect();
        let mut pool = pool(&held, empty);
        let places = held.len() + empty;
        let mut there: Vec<Owner> = held.iter().map(|&id| (0, ExpertId(id))).collect();
        for (id, read, leaves) in steps {
            let expert = (0, ExpertId(id));
            if there.contains(&expert) {
                continue;
            }
            let home = match pool.take(|_| false, heat).expect("a place") {
                Taken::Empty(home) => home,
                Taken::Over(left) => {
                    there.retain(|&one| one != left);
                    Home(left.1.0)
                }
            };
            if read {
                pool.keep(expert);
                there.push(expert);
            } else {
                pool.give(home);
            }
            if leaves && let Some(&first) = there.first() {
                pool.rehomed(first, Home(first.1.0));
                there.remove(0);
            }
            prop_assert_eq!(pool.places(), places);
            for one in (0..64).map(|id| (0, ExpertId(id))) {
                prop_assert_eq!(pool.holds(one), there.contains(&one), "{:?}", one);
            }
        }
    }
}
