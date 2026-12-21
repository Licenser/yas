use super::by_card;
use crate::experts::{ExpertId, FirstTokens, Picked, Picks};
use crate::gpu::Bytes;
use proptest::collection::{btree_map, vec};
use proptest::prelude::*;
use std::slice;

/// How many experts a layer of these tests has.
const EXPERTS: usize = 16;

/// The cards a layer's experts may run on, and the pass's.
#[derive(Clone, Debug)]
struct Layer {
    /// Whether each card runs each expert, by card.
    runs: Vec<Vec<bool>>,
    /// The bytes of each expert.
    needs: Vec<usize>,
    here: usize,
}

impl Layer {
    fn cards(&self) -> usize {
        self.runs.len()
    }

    /// The bytes each card goes over for `picked`, the pass's card `told` ones where given.
    fn over(&self, picked: &[Picked], told: Option<Bytes>) -> Vec<Bytes> {
        let runs = |card: usize, id: ExpertId| self.runs[card][id.0];
        let needs = |id: ExpertId| Bytes(self.needs[id.0]);
        by_card(picked, self.cards(), self.here, told, runs, needs)
    }
}

/// Layers of one to four cards, each running about half the experts.
fn layers() -> impl Strategy<Value = Layer> {
    (1_usize..=4).prop_flat_map(|cards| {
        let runs = vec(vec(any::<bool>(), EXPERTS), cards);
        let needs = vec(1_usize..1 << 20, EXPERTS);
        (runs, needs, 0..cards).prop_map(|(runs, needs, here)| Layer { runs, needs, here })
    })
}

/// A layer's picks, each of another expert and by one to seven tokens.
fn picks() -> impl Strategy<Value = Vec<Picked>> {
    btree_map(0..EXPERTS, 1_u32..8, 0..EXPERTS).prop_map(|picks| {
        let picked = |(id, tokens)| Picked {
            expert: ExpertId(id),
            tokens: Picks(tokens),
            first: FirstTokens::default(),
        };
        picks.into_iter().map(picked).collect()
    })
}

proptest! {
    /// A pick's bytes, once for each token, fall on one card that runs it: the pass's card where that runs it, else
    /// one before which no card runs it; on none where no card runs it.
    #[test]
    fn a_pick_runs_on_the_pass_card_where_it_can_else_on_the_first_that_can(
        layer in layers(),
        picked in picks(),
    ) {
        for pick in &picked {
            let id = pick.expert.0;
            let runs = |card: usize| layer.runs[card][id];
            let over = layer.over(slice::from_ref(pick), None);
            let on: Vec<usize> = (0..layer.cards()).filter(|&card| over[card].0 > 0).collect();
            match on.as_slice() {
                [] => prop_assert!(!(0..layer.cards()).any(runs), "expert {} on no card", id),
                &[card] => {
                    prop_assert_eq!(over[card].0, pick.tokens.0 as usize * layer.needs[id]);
                    prop_assert!(runs(card));
                    let first = !runs(layer.here) && !(0..card).any(runs);
                    prop_assert!(card == layer.here || first, "expert {} on card {}", id, card);
                }
                _ => prop_assert!(false, "expert {} on cards {:?}", id, on),
            }
        }
    }

    /// Each card goes over the bytes of a layer's picks together as it would for each of them alone.
    #[test]
    fn each_card_goes_over_the_sum_of_its_picks(layer in layers(), picked in picks()) {
        let mut alone = vec![0; layer.cards()];
        for pick in &picked {
            let over = layer.over(slice::from_ref(pick), None);
            for (sum, bytes) in alone.iter_mut().zip(over) {
                *sum += bytes.0;
            }
        }
        let together: Vec<usize> = layer.over(&picked, None).iter().map(|bytes| bytes.0).collect();
        prop_assert_eq!(together, alone);
    }

    /// The bytes told of the pass's card stand for its own and leave the other cards' as they are.
    #[test]
    fn told_bytes_stand_for_the_pass_cards_alone(
        layer in layers(),
        picked in picks(),
        told in 0_usize..1 << 24,
    ) {
        let mut want = layer.over(&picked, None);
        want[layer.here] = Bytes(told);
        prop_assert_eq!(layer.over(&picked, Some(Bytes(told))), want);
    }
}
