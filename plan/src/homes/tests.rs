use super::{Card, Homes, Host, Price, Takes, homes};
use crate::example::{Skew, model};
use crate::model::Model;
use crate::units::{Bytes, Rate, Seconds};
use proptest::prelude::*;

/// The weights that every token needs, and a model of 24 layers of 64 experts of 8 MiB, 12 GiB in all.
const DENSE: Bytes = Bytes::gib(2);

fn experts() -> Model {
    model(Skew::Zipf { exponent: 1.0 }, 0)
}

const fn price(start: f64, each_mib: f64) -> Price {
    Price {
        start: Seconds(start / 1e6),
        each_byte: Seconds(each_mib / 1e6 / 1_048_576.0),
    }
}

/// Every choice for the weights among `cards`, the soonest first.
fn homes_of(cards: &[Card]) -> Vec<(Homes, Takes)> {
    homes(&experts(), DENSE, cards, &HOST)
}

/// A CPU that takes 15 us for each MiB of an expert.
const HOST: Host = Host {
    experts: price(45.0, 15.0),
};

/// A card with room for `gib` of weights that takes `step` ms for the dense ones, 2 us a MiB of experts and a trip of
/// `trip` us.
fn card(gib: u64, step: f64, trip: f64) -> Card {
    Card {
        room: Bytes::gib(gib),
        pass: Bytes::mib(100),
        step: Seconds::ms(step),
        read: Seconds::ms(20.0 * step),
        experts: price(5.0, 2.0),
        trip: Seconds(trip / 1e6),
        to_host: Seconds(trip / 2e6),
        copies: Rate::gb(12.0),
    }
}

/// The soonest choice among `cards`.
fn best(cards: &[Card]) -> (Homes, Takes) {
    homes_of(cards).remove(0)
}

/// Of two cards the one that does a step's dense work sooner runs the layers, though the other has more memory.
#[test]
fn the_sooner_card_runs_the_layers_and_not_the_roomier() {
    let (homes, _) = best(&[card(12, 6.0, 40.0), card(8, 2.0, 40.0)]);
    assert_eq!((homes.layers_on, homes.beside), (1, vec![0]));
}

/// A card whose trips take longer than the CPU's experts is left out, and one with short trips is used.
#[test]
fn a_card_is_used_only_where_it_makes_a_request_sooner() {
    for (trip, beside) in [(40.0, vec![1]), (4000.0, Vec::new())] {
        let (homes, _) = best(&[card(6, 2.0, 40.0), card(6, 9.0, trip)]);
        assert_eq!((homes.layers_on, homes.beside), (0, beside), "{trip} us");
    }
}

/// A card that cannot hold the weights that every token needs runs no layers, however soon it would.
#[test]
fn the_layers_go_where_their_weights_fit() {
    let (homes, _) = best(&[card(1, 0.1, 40.0), card(6, 9.0, 40.0)]);
    assert_eq!(homes.layers_on, 1);
    assert!(homes_of(&[card(1, 1.0, 40.0)]).is_empty());
}

/// What a layer waits for the CPU counts for the card that runs it wherever a token's experts are in memory, and else not.
#[test]
fn a_layer_waits_for_the_cpu_only_where_that_runs_some() {
    let step = |gib, trip| best(&[card(gib, 2.0, trip)]).1.step.0;
    assert_eq!(step(20, 40.0), step(20, 90.0));
    let layers = f64::from(experts().layers.0);
    let more = step(3, 90.0) - step(3, 40.0);
    assert!(more > 0.0 && more <= layers * 25e-6 + 1e-9, "{more}");
}

/// A slower link takes longer to read a prompt, whose missing experts go over it, and no longer for a step.
#[test]
fn a_slow_link_costs_the_prompt() {
    let slow = Card {
        copies: Rate::gb(3.0),
        ..card(6, 2.0, 40.0)
    };
    let [(_, fast), (_, slow)] = [best(&[card(6, 2.0, 40.0)]), best(&[slow])];
    assert!(slow.read > fast.read);
    assert_eq!(slow.step, fast.step);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// The cards have no order: whichever comes first in the list, the same ones get the same weights.
    #[test]
    fn the_order_of_the_cards_does_not_matter(
        cards in prop::collection::vec((3_u64..9, 1.0..9.0, 10.0..900.0), 2..4),
        turn in 1_usize..3,
    ) {
        let cards: Vec<Card> = cards.into_iter().map(|(gib, step, trip)| card(gib, step, trip)).collect();
        let turn = turn % cards.len();
        let mut turned = cards.clone();
        turned.rotate_left(turn);
        let (one, other) = (best(&cards), best(&turned));
        let named = |c: usize| (c + turn) % cards.len();
        prop_assert_eq!(one.0.layers_on, named(other.0.layers_on));
        prop_assert_eq!(one.0.beside, other.0.beside.into_iter().map(named).collect::<Vec<_>>());
    }
}
