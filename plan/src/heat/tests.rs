use super::{HALVED_OVER, HalvedOver, Heats};
use crate::example::{Skew, model};
use crate::units::{Chance, ExpertId, Experts, Layer};

const ONE: ExpertId = ExpertId::new(3, 5);
const OTHER: ExpertId = ExpertId::new(4, 5);

/// An expert is told to get as many of each token's picks as its chance says, and one of no chance
/// none, so that a planner may go by the rates before the first token.
#[test]
fn rates_start_as_the_chances_say() {
    let mut model = model(Skew::Zipf { exponent: 1.0 }, 3);
    model.chances[OTHER.flat(model.experts)] = Chance(0.0);
    let heats = Heats::steady(&model);
    for expert in model.every() {
        assert!((heats.rate(expert) - model.heat(expert)).abs() < 1e-9);
    }
    let coldest = model.every().min_by_key(|expert| heats.of(*expert));
    assert_eq!((coldest, heats.rate(OTHER)), (Some(OTHER), 0.0));
}

/// Whatever the chances said, the rate of an expert goes over to the picks it gets: one of each token,
/// and half as many 32 tokens after the last.
#[test]
fn rates_follow_the_picks() {
    for exponent in [0.0, 0.5, 2.0] {
        let mut heats = Heats::steady(&model(Skew::Zipf { exponent }, 3));
        for _ in 0..600 {
            heats.token();
            heats.picked(ONE);
        }
        assert!((heats.rate(ONE) - 1.0).abs() < 1e-3);
        for halvings in 1..5 {
            (0..32).for_each(|_| heats.token());
            assert!((heats.rate(ONE) - 0.5_f64.powi(halvings)).abs() < 1e-3);
        }
    }
}

/// Of two experts picked equally often, the one picked later is hotter, and stays so without further
/// picks of either.
#[test]
fn a_later_pick_weighs_more() {
    let mut heats = Heats::steady(&model(Skew::Even, 3));
    heats.token();
    heats.picked(ONE);
    heats.token();
    heats.picked(OTHER);
    for _ in 0..100 {
        assert!(heats.of(OTHER) > heats.of(ONE));
        heats.token();
    }
}

/// An expert picked as often of every token as its rate says keeps that rate, one never picked none.
#[test]
fn heats_at_rates_tell_the_rates() {
    let model = model(Skew::Zipf { exponent: 1.0 }, 3);
    let rates = |expert: ExpertId| f64::from(expert.flat(model.experts) as u32 % 7) / 3.0;
    let heats = Heats::at_rates(model.experts, model.every().map(rates));
    for expert in model.every() {
        assert!(
            (heats.rate(expert) - rates(expert)).abs() < 1e-9,
            "{expert:?}"
        );
    }
}

/// Each layer's picks lose half their weight over what was told of it, or as those counted here do.
#[test]
fn heats_tell_how_fast_each_layer_fades() {
    let heats = Heats::at_rates(Experts(1), [1.0, 1.0]);
    assert_eq!(heats.fades(Layer(1)), HalvedOver(HALVED_OVER));
    let fading = heats.fading(vec![HalvedOver(64.0), HalvedOver(8.0)]);
    assert_eq!(
        [0, 1].map(|layer| fading.fades(Layer(layer)).0),
        [64.0, 8.0]
    );
}

#[test]
fn ranks_order_as_heats_do() {
    let logs = [f64::MIN, -7.5, -0.25, 0.0, 0.25, 3.0, 1e300];
    let ranks = logs.map(|log| super::Heat::of(log).rank());
    assert!(ranks.is_sorted_by(|a, b| a < b), "{ranks:?}");
}
