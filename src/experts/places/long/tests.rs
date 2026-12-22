use super::{Expected, LayerTakes, falls, order, saved};
use crate::experts::ExpertId;
use crate::experts::costs::Prices;
use crate::gpu::Bytes;
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;

/// Prices at `bytes` a second.
fn prices(bytes: f64) -> Prices {
    let mut prices = Prices::default();
    for _ in 0..8 {
        prices.push(
            Bytes(1 << 30),
            Duration::from_secs_f64(f64::from(1 << 30) / bytes),
        );
    }
    prices
}

/// A layer's experts of 10 MB, each picked by so many of its tokens.
fn experts(tokens: &[f64]) -> Vec<Expected> {
    let expected = tokens.iter().enumerate().map(|(id, &tokens)| Expected {
        id: ExpertId(id),
        tokens,
        bytes: Bytes(10_000_000),
    });
    expected.collect()
}

fn layer(before: f64, card: f64) -> LayerTakes {
    LayerTakes {
        before,
        card,
        ahead: true,
        room: Bytes(1_000_000_000),
    }
}

proptest! {
    /// No expert costs time or saves more than one picked more, and none saves any where the card is busy longest.
    #[test]
    fn the_most_picked_save_the_most(
        tokens in vec(0.0..500.0_f64, 1..40),
        before in 0.0..0.1_f64,
        busy in 0.0..0.3_f64,
    ) {
        let (link, host) = (prices(20e9), prices(50e9));
        let of = |card| saved(layer(before, card), experts(&tokens), &link, &host).expect("both have prices");
        let each = of(before + busy);
        prop_assert_eq!(each.len(), tokens.len());
        for pair in each.windows(2) {
            prop_assert!(tokens[pair[0].0.0] >= tokens[pair[1].0.0]);
            prop_assert!(pair[0].1 >= pair[1].1 - 1e-12);
        }
        prop_assert!(each.iter().all(|&(_, saved)| saved >= 0.0));
        prop_assert!(of(1e6).iter().all(|&(_, saved)| saved == 0.0));
    }

    /// The steps together save all that there is between the first time and the shortest.
    #[test]
    fn steps_share_what_they_save(times in vec(0.0..1.0_f64, 1..40)) {
        let each = falls(&times);
        let least = times.iter().copied().fold(f64::INFINITY, f64::min);
        prop_assert_eq!(each.len(), times.len() - 1);
        prop_assert!((each.iter().sum::<f64>() - (times[0] - least)).abs() < 1e-9);
        prop_assert!(each.windows(2).all(|pair| pair[0] >= pair[1] - 1e-12));
    }

    /// Picks order experts that save the same, and no others.
    #[test]
    fn picks_order_those_that_save_the_same(few in 0.0..1000.0_f64, more in 1.0..1000.0_f64) {
        prop_assert!(order(0.001, few + more) > order(0.001, few));
        prop_assert!(order(0.001, few + more) < order(0.0011, few));
    }
}
