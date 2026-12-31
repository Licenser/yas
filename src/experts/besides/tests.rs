use super::{Besides, Elsewhere, Part, Ran};
use crate::gpu::Bytes;
use crate::tokens::TokenCount;
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::time::Duration;

/// The price of a card that has none.
fn unpriced(_: usize, _: TokenCount, _: Bytes) -> Option<Duration> {
    None
}

proptest! {
    /// A layer's time leaves out what the slowest place takes for its experts at the prices known when it is
    /// told, so that one timed before its size had a price is as right as one timed after.
    #[test]
    fn a_layers_time_leaves_out_its_experts_at_the_latest_prices(
        besides_them in 0_u64..1000,
        host in 0_u64..1000,
        cards in prop::collection::vec(1_usize..1000, 0..3),
        (first, latest) in (1_u32..5, 1_u32..5),
    ) {
        let priced = |price: u32| {
            move |_: usize, _: TokenCount, bytes: Bytes| Some(Duration::from_micros(bytes.0 as u64) * price)
        };
        let on_cards = cards.iter().max().map_or(0, |&bytes| bytes as u64 * u64::from(latest));
        let took = Duration::from_micros(besides_them + host.max(on_cards));
        let mut besides = Besides::default();
        for _ in 0..3 {
            let cards = cards.iter().enumerate().map(|(card, &bytes)| (card, Bytes(bytes)));
            let ran = Ran { host: Duration::from_micros(host), cards: cards.collect() };
            besides.push(TokenCount(2), Part::Layer(0), took, ran);
            besides.layers(priced(first));
        }
        let layers = besides.layers(priced(latest));
        prop_assert_eq!(layers.len(), 1);
        let told = layers[0].took.milliseconds.0;
        prop_assert!((told - Duration::from_micros(besides_them).as_secs_f64() * 1e3).abs() < 1e-6, "{told}");
        prop_assert_eq!(besides.layers(unpriced).is_empty(), !cards.is_empty());
    }

    /// The trip to a place is what a layer takes longer with some of its experts there, besides their run, by the layers
    /// that were timed both ways: neither those that a third place ran some of nor those always on one side tell it.
    #[test]
    fn a_layers_trip_to_a_place_is_what_it_takes_longer(
        besides_them in prop::collection::vec(100_u64..1000, 1..5),
        (to_host, to_card) in (0_u64..500, 0_u64..500),
        (host, bytes) in (1_u64..1000, 1_usize..1000),
    ) {
        let price = |card: usize, bytes: Bytes| Some(Duration::from_micros((bytes.0 * (1 + card)) as u64));
        let runs = bytes as u64;
        let mut besides = Besides::default();
        let mut push = |row, micros: u64, host: u64, cards: &[usize]| for _ in 0..3 {
            let ran = Ran {
                host: Duration::from_micros(host),
                cards: cards.iter().map(|&card| (card, Bytes(bytes))).collect(),
            };
            besides.push(TokenCount(1), Part::Layer(row), Duration::from_micros(micros), ran);
        };
        let rows = besides_them.len();
        for (row, own) in besides_them.into_iter().enumerate() {
            push(row, own + runs, 0, &[0]);
            push(row, own + to_host + host.max(runs), host, &[0]);
            push(row, own + to_card + 2 * runs, 0, &[0, 1]);
            push(row, own + 5000, host, &[0, 1]);
        }
        push(rows, 9000, host, &[0]);
        push(rows + 1, 10, 0, &[0]);
        for (beside, trip) in [(Elsewhere::Host, to_host), (Elsewhere::Card(1), to_card)] {
            let told = besides.trip(TokenCount(1), beside, price).expect("a trip").milliseconds.0;
            prop_assert!((told - Duration::from_micros(trip).as_secs_f64() * 1e3).abs() < 1e-6, "{told}");
            prop_assert!(besides.trip(TokenCount(2), beside, price).is_none());
        }
        prop_assert!(besides.trip(TokenCount(1), Elsewhere::Card(2), price).is_none());
    }

    /// Passes of each number of tokens time every layer, what comes before the first and what comes after
    /// the last as often, whatever passes come between.
    #[test]
    fn every_part_is_timed_in_turn(
        start in 0_usize..4,
        layers in 1_usize..9,
        passes in prop::collection::vec(1_u32..4, 0..60),
    ) {
        let mut besides = Besides::default();
        let rows = start..start + layers;
        let parts = rows.clone().map(Part::Layer).chain([Part::Begin, Part::Head]);
        let mut turns = vec![BTreeMap::from_iter(parts.map(|part| (part, 0_usize))); 4];
        for tokens in passes {
            let turn = besides.turn(TokenCount(tokens), &rows).unwrap();
            let part = turn.only.expect("one part");
            *turns[tokens as usize].get_mut(&part).expect("a part of the pass") += 1;
        }
        for parts in &turns {
            let (least, most) = (parts.values().min().unwrap(), parts.values().max().unwrap());
            prop_assert!(most - least <= 1, "{turns:?}");
        }
    }
}

/// A part's time is told once it was timed as often as a speed, apart for each number of tokens.
#[test]
fn a_parts_time_is_told_once_known() {
    let mut besides = Besides::default();
    let parts = [(Part::Begin, 1), (Part::Layer(7), 3), (Part::Head, 5)];
    for (part, least) in parts {
        for (tokens, took) in [(1, least - 1), (1, least + 6), (2, least)] {
            let took = Duration::from_millis(took);
            besides.push(TokenCount(tokens), part, took, Ran::default());
        }
    }
    assert_eq!(
        (besides.layers(unpriced), besides.begins(), besides.heads()),
        Default::default()
    );
    for (part, least) in parts {
        besides.push(
            TokenCount(1),
            part,
            Duration::from_millis(least),
            Ran::default(),
        );
    }
    let layers = besides.layers(unpriced);
    let layers: Vec<_> = (layers.iter())
        .map(|time| (time.row, time.tokens, time.took.milliseconds.0))
        .collect();
    assert_eq!(layers, [(7, TokenCount(1), 3.0)]);
    let [begins, heads] = [besides.begins(), besides.heads()].map(|told| {
        let times = told
            .iter()
            .map(|time| (time.tokens, time.took.milliseconds.0));
        times.collect::<Vec<_>>()
    });
    assert_eq!(
        (begins, heads),
        (vec![(TokenCount(1), 1.0)], vec![(TokenCount(1), 5.0)])
    );
}

/// A layer has a time even where it is always quicker than its experts usually are.
#[test]
fn a_layer_quicker_than_its_experts_usually_are_has_a_time() {
    for (took, left) in [(5, 2.0), (3, 0.0), (1, 0.0)] {
        let mut besides = Besides::default();
        for _ in 0..3 {
            let [took, host] = [took, 3].map(Duration::from_millis);
            let ran = Ran {
                host,
                ..Ran::default()
            };
            besides.push(TokenCount(1), Part::Layer(0), took, ran);
        }
        let layers = besides.layers(unpriced);
        let times: Vec<f64> = (layers.iter())
            .map(|time| time.took.milliseconds.0)
            .collect();
        assert_eq!(times, [left], "{took:?}");
    }
}
