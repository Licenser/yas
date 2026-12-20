use super::{Besides, Part};
use crate::tokens::TokenCount;
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::time::Duration;

proptest! {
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
            besides.push(TokenCount(tokens), part, took, Duration::ZERO);
        }
    }
    assert_eq!(
        (besides.layers(), besides.begins(), besides.heads()),
        Default::default()
    );
    for (part, least) in parts {
        besides.push(
            TokenCount(1),
            part,
            Duration::from_millis(least),
            Duration::ZERO,
        );
    }
    let layers = besides.layers();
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
            let [took, experts] = [took, 3].map(Duration::from_millis);
            besides.push(TokenCount(1), Part::Layer(0), took, experts);
        }
        let layers = besides.layers();
        let times: Vec<f64> = (layers.iter())
            .map(|time| time.took.milliseconds.0)
            .collect();
        assert_eq!(times, [left], "{took:?}");
    }
}
