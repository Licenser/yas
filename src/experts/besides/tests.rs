use super::Besides;
use crate::tokens::TokenCount;
use proptest::prelude::*;
use std::time::Duration;

proptest! {
    /// Passes of each number of tokens time every layer as often, whatever passes come between.
    #[test]
    fn every_layer_is_timed_in_turn(
        start in 0_usize..4,
        layers in 1_usize..9,
        passes in prop::collection::vec(1_u32..4, 0..60),
    ) {
        let mut besides = Besides::default();
        let mut turns = vec![vec![0_usize; layers]; 4];
        for tokens in passes {
            let turn = besides.turn(TokenCount(tokens), &(start..start + layers)).unwrap();
            turns[tokens as usize][turn.row - start] += 1;
        }
        for rows in &turns {
            let (least, most) = (rows.iter().min().unwrap(), rows.iter().max().unwrap());
            prop_assert!(most - least <= 1, "{turns:?}");
        }
    }
}

/// A layer's time is told once it was timed as often as a speed, apart for each number of tokens.
#[test]
fn a_layers_time_is_told_once_known() {
    let mut besides = Besides::default();
    for (tokens, took) in [(1, 2), (1, 9), (2, 5)] {
        besides.push(TokenCount(tokens), 7, Duration::from_millis(took));
    }
    assert_eq!(besides.times(), []);
    besides.push(TokenCount(1), 7, Duration::from_millis(3));
    let told = besides.times();
    let told: Vec<_> = told
        .iter()
        .map(|time| (time.row, time.tokens, time.milliseconds.0))
        .collect();
    assert_eq!(told, [(7, TokenCount(1), 3.0)]);
}
