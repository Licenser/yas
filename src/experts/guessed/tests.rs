//! Which experts go first of those that a router picked a layer early, and how many of them are copied.

use super::{MOST, Share, Told, likeliest};
use crate::experts::ExpertId;
use proptest::prelude::*;
use std::collections::BTreeSet;

#[test]
fn an_expert_high_with_any_token_goes_before_one_picked_by_more_tokens_lower() {
    // Two tokens of three picks each, the highest first.
    let ids = [7, 4, 9, 5, 4, 7];
    let first: Vec<usize> = likeliest(ids.into_iter(), 3)
        .iter()
        .map(|id| id.0)
        .collect();
    assert_eq!(first, [7, 5, 4, 9]);
}

proptest! {
    /// Each expert is copied at most once, whatever the tokens picked, and none that no token picked.
    #[test]
    fn every_picked_expert_is_named_once(ids in prop::collection::vec(0_u32..16, 0..32)) {
        let named = likeliest(ids.iter().copied(), 8);
        let picked: BTreeSet<ExpertId> = ids.iter().map(|&id| ExpertId(id as usize)).collect();
        prop_assert_eq!(named.len(), picked.len());
        prop_assert_eq!(named.into_iter().collect::<BTreeSet<_>>(), picked);
    }
}

/// Whether `a` is `b` but for rounding.
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// What layers told whose picks came `picks` seconds after they began and whose experts the host had run after `host`, and
/// that had `picked` of each ten of the experts guessed for them, place by place, whether a layer early or two.
fn told((picks, host): (f64, f64), picked: [usize; MOST]) -> Told {
    let mut told = Told::default();
    for layer in 0..20 {
        told.until_picks.push(picks);
        told.until_host.push(host);
        for shares in &mut told.shares {
            for (share, picked) in shares.iter_mut().zip(picked) {
                share.push(layer % 10 < picked);
            }
        }
    }
    told
}

#[test]
fn a_copy_goes_while_its_chance_is_above_what_of_it_comes_beside_the_hosts_reading() {
    let told = told((1.5, 9.0), [8, 8, 4, 8]);
    // Each takes a second: the first is there before the host reads, half of the second and third, none of the last.
    assert!(told.worth((1, 0), (0.0, 1.0), 0.0));
    assert!(told.worth((1, 1), (1.0, 1.0), 0.0));
    assert!(!told.worth((1, 2), (1.0, 1.0), 0.0));
    assert!(!told.worth((1, 3), (2.0, 1.0), 0.0));
}

#[test]
fn a_copy_that_a_card_runs_after_the_host_is_done_does_not_go() {
    let told = told((1.5, 3.0), [10; MOST]);
    assert!(told.worth((1, 0), (0.0, 1.0), 1.9));
    assert!(!told.worth((1, 0), (0.0, 1.0), 2.1));
    // Guessed a layer before it, there is the time of both.
    assert!(told.worth((2, 0), (0.0, 1.0), 4.9));
    assert!(!told.worth((2, 0), (0.0, 1.0), 5.1));
}

#[test]
fn a_copy_over_the_start_of_a_layer_is_beside_the_reading_before_it_alone() {
    let told = told((2.0, 4.0), [5; MOST]);
    // From the reading's last quarter to the next one's start.
    assert!(near(told.beside_host(3.5, 2.5), 0.2));
    assert!(near(told.beside_host(0.0, 2.0), 0.0));
    assert!(near(told.beside_host(2.0, 2.0), 1.0));
}

#[test]
fn nothing_is_copied_before_a_layer_told_how_long_the_host_takes() {
    assert!(!Told::default().worth((1, 0), (0.0, 1.0), 0.0));
}

proptest! {
    /// A later layer weighs as much as any other of the latest 64, and older ones nothing.
    #[test]
    fn the_chance_is_the_share_of_the_latest_layers(picked in prop::collection::vec(any::<bool>(), 1..200)) {
        let mut share = Share::default();
        for &picked in &picked {
            share.push(picked);
        }
        let latest = &picked[picked.len().saturating_sub(64)..];
        let of = |count: usize| f64::from(u32::try_from(count).unwrap());
        let right = latest.iter().filter(|picked| **picked).count();
        prop_assert!(near(share.chance(), of(right) / of(latest.len())));
    }
}
