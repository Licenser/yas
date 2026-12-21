use super::{Map, Past, Read, Scoring};
use crate::experts::{ExpertId, Owner, Picks};
use crate::gpu::Bytes;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;
use std::time::Duration;

/// Each expert's size and whether the cards hold it for good, by row.
type Layers = Vec<Vec<(Bytes, bool)>>;

/// Up to three layers of up to ten experts each, of one of two sizes, some held for good.
fn layers() -> impl Strategy<Value = Layers> {
    let size = prop_oneof![Just(Bytes(1)), Just(Bytes(2))];
    vec(vec((size, any::<bool>()), 0..10), 1..4)
}

/// A read of the experts of `layers`.
fn read(layers: &Layers) -> Read {
    let sizes = layers
        .iter()
        .map(|row| row.iter().map(|&(size, _)| size).collect());
    let held = layers
        .iter()
        .map(|row| row.iter().map(|&(_, held)| held).collect());
    Read::new(sizes.collect(), held.collect())
}

/// Every expert of `layers`.
fn every(layers: &Layers) -> Vec<Owner> {
    let rows = layers.iter().enumerate();
    rows.flat_map(|(row, ids)| (0..ids.len()).map(move |id| (row, ExpertId(id))))
        .collect()
}

/// A rate for each expert of `layers` from `rates`, repeated as needed; few values, so that some tie.
fn rate(layers: &Layers, rates: &[u8]) -> impl Fn(Owner) -> f64 {
    let every = every(layers);
    move |expert| {
        let at = every.iter().position(|&one| one == expert).unwrap_or(0);
        f64::from(rates[at % rates.len()])
    }
}

/// Picks of experts of `layers`, each found by its index among all.
fn picks(layers: &Layers, picks: &[(Index, u32)]) -> Vec<(Owner, Picks)> {
    let every = every(layers);
    if every.is_empty() {
        return Vec::new();
    }
    picks
        .iter()
        .map(|(at, picks)| (*at.get(&every), Picks(*picks)))
        .collect()
}

proptest! {
    /// Each map puts in the places of each size as many of its hottest of that size as the cards hold for good.
    #[test]
    fn each_map_fills_the_places_of_each_size_with_its_hottest(
        layers in layers(),
        rates in vec(0_u8..4, 1..30),
    ) {
        let rate = rate(&layers, &rates);
        let placed = read(&layers).hottest(&rate);
        for size in [Bytes(1), Bytes(2)] {
            let of_size = every(&layers).into_iter().filter(|&(row, id)| layers[row][id.0].0 == size);
            let (taken, passed): (Vec<Owner>, Vec<Owner>) =
                of_size.partition(|&(row, id)| placed[row][id.0]);
            let held = layers.iter().flatten().filter(|&&(of, held)| of == size && held);
            prop_assert_eq!(taken.len(), held.count());
            let coldest_taken = taken.iter().map(|&expert| rate(expert)).fold(f64::INFINITY, f64::min);
            let hottest_passed = passed.iter().map(|&expert| rate(expert)).fold(f64::NEG_INFINITY, f64::max);
            prop_assert!(coldest_taken >= hottest_passed);
        }
    }

    /// No map, the held experts included, has more of a read's picks in the places than the read's own hottest.
    #[test]
    fn no_map_beats_the_reads_own_hottest(
        layers in layers(),
        steps in vec(0_u8..4, 1..30),
        passes in vec(0_u8..4, 1..30),
        picked in vec((any::<Index>(), 1_u32..64), 1..40),
    ) {
        let mut read = read(&layers);
        read.map(Map::Steps, rate(&layers, &steps));
        read.map(Map::Passes, rate(&layers, &passes));
        for (expert, picks) in picks(&layers, &picked) {
            read.picked(expert, picks);
        }
        if let Some(shares) = read.shares() {
            prop_assert_eq!(shares.maps.len(), 3);
            for (map, share) in shares.maps {
                prop_assert!(share <= shares.best, "{} has {} of {}", map, share, shares.best);
            }
        }
    }

    /// Scored a placement a step, with each weight of the prior a read holds the picks of the hottest by the read heats
    /// as they were before it, in at most a step for each weight and one more.
    #[test]
    fn each_weight_holds_what_the_read_heats_before_the_read_place(
        layers in layers(),
        priors in vec(0.001_f64..1.0, 1..30),
        earlier in vec(0_u32..64, 1..30),
        picked in vec((any::<Index>(), 1_u32..64), 1..40),
    ) {
        let every = every(&layers);
        let at = |expert| every.iter().position(|&one| one == expert).unwrap_or(0);
        #[expect(clippy::cast_precision_loss, reason = "a few experts")]
        let prior = |expert| priors[at(expert) % priors.len()] + at(expert) as f64 * 1e-9;
        let before = |expert, weight: TokenCount| {
            f64::from(earlier[at(expert) % earlier.len()]) + f64::from(weight.0) * prior(expert)
        };
        let picks = picks(&layers, &picked);
        let mut read = read(&layers);
        for &(expert, picks) in &picks {
            read.picked(expert, picks);
        }
        let of_read = |expert| picks.iter().filter(|(one, _)| *one == expert).map(|(_, picks)| f64::from(picks.0)).sum::<f64>();
        let ladder: Vec<TokenCount> = (0..u32::BITS).map(|doubling| TokenCount(1 << doubling)).collect();
        let each: Vec<u64> = ladder.iter().map(|&weight| read.held(&read.hottest(|expert| before(expert, weight)))).collect();
        let mut scoring = Scoring::new(read, ladder.clone(), TokenCount(1));
        let mut steps = 1;
        while scoring.step(|expert, weight| before(expert, weight) + of_read(expert)) {
            steps += 1;
        }
        prop_assert!(steps <= ladder.len() + 1, "{} steps", steps);
        let (_, held) = scoring.scored(&mut Past::default());
        prop_assert_eq!(held, each);
    }

    /// Picks told over several passes in any order score as when told at once.
    #[test]
    fn picks_told_in_parts_score_as_told_at_once(
        layers in layers(),
        rates in vec(0_u8..4, 1..30),
        picked in vec((any::<Index>(), 2_u32..64), 1..40).prop_shuffle(),
    ) {
        let at_once = picks(&layers, &picked);
        let mut whole = read(&layers);
        whole.map(Map::Steps, rate(&layers, &rates));
        let mut parts = read(&layers);
        parts.map(Map::Steps, rate(&layers, &rates));
        for &(expert, Picks(picks)) in at_once.iter().rev() {
            parts.picked(expert, Picks(picks / 2));
            parts.picked(expert, Picks(picks - picks / 2));
        }
        let merged = at_once.iter().fold(Vec::<(Owner, u32)>::new(), |mut merged, &(expert, Picks(picks))| {
            match merged.iter_mut().find(|(one, _)| *one == expert) {
                Some((_, all)) => *all += picks,
                None => merged.push((expert, picks)),
            }
            merged
        });
        for (expert, picks) in merged {
            whole.picked(expert, Picks(picks));
        }
        prop_assert_eq!(parts.shares(), whole.shares());
    }
}

proptest! {
    /// A placement adds at most the bytes of the places the cards hold for good, and none where it ranks the experts
    /// held first.
    #[test]
    fn a_placement_adds_at_most_the_places_held(layers in layers(), rates in vec(0_u8..4, 1..30)) {
        let read = read(&layers);
        let held = layers.iter().flatten().filter(|(_, held)| *held).map(|(size, _)| size.0).sum();
        let rate = rate(&layers, &rates);
        prop_assert!(read.adds(&rate).0 <= held);
        let first = |(row, id): Owner| rate((row, id)) + if layers[row][id.0].1 { f64::from(u8::MAX) } else { 0.0 };
        prop_assert_eq!(read.adds(first), Bytes(0));
    }

    /// From reads that took a set time for each token and for each pick missed, the least squares give back the
    /// latter once the reads missed unlike shares of their picks, and nothing while all missed alike.
    #[test]
    fn a_missed_pick_takes_what_the_reads_tell(
        per_token in 1e-5..1e-4_f64,
        per_miss in 1e-6..1e-5_f64,
        reads in vec((1_000_u32..10_000, prop::sample::select(vec![20_u32, 50, 80])), 2..8),
    ) {
        let mut past = Past::default();
        for &(tokens, missed) in &reads {
            let (picks, missed) = (tokens * 100, tokens * missed);
            let took = Duration::from_secs_f64(f64::from(tokens) * per_token + f64::from(missed) * per_miss);
            let (tokens, picks, held) = (u64::from(tokens), u64::from(picks), u64::from(picks - missed));
            past.add(tokens, picks, held, held, took);
        }
        let alike = reads.iter().all(|&(_, missed)| missed == reads[0].1);
        match past.missed() {
            None => prop_assert!(alike),
            Some(missed) => {
                prop_assert!(!alike);
                let off = (missed.as_secs_f64() - per_miss).abs() / per_miss;
                prop_assert!(off < 1e-3, "{:?} for {}", missed, per_miss);
            }
        }
    }
}

/// A read that picked nothing has no shares.
#[test]
fn a_read_without_picks_has_no_shares() {
    let layers = vec![vec![(Bytes(1), true), (Bytes(1), false)]];
    let mut read = read(&layers);
    read.pass(8, 1);
    assert_eq!(read.shares(), None);
}
