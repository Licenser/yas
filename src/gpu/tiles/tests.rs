use super::{
    Kind, Launched, Soonest, TileCount, TileShape, Tiles, Timing, begins_wider, stq_takes,
};
use crate::backend::TileForm;
use crate::quant::WeightType;
use crate::stats::Milliseconds;
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::iter;
use std::time::Duration;

/// Launches of `rows` rows of one matrix.
fn shape(rows: u32) -> TileShape {
    TileShape {
        launched: Launched::Alone,
        kind: Kind::Rows(WeightType::S8_K),
        rows,
        columns: 3072,
        parts: 1,
    }
}

/// `timing` run to its end, launch `n` of `tiles` tiles in `form` taking `took(n, tiles, form)` microseconds.
fn timed(mut timing: Timing, took: impl Fn(usize, u32, TileForm) -> u64) -> Soonest {
    let mut launches = 0;
    while let Some((tiles, form)) = timing.next() {
        timing.learn(Duration::from_micros(took(launches, tiles.0, form)));
        launches += 1;
    }
    assert_eq!(timing.left, []);
    timing.soonest
}

/// Every count of `counts` in all forms, the one that launches begin with first.
fn in_all_forms(counts: &BTreeSet<u32>) -> Timing {
    let forms = |&tiles| (TileCount(tiles), TileForm::ALL.to_vec());
    Timing::new(shape(9216), counts.iter().map(forms).collect())
}

proptest! {
    /// The form chosen for a count of tiles is the soonest one, up to what times stray by, and any count
    /// between two takes the form of the fewer tiles.
    #[test]
    fn each_count_takes_its_soonest_form(
        counts in btree_set(1..500_u32, 1..8),
        times in vec(vec(1_000..2_000_u64, TileForm::ALL.len()), 8),
        strays in vec(0..10_u64, 64),
        more in 0..500_u32,
    ) {
        let place = |tiles: u32| counts.iter().position(|&count| count == tiles).unwrap();
        let took = |tiles: u32, form: TileForm| {
            times[place(tiles)][TileForm::ALL.iter().position(|&of| of == form).unwrap()]
        };
        let soonest = timed(in_all_forms(&counts), |n, tiles, form| {
            took(tiles, form) + strays[n % strays.len()]
        });
        for &tiles in &counts {
            let least = TileForm::ALL.into_iter().map(|form| took(tiles, form)).min().unwrap();
            let chosen = soonest.at(TileCount(tiles))[0];
            prop_assert!(took(tiles, chosen) <= least + 20, "{tiles} tiles in {chosen:?}");
        }
        let fewer = counts.range(..=more).next_back().or(counts.first()).unwrap();
        prop_assert_eq!(soonest.at(TileCount(more)), soonest.at(TileCount(*fewer)));
    }

    /// Forms that take the same time keep the one launches begin with, while the GPU gets faster or slower
    /// from launch to launch.
    #[test]
    fn forms_as_fast_as_each_other_keep_the_first(
        counts in btree_set(1..500_u32, 1..8),
        drift in -20..20_i64,
    ) {
        let soonest = timed(in_all_forms(&counts), |n, _, _| {
            10_000_u64.strict_add_signed(drift * i64::try_from(n).unwrap())
        });
        for tiles in counts {
            prop_assert_eq!(soonest.at(TileCount(tiles))[0], TileForm::ALL[0]);
        }
    }
}

/// Counts whose launches have one form take no launches, and the times of the others are told.
#[test]
fn only_counts_with_a_choice_are_timed() {
    let counts = vec![
        (TileCount(1), vec![TileForm::Words]),
        (TileCount(2), vec![TileForm::Words, TileForm::Wider]),
        (TileCount(4), vec![TileForm::Wider]),
    ];
    let mut timing = Timing::new(shape(9216), counts);
    let mut launched = Vec::new();
    while let Some((tiles, form)) = timing.next() {
        assert_eq!(tiles, TileCount(2));
        launched.push(form);
        timing.learn(Duration::from_micros(10));
    }
    let [compared] = &timing.compared[..] else {
        panic!("one count had a choice");
    };
    assert_eq!(compared.of.tiles, TileCount(2));
    let told = (compared.ways.iter()).map(|times| (times.way, times.milliseconds.clone()));
    let taken = |form| {
        let times = launched.iter().filter(|of| **of == form).count();
        (form, vec![Milliseconds(0.01); times])
    };
    assert_eq!(
        told.collect::<Vec<_>>(),
        [TileForm::Words, TileForm::Wider].map(taken)
    );
    let form = |tiles| timing.soonest.at(TileCount(tiles))[0];
    assert_eq!(
        [1, 2, 4].map(form),
        [TileForm::Words, TileForm::Words, TileForm::Wider]
    );
}

/// A shape is to be timed once launches meet it or a load expects it, until it is, and never again: not one
/// whose times are known, nor one the GPU had no room for.
#[test]
fn a_shape_is_timed_once() {
    let mut tiles = Tiles::default();
    let [timed, known, roomless] = [128, 256, 384].map(shape);
    for shape in [timed, known, roomless] {
        assert_eq!(tiles.soonest(shape, TileCount(1), |_| true), None);
        tiles.expect(shape);
    }
    assert_eq!(tiles.lacking, BTreeSet::from([timed, known, roomless]));
    tiles.know(
        known,
        Soonest(vec![(TileCount(1), vec![TileForm::Ldmatrix])]),
    );
    assert_eq!(tiles.lacking.pop_first(), Some(timed));
    let mut timing = Timing::new(timed, vec![(TileCount(1), vec![TileForm::Words])]);
    tiles.timing = Some(timing.clone());
    tiles.expect(timed);
    assert_eq!(tiles.lacking.pop_first(), Some(roomless));
    tiles.timing = None;
    tiles.end(timing.clone());
    (timing.shape, timing.soonest) = (roomless, Soonest::default());
    tiles.end(timing);
    let forms = [timed, known, roomless].map(|shape| tiles.soonest(shape, TileCount(9), |_| true));
    assert_eq!(
        forms,
        [Some(TileForm::Words), Some(TileForm::Ldmatrix), None]
    );
    assert!(tiles.lacking.is_empty());
}

/// Launches of matrices in STQ sum in f16 and multiply in FP8, which change their products, only where each is allowed.
#[test]
fn stq_changes_its_products_only_where_allowed() {
    for (in_half, in_fp8) in [(false, false), (false, true), (true, false), (true, true)] {
        let taken: Vec<_> = TileForm::ALL
            .into_iter()
            .filter(|&form| stq_takes(form, in_half, in_fp8))
            .collect();
        let slight = [(in_half, TileForm::Halves), (in_fp8, TileForm::Fp8)];
        let slight = slight.into_iter().filter(|(allowed, _)| *allowed);
        let want: Vec<_> = iter::once(TileForm::Words)
            .chain(slight.map(|(_, form)| form))
            .collect();
        assert_eq!(taken, want);
    }
}

/// A shape is timed anew once a form is allowed that it was not timed in, and not where one of those timed no longer is,
/// whose place the next takes.
#[test]
fn a_shape_lacks_only_forms_it_was_not_timed_in() {
    let timed = |forms: &[TileForm]| Soonest(vec![(TileCount(1), forms.to_vec())]);
    let (words, halves, fp8) = (TileForm::Words, TileForm::Halves, TileForm::Fp8);
    for (known, allowed, holds) in [
        (&[words][..], &[words][..], true),
        (&[words], &[words, fp8], false),
        (&[fp8, words], &[words, fp8], true),
        (&[fp8, words], &[words], true),
        (&[fp8, words], &[words, halves], false),
    ] {
        let counts = [1, 2].map(|tiles| (TileCount(tiles), allowed.to_vec()));
        assert_eq!(
            super::holds(&timed(known), &counts),
            holds,
            "{known:?} for {allowed:?}"
        );
    }
    let mut tiles = Tiles::default();
    tiles.know(shape(128), timed(&[fp8, words]));
    let without = |form| form != fp8;
    assert_eq!(
        tiles.soonest(shape(128), TileCount(1), without),
        Some(words)
    );
}

/// On a GPU of 68 multiprocessors, a launch begins in tiles of 256 tokens where those were timed sooner on a
/// 2080 Ti: from three rounds of its blocks on; the tokens of one tile of 128 never do.
#[test]
fn launches_begin_in_the_tiles_of_256_tokens_where_they_were_sooner() {
    for (rows, tokens, wider) in [
        (9216, 200, false),
        (9216, 300, true),
        (9216, 14_183, true),
        (3072, 1000, false),
        (3072, 14_183, true),
        (262_144, 128, false),
        (262_144, 129, true),
    ] {
        let begins = begins_wider(rows, TileCount::holding(tokens), 3, 68);
        assert_eq!(begins, wider, "{rows} rows, {tokens} tokens");
    }
}
