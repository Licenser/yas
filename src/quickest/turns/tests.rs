use super::{LUCK, MOST_TURNS, TURNS, Turns, clear_of};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;

/// `turns` run to their end, run `n` of the way at `place` taking `took(n, place)` microseconds; and how often each ran.
fn run(mut turns: Turns, ways: usize, took: impl Fn(usize, usize) -> u64) -> (Turns, Vec<usize>) {
    let mut runs = vec![0; ways];
    while let Some(place) = turns.next() {
        turns.learn(Duration::from_micros(took(runs.iter().sum(), place)));
        runs[place] += 1;
    }
    (turns, runs)
}

proptest! {
    /// The way ranked first is the quickest one, up to what times stray by, and every way is ranked once.
    #[test]
    fn the_quickest_is_ranked_first(
        times in vec(1_000..2_000_u64, 1..6),
        strays in vec(0..10_u64, 64),
        seed in any::<u64>(),
    ) {
        let (turns, _) = run(Turns::new(times.len(), seed), times.len(), |n, place| {
            times[place] + strays[n % strays.len()]
        });
        let ranked = turns.ranked();
        prop_assert!(times[ranked[0]] <= times.iter().min().unwrap() + 20);
        let mut places = ranked.clone();
        places.sort_unstable();
        prop_assert_eq!(places, (0..times.len()).collect::<Vec<_>>());
    }

    /// Ways that take the same keep the first in its place, while the machine gets faster or slower from run to run.
    #[test]
    fn a_drift_changes_nothing(ways in 1..6_usize, drift in -20..20_i64, seed in any::<u64>()) {
        let (turns, _) = run(Turns::new(ways, seed), ways, |n, _| {
            10_000_u64.strict_add_signed(drift * i64::try_from(n).unwrap())
        });
        prop_assert_eq!(turns.ranked()[0], 0);
    }

    /// A way runs no more once it cannot take the first's place, and the first runs in every turn of another.
    #[test]
    fn a_way_that_lost_runs_no_more(ways in 2..6_usize, seed in any::<u64>()) {
        let (_, runs) = run(Turns::new(ways, seed), ways, |_, place| if place < 2 { 100 - place as u64 } else { 200 });
        let mut want = vec![2; ways];
        want[..2].fill(TURNS);
        prop_assert_eq!(runs, want);
    }
}

/// A way that takes less in most turns, but not in all but one, does not take the first's place; one long time does not
/// keep it from there.
#[test]
fn a_gain_within_the_scatter_changes_nothing() {
    for seed in 0..16 {
        let mut turns = Turns::new(2, seed);
        let mut slow = [2, 4]
            .into_iter()
            .collect::<std::collections::BTreeSet<usize>>();
        let mut run = 0;
        while let Some(place) = turns.next() {
            let loses = place == 1 && slow.contains(&(run / 2));
            turns.learn(Duration::from_micros(
                [100, if loses { 101 } else { 99 }][place],
            ));
            run += 1;
        }
        assert_eq!(turns.ranked(), [0, 1]);
        slow.pop_last();
        let (mut turns, mut run) = (Turns::new(2, seed), 0);
        while let Some(place) = turns.next() {
            let loses = place == 1 && slow.contains(&(run / 2));
            turns.learn(Duration::from_micros(
                [100, if loses { 500 } else { 99 }][place],
            ));
            run += 1;
        }
        assert_eq!(turns.ranked(), [1, 0]);
    }
}

/// In a coin's throws, so many wins or more are no likelier than what counts as luck, and one fewer is.
#[test]
fn a_clear_win_is_no_luck() {
    let likely = |turns: usize, wins: usize| {
        // The chances of each count of wins after one turn more, from those before.
        let mut chances = vec![1.0];
        for _ in 0..turns {
            let lost = chances.iter().map(|chance| chance / 2.0).chain([0.0]);
            let won = [0.0]
                .into_iter()
                .chain(chances.iter().map(|chance| chance / 2.0));
            chances = lost.zip(won).map(|(lost, won)| lost + won).collect();
        }
        chances[wins..].iter().sum::<f64>()
    };
    for turns in TURNS..=MOST_TURNS {
        let clear = clear_of(turns);
        let luck = 1.0 / f64::from(LUCK);
        assert!(likely(turns, clear) <= luck + 1e-9 && likely(turns, clear - 1) > luck);
    }
    assert_eq!([TURNS, MOST_TURNS].map(clear_of), [6, 21]);
}

/// A way alone is not timed.
#[test]
fn a_way_alone_takes_no_turn() {
    let turns = Turns::new(1, 0);
    assert_eq!((turns.next(), turns.ranked()), (None, vec![0]));
}
