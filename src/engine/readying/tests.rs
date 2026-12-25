use super::{Guess, Odds, Outcomes, Readying, normal};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::BTreeMap;
use std::time::Duration;

/// The fewest tokens of a long read.
const LONG: TokenCount = TokenCount(1 << 10);

/// A request: whether the cards were readied before it, whether it read long and the doubling of its tokens if so,
/// and the microseconds of a token of its read or of its answer.
type Request = (bool, Option<u32>, u32);

/// Up to 32 requests, long reads of 1K to 8K tokens.
fn requests() -> impl Strategy<Value = Vec<Request>> {
    vec(
        (any::<bool>(), prop::option::of(10_u32..13), 1_u32..1_000),
        0..32,
    )
}

/// The mean of `values` and the variance of that mean, by two passes; none of fewer than two.
fn guess(values: &[f64]) -> Option<Guess> {
    let count = f64::from(u32::try_from(values.len()).ok()?);
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();
    (values.len() > 1).then_some(Guess {
        mean,
        spread: squares / (count - 1.0) / count,
    })
}

/// Whether two guesses of times of a microsecond or more agree to rounding, or are both none.
fn close(got: Option<Guess>, want: Option<Guess>) -> bool {
    let near = |got: f64, want: f64, least: f64| (got - want).abs() <= 1e-9 * want.abs().max(least);
    got.zip(want)
        .map_or(got.is_none() && want.is_none(), |(got, want)| {
            near(got.mean, want.mean, 1e-6) && near(got.spread, want.spread, 1e-12)
        })
}

/// Odds of a long share of requests, the tokens of their reads and of the others' answers, and what readying saves
/// and costs a token as measured.
fn odds() -> impl Strategy<Value = Odds> {
    let guess =
        || (-1e-3..1e-3_f64, 0.0..1e-6_f64).prop_map(|(mean, spread)| Guess { mean, spread });
    (0.0..=1.0_f64, 0.0..1e5_f64, 0.0..1e4_f64, guess(), guess()).prop_map(
        |(long, read, answered, saved, cost)| Odds {
            long,
            read,
            answered,
            saved,
            cost,
        },
    )
}

proptest! {
    /// Readying saves long reads what those after none took more a token than those after it of the same doubling of
    /// tokens, each doubling with two reads after each weighing as many reads as it had, its spread so weighed; it
    /// costs the answers to the others what they took more after it.
    #[test]
    fn readying_is_told_by_requests_alike(requests in requests()) {
        let mut outcomes = Outcomes::default();
        let (mut reads, mut answers) = (BTreeMap::<u32, [Vec<f64>; 2]>::new(), [Vec::new(), Vec::new()]);
        for &(readied, long, micros) in &requests {
            let per_token = f64::from(micros) * 1e-6;
            let took = |tokens: u32| (TokenCount(tokens), Duration::from_secs_f64(per_token * f64::from(tokens)));
            let took_by = if readied { &mut outcomes.readied } else { &mut outcomes.not };
            if let Some(doubling) = long {
                took_by.add(Some(took(1 << doubling)), Some(took(7)), LONG);
                reads.entry(doubling).or_default()[usize::from(readied)].push(per_token);
            } else {
                took_by.add(Some(took(LONG.0 - 1)), Some(took(64)), LONG);
                answers[usize::from(readied)].push(per_token);
            }
        }
        let alike: Vec<_> = reads.values().filter_map(|[not, readied]| {
            let these = f64::from(u32::try_from(not.len() + readied.len()).ok()?);
            let (not, readied) = (guess(not)?, guess(readied)?);
            Some((these, not.mean - readied.mean, not.spread + readied.spread))
        }).collect();
        let weight: f64 = alike.iter().map(|&(these, ..)| these).sum();
        let saved = (weight > 0.0).then(|| Guess {
            mean: alike.iter().map(|&(these, saved, _)| these / weight * saved).sum(),
            spread: alike.iter().map(|&(these, _, spread)| (these / weight).powi(2) * spread).sum(),
        });
        prop_assert!(close(outcomes.saved(), saved), "{:?} for {:?}", outcomes.saved(), saved);
        let cost = guess(&answers[1]).zip(guess(&answers[0])).map(|(readied, not)| Guess {
            mean: readied.mean - not.mean,
            spread: readied.spread + not.spread,
        });
        prop_assert!(close(outcomes.cost(), cost), "{:?} for {:?}", outcomes.cost(), cost);
    }

    /// More saved a token of long reads, or less cost a token of short requests' answers, never turns readying down,
    /// as measured nor as drawn from the same stream.
    #[test]
    fn more_to_save_never_turns_readying_down(odds in odds(), by in 0.0..1e-3_f64, seed in any::<u64>()) {
        let saved = Guess { mean: odds.saved.mean + by, ..odds.saved };
        let cost = Guess { mean: odds.cost.mean - by, ..odds.cost };
        let drawn = |odds: &Odds| odds.drawn(&mut StdRng::seed_from_u64(seed));
        for more in [Odds { saved, ..odds }, Odds { cost, ..odds }] {
            prop_assert!(!odds.worth() || more.worth(), "{:?} turned down as {:?}", odds, more);
            prop_assert!(!drawn(&odds) || drawn(&more), "{:?} turned down as {:?}", odds, more);
        }
    }

    /// The surer the measurements, the more seldom the choice they favour less is drawn from the same stream; sure,
    /// never.
    #[test]
    fn surer_measurements_draw_the_other_choice_less(odds in odds(), surer in 0.0..1.0_f64, seed in any::<u64>()) {
        let against = |odds: Odds| {
            let mut rng = StdRng::seed_from_u64(seed);
            (0..64).filter(|_| odds.drawn(&mut rng) != odds.worth()).count()
        };
        let sure = |by: f64| Odds {
            saved: Guess { spread: odds.saved.spread * by, ..odds.saved },
            cost: Guess { spread: odds.cost.spread * by, ..odds.cost },
            ..odds
        };
        prop_assert!(against(sure(surer)) <= against(odds));
        prop_assert_eq!(against(sure(0.0)), 0);
    }

    /// While requests tell too little, readying is tried after an answer that a long read may follow where the last
    /// such answer left the cards as they were, the first among them; after no other answer.
    #[test]
    fn readying_is_tried_where_the_last_time_left_the_cards_as_they_were(answers in vec((any::<bool>(), any::<bool>()), 0..32)) {
        let mut readying = Readying::new(LONG);
        let mut began = false;
        for (long, begins) in answers {
            let tried = readying.alternates(long);
            prop_assert_eq!(tried, long && !began);
            if long {
                began = tried && begins;
                readying.alternated(began);
            }
        }
    }
}

/// The standard normal's draws have a mean of 0 and a variance of 1.
#[test]
fn normal_draws_are_standard() {
    let mut rng = StdRng::seed_from_u64(5);
    let draws: Vec<f64> = (0..100_000).map(|_| normal(&mut rng)).collect();
    let guess = guess(&draws).unwrap();
    let variance = guess.spread * 1e5;
    assert!(
        guess.mean.abs() < 0.02 && (variance - 1.0).abs() < 0.02,
        "{guess:?}"
    );
}
