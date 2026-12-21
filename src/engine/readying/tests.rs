use super::{Odds, Readying};
use proptest::prelude::*;
use std::time::Duration;

/// Odds over the spans of their parts: shares from none to all, a share gained from all lost to all, up to ten
/// million picks, a missed pick up to 10 µs, and up to 10 s to bring back the loan and what readying moved.
fn odds() -> impl Strategy<Value = Odds> {
    (
        0.0..=1.0,
        0.0..1e7,
        -1.0..=1.0,
        0_u64..10_000,
        0.0..=1.0,
        0_u64..10_000_000_000,
    )
        .prop_map(|(long, picks, gained, missed, done, back)| Odds {
            long,
            picks,
            gained,
            missed: Duration::from_nanos(missed),
            done,
            back: Duration::from_nanos(back),
        })
}

proptest! {
    /// More of what readying saves, or less of what it costs, never turns it from worth it to not.
    #[test]
    fn more_to_save_never_turns_readying_down(odds in odds(), by in 0.0..1.0_f64) {
        let more = [
            Odds { long: (odds.long + by).min(1.0), ..odds },
            Odds { picks: odds.picks * (1.0 + by), ..odds },
            Odds { gained: (odds.gained + by).min(1.0), ..odds },
            Odds { missed: odds.missed.mul_f64(1.0 + by), ..odds },
            Odds { done: (odds.done + by).min(1.0), ..odds },
            Odds { back: odds.back.mul_f64(1.0 - by), ..odds },
        ];
        for (at, more) in more.iter().enumerate() {
            prop_assert!(!odds.worth() || more.worth(), "part {} turned {:?} down as {:?}", at, odds, more);
        }
    }
}

/// Readying that loses picks saves nothing, so any cost outweighs it.
#[test]
fn readying_that_loses_picks_is_not_worth_it() {
    let odds = Odds {
        long: 0.5,
        picks: 1e6,
        gained: -0.1,
        missed: Duration::from_micros(1),
        done: 1.0,
        back: Duration::from_millis(1),
    };
    assert_eq!(odds.saves(), Duration::ZERO);
    assert!(!odds.worth());
}

proptest! {
    /// Of the answers that a long read may follow, every other one readies the cards, the first among them; no other
    /// answer does.
    #[test]
    fn every_other_answer_a_long_read_may_follow_readies_the_cards(long in prop::collection::vec(any::<bool>(), 0..32)) {
        let mut readying = Readying::default();
        let mut may = 0;
        for long in long {
            let readies = readying.readies(long);
            prop_assert_eq!(readies, long && may % 2 == 0);
            may += usize::from(long);
        }
    }
}
