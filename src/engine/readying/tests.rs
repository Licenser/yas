use super::{Odds, Outcomes, Readying};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::time::Duration;

/// The fewest tokens of a long read.
const LONG: TokenCount = TokenCount(1 << 10);

/// A request: whether the cards were readied before it, whether it read long and the doubling of its tokens if so,
/// and the microseconds of a token of its read or of its answer.
type Request = (bool, Option<u32>, u32);

/// Up to 24 requests, long reads of 1K to 32K tokens.
fn requests() -> impl Strategy<Value = Vec<Request>> {
    vec(
        (any::<bool>(), prop::option::of(10_u32..16), 1_u32..1_000),
        0..24,
    )
}

/// The mean of `values`, none of none.
fn mean(values: &[f64]) -> Option<f64> {
    let count = f64::from(u32::try_from(values.len()).ok()?);
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / count)
}

proptest! {
    /// Readying saves long reads what those after none took more a token than those after it of the same doubling of
    /// tokens, each doubling weighing as many reads as it had; it costs the answers to the others what they took more
    /// after it.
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
        let alike = reads.values().filter_map(|[not, readied]| {
            let these = f64::from(u32::try_from(not.len() + readied.len()).ok()?);
            Some((these, these * (mean(not)? - mean(readied)?)))
        });
        let (weight, saved) = alike.fold((0.0, 0.0), |(w, s), (these, saved)| (w + these, s + saved));
        let want = (weight > 0.0).then(|| saved / weight);
        let close = |got: Option<f64>, want: Option<f64>| {
            got.zip(want).map_or(got.is_none() && want.is_none(), |(got, want)| (got - want).abs() <= 1e-9)
        };
        prop_assert!(close(outcomes.saved(), want), "{:?} for {:?}", outcomes.saved(), want);
        let cost = mean(&answers[1]).zip(mean(&answers[0])).map(|(readied, not)| readied - not);
        prop_assert!(close(outcomes.cost(), cost), "{:?} for {:?}", outcomes.cost(), cost);
    }

    /// More saved a token of long reads, or less cost a token of short requests' answers, never turns readying down.
    #[test]
    fn more_to_save_never_turns_readying_down(
        long in 0.0..=1.0_f64,
        read in 0.0..1e5_f64,
        answered in 0.0..1e4_f64,
        saved in -1e-3..1e-3_f64,
        cost in -1e-3..1e-3_f64,
        by in 0.0..1e-3_f64,
    ) {
        let odds = Odds { long, read, answered, saved, cost };
        for more in [Odds { saved: saved + by, ..odds }, Odds { cost: cost - by, ..odds }] {
            prop_assert!(!odds.worth() || more.worth(), "{:?} turned down as {:?}", odds, more);
        }
    }

    /// While requests tell too little, of the answers that a long read may follow every other one readies the cards,
    /// the first among them; no other answer does.
    #[test]
    fn every_other_answer_a_long_read_may_follow_readies_the_cards(long in vec(any::<bool>(), 0..32)) {
        let mut readying = Readying::new(LONG);
        let mut may = 0;
        for long in long {
            prop_assert_eq!(readying.alternates(long), long && may % 2 == 0);
            may += usize::from(long);
        }
    }
}
