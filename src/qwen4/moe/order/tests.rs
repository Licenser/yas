use super::{Order, Orders};
use proptest::collection::btree_set;
use proptest::prelude::*;
use std::time::Duration;

/// More trials than a few counts of tokens need.
const MANY: usize = 200;

proptest! {
    /// Each count of tokens that passes run ends with the order that takes it the least time, whichever takes
    /// another count the least, and the timing comes to an end.
    #[test]
    fn each_count_takes_its_sooner_order(
        counts in btree_set(2..=8_usize, 1..6),
        times in prop::array::uniform9((100..200_u64, 100..200_u64)),
    ) {
        let micros = |tokens: usize, order| match order {
            Order::WithRouter => times[tokens].0,
            Order::WithRoute => times[tokens].1,
        };
        let orders = Orders::default();
        for &tokens in &counts {
            prop_assert_eq!(orders.of(tokens), Order::WithRouter, "{} tokens, untimed", tokens);
        }
        let mut trials = 0;
        // A count's times may put in doubt what is said of another until that one comes again.
        for _ in 0..=2 * counts.len() {
            while let Some(trial) = orders.due() {
                trials += 1;
                prop_assert!(trials < MANY);
                let time = Duration::from_micros(micros(trial.tokens, trial.order));
                orders.learn(trial, Some(time));
            }
            for &tokens in &counts {
                let _ = orders.of(tokens);
            }
        }
        for &tokens in &counts {
            let [router, route] = [Order::WithRouter, Order::WithRoute].map(|order| micros(tokens, order));
            if router != route {
                let sooner = if route < router { Order::WithRoute } else { Order::WithRouter };
                prop_assert_eq!(orders.of(tokens), sooner, "{} tokens: {} and {}", tokens, router, route);
            }
        }
    }
}

/// Where nothing can be timed, passes keep the first order and nothing is due until another pass ran.
#[test]
fn what_cannot_be_timed_is_let_go() {
    let orders = Orders::default();
    let _ = orders.of(4);
    let trial = orders.due().unwrap();
    orders.learn(trial, None);
    assert!(orders.due().is_none());
    assert_eq!(orders.of(4), Order::WithRouter);
    assert!(orders.due().is_some());
}
