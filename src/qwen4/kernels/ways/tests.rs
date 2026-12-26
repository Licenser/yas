use super::{Reading, Way, Ways, Written};
use crate::backend::ReadShape;
use crate::quant::WeightType;
use crate::qwen4::kernels::PERSIST_TOKENS;
use crate::stats::Milliseconds;
use crate::tokens::TokenCount;
use proptest::prelude::*;
use proptest::sample::subsequence;
use std::time::Duration;

/// Reads of a model's streams after a write.
const READING: Reading = Reading {
    shape: ReadShape {
        down: WeightType::Q8_0,
        copies: 4,
        dim: 2048,
        rank: 256,
        apart: false,
    },
    up: WeightType::Q6_K,
    write: Some(Written::Summed),
};

proptest! {
    /// Passes learn no way until all are timed, and from then on take the soonest of those that there are kernels
    /// for, which alone are timed and told; with one way they take it at once.
    #[test]
    fn reads_go_the_soonest_way_there_is_a_kernel_for(
        ways in subsequence(Way::ALL.to_vec(), 1..=Way::ALL.len()),
        times in [1_000..2_000_u64, 1_000..2_000, 1_000..2_000],
        tokens in 2..=PERSIST_TOKENS,
    ) {
        let took = |way: Way| times[Way::ALL.iter().position(|of| *of == way).unwrap()];
        let mut known = Ways::default();
        let only = (ways.len() == 1).then(|| ways[0]);
        prop_assert_eq!(known.soonest(READING, tokens, || ways.clone()), only);
        while let Some(trial) = known.due() {
            prop_assert_eq!((trial.reading, trial.tokens), (READING, tokens));
            prop_assert!(ways.contains(&trial.way), "{:?} has no kernel", trial.way);
            known.learn(&trial, Duration::from_micros(took(trial.way)));
        }
        let least = ways.iter().map(|&way| took(way)).min();
        let soonest = known.soonest(READING, tokens, || unreachable!("known by now"));
        prop_assert_eq!(soonest.map(took), least);
        let compared = known.compared();
        prop_assert_eq!(compared.len(), usize::from(ways.len() > 1));
        for told in compared {
            prop_assert_eq!(told.of.tokens, TokenCount::of(tokens));
            prop_assert_eq!(told.ways.iter().map(|times| times.way).collect::<Vec<_>>(), &ways[..]);
            for times in told.ways {
                let one = Duration::from_micros(took(times.way)).as_secs_f64() * 1e3;
                prop_assert!(times.milliseconds.iter().all(|time| *time == Milliseconds(one)));
            }
        }
    }
}
