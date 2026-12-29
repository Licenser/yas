use super::operations::spans;
use super::{Alone, Build, Operation, ROUNDS, Ran, difference};
use crate::gpu::{Architecture, Gpu};
use crate::quant::WeightType;
use proptest::prelude::*;

proptest! {
    /// The experts' spans lie one after another and take every row, the first experts' the most.
    #[test]
    fn experts_share_all_rows(experts in 1_usize..100, rows in 0_usize..10_000) {
        let spans = spans(experts, rows);
        prop_assert_eq!(spans.len(), experts);
        let mut end = 0;
        for &(first, count) in &spans {
            prop_assert_eq!(first, end);
            end += count;
        }
        prop_assert_eq!(end, rows);
        prop_assert!(spans[0].1 + 1 >= spans[experts - 1].1);
    }
}

#[test]
fn results_differ_by_their_largest_difference() {
    assert!(difference(&[1.0, -4.0], &[1.0, -4.0]).abs() < f64::EPSILON);
    assert!((difference(&[1.0, -4.0], &[2.0, -4.0]) - 0.25).abs() < f64::EPSILON);
    assert!(difference(&[1.0], &[f32::NAN]).is_infinite());
    assert!(difference(&[1.0], &[1.0, 2.0]).is_infinite());
}

/// Every type of weights is timed in products and in experts.
#[test]
fn every_type_is_timed() {
    let all = Operation::all();
    for kind in WeightType::ALL {
        let format = kind.format();
        let in_products =
            |of: &Operation| matches!(of, Operation::Product { kind, .. } if *kind == format);
        let in_experts =
            |of: &Operation| matches!(of, Operation::Experts { kind, .. } if *kind == format);
        assert!(all.iter().any(in_products), "products in {format}");
        assert!(all.iter().any(in_experts), "experts in {format}");
    }
}

/// Every operation runs by each build of Blackwell's kernels, and gives what yas's own gives with the same options.
#[test]
fn every_build_gives_the_same_results() {
    let mut wrong = Vec::new();
    for ordinal in Gpu::roomiest_of_each_architecture().unwrap() {
        if Gpu::new(ordinal).unwrap().architecture() != Architecture::Blackwell {
            continue;
        }
        let alone = Alone::open(ordinal, &Build::all()).unwrap();
        for operation in Operation::small() {
            let timed = alone.time(operation).unwrap();
            for of in timed.builds {
                let Ran::Took(took) = of.ran else {
                    wrong.push(format!("{operation:?} by {:?}: {:?}", of.build, of.ran));
                    continue;
                };
                assert_eq!(took.milliseconds.len(), ROUNDS, "{operation:?}");
                // Products in FP8 round weights and tokens.
                let most = if of.build == Build::OwnInFp8 {
                    0.2
                } else {
                    1e-3
                };
                let differs = took.differs.unwrap();
                if differs > most {
                    wrong.push(format!("{operation:?} by {:?}: {differs}", of.build));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
