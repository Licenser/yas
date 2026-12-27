use super::{HostKernel, compared, time_all};
use crate::instructions::Runnable;
use crate::quant::{WeightType, int8, stq};
use crate::tokens::TokenCount;
use serde_json::json;

/// Once a kernel was used, its forms on this CPU are told with the one taken, and with times where there are several.
#[test]
fn the_forms_of_a_used_kernel_are_told() {
    let _ = int8::product(WeightType::T4_K)
        .unwrap()
        .quickest(TokenCount(7));
    let kernel = HostKernel::Products {
        weights: WeightType::T4_K,
        tokens: TokenCount(6),
    };
    let known: Vec<_> = (compared().into_iter())
        .filter(|known| known.of.kernel == kernel)
        .collect();
    let [known] = &known[..] else {
        panic!("told {} times", known.len());
    };
    let ways: Vec<_> = known.ways.iter().map(|way| way.way.as_str()).collect();
    assert!(ways.contains(&known.of.taken.as_str()), "{ways:?}");
    for on in Runnable::choices() {
        let set = on.set().to_string();
        assert!(ways.iter().any(|way| way.starts_with(&set)), "{set}");
    }
    let timed = |timed: usize| (known.ways.iter()).all(|way| way.milliseconds.len() == timed);
    assert!(if ways.len() == 1 { timed(0) } else { !timed(0) });
    let told = serde_json::to_value(known).unwrap();
    let of = json!([
        told["kernel"],
        told["weights"],
        told["tokens"],
        told["taken"]
    ]);
    assert_eq!(of, json!(["products", "T4_K", 6, known.of.taken]));
    assert_eq!(told["ways"][0]["way"], ways[0]);
}

/// Prints what each form of every kernel took, as `yas profile` tells it.
#[test]
#[ignore = "prints times, which count only on a machine that does nothing else"]
fn speeds_of_all_forms() {
    time_all();
    for known in compared() {
        println!("{}", serde_json::to_string(&known).unwrap());
    }
    for known in stq::compared() {
        println!("{}", serde_json::to_string(&known).unwrap());
    }
}
