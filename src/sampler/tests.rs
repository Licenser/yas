use super::{Sampler, pick};
use crate::openai::{Seed, Temperature, TopP};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;

fn sampler(temperature: f32, top_p: f32, seed: i64) -> Sampler {
    Sampler::new(
        Temperature::try_from(temperature).unwrap(),
        TopP::try_from(top_p).unwrap(),
        Some(Seed(seed)),
    )
}

fn id(index: usize) -> TokenId {
    TokenId(u32::try_from(index).unwrap())
}

/// Each token's weight: its unnormalised probability at `temperature`.
fn weights(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits
        .iter()
        .map(|&l| ((l - max) / temperature).exp().max(0.0))
        .collect()
}

/// The token a full sort picks for draw `u`: heaviest first, lower ids first among equals,
/// keeping each token while the mass before it is below `top_p`.
fn sorted_pick(logits: &[f32], temperature: f32, top_p: f32, u: f64) -> TokenId {
    let weights = weights(logits, temperature);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let mut kept = 0.0;
    let mut nucleus = Vec::new();
    for &i in &order {
        if !nucleus.is_empty() && kept >= f64::from(top_p) * total {
            break;
        }
        kept += f64::from(weights[i]);
        nucleus.push(i);
    }
    walk(&nucleus, &weights, u * kept)
}

/// The first of `tokens` at which the running weight passes `target`.
fn walk(tokens: &[usize], weights: &[f32], target: f64) -> TokenId {
    let mut sum = 0.0;
    for &i in tokens {
        sum += f64::from(weights[i]);
        if sum > target {
            return id(i);
        }
    }
    id(*tokens.iter().rfind(|&&i| weights[i] > 0.0).unwrap())
}

/// Logits with ties, impossible tokens, and near-flat runs whose nucleus spans many candidates.
fn logits() -> impl Strategy<Value = Vec<f32>> {
    let token = |spread: f32| {
        prop_oneof![
            4 => -spread..spread,
            1 => Just(f32::NEG_INFINITY),
            2 => Just(1.0_f32),
            2 => Just(0.5_f32),
        ]
    };
    prop_oneof![vec(token(30.0), 1..400), vec(token(1.0), 65..400)]
        .prop_filter("some token is possible", |l| {
            l.iter().any(|x| x.is_finite())
        })
}

/// How often each token is drawn in `draws` samples.
fn frequencies(sampler: &mut Sampler, logits: &[f32], draws: u32) -> Vec<f64> {
    let mut counts = vec![0_u32; logits.len()];
    for _ in 0..draws {
        counts[sampler.sample(logits).0 as usize] += 1;
    }
    counts
        .iter()
        .map(|&c| f64::from(c) / f64::from(draws))
        .collect()
}

#[test]
fn frequencies_follow_the_tempered_nucleus() {
    let logits = [0.0, 2.0_f32.ln(), 3.0_f32.ln(), f32::NEG_INFINITY];
    let cases: [(f32, f32, [f64; 4]); 3] = [
        (1.0, 1.0, [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 0.0]),
        (0.5, 1.0, [1.0 / 14.0, 4.0 / 14.0, 9.0 / 14.0, 0.0]),
        (1.0, 0.6, [0.0, 0.4, 0.6, 0.0]),
    ];
    for (temperature, top_p, expected) in cases {
        let seen = frequencies(&mut sampler(temperature, top_p, 7), &logits, 60_000);
        for (token, (seen, expected)) in seen.iter().zip(expected).enumerate() {
            assert!(
                (seen - expected).abs() < 0.01,
                "T={temperature} top_p={top_p} token {token}: drawn {seen}, expected {expected}"
            );
        }
    }
}

#[test]
fn nan_logits_are_never_picked_nor_shift_the_rest() {
    let logits = [f32::NAN, 1.0, f32::NAN, 0.5];
    let second = (-0.5_f64).exp() / (1.0 + (-0.5_f64).exp());
    let cases: [(f32, f32, [f64; 4]); 3] = [
        (0.0, 1.0, [0.0, 1.0, 0.0, 0.0]),
        (1.0, 1.0, [0.0, 1.0 - second, 0.0, second]),
        (1.0, 0.1, [0.0, 1.0, 0.0, 0.0]),
    ];
    for (temperature, top_p, expected) in cases {
        let seen = frequencies(&mut sampler(temperature, top_p, 3), &logits, 4000);
        for (token, (seen, expected)) in seen.iter().zip(expected).enumerate() {
            assert!(
                (seen - expected).abs() < 0.03,
                "T={temperature} top_p={top_p} token {token}: drawn {seen}, expected {expected}"
            );
        }
    }
}

#[test]
fn infinite_logits_fall_back_to_the_likeliest_token() {
    let mut sampler = sampler(1.0, 0.5, 5);
    assert_eq!(sampler.sample(&[f32::NEG_INFINITY; 3]), TokenId(0));
    assert_eq!(sampler.sample(&[0.0, f32::INFINITY, 1.0]), TokenId(1));
}

proptest! {
    /// At temperature 0 the likeliest token wins, the lowest id among equals.
    #[test]
    fn zero_temperature_picks_the_likeliest_token(logits in logits(), top_p in 0.0_f32..=1.0) {
        let best = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
            .unwrap();
        prop_assert_eq!(sampler(0.0, top_p, 1).sample(&logits), id(best));
    }

    /// The nucleus is found among a growing set of the likeliest tokens, exactly as a full
    /// sort finds it.
    #[test]
    fn nucleus_picks_match_a_full_sort(
        logits in logits(),
        temperature in 0.05_f32..=2.0,
        top_p in 0.0_f32..1.0,
        u in 0.0_f64..1.0,
    ) {
        let mut candidates = Vec::new();
        prop_assert_eq!(
            pick(&logits, temperature, top_p, u, &mut candidates),
            sorted_pick(&logits, temperature, top_p, u)
        );
    }

    /// With the whole mass in play, the draw walks the tokens in id order.
    #[test]
    fn full_mass_picks_walk_the_vocabulary(
        logits in logits(),
        temperature in 0.05_f32..=2.0,
        u in 0.0_f64..1.0,
    ) {
        let weights = weights(&logits, temperature);
        let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        let all: Vec<usize> = (0..logits.len()).collect();
        let mut candidates = Vec::new();
        prop_assert_eq!(
            pick(&logits, temperature, 1.0, u, &mut candidates),
            walk(&all, &weights, u * total)
        );
    }

    /// A seed fixes the whole run of samples.
    #[test]
    fn a_seed_repeats_its_samples(
        runs in vec(logits(), 1..8),
        temperature in 0.0_f32..=2.0,
        top_p in 0.0_f32..=1.0,
        seed in any::<i64>(),
    ) {
        let (mut a, mut b) = (sampler(temperature, top_p, seed), sampler(temperature, top_p, seed));
        for logits in &runs {
            prop_assert_eq!(a.sample(logits), b.sample(logits));
        }
    }
}
