use super::{
    Allowed, CUT, Cuts, Recommended, Sampler, Settings, floor_at, greedy, light_weight, pick,
    pick_cut,
};
use crate::fixture::needed;
use crate::logits::{Logits, Needs};
use crate::model_files::{Metadata, Value};
use crate::openai::{
    FrequencyPenalty, LogitBias, MinP, PresencePenalty, RepetitionPenalty, Seed, Temperature, TopK,
    TopP,
};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;

fn sampler(temperature: f32, top_p: f32, seed: i64) -> Sampler {
    let settings = Settings {
        temperature: Temperature::try_from(temperature).unwrap(),
        top_p: TopP::try_from(top_p).unwrap(),
        seed: Some(Seed(seed)),
        ..Settings::default()
    };
    Sampler::new(settings, &[])
}

/// A file's values out of their range or of another type are left out, the others kept.
#[test]
fn a_file_recommends_only_values_that_can_be_asked_for() {
    let of = |temp: Value, top_k: Value| -> Recommended {
        let stated = [
            ("temp", temp),
            ("top_k", top_k),
            ("min_p", Value::F32(0.05)),
        ];
        let stated = stated.map(|(name, value)| (format!("general.sampling.{name}"), value));
        Recommended::from_metadata(&stated.into_iter().collect::<Metadata>())
    };
    let min_p = MinP::try_from(0.05).ok();
    let kept = Recommended {
        min_p,
        ..Recommended::default()
    };
    assert_eq!(of(Value::F32(2.5), Value::I32(-2)), kept);
    assert_eq!(of(Value::String("hot".into()), Value::F32(20.0)), kept);
    let every = Recommended {
        temperature: Temperature::try_from(0.6).ok(),
        top_k: Some(TopK(0)),
        ..kept
    };
    assert_eq!(of(Value::F32(0.6), Value::I32(-1)), every);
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
    nucleus_pick(&heaviest_first(&weights), &weights, top_p, u)
}

/// The tokens heaviest first, lower ids first among equals.
fn heaviest_first(weights: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
    order
}

/// The token draw `u` picks among the first tokens of `order`, each kept while the mass before it
/// is below `top_p`.
fn nucleus_pick(order: &[usize], weights: &[f32], top_p: f32, u: f64) -> TokenId {
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let mut kept = 0.0;
    let mut nucleus = Vec::new();
    for &i in order {
        if !nucleus.is_empty() && kept >= f64::from(top_p) * total {
            break;
        }
        kept += f64::from(weights[i]);
        nucleus.push(i);
    }
    walk(&nucleus, weights, u * kept)
}

/// The token the whole computation picks: in id order with the whole mass, else from the sorted
/// nucleus.
fn reference_pick(logits: &[f32], temperature: f32, top_p: f32, u: f64) -> TokenId {
    if top_p < 1.0 {
        return sorted_pick(logits, temperature, top_p, u);
    }
    let weights = weights(logits, temperature);
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let all: Vec<usize> = (0..logits.len()).collect();
    walk(&all, &weights, u * total)
}

/// Each prefix's weight in `order`, summed in that order.
fn running_sums(order: impl Iterator<Item = f32>) -> Vec<f64> {
    order
        .scan(0.0, |sum, w| {
            *sum += f64::from(w);
            Some(*sum)
        })
        .collect()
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

/// The token a full sort picks for draw `u` at `temperature`, each of `cuts` made in turn.
fn sorted_cut_pick(logits: &[f32], temperature: f32, cuts: Cuts, u: f64) -> TokenId {
    let weights = weights(logits, temperature);
    let mass = |tokens: &[usize]| -> f64 { tokens.iter().map(|&i| f64::from(weights[i])).sum() };
    let mut kept = heaviest_first(logits);
    kept.truncate(cuts.top_k);
    kept.sort_unstable();
    if cuts.top_p < 1.0 {
        let share = f64::from(cuts.top_p) * mass(&kept);
        kept.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
        let sums = running_sums(kept.iter().map(|&i| weights[i]));
        let ends = sums.iter().position(|&sum| sum >= share);
        kept.truncate(ends.map_or(kept.len(), |last| last + 1));
    }
    kept.retain(|&i| weights[i] >= cuts.min_p);
    walk(&kept, &weights, u * mass(&kept))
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

/// Logits shaped like the model's: a few likely tokens near the maximum and a long tail 15 to 40
/// below it.
fn model_logits() -> impl Strategy<Value = Vec<f32>> {
    (
        -10.0_f32..30.0,
        vec(15.0_f32..40.0, 1000..4000),
        vec((any::<Index>(), 0.0_f32..8.0), 1..24),
    )
        .prop_map(|(top, tail, likely)| {
            let mut logits: Vec<f32> = tail.iter().map(|below| top - below).collect();
            for (at, below) in likely {
                let at = at.index(logits.len());
                logits[at] = top - below;
            }
            logits
        })
}

/// Where a token's logit lies: this many temperatures below the maximum, or this many floats
/// from the cut.
#[derive(Clone, Copy, Debug)]
enum Place {
    Below(f32),
    Cut(i32),
}

/// `x` moved `steps` floats up, or down when negative.
fn nudge(x: f32, steps: i32) -> f32 {
    (0..steps.unsigned_abs()).fold(x, |x, _| {
        if steps > 0 {
            x.next_up()
        } else {
            x.next_down()
        }
    })
}

/// The floats nearest `x`: two below, itself and two above.
fn around(x: f64) -> [f64; 5] {
    [
        x.next_down().next_down(),
        x.next_down(),
        x,
        x.next_up(),
        x.next_up().next_up(),
    ]
}

/// The f32 nearest `x`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "rounding to f32 is the point"
)]
fn narrow(x: f64) -> f32 {
    x as f32
}

/// Which of the heavy tokens below the likely ones a case keeps.
#[derive(Clone, Copy, Debug)]
enum Heavy {
    All,
    OffTheCut,
    None,
}

/// Logits and their temperature: the maximum and a few likely tokens with equal weights, tokens
/// within floats of the cut on either side, a block just below it whose weights add up to more
/// than a step of `top_p`, and a far tail.
fn cut_logits() -> impl Strategy<Value = (Vec<f32>, f32)> {
    let place = prop_oneof![
        2 => (3.0..CUT).prop_map(Place::Below),
        2 => (-4..=4).prop_map(Place::Cut),
        8 => (-40..-4).prop_map(Place::Cut),
        3 => (CUT + 0.5..2.0 * CUT).prop_map(Place::Below),
    ];
    let likely = (any::<Index>(), select(vec![0.0_f32, 0.25, 1.0, 3.0]));
    let temperature = prop_oneof![Just(1.0_f32), Just(0.5), 0.05_f32..=2.0];
    (
        temperature,
        -4.0_f32..4.0,
        vec(place, 100..300),
        vec(likely, 1..5),
        select(vec![Heavy::All, Heavy::OffTheCut, Heavy::None]),
    )
        .prop_map(|(temperature, top, places, likely, heavy)| {
            let cut = top - CUT * temperature;
            let mut logits: Vec<f32> = places
                .iter()
                .map(|&place| match place {
                    Place::Below(below) => top - below * temperature,
                    Place::Cut(steps) => nudge(cut, steps),
                })
                .collect();
            for (at, below) in likely {
                logits.insert(at.index(logits.len() + 1), top - below * temperature);
            }
            let keep = |scaled: f32| match heavy {
                Heavy::All => true,
                Heavy::OffTheCut => scaled != -CUT,
                Heavy::None => !(3.5..=CUT).contains(&-scaled),
            };
            logits.retain(|&logit| keep((logit - top) / temperature));
            (logits, temperature)
        })
}

/// Cuts of every kind, each made or not; a `min_p` of 1e-9 lies below the heavy tokens' weights.
fn cuts() -> impl Strategy<Value = Cuts> {
    let top_k = prop_oneof![1..80_usize, 80..500_usize, Just(usize::MAX)];
    let top_p = prop_oneof![Just(1.0_f32), 0.0_f32..1.0];
    let min_p = prop_oneof![Just(0.0_f32), Just(1e-9_f32), 0.0_f32..0.1, 0.0_f32..=1.0];
    (top_k, top_p, min_p).prop_map(|(top_k, top_p, min_p)| Cuts {
        top_k,
        top_p,
        min_p,
    })
}

/// A `min_p`, a temperature and rows of logits: the maximum, then tokens within floats of the lowest
/// logit `min_p` keeps, ties among them, and others of which it keeps every one, none or some.
fn min_p_logits() -> impl Strategy<Value = (f32, f32, Vec<Vec<f32>>)> {
    let min_p = prop_oneof![
        Just(0.005_f32),
        Just(1.0),
        1e-8_f32..1e-4,
        1e-4_f32..0.1,
        0.1_f32..=1.0
    ];
    let temperature = prop_oneof![Just(1.0_f32), 0.05_f32..=2.0];
    let row = |edge: f32| {
        let kept = 0.0..=-edge;
        let cut = -edge + 0.01..60.0_f32;
        let others = prop_oneof![
            kept.clone().prop_map(Some),
            cut.clone().prop_map(Some),
            Just(None)
        ];
        let others = prop_oneof![
            vec(kept.prop_map(Some), 0..200),
            vec(cut.prop_map(Some), 0..200),
            vec(others, 0..200),
        ];
        (-30.0_f32..30.0, vec(-4..=4, 0..100), others, any::<Index>())
    };
    (min_p, temperature).prop_flat_map(move |(min_p, temperature)| {
        let edge = min_p.ln();
        let rows = row(edge).prop_map(move |(top, near, others, at)| {
            let near = near
                .iter()
                .map(|&steps| nudge(top + edge * temperature, steps));
            let others = others.iter().enumerate().map(|(i, below)| match below {
                Some(below) => top - below * temperature,
                None if i % 2 == 0 => f32::NAN,
                None => f32::NEG_INFINITY,
            });
            let mut logits: Vec<f32> = others
                .chain(near)
                .map(|l| if l > top { top } else { l })
                .collect();
            // The tokens at the edge lie among the others.
            let middle = at.index(logits.len() + 1);
            logits.rotate_left(middle);
            logits.insert(middle, top);
            logits
        });
        (Just(min_p), Just(temperature), vec(rows, 1..5))
    })
}

/// Settings that pick the likeliest token after these penalties.
fn penalized(presence: f32, frequency: f32, repetition: f32) -> Settings {
    Settings {
        temperature: Temperature::try_from(0.0_f32).unwrap(),
        presence_penalty: PresencePenalty::try_from(presence).unwrap(),
        frequency_penalty: FrequencyPenalty::try_from(frequency).unwrap(),
        repetition_penalty: RepetitionPenalty::try_from(repetition).unwrap(),
        ..Settings::default()
    }
}

/// How often each token is drawn in `draws` samples.
fn frequencies(sampler: &mut Sampler, logits: &[f32], draws: u32) -> Vec<f64> {
    let mut counts = vec![0_u32; logits.len()];
    for _ in 0..draws {
        counts[sampler.sample(&mut logits.to_vec()).0 as usize] += 1;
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

/// Four tokens that weigh 1 to 4, cut alone and in turn: `top_p` takes its share of what `top_k`
/// left, and `min_p` does not shrink that share.
#[test]
fn frequencies_follow_the_cuts_in_turn() {
    let logits = [0.0, 2.0_f32.ln(), 3.0_f32.ln(), 4.0_f32.ln()];
    let cases: [(u32, f32, f32, [f64; 4]); 5] = [
        (2, 1.0, 0.0, [0.0, 0.0, 3.0 / 7.0, 4.0 / 7.0]),
        (0, 1.0, 0.4, [0.0, 2.0 / 9.0, 3.0 / 9.0, 4.0 / 9.0]),
        (0, 0.42, 0.0, [0.0, 0.0, 3.0 / 7.0, 4.0 / 7.0]),
        (3, 0.42, 0.0, [0.0, 0.0, 0.0, 1.0]),
        (0, 0.5, 0.6, [0.0, 0.0, 3.0 / 7.0, 4.0 / 7.0]),
    ];
    for (top_k, top_p, min_p, expected) in cases {
        let settings = Settings {
            top_p: TopP::try_from(top_p).unwrap(),
            top_k: TopK(top_k),
            min_p: MinP::try_from(min_p).unwrap(),
            seed: Some(Seed(11)),
            ..Settings::default()
        };
        let seen = frequencies(&mut Sampler::new(settings, &[]), &logits, 60_000);
        for (token, (seen, expected)) in seen.iter().zip(expected).enumerate() {
            assert!(
                (seen - expected).abs() < 0.01,
                "top_k={top_k} top_p={top_p} min_p={min_p} token {token}: drawn {seen}, expected \
                 {expected}"
            );
        }
    }
}

/// The presence penalty weighs a token of the answer once, the frequency penalty each time, and
/// the repetition penalty one of the prompt too, whose negative logit it moves down.
#[test]
fn penalties_turn_the_pick_to_other_tokens() {
    let likely = [1.0, 0.9, -1.0];
    let unlikely = [-1.0, -1.5, -5.0];
    let cases: [(Settings, [f32; 3], [u32; 4]); 4] = [
        (penalized(0.5, 0.0, 1.0), likely, [0, 1, 0, 0]),
        (penalized(0.0, 0.5, 1.0), likely, [0, 1, 0, 1]),
        (penalized(0.0, 0.0, 2.0), likely, [1, 0, 0, 0]),
        (penalized(0.0, 0.0, 2.0), unlikely, [1, 0, 0, 0]),
    ];
    for (settings, logits, expected) in cases {
        let mut sampler = Sampler::new(settings.clone(), &[TokenId(0)]);
        let picks = expected.map(|_| sampler.sample(&mut logits.to_vec()).0);
        assert_eq!(picks, expected, "{settings:?} {logits:?}");
    }
}

/// Token 0 is the likeliest if its bias is added after the repetition penalty, token 1 without
/// biases, and token 2 once the biases are added first.
#[test]
fn biases_are_added_before_the_penalties() {
    let bias = |token, by: f32| (TokenId(token), LogitBias::try_from(by).unwrap());
    let settings = Settings {
        logit_bias: HashMap::from([bias(0, 3.0), bias(1, -2.0)]),
        ..penalized(0.0, 0.0, 2.0)
    };
    let mut sampler = Sampler::new(settings, &[TokenId(0)]);
    assert_eq!(sampler.sample(&mut [1.0, 4.0, 2.5]), TokenId(2));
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
    assert_eq!(sampler.sample(&mut [f32::NEG_INFINITY; 3]), TokenId(0));
    assert_eq!(sampler.sample(&mut [0.0, f32::INFINITY, 1.0]), TokenId(1));
}

/// Logits of few values, so that most are equal to others and either zero stands beside the other.
fn tied_logits() -> impl Strategy<Value = Vec<f32>> {
    let (nan, starved) = (f32::NAN, f32::NEG_INFINITY);
    let values = select(vec![
        vec![starved, nan],
        vec![-0.0, 0.0],
        vec![-0.0, 0.0, -1.5, starved],
        vec![-3.0, 0.25, 2.0, nan],
        vec![1.0, 2.0, f32::INFINITY],
    ]);
    values.prop_flat_map(|values| vec(select(values), 1..300))
}

/// Bits of the tokens a pick is made among: few, any, or whole words of them.
fn allowed_words() -> impl Strategy<Value = Vec<u32>> {
    let word = prop_oneof![
        2 => Just(0_u32),
        2 => Just(u32::MAX),
        2 => (0..32_u32).prop_map(|bit| 1 << bit),
        1 => any::<u32>(),
    ];
    prop_oneof![vec(word, 1..130), vec(Just(u32::MAX), 130)]
}

/// Biases and penalties weigh the tokens a pick is made among, and the penalties count what it picks.
#[test]
fn a_pick_among_tokens_is_weighed_as_any_other() {
    let allowed = Allowed::new(&[0b110]).unwrap();
    let mut sampler = Sampler::new(penalized(0.5, 0.0, 1.0), &[]);
    let picks = [(); 3].map(|()| sampler.pick_among(&mut [9.0, 1.0, 0.9], allowed).0);
    assert_eq!(picks, [1, 2, 1]);
    let bias = LogitBias::try_from(1.0).unwrap();
    let settings = Settings {
        logit_bias: HashMap::from([(TokenId(0), bias), (TokenId(2), bias)]),
        ..penalized(0.0, 0.0, 1.0)
    };
    let picked = Sampler::new(settings, &[]).pick_among(&mut [9.0, 1.0, 0.9], allowed);
    assert_eq!(picked, TokenId(2));
    assert!(Allowed::new(&[0, 0]).is_none());
}

/// The sampler needs no more than the likeliest logits, unless something weighs others or no
/// `top_k` leaves them out.
#[test]
fn a_sampler_needs_what_its_settings_read() {
    let needs = |settings: Settings| Sampler::new(settings, &[]).needs();
    let top_k = |top_k| Settings {
        top_k: TopK(top_k),
        ..Settings::default()
    };
    let greedy = Settings {
        temperature: Temperature::try_from(0.0).unwrap(),
        ..top_k(20)
    };
    assert_eq!(needs(top_k(20)), Needs::Likeliest(20));
    assert_eq!(needs(top_k(0)), Needs::All);
    assert_eq!(needs(greedy.clone()), Needs::Greedy);
    assert_eq!(needs(penalized(0.5, 0.0, 1.0)), Needs::All);
    let bias = LogitBias::try_from(1.0).unwrap();
    let biased = Settings {
        logit_bias: HashMap::from([(TokenId(3), bias)]),
        ..greedy
    };
    assert_eq!(needs(biased), Needs::All);
}

proptest! {
    /// Given what it needs of the logits, a sampler picks the tokens it picks from all of them.
    #[test]
    fn what_a_sampler_needs_gives_the_picks_of_all_logits(
        rows in vec(prop_oneof![logits(), tied_logits(), model_logits()], 1..6),
        temperature in prop_oneof![1 => Just(0.0_f32), 4 => 0.05_f32..=2.0],
        top_k in prop_oneof![4 => 1..80_u32, 1 => Just(0_u32), 1 => 80..5000_u32],
        top_p in prop_oneof![Just(1.0_f32), 0.0_f32..=1.0],
        min_p in prop_oneof![Just(0.0_f32), Just(1e-9_f32), 0.0_f32..0.1, 0.0_f32..=1.0],
        seed in any::<i64>(),
    ) {
        let settings = Settings {
            temperature: Temperature::try_from(temperature).unwrap(),
            top_p: TopP::try_from(top_p).unwrap(),
            top_k: TopK(top_k),
            min_p: MinP::try_from(min_p).unwrap(),
            seed: Some(Seed(seed)),
            ..Settings::default()
        };
        let mut whole = Sampler::new(settings.clone(), &[]);
        let mut handed = Sampler::new(settings, &[]);
        for row in rows {
            let mut some = needed(&row, handed.needs());
            let want = whole.pick(&mut Logits::All(row));
            prop_assert_eq!(handed.pick(&mut some), want);
        }
    }

    /// A pick among some tokens is the pick of a model that has no others: the cuts are made in what
    /// is left, one number is drawn a token, and tokens past the last word are left out.
    #[test]
    fn a_pick_among_tokens_is_that_of_a_vocabulary_of_them(
        rows in vec(
            (prop_oneof![logits(), tied_logits(), model_logits()], allowed_words()),
            1..6,
        ),
        temperature in prop_oneof![1 => Just(0.0_f32), 4 => 0.05_f32..=2.0],
        cuts in cuts(),
        seed in any::<i64>(),
    ) {
        let top_k = u32::try_from(cuts.top_k).unwrap_or(0);
        let settings = Settings {
            temperature: Temperature::try_from(temperature).unwrap(),
            top_p: TopP::try_from(cuts.top_p).unwrap(),
            top_k: TopK(top_k),
            min_p: MinP::try_from(cuts.min_p).unwrap(),
            seed: Some(Seed(seed)),
            ..Settings::default()
        };
        let mut among = Sampler::new(settings.clone(), &[]);
        let mut alone = Sampler::new(settings, &[]);
        for (mut row, words) in rows {
            // Zeros of either sign are equal, and which of equals a cut keeps goes by where its runs end.
            for logit in &mut row {
                *logit += 0.0;
            }
            let held = |at: &usize| words.get(at / 32).is_some_and(|word| word >> (at % 32) & 1 == 1);
            let kept: Vec<usize> = (0..row.len()).filter(held).collect();
            prop_assume!(!kept.is_empty());
            let mut left: Vec<f32> = kept.iter().map(|&at| row[at]).collect();
            let want = id(kept[alone.sample(&mut left).0 as usize]);
            let picked = among.pick_among(&mut row, Allowed::new(&words).unwrap());
            prop_assert_eq!(picked, want);
        }
    }

    /// A token taken in place of a pick leaves the sampler as its pick does: each token after it
    /// is the same, by the draws and by the penalties.
    #[test]
    fn a_taken_token_counts_as_a_pick(
        rows in vec(vec(-4.0_f32..4.0, 12), 2..12),
        temperature in prop_oneof![Just(0.0_f32), 0.5_f32..=2.0],
        seed in any::<i64>(),
        at in any::<Index>(),
    ) {
        let settings = Settings {
            temperature: Temperature::try_from(temperature).unwrap(),
            seed: Some(Seed(seed)),
            ..penalized(0.5, 0.5, 1.5)
        };
        let mut picking = Sampler::new(settings.clone(), &[]);
        let mut taking = Sampler::new(settings, &[]);
        let at = at.index(rows.len());
        for (place, row) in rows.iter().enumerate() {
            let picked = picking.sample(&mut row.clone());
            if place == at {
                taking.take(picked);
            } else {
                prop_assert_eq!(taking.sample(&mut row.clone()), picked, "{}", place);
            }
        }
    }

    /// At temperature 0 the likeliest token wins, the lowest id among equals.
    #[test]
    fn zero_temperature_picks_the_likeliest_token(logits in logits(), top_p in 0.0_f32..=1.0) {
        let best = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
            .unwrap();
        prop_assert_eq!(sampler(0.0, top_p, 1).sample(&mut logits.clone()), id(best));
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

    /// The cuts leave the tokens a full sort leaves when it makes them in turn.
    #[test]
    fn cut_picks_match_a_full_sort(
        logits in prop_oneof![logits(), model_logits()],
        temperature in 0.05_f32..=2.0,
        cuts in cuts(),
        u in 0.0_f64..1.0,
    ) {
        let mut candidates = Vec::new();
        prop_assert_eq!(
            pick_cut(&logits, temperature, cuts, u, &mut candidates),
            sorted_cut_pick(&logits, temperature, cuts, u)
        );
    }

    /// `min_p` alone keeps the tokens whose rounded weight reaches it, those at its edge too, and
    /// each seed's draws fall among them as where every token is weighed.
    #[test]
    fn min_p_alone_draws_among_the_tokens_whose_weights_reach_it(
        (min_p, temperature, rows) in min_p_logits(),
        seed in any::<i64>(),
    ) {
        let settings = Settings {
            temperature: Temperature::try_from(temperature).unwrap(),
            min_p: MinP::try_from(min_p).unwrap(),
            seed: Some(Seed(seed)),
            ..Settings::default()
        };
        let mut sampler = Sampler::new(settings, &[]);
        let mut numbers = StdRng::seed_from_u64(seed.cast_unsigned());
        let cuts = Cuts { top_k: usize::MAX, top_p: 1.0, min_p };
        for logits in rows {
            let want = sorted_cut_pick(&logits, temperature, cuts, numbers.random());
            prop_assert_eq!(sampler.sample(&mut logits.clone()), want);
        }
    }

    /// Cuts that leave every token draw what is drawn without them.
    #[test]
    fn cuts_that_leave_every_token_change_no_pick(
        logits in logits(),
        temperature in 0.05_f32..=2.0,
        top_p in prop_oneof![Just(1.0_f32), 0.0_f32..1.0],
        spare in 0..3_usize,
        u in 0.0_f64..1.0,
    ) {
        let cuts = Cuts { top_k: logits.len() + spare, top_p, min_p: 0.0 };
        let (mut candidates, mut others) = (Vec::new(), Vec::new());
        prop_assert_eq!(
            pick_cut(&logits, temperature, cuts, u, &mut candidates),
            pick(&logits, temperature, top_p, u, &mut others)
        );
    }

    /// A request that sets neither `top_k` nor `min_p` draws one number a token from its seed's
    /// sequence, and `pick` answers it.
    #[test]
    fn without_top_k_and_min_p_the_seeds_numbers_decide_each_pick(
        runs in vec(logits(), 1..8),
        temperature in 0.05_f32..=2.0,
        top_p in 0.0_f32..=1.0,
        seed in any::<i64>(),
    ) {
        let mut sampler = sampler(temperature, top_p, seed);
        let mut numbers = StdRng::seed_from_u64(seed.cast_unsigned());
        let mut candidates = Vec::new();
        for logits in &runs {
            let want = pick(logits, temperature, top_p, numbers.random(), &mut candidates);
            prop_assert_eq!(sampler.sample(&mut logits.clone()), want);
        }
    }

    /// Each pick of an answer is the likeliest token once every token in front of it is weighed,
    /// and the logits of the tokens that are not stay as they are.
    #[test]
    fn penalties_weigh_the_tokens_in_front_of_each_pick(
        prompt in vec((0..12_u32).prop_map(TokenId), 0..8),
        rows in vec(vec(-4.0_f32..4.0, 12), 1..16),
        presence in prop_oneof![Just(0.0_f32), -2.0_f32..=2.0],
        frequency in prop_oneof![Just(0.0_f32), -2.0_f32..=2.0],
        repetition in prop_oneof![Just(1.0_f32), 0.1_f32..4.0],
    ) {
        let mut sampler = Sampler::new(penalized(presence, frequency, repetition), &prompt);
        let mut answer: Vec<TokenId> = Vec::new();
        for mut logits in rows {
            let weighed = (0..).map(TokenId).zip(&logits).map(|(token, &logit)| {
                let uses = answer.iter().filter(|&&picked| picked == token).count();
                let uses = f32::from(u8::try_from(uses).unwrap());
                let repeated = uses > 0.0 || prompt.contains(&token);
                let scaled = match (repeated, logit > 0.0) {
                    (true, true) => logit / repetition,
                    (true, false) => logit * repetition,
                    (false, _) => logit,
                };
                if uses > 0.0 { scaled - (presence + uses * frequency) } else { scaled }
            });
            let want: Vec<f32> = weighed.collect();
            let token = sampler.sample(&mut logits);
            prop_assert_eq!(&logits, &want);
            prop_assert_eq!(token, greedy(&want));
            answer.push(token);
        }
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
            prop_assert_eq!(a.sample(&mut logits.clone()), b.sample(&mut logits.clone()));
        }
    }
}

/// The heaviest light tokens lie just below the cut, where the light weight must still bound
/// exp's rounded results.
#[test]
fn light_tokens_weigh_at_most_the_light_weight() {
    let mut x = (-CUT).next_down();
    for _ in 0..10_000 {
        assert!(
            f64::from(x.exp()) <= light_weight(),
            "exp({x}) = {}",
            x.exp()
        );
        x = x.next_down();
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// A token lies at most `depth` temperatures deep when its scaled logit is at least `-depth`;
    /// the floor makes that one compare of the logit, so it must split the logits exactly where the
    /// scaled values cross.
    #[test]
    fn the_floor_splits_where_the_scaled_logits_cross_its_depth(
        max in -100.0_f32..100.0,
        depth in prop_oneof![Just(CUT), 0.0..CUT],
        temperature in 0.05_f32..=2.0,
        spread in vec(-150.0_f32..0.0, 32),
        steps in vec(-3..=3, 16),
    ) {
        let floor = floor_at(max, temperature, depth).unwrap();
        let estimate = max - depth * temperature;
        let near = steps.iter().flat_map(|&s| [nudge(floor, s), nudge(estimate, s)]);
        for logit in spread.iter().map(|&s| max + s).chain(near) {
            prop_assert_eq!(
                logit >= floor,
                (logit - max) / temperature >= -depth,
                "logit {} floor {}", logit, floor
            );
        }
        prop_assert!((floor.next_down() - max) / temperature < -depth);
    }

    /// On logits shaped like the model's a draw is mostly answered from the heavy tokens alone;
    /// whichever way it is answered, it picks the token the whole computation picks.
    #[test]
    fn model_shaped_picks_match_the_whole_computation(
        logits in model_logits(),
        temperature in 0.05_f32..=2.0,
        top_p in prop_oneof![Just(1.0_f32), 0.1_f32..1.0],
        u in 0.0_f64..1.0,
    ) {
        let mut candidates = Vec::new();
        prop_assert_eq!(
            pick(&logits, temperature, top_p, u, &mut candidates),
            reference_pick(&logits, temperature, top_p, u)
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// The light tokens' unknown weights move where a token's running weight ends, and where the
    /// nucleus ends: draws and nucleus masses placed at and next to those ends are where an answer
    /// from the heavy tokens alone would go wrong. Random draws rarely land there.
    #[test]
    fn picks_at_token_ends_match_the_whole_computation(
        (logits, temperature) in cut_logits(),
        ends in vec(any::<Index>(), 6),
        kept in vec(any::<Index>(), 2),
    ) {
        let weights = weights(&logits, temperature);
        let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        let mut candidates = Vec::new();
        let ends_at = running_sums(weights.iter().copied());
        let all: Vec<usize> = (0..logits.len()).collect();
        for token in ends.iter().map(|end| end.index(logits.len())) {
            for u in around(ends_at[token] / total).into_iter().filter(|u| (0.0..1.0).contains(u)) {
                prop_assert_eq!(
                    pick(&logits, temperature, 1.0, u, &mut candidates),
                    walk(&all, &weights, u * total),
                    "u {} at the end of token {}", u, token
                );
            }
        }
        let order = heaviest_first(&weights);
        let kept_at = running_sums(order.iter().map(|&i| weights[i]));
        let heavy = weights.iter().filter(|&&w| f64::from(w) > light_weight()).count();
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let light = logits.iter().filter(|&&l| (l - top) / temperature < -CUT).count();
        let light_mass = f64::from(u32::try_from(light).unwrap()) * light_weight();
        let ranks = [heavy, logits.len()].into_iter().zip(&kept).map(|(end, rank)| rank.index(end));
        for rank in ranks.chain([heavy - 1, heavy.min(logits.len() - 1)]) {
            for share in [-0.5, 0.0, 0.5, 1.5] {
                let mass = narrow((kept_at[rank] + share * light_mass) / total);
                for top_p in [mass, mass.next_up()] {
                    if !(0.0..1.0).contains(&top_p) {
                        continue;
                    }
                    for u in [0.7, 1.0_f64.next_down()] {
                        prop_assert_eq!(
                            pick(&logits, temperature, top_p, u, &mut candidates),
                            nucleus_pick(&order, &weights, top_p, u),
                            "top_p {} at the end of rank {}", top_p, rank
                        );
                    }
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// With `min_p` alone beside `top_p` the light tokens count in the mass unweighed: nucleus
    /// masses at and next to the ends of tokens are where their weights decide.
    #[test]
    fn cut_picks_at_token_ends_match_a_full_sort(
        (logits, temperature) in cut_logits(),
        min_p in select(vec![1e-9_f32, 3e-9, 1e-3]),
        kept in vec(any::<Index>(), 2),
    ) {
        let weights = weights(&logits, temperature);
        let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        let order = heaviest_first(&weights);
        let kept_at = running_sums(order.iter().map(|&i| weights[i]));
        let heavy = weights.iter().filter(|&&w| f64::from(w) > light_weight()).count();
        let light_mass = total - kept_at[heavy - 1];
        let mut candidates = Vec::new();
        for rank in kept.iter().map(|rank| rank.index(heavy)).chain([heavy - 1]) {
            for share in [-0.5, 0.0, 0.5, 1.5] {
                let mass = narrow((kept_at[rank] + share * light_mass) / total);
                for top_p in [mass, mass.next_up()] {
                    if !(0.0..1.0).contains(&top_p) {
                        continue;
                    }
                    let cuts = Cuts { top_k: usize::MAX, top_p, min_p };
                    for u in [0.0, 0.7, 1.0_f64.next_down()] {
                        prop_assert_eq!(
                            pick_cut(&logits, temperature, cuts, u, &mut candidates),
                            sorted_cut_pick(&logits, temperature, cuts, u),
                            "top_p {} at the end of rank {}", top_p, rank
                        );
                    }
                }
            }
        }
    }
}

/// The likeliest token as a scan one logit at a time finds it.
fn scanned(logits: &[f32]) -> TokenId {
    let mut best = (f32::NEG_INFINITY, 0);
    for (id, &logit) in logits.iter().enumerate() {
        if logit > best.0 {
            best = (logit, id);
        }
    }
    id(best.1)
}

/// Logits with NaN, infinities and ties at the maximum: below 1 with 1 often the maximum, the same
/// with a rare +inf, signed zeros among values below them, or none above -inf.
fn greedy_logits() -> impl Strategy<Value = Vec<f32>> {
    let below = || {
        prop_oneof![
            12 => -30.0_f32..1.0,
            2 => Just(1.0_f32),
            2 => Just(f32::NAN),
            1 => Just(f32::NEG_INFINITY),
        ]
    };
    let infinite = prop_oneof![19 => below(), 1 => Just(f32::INFINITY)];
    let zeros = select(vec![0.0_f32, -0.0, -1.0, f32::NAN, f32::NEG_INFINITY]);
    let none = select(vec![f32::NAN, f32::NEG_INFINITY]);
    prop_oneof![
        vec(below(), 0..300),
        vec(infinite, 0..300),
        vec(zeros, 0..300),
        vec(none, 0..40),
    ]
}

proptest! {
    /// The greedy pick is the scan's on logits of any length: the first of the likeliest tokens,
    /// never a NaN, or the first token where none is above -inf.
    #[test]
    fn the_greedy_pick_is_the_first_likeliest_token_a_scan_finds(logits in greedy_logits()) {
        prop_assert_eq!(greedy(&logits), scanned(&logits));
    }
}
