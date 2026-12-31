use super::{Heat, Heats, ReadHeats, Steps, Weight, halved_over};
use crate::experts::limits::HALVED_OVER;
use crate::experts::{ExpertId, Picks};
use crate::stats::ExpertCount;
use crate::timings::count;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;
use yas_plan::heat::HalvedOver;
use yas_plan::model::LayerType;
use yas_plan::units::{Experts, StepTokens};

/// Heats of two layers of `experts` experts, none picked yet.
fn cold(experts: usize) -> Heats {
    let mut heats = Heats::default();
    for row in 0..2 {
        heats.join(row, vec![Heat::NONE; experts]);
    }
    heats
}

/// Runs `tokens` tokens through both layers, `picks` of them picking expert 0 of the first.
fn run(heats: &mut Heats, tokens: usize, picks: u32) {
    heats.pass(tokens, 2);
    heats.picked((0, ExpertId(0)), Picks(picks), Weight::of(tokens));
}

proptest! {
    /// Tokens that all pick an expert heat it alike however they are cut into passes, so that a
    /// prompt, drafted steps and single tokens teach the same.
    #[test]
    fn an_expert_is_as_hot_however_its_tokens_are_cut(cuts in vec(1_usize..200, 1..8)) {
        let tokens: usize = cuts.iter().sum();
        let (mut cut, mut single) = (cold(1), cold(1));
        for &pass in &cuts {
            run(&mut cut, pass, u32::try_from(pass).unwrap());
        }
        for _ in 0..tokens {
            run(&mut single, 1, 1);
        }
        let [cut, single] = [&cut, &single].map(|heats| heats.of((0, ExpertId(0))).0);
        prop_assert!((cut - single).abs() < 1e-9, "{cut} cut, {single} single");
    }

    /// An expert picked by every token is as hot as one that a profile says is, once the tokens are
    /// many; and one no longer picked loses half its weight in every 32 tokens.
    #[test]
    fn heat_follows_the_text(after in 1_usize..40) {
        prop_assume!(after != 2);
        let mut heats = cold(2);
        heats.join(1, vec![Heat::steady(1.0); 2]);
        for _ in 0..400 {
            run(&mut heats, 1, 1);
        }
        let now = heats.tokens / 32.0;
        let steady = heats.of((1, ExpertId(0))).0;
        let picked = heats.of((0, ExpertId(0))).0;
        prop_assert!((picked - now - steady).abs() < 0.02);
        // Another expert starts to be picked, and overtakes the first once that has halved enough.
        for _ in 0..16 * after {
            heats.pass(1, 2);
            heats.picked((0, ExpertId(1)), Picks(1), Weight::of(1));
        }
        let other = heats.of((0, ExpertId(1)));
        prop_assert_eq!(other > heats.of((0, ExpertId(0))), after > 2);
    }
}

proptest! {
    /// An expert that gets so many of every token's picks has that rate, whether a profile says so or
    /// the text does, and half of it 32 tokens after its last pick.
    #[test]
    fn a_rate_is_the_picks_of_a_token(picks in 1_u32..4, rest in 1_usize..5) {
        let mut heats = cold(2);
        heats.join(1, vec![Heat::steady(f64::from(picks)); 2]);
        let [text, profile] = [(0, ExpertId(0)), (1, ExpertId(0))];
        prop_assert!((heats.rate(profile) - f64::from(picks)).abs() < 1e-9);
        for _ in 0..600 {
            run(&mut heats, 1, picks);
        }
        prop_assert!((heats.rate(text) - f64::from(picks)).abs() < 1e-3);
        heats.pass(32 * rest, 2);
        let halved = f64::from(picks) * 0.5_f64.powi(i32::try_from(rest).unwrap());
        prop_assert!((heats.rate(text) - halved).abs() < 1e-3);
        prop_assert!(heats.rate((0, ExpertId(1))) < 1e-9);
    }
}

proptest! {
    /// Experts are as hot together as one that got the picks of all of them, however long ago each
    /// pick was; those never picked add nothing.
    #[test]
    fn experts_are_as_hot_together_as_one_with_all_their_picks(
        picks in vec((0_usize..3, 1_usize..2000), 0..20),
    ) {
        let (mut apart, mut one) = (cold(4), cold(4));
        for (expert, tokens) in picks {
            run(&mut one, tokens, 1);
            apart.pass(tokens, 2);
            apart.picked((1, ExpertId(expert)), Picks(1), Weight::of(tokens));
        }
        let together = apart.of_all((0..4).map(|id| (1, ExpertId(id)))).0;
        let want = one.of((0, ExpertId(0))).0;
        let same = together.total_cmp(&want).is_eq() || (together - want).abs() < 1e-9;
        prop_assert!(same, "{together}, {want}");
    }
}

proptest! {
    /// The experts that a read leaves out stay as hot together as those of a layer whose tokens pick as many, in their order.
    #[test]
    fn a_layer_that_a_read_leaves_out_stays_as_hot_as_the_others(
        before in vec((0_usize..4, 1_usize..200), 0..6),
        reads in vec(1_usize..20_000, 1..4),
        used in 1_usize..9,
    ) {
        const EXPERTS: usize = 5;
        let mut heats = cold(EXPERTS);
        let all = |heats: &Heats, row| heats.of_all((0..EXPERTS).map(|id| (row, ExpertId(id)))).0;
        let picks = |tokens: usize| Picks(u32::try_from(used * tokens).unwrap());
        for &(expert, tokens) in &before {
            heats.pass(tokens, 2);
            for row in 0..2 {
                heats.picked((row, ExpertId(expert)), picks(tokens), Weight::of(tokens));
            }
        }
        let order = heats.experts[1].clone();
        for &tokens in &reads {
            heats.pass(tokens, 2);
            heats.picked((0, ExpertId(0)), picks(tokens), Weight::of(tokens));
            heats.left_out(1, TokenCount::of(tokens), ExpertCount(used));
        }
        prop_assert!((all(&heats, 0) - all(&heats, 1)).abs() < 1e-9);
        for (one, a) in order.iter().enumerate() {
            for (other, b) in order.iter().enumerate() {
                let now = heats.of((1, ExpertId(one))).cmp(&heats.of((1, ExpertId(other))));
                prop_assert_eq!(a.cmp(b), now);
            }
        }
    }
}

#[test]
fn the_hottest_come_first_and_of_equals_one_of_each_layer_in_turn() {
    let mut heats = cold(2);
    heats.pass(1, 2);
    heats.picked((0, ExpertId(0)), Picks(1), Weight::of(1));
    let order = [(0, 0), (1, 1), (0, 1), (1, 0)].map(|(row, id)| (row, ExpertId(id)));
    assert_eq!(heats.hottest(), order);
}

proptest! {
    /// As many of the first as there are layers come from all of them, so that slots cut for them fit the
    /// experts of each layer.
    #[test]
    fn of_equals_the_first_are_of_every_layer(layers in 1_usize..6, experts in 1_usize..9, turns in 1_usize..9) {
        let mut heats = Heats::default();
        for row in 0..layers {
            heats.join(row, vec![Heat::NONE; experts]);
        }
        let turns = turns.min(experts);
        let mut of_each = vec![0; layers];
        for (row, _) in heats.hottest().into_iter().take(turns * layers) {
            of_each[row] += 1;
        }
        prop_assert_eq!(of_each, vec![turns; layers]);
    }
}

/// Steps of two layers of `experts` experts, none picked yet, the second of `second` type, whose picks halve
/// over as many steps as tokens' picks do.
fn steps_of(experts: usize, second: LayerType) -> Steps {
    let mut steps = Steps::default();
    steps.join(0, vec![Heat::NONE; experts], LayerType::Once, HALVED_OVER);
    steps.join(1, vec![Heat::NONE; experts], second, HALVED_OVER);
    steps
}

/// Steps of two layers of `experts` experts that run once a step, none picked yet.
fn cold_steps(experts: usize) -> Steps {
    steps_of(experts, LayerType::Once)
}

proptest! {
    /// Steps of one token heat experts as tokens do, so that answers without drafts are planned as before.
    #[test]
    fn steps_of_a_token_heat_experts_as_tokens_do(picks in vec(proptest::option::of(0_usize..3), 1..300)) {
        let (mut tokens, mut steps) = (cold(3), cold_steps(3));
        for pick in picks {
            tokens.pass(1, 2);
            steps.pass(1, 0..2);
            if let Some(id) = pick {
                tokens.picked((0, ExpertId(id)), Picks(1), Weight::of(1));
                steps.picked((0, ExpertId(id)));
            }
        }
        for id in (0..3).map(ExpertId) {
            let [token, step] = [tokens.rate((0, id)), steps.heats().rate((0, id))];
            prop_assert!((token - step).abs() < 1e-9, "{token} a token, {step} a step");
        }
    }

    /// An expert that every step picks has a rate of one a step, however many tokens each step runs.
    #[test]
    fn an_expert_every_step_picks_has_a_rate_of_one(tokens in vec(1_usize..9, 400..500)) {
        let mut steps = cold_steps(2);
        for tokens in tokens {
            steps.pass(tokens, 0..2);
            steps.picked((0, ExpertId(0)));
        }
        let rate = steps.heats().rate((0, ExpertId(0)));
        prop_assert!((rate - 1.0).abs() < 1e-3, "{rate}");
    }
}

/// Steps run as many tokens as those of late, each step by its share of the layers; one before the first.
/// Passes through looped layers alone are no steps.
#[test]
fn steps_run_the_tokens_of_those_of_late() {
    let mut steps = Steps::default();
    for row in 0..4 {
        steps.join(row, vec![Heat::NONE; 2], LayerType::Once, HALVED_OVER);
    }
    steps.join(4, vec![Heat::NONE; 2], LayerType::Looped, HALVED_OVER);
    assert_eq!(steps.tokens(), StepTokens(1));
    for _ in 0..200 {
        steps.pass(1, 0..4);
        steps.pass(8, 4..5);
    }
    assert_eq!(steps.tokens(), StepTokens(1));
    for _ in 0..200 {
        steps.pass(5, 0..3);
        // A pass of a token through the layer left weighs a third as much.
        steps.pass(1, 3..4);
    }
    assert_eq!(steps.tokens(), StepTokens(4));
}

proptest! {
    /// An expert that every run of a looped layer picks gets as many picks a step as the layer runs in the
    /// steps that run it, the step's own run among them or not, and keeps that rate through steps that run
    /// only the other layers, so that a drafter that steps pass by stays as hot as it was.
    #[test]
    fn a_looped_layer_ages_only_with_the_steps_it_runs_in(
        runs in 1_u32..4,
        within in any::<bool>(),
        rest in 1_usize..200,
    ) {
        let mut steps = steps_of(2, LayerType::Looped);
        let [once, looped] = [(0, ExpertId(0)), (1, ExpertId(0))];
        for _ in 0..600 {
            steps.pass(1, if within { 0..2 } else { 0..1 });
            steps.picked(once);
            for run in 0..runs {
                if run > 0 || !within {
                    steps.pass(1, 1..2);
                }
                steps.picked(looped);
            }
        }
        let rate = |steps: &Steps, expert| steps.heats().rate(expert);
        let drafted = rate(&steps, looped);
        prop_assert!((drafted - f64::from(runs)).abs() < 1e-3, "{drafted}");
        prop_assert!((rate(&steps, once) - 1.0).abs() < 1e-3);
        for _ in 0..rest {
            steps.pass(1, 0..1);
            steps.picked(once);
        }
        prop_assert!((rate(&steps, looped) - drafted).abs() < 1e-9);
        prop_assert!((rate(&steps, once) - 1.0).abs() < 1e-3);
    }
}

proptest! {
    /// An expert that every step picks has a rate of one a step whatever its layer's half-life, as a profile's
    /// rate is; once as many steps as the half-life pass without it, half of that.
    #[test]
    fn a_step_rate_halves_over_its_layers_half_life(halved in 4_u32..96, picks in 1_u32..4) {
        let mut steps = Steps::default();
        let steady = Heat::steady(f64::from(picks));
        steps.join(0, vec![Heat::NONE, steady], LayerType::Once, f64::from(halved));
        let [text, profile] = [(0, ExpertId(0)), (0, ExpertId(1))];
        prop_assert!((steps.heats().rate(profile) - f64::from(picks)).abs() < 1e-9);
        for _ in 0..halved * 24 {
            steps.pass(1, 0..1);
            for _ in 0..picks {
                steps.picked(text);
            }
        }
        let rate = steps.heats().rate(text);
        prop_assert!((rate - f64::from(picks)).abs() < 1e-3, "{rate}");
        for _ in 0..halved {
            steps.pass(1, 0..1);
        }
        let rate = steps.heats().rate(text);
        prop_assert!((rate - f64::from(picks) / 2.0).abs() < 1e-3, "{rate}");
    }

    /// Layers whose picks halve over different steps tell their experts' heats as rates, so that a planner
    /// ranks experts of both by how often steps pick them, and over how many steps those rates halve.
    #[test]
    fn layers_of_different_half_lives_tell_rates(short in 4_u32..32, long in 32_u32..96) {
        let mut steps = Steps::default();
        steps.join(0, vec![Heat::NONE; 2], LayerType::Once, f64::from(short));
        steps.join(1, vec![Heat::NONE; 2], LayerType::Once, f64::from(long));
        for step in 0..long * 24 {
            steps.pass(1, 0..2);
            steps.picked((0, ExpertId(0)));
            if step % 2 == 0 {
                steps.picked((1, ExpertId(0)));
            }
            if step % 3 == 0 {
                steps.picked((0, ExpertId(1)));
            }
        }
        let told = steps.told(&[0, 1], Experts(2));
        let of = |layer, index| told.of(yas_plan::units::ExpertId::new(layer, index));
        prop_assert!(of(0, 0) > of(1, 0));
        prop_assert!(of(1, 0) > of(0, 1));
        prop_assert!(of(0, 1) > of(1, 1));
        for (layer, halved_over, more) in [(0, short, short), (1, long, long - short)] {
            let fades = told.fades(yas_plan::units::Layer(layer));
            prop_assert_eq!(fades, HalvedOver(f64::from(halved_over)));
            (0..more).for_each(|_| steps.pass(1, 0..2));
            let expert = yas_plan::units::ExpertId::new(layer, 0);
            let halves = steps.told(&[0, 1], Experts(2)).rate(expert) / told.rate(expert);
            prop_assert!((halves - 0.5).abs() < 1e-6, "{halves}");
        }
    }
}

/// A layer's picks halve over the steps in which an expert of average heat gets one pick.
#[test]
fn a_layers_half_life_holds_one_pick_of_an_average_expert() {
    assert!((halved_over(384, 6) - 64.0).abs() < 1e-9);
    assert!((halved_over(64, 8) - 8.0).abs() < 1e-9);
}

/// Read heats of one layer whose experts the profile expects a token to pick `prior` times.
fn read_heats(prior: &[f64]) -> ReadHeats {
    let mut heats = ReadHeats::default();
    heats.join(0, prior.to_vec());
    heats
}

proptest! {
    /// Each expert's chance to be picked grows with its picks and with the tokens, and those by one token add up to
    /// what it picks, where none is sure; without any picks known all are alike.
    #[test]
    fn hotter_experts_are_likelier_picked(
        prior in vec(0.0_f64..0.1, 8..64),
        picks in vec(0_u32..50, 64),
        (weight, used, tokens) in (1_u32..1000, 1_usize..5, 1_usize..500),
    ) {
        let mut heats = read_heats(&prior);
        for (id, &picks) in picks.iter().enumerate().take(prior.len()) {
            heats.picked((0, ExpertId(id)), Picks(picks));
        }
        let weight = TokenCount(weight);
        let chances = |tokens| heats.chances(0, weight, ExpertCount(used), tokens);
        let (one, some, more) = (chances(1), chances(tokens), chances(tokens + 1));
        let all: f64 = one.iter().sum();
        let sure = one.contains(&1.0);
        prop_assert!(all <= count(used) * (1.0 + 1e-9) && (sure || all >= count(used) * (1.0 - 1e-9)));
        for (a, &chance) in some.iter().enumerate() {
            prop_assert!((0.0..=1.0).contains(&chance) && chance <= more[a]);
            let rate = |id| heats.rate((0, ExpertId(id)), weight);
            prop_assert!((0..prior.len()).all(|b| rate(b) > rate(a) || some[b] <= chance));
        }
        let cold = read_heats(&vec![0.0; prior.len()]).chances(0, weight, ExpertCount(used), tokens);
        prop_assert!(cold.iter().all(|chance| chance.to_bits() == cold[0].to_bits() && *chance > 0.0));
    }
}

/// Up to twelve experts' picks of a token by a profile, few values so that some tie.
fn prior() -> impl Strategy<Value = Vec<f64>> {
    vec((0_u8..4).prop_map(|picks| f64::from(picks) / 8.0), 1..12)
}

proptest! {
    /// Before any read, the read heats order the experts as the profile does, whatever the prior weighs.
    #[test]
    fn without_reads_the_read_heats_order_the_experts_as_the_profile(prior in prior(), weight in 1_u32..1 << 20) {
        let heats = read_heats(&prior);
        let rate = |id: usize| heats.rate((0, ExpertId(id)), TokenCount(weight));
        for one in 0..prior.len() {
            for other in 0..prior.len() {
                prop_assert_eq!(prior[one].total_cmp(&prior[other]), rate(one).total_cmp(&rate(other)));
            }
        }
    }

    /// A planner is told the read heats of a layer as picks of a token that add up to those a token makes, in the
    /// order of the read heats.
    #[test]
    fn the_read_heats_are_told_as_a_tokens_picks(
        prior in prior(),
        weight in 0_u32..1 << 20,
        picked in vec((any::<Index>(), 1_u32..64), 0..8),
        picks in 1_usize..9,
    ) {
        let mut heats = read_heats(&prior);
        for (at, many) in &picked {
            heats.picked((0, ExpertId(at.index(prior.len()))), Picks(*many));
        }
        let experts = Experts(u32::try_from(prior.len()).unwrap_or(u32::MAX));
        let told = heats.told(&[0], experts, TokenCount(weight), |_| picks);
        let ids = || (0..prior.len()).map(|id| yas_plan::units::ExpertId::new(0, u32::try_from(id).unwrap_or(u32::MAX)));
        let all: f64 = ids().map(|id| told.rate(id)).sum();
        let rated = |id: usize| heats.rate((0, ExpertId(id)), TokenCount(weight));
        if (0..prior.len()).any(|id| rated(id) > 0.0) {
            prop_assert!((all - f64::from(u32::try_from(picks).unwrap_or(u32::MAX))).abs() < 1e-6, "{}", all);
        }
        let none = heats.told(&[0], experts, TokenCount(weight), |_| 0);
        prop_assert!(ids().all(|id| none.rate(id) == 0.0), "a layer whose tokens pick none");
        for (one, a) in ids().enumerate() {
            for (other, b) in ids().enumerate() {
                if rated(one) > rated(other) {
                    prop_assert!(told.rate(a) > told.rate(b));
                }
            }
        }
    }

    /// A read raises the experts it picked and leaves the others as they were.
    #[test]
    fn a_read_raises_exactly_the_experts_it_picked(
        prior in prior(),
        weight in 1_u32..1 << 20,
        picked in vec((any::<Index>(), 1_u32..64), 0..8),
    ) {
        let mut heats = read_heats(&prior);
        let rate = |heats: &ReadHeats, id: usize| heats.rate((0, ExpertId(id)), TokenCount(weight));
        let before: Vec<f64> = (0..prior.len()).map(|id| rate(&heats, id)).collect();
        let picked: Vec<usize> = picked.iter().map(|(at, picks)| {
            let id = at.index(prior.len());
            heats.picked((0, ExpertId(id)), Picks(*picks));
            id
        }).collect();
        for (id, before) in before.into_iter().enumerate() {
            let after = rate(&heats, id);
            if picked.contains(&id) {
                prop_assert!(after > before, "{} of {}", after, before);
            } else {
                prop_assert_eq!(after.to_bits(), before.to_bits());
            }
        }
    }

    /// The prior weighs what held the most picks over all reads, the heaviest of those that held as many; before any
    /// read, the heaviest.
    #[test]
    fn the_prior_weighs_what_held_the_most_over_all_reads(
        reads in vec(vec(0_u64..4, u32::BITS as usize), 0..4),
    ) {
        let mut heats = read_heats(&[1.0]);
        for held in &reads {
            heats.learn(held);
        }
        let ladder: Vec<TokenCount> = ReadHeats::ladder().collect();
        let all = |at: usize| reads.iter().map(|held| held[at]).sum::<u64>();
        let most = (0..ladder.len()).map(all).max().unwrap_or(0);
        let at = ladder.iter().position(|&weight| weight == heats.weight()).unwrap_or(0);
        prop_assert_eq!(all(at), most);
        prop_assert!((at + 1..ladder.len()).all(|heavier| all(heavier) < most));
    }
}
