use super::{Heat, Heats, Weight};
use crate::experts::{ExpertId, Picks};
use proptest::collection::vec;
use proptest::prelude::*;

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

#[test]
fn the_hottest_come_first_and_of_equals_the_last_layers() {
    let mut heats = cold(2);
    heats.pass(1, 2);
    heats.picked((0, ExpertId(0)), Picks(1), Weight::of(1));
    let order = [(0, 0), (1, 1), (1, 0), (0, 1)].map(|(row, id)| (row, ExpertId(id)));
    assert_eq!(heats.hottest(), order);
}
