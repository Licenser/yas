use super::{
    BEGUN, Came, Done, Judged, MOST, Passes, STEP_TOKENS, TIMED, WHOLE, Whole, came_alone, counts,
};
use crate::gpu::{Changed, Choice, ChoiceFor, GpuError, Kind, Launched};
use crate::model::Zeros;
use crate::quant::WeightType;
use crate::quickest::turns::{MOST_TURNS, TURNS};
use crate::tokenizer::fixture::TOKENIZER;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::collections::BTreeSet;
use std::time::Duration;

/// A choice that another way saves a few microseconds of, told from others by its count of tokens.
fn change(tokens: u32) -> (usize, Changed) {
    let choice = Choice::FewTokens {
        launched: Launched::Alone,
        kind: Kind::Rows(WeightType::Q8_0),
        rows: 1,
        columns: 1,
    };
    let of = ChoiceFor {
        choice,
        tokens: TokenCount(tokens),
    };
    let saves = Duration::from_micros(1 + u64::from(tokens) * 7 % 5);
    (0, Changed { of, saves })
}

proptest! {
    /// Passes are timed with every count of a step's tokens, and with fewer than any read has but no fewer than half.
    #[test]
    fn every_count_of_tokens_has_one_near_it(context in 512..100_000_usize, tokens in 1..100_000_usize) {
        let all: BTreeSet<usize> = counts(context).into_iter().collect();
        prop_assert!((1..=STEP_TOKENS).all(|step| all.contains(&step)));
        prop_assume!(tokens < context);
        let near = *all.range(..=tokens).next_back().unwrap();
        prop_assert!(near * 2 > tokens);
    }

    /// Ways stay as timed only where whole passes are quicker with them: those that stay save time together, and each taken
    /// back saves none. Both ways run alike, longer passes less often, and choices yet to come go as before.
    #[test]
    fn ways_that_make_no_pass_quicker_are_taken_back(slower in vec(-50..50_i64, 1..12), pass in 1..500_u64) {
        let count = u32::try_from(slower.len()).unwrap();
        let slower_by = |(_, changed): &(usize, Changed)| slower[changed.of.tokens.0 as usize];
        let pass = Duration::from_millis(pass);
        let mut whole = Whole::new((0..count).map(change).collect(), pass);
        let saves: Vec<_> = whole.of.iter().map(|(_, changed)| changed.saves).collect();
        prop_assert!(saves.is_sorted_by(|a, b| a >= b));
        let (mut stay, mut taken_back) = (Vec::new(), Vec::new());
        while whole.goes_on() {
            let mut ran = [0; 2];
            while let Some(as_begun) = whole.next() {
                ran[if as_begun { BEGUN } else { TIMED }] += 1;
                let held_back: Vec<_> = whole.held_back().copied().collect();
                prop_assert_eq!(whole.of.iter().all(|of| held_back.contains(of)), as_begun);
                prop_assert!(stay.iter().all(|of| !held_back.contains(of)));
                let others = (0..count).map(change).filter(|of| !held_back.contains(of) && !taken_back.contains(of));
                let took: i64 = 1_000 + others.map(|of| slower_by(&of)).sum::<i64>();
                whole.learn(Duration::from_micros(took.unsigned_abs()));
            }
            prop_assert_eq!(ran[0], ran[1]);
            let turns = u32::try_from(ran[0]).unwrap() - 1;
            prop_assert!(turns as usize <= MOST_TURNS && (turns as usize <= TURNS || pass * 2 * turns <= WHOLE));
            match whole.judge() {
                Judged::Stay(of) => {
                    prop_assert!(of.iter().map(slower_by).sum::<i64>() < 0);
                    stay.extend(of);
                }
                Judged::TakenBack(of) => {
                    prop_assert!(of.iter().all(|of| slower_by(of) >= 0));
                    taken_back.extend(of);
                }
                Judged::Halved => {}
            }
        }
        prop_assert_eq!(stay.len() + taken_back.len(), slower.len());
    }

    /// Whole passes cut short at any point leave each choice that neither stayed nor was taken back to be timed anew.
    #[test]
    fn passes_cut_short_tell_what_they_never_confirmed(slower in vec(-50..50_i64, 1..12), passes in 0..300_usize) {
        let count = u32::try_from(slower.len()).unwrap();
        let mut whole = Whole::new((0..count).map(change).collect(), Duration::from_millis(100));
        let mut settled = Vec::new();
        for _ in 0..passes {
            let Some(as_begun) = whole.next() else { break };
            let of = whole.of.iter().filter(|_| !as_begun);
            let took: i64 = 1_000 + of.map(|(_, changed)| slower[changed.of.tokens.0 as usize]).sum::<i64>();
            whole.learn(Duration::from_micros(took.unsigned_abs()));
            if whole.next().is_none()
                && let Judged::Stay(of) | Judged::TakenBack(of) = whole.judge()
            {
                settled.extend(of);
            }
            if !whole.goes_on() {
                break;
            }
        }
        let mut all: Vec<_> = whole.unconfirmed().chain(settled).map(|(_, changed)| changed.of).collect();
        all.sort_unstable();
        prop_assert_eq!(all, (0..count).map(|tokens| change(tokens).1.of).collect::<Vec<_>>());
    }

    /// Every count of tokens has one trial, long ones last, also after ones without room; the model counts as timed only where all had
    /// room. Once a pass failed none is left, and nothing is told of.
    #[test]
    fn every_count_of_tokens_has_one_trial(
        context in 16..10_000_u32,
        long in 0..4_usize,
        came in vec(select(vec![Came::GoesOn, Came::Ended, Came::NoRoom]), 0..40),
        fails in any::<bool>(),
    ) {
        let mut passes = Passes::new(&[], &TOKENIZER, TokenCount(context), false);
        passes.long = passes.left.drain(..long).collect();
        let last = if fails { Err(GpuError::NoDevice) } else { Ok(Came::Ended) };
        let mut came = came.into_iter().map(Ok).chain([last]);
        let (mut ran, mut roomless, mut failed) = (Vec::new(), 0, false);
        while let Some(trial) = passes.trial.take().or_else(|| passes.next_trial()) {
            let came = came.next().unwrap_or(Ok(Came::Ended));
            passes.done.timed += 1;
            let tokens = trial.tokens;
            let ended = passes.follow(trial, &came);
            prop_assert_eq!(passes.trial.as_ref().map(|trial| trial.tokens), (!ended).then_some(tokens));
            prop_assert_eq!(ended, !matches!(came, Ok(Came::GoesOn)));
            ran.extend(ended.then_some(tokens));
            roomless += usize::from(matches!(came, Ok(Came::NoRoom)));
            failed |= came.is_err();
        }
        let mut all = counts(context as usize);
        all.reverse();
        all.truncate(if failed { ran.len() } else { all.len() });
        prop_assert_eq!(ran, all);
        let done = passes.take_done();
        prop_assert_eq!(done.roomless, if failed { 0 } else { roomless });
        prop_assert_eq!(done.all_ran(), done.roomless == 0);
        prop_assert!(!failed || done == Done::default());
    }

    /// Where passes stray by more than the choices would save, all go as before after one round of passes.
    #[test]
    fn a_gain_that_would_not_show_is_not_looked_for(count in 2..12_u32, strays in vec(2_000..4_000_u64, 64)) {
        let mut whole = Whole::new((0..count).map(change).collect(), Duration::from_millis(10));
        let mut strays = strays.into_iter().cycle();
        while let Some(as_begun) = whole.next() {
            // Every other turn's passes are quicker by the ways timed.
            let slower = as_begun == (whole.turns.won(TIMED).0 % 2 == 0);
            whole.learn(Duration::from_micros(10_000 + u64::from(slower) * strays.next().unwrap()));
        }
        prop_assert!(matches!(whole.judge(), Judged::TakenBack(of) if of.len() == count as usize));
        prop_assert!(!whole.goes_on());
    }
}

/// Launches by themselves that had no room are told from ones that no pass so long has: the latter leave nothing to time.
#[test]
fn launches_without_room_are_not_told_as_timed() {
    for (ran, left, passes, came) in [
        (Zeros::Ran, 1, 1, Came::GoesOn),
        (Zeros::Ran, 0, 1, Came::Ended),
        (Zeros::Ran, 1, MOST, Came::Ended),
        (Zeros::NoReads, 0, 1, Came::Ended),
        (Zeros::NoRoom, 0, 1, Came::NoRoom),
        (Zeros::NoRoom, 1, MOST, Came::NoRoom),
    ] {
        assert_eq!(
            came_alone(ran, left, passes),
            came,
            "{ran:?} {left} {passes}"
        );
    }
}
