use super::{Added, BATCH, RARELY, SILENT, Stepped};
use crate::gpu::Bytes;
use crate::timings::count;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Duration;

const MIB: usize = 1 << 20;

/// A step of `tokens` tokens that took `micros` and `copied` and ran on the host as many MiB.
fn stepped(tokens: u32, micros: f64, copied: usize, on_host: usize) -> Stepped {
    Stepped {
        tokens: TokenCount(tokens),
        took: Duration::from_secs_f64(micros * 1e-6),
        copied: Bytes(copied * MIB),
        on_host: Bytes(on_host * MIB),
        guessed: false,
    }
}

/// The microseconds that a MiB copied and one run on the host add.
fn told(added: &Added) -> [Option<f64>; 2] {
    [added.copied(), added.on_host()].map(|took| took.map(|took| took.milliseconds.0 * 1e3))
}

fn near(got: Option<f64>, want: f64) -> bool {
    got.is_some_and(|got| (got - want).abs() < 0.01)
}

proptest! {
    /// Steps give what each MiB adds, whatever steps of as many tokens take besides, and with a stall in every
    /// eighth, as the stalls stay out.
    #[test]
    fn steps_give_what_copies_and_runs_on_the_host_add(
        copied in 0.0..50.0_f64,
        on_host in 0.0..50.0_f64,
        besides in vec(5_000.0..20_000.0_f64, 3),
        work in vec((0_usize..40, 0_usize..40), 3 * BATCH),
        stall in 100_000.0..1_000_000.0_f64,
    ) {
        let mut added = Added::default();
        for (at, &(up, host)) in work.iter().enumerate() {
            let size = at % besides.len();
            let its = copied * count(up) + on_host * count(host);
            let stalls = if at % 8 == 0 { stall } else { 0.0 };
            added.push(stepped(TokenCount::of(size + 1).0, besides[size] + its + stalls, up, host));
        }
        let [copy, host] = told(&added);
        prop_assert!(near(copy, copied) && near(host, on_host), "{copy:?} for {copied}, {host:?} for {on_host}");
    }
}

/// Nothing is told before there are enough batches, nor by steps that all did as much.
#[test]
fn only_steps_that_differ_tell_what_they_add() {
    let mut added = Added::default();
    for at in 0..3 * BATCH {
        assert_eq!(told(&added), [None; 2], "after {at} steps");
        added.push(stepped(1, 10_000.0 + count(at % 7), at % 7, at % 3));
    }
    assert!(told(&added).iter().all(Option::is_some));
    let mut alike = Added::default();
    for _ in 0..8 * BATCH {
        alike.push(stepped(1, 10_000.0, 5, 5));
    }
    assert_eq!(told(&alike), [None; 2]);
}

/// Steps that copy as they run on the host do not tell the two apart.
#[test]
fn work_that_always_comes_together_tells_nothing() {
    let mut added = Added::default();
    for at in 0..8 * BATCH {
        added.push(stepped(
            1,
            10_000.0 + count(at % 7) * 100.0,
            at % 7,
            2 * (at % 7),
        ));
    }
    assert_eq!(told(&added), [None; 2]);
}

/// Work that steps seem quicker with adds nothing.
#[test]
fn nothing_adds_less_than_no_time() {
    let mut added = Added::default();
    for at in 0..3 * BATCH {
        let (up, host) = (at % 7, at % 3);
        added.push(stepped(
            1,
            10_000.0 - 50.0 * count(up) + 20.0 * count(host),
            up,
            host,
        ));
    }
    let [copy, host] = told(&added);
    assert!(near(copy, 0.0) && near(host, 20.0), "{copy:?} {host:?}");
}

/// What copies add is forgotten once too few come to tell, so that a cost that kept experts from moving ends.
#[test]
fn steps_without_copies_forget_what_copies_added() {
    let mut added = Added::default();
    for at in 0..3 * BATCH {
        added.push(stepped(1, 10_000.0 + count(at % 7), at % 7, at % 3));
    }
    for _ in 0..SILENT * BATCH {
        assert!(told(&added).iter().all(Option::is_some));
        added.push(stepped(1, 10_000.0, 0, 5));
    }
    assert_eq!(told(&added), [None; 2]);
}

proptest! {
    /// Steps guess where that makes them quicker, whatever else they do and even if that never changes, and try the other
    /// way ever more rarely.
    #[test]
    fn steps_guess_where_that_makes_them_quicker(
        guess in prop_oneof![-5_000.0..-50.0_f64, 50.0..5_000.0_f64],
        besides in vec(10_000.0..80_000.0_f64, 3),
        work in prop_oneof![vec((0_usize..40, 0_usize..40), BATCH), Just(vec![(0, 0); BATCH])],
    ) {
        let mut added = Added::default();
        let mut other_way = Vec::new();
        for at in 0..4 * RARELY as usize * BATCH {
            let ((up, host), size) = (work[at % BATCH], at % besides.len());
            let guessed = added.guesses();
            other_way.push(guessed != (guess < 0.0));
            let its = 30.0 * count(up) + 20.0 * count(host) + if guessed { guess } else { 0.0 };
            added.push(Stepped {
                guessed,
                ..stepped(TokenCount::of(size + 1).0, besides[size] + its, up, host)
            });
        }
        let tried = |steps: &[bool]| steps.iter().filter(|other| **other).count();
        prop_assert_eq!(tried(&other_way[BATCH..2 * BATCH]), 0, "the batch after the first trial");
        let (early, late) = other_way.split_at(other_way.len() / 2);
        prop_assert!(tried(late) < tried(early) && tried(late) * 100 < late.len());
    }
}

/// Guesses that begin to pay are taken up once a trial tells.
#[test]
fn guesses_that_begin_to_pay_are_taken_up() {
    let mut added = Added::default();
    let mut run = |batches: usize, guess: f64| {
        let mut last = false;
        for at in 0..batches * BATCH {
            last = added.guesses();
            let took = 20_000.0 + if last { guess } else { 0.0 };
            added.push(Stepped {
                guessed: last,
                ..stepped(1, took, at % 7, at % 3)
            });
        }
        last
    };
    assert!(!run(8, 1_000.0));
    assert!(run(8 * RARELY as usize, -1_000.0));
}
