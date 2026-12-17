use super::{Breaker, Due, Limits};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;

/// An answer long enough to be judged.
const LONG: TokenCount = TokenCount(100);

/// Whether an answer's drafts paid.
const PAYS: Option<bool> = Some(true);
const FAILS: Option<bool> = Some(false);

/// Limits of `failed` failed answers and waits from `first` to `longest` tokens.
const fn limits(failed: usize, first: u32, longest: u32) -> Limits {
    Limits {
        failed,
        first: TokenCount(first),
        longest: TokenCount(longest),
    }
}

/// A breaker whose drafter drafts.
fn breaker(failed: usize, first: u32, longest: u32) -> Breaker {
    Breaker::new(limits(failed, first, longest))
}

/// What `breaker` gives at the end of each of `answers`.
fn ends(breaker: &mut Breaker, answers: &[(Option<bool>, TokenCount)]) -> Vec<Option<Due>> {
    (answers.iter())
        .map(|&(pays, tokens)| breaker.answered(pays, tokens))
        .collect()
}

/// The tokens the drafter of `breaker`, which rests, waits for, one an answer.
fn wait(mut breaker: Breaker) -> u32 {
    let due = |_: &u32| breaker.answered(FAILS, TokenCount(1)) == Some(Due::Return);
    (1..=1 << 16).find(due).expect("the rest ends")
}

/// Has the drafter of `breaker`, which rests, wait it out and fail the answer that tries it.
fn fail_again(breaker: &mut Breaker) {
    let wait = TokenCount(wait(breaker.clone()));
    let got = ends(breaker, &[(PAYS, wait), (FAILS, LONG)]);
    assert_eq!(got, [Some(Due::Return), Some(Due::Rest)]);
}

/// Limits read as `<failed answers>:<first wait>:<longest wait>`, with at least one failed answer,
/// a first wait of at least one token and a longest wait no shorter than the first; an error names
/// what it read.
#[test]
fn limits_read_as_failed_answers_first_wait_and_longest_wait() {
    assert_eq!(
        "3:256:4096".parse::<Limits>().unwrap(),
        limits(3, 256, 4096)
    );
    assert_eq!("1:1:1".parse::<Limits>().unwrap(), limits(1, 1, 1));
    assert_eq!("2:64:64".parse::<Limits>().unwrap(), limits(2, 64, 64));
    let wrong = [
        "",
        "3:256",
        "3:256:4096:8192",
        "3::4096",
        "x:256:4096",
        "3:256:4k",
        "3:-1:4096",
        "3:2.5:4096",
        "0:256:4096",
        "3:0:4096",
        "3:256:255",
    ];
    for wrong in wrong {
        let error = wrong.parse::<Limits>().expect_err(wrong);
        assert!(error.to_string().contains(&format!("`{wrong}`")), "{error}");
    }
}

/// The drafter rests at exactly the `failed`-th failed answer in a row; one that pays starts the
/// row anew, and one that is under 64 tokens, or whose rule cannot tell, leaves it as it is.
#[test]
fn the_drafter_rests_at_the_last_failed_answer_of_its_row() {
    for failed in 1..=4 {
        let mut breaker = breaker(failed, 256, 4096);
        let row = vec![(FAILS, LONG); failed - 1];
        assert_eq!(ends(&mut breaker, &row), vec![None; failed - 1], "{failed}");
        assert_eq!(breaker.answered(PAYS, LONG), None, "the row starts anew");
        assert_eq!(ends(&mut breaker, &row), vec![None; failed - 1], "{failed}");
        let unjudged = [
            (FAILS, TokenCount(63)),
            (PAYS, TokenCount(63)),
            (None, LONG),
        ];
        assert_eq!(ends(&mut breaker, &unjudged), [None; 3], "not judged");
        assert!(!breaker.rests(), "{failed}");
        let last = breaker.answered(FAILS, TokenCount(64));
        assert_eq!((last, breaker.rests()), (Some(Due::Rest), true), "{failed}");
    }
}

/// A drafter that rests returns at the answer whose tokens bring those decoded since to the wait,
/// not one token earlier.
#[test]
fn the_drafter_returns_once_the_tokens_since_reach_the_wait() {
    let mut breaker = breaker(1, 256, 4096);
    let answers = [100, 100, 100, 55, 1].map(|tokens| (FAILS, TokenCount(tokens)));
    let got = ends(&mut breaker, &answers);
    assert_eq!(got, [Some(Due::Rest), None, None, None, Some(Due::Return)]);
    assert!(!breaker.rests());
}

/// One failed answer sends a drafter that returned back to rest, however many its row takes else,
/// for twice the wait, up to the longest.
#[test]
fn each_failed_return_doubles_the_wait_up_to_the_longest() {
    let mut breaker = breaker(2, 3, 20);
    ends(&mut breaker, &[(FAILS, LONG), (FAILS, LONG)]);
    let mut waits = Vec::new();
    for _ in 0..6 {
        waits.push(wait(breaker.clone()));
        fail_again(&mut breaker);
    }
    assert_eq!(waits, [3, 6, 12, 20, 20, 20]);
}

/// Tokens waited and waits near the largest count stay at it.
#[test]
fn waits_near_the_largest_count_stay_at_it() {
    let mut breaker = breaker(1, 3_000_000_000, u32::MAX);
    let most = TokenCount(u32::MAX);
    let answers = [
        (FAILS, LONG),
        (FAILS, TokenCount(2_999_999_999)),
        (FAILS, most),
        (FAILS, LONG),
        (FAILS, TokenCount(u32::MAX - 1)),
        (FAILS, TokenCount(1)),
    ];
    let (rest, back) = (Some(Due::Rest), Some(Due::Return));
    let got = ends(&mut breaker, &answers);
    assert_eq!(got, [rest, None, back, rest, None, back]);
}

/// An answer that pays after a return puts the wait back to the first and the row to its start.
#[test]
fn only_an_answer_that_pays_puts_the_wait_back_to_the_first() {
    let mut breaker = breaker(2, 4, 64);
    ends(&mut breaker, &[(FAILS, LONG), (FAILS, LONG)]);
    fail_again(&mut breaker);
    fail_again(&mut breaker);
    assert_eq!(wait(breaker.clone()), 16);
    let answers = [
        (FAILS, TokenCount(16)),
        (PAYS, TokenCount(63)),
        (PAYS, LONG),
        (FAILS, LONG),
        (FAILS, LONG),
    ];
    let got = ends(&mut breaker, &answers);
    let want = [Some(Due::Return), None, None, None, Some(Due::Rest)];
    assert_eq!(got, want);
    assert_eq!(wait(breaker), 4);
}

/// Over any answers the drafter goes to rest only at one that is judged to fail, and returns
/// exactly where the tokens since reach the wait, which lies between the first and the longest,
/// grows only by doubling, and shrinks only to the first.
#[test]
fn the_drafter_rests_and_returns_only_by_its_answers_and_its_waits() {
    let answer = (proptest::option::weighted(0.9, any::<bool>()), 0..200_u32);
    proptest!(|(
        failed in 1..4_usize,
        first in 1..32_u32,
        above in 0..200_u32,
        answers in vec(answer, 1..60),
    )| {
        let longest = first + above;
        let mut breaker = breaker(failed, first, longest);
        prop_assert!(!breaker.rests());
        let (mut waits, mut waited) = (first, 0);
        for (pays, tokens) in std::iter::repeat_n((FAILS, 64), failed).chain(answers) {
            let rested = breaker.rests();
            let due = breaker.answered(pays, TokenCount(tokens));
            match due {
                Some(Due::Rest) => {
                    prop_assert!(!rested && breaker.rests());
                    prop_assert_eq!((pays, tokens >= 64), (FAILS, true));
                    let now = wait(breaker.clone());
                    let doubled = (2 * waits).min(longest);
                    prop_assert!([first, waits, doubled].contains(&now), "{waits} then {now}");
                    (waits, waited) = (now, 0);
                }
                Some(Due::Return) => {
                    prop_assert!(rested && !breaker.rests());
                    prop_assert!(waited < waits && waited + tokens >= waits);
                }
                None => {
                    prop_assert_eq!(breaker.rests(), rested);
                    waited += tokens;
                    prop_assert!(!rested || waited < waits);
                }
            }
        }
    });
}
