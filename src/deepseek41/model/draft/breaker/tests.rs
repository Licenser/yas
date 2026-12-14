use super::{Breaker, Due, Limits};
use crate::deepseek41::model::draft::{DraftCounts, Verify};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;

/// The gated rule the breakers judge by: a step that read drafts keeps 2 of them on average.
const GATED: Verify = Verify::Gated {
    least: 2.0,
    sure: 0.3,
};

/// Counts that pay under [`GATED`]: 4 steps read drafts and kept 8.
const PAYS: DraftCounts = DraftCounts {
    steps: 32,
    read: 4,
    drafted: 12,
    kept: 8,
};

/// Counts one kept draft short of paying under [`GATED`].
const FAILS: DraftCounts = DraftCounts { kept: 7, ..PAYS };

/// An answer long enough to be judged.
const LONG: TokenCount = TokenCount(100);

/// Limits of `failed` failed answers and waits from `first` to `longest` tokens.
const fn limits(failed: usize, first: u32, longest: u32) -> Limits {
    Limits {
        failed,
        first: TokenCount(first),
        longest: TokenCount(longest),
    }
}

/// A breaker under [`GATED`] with its drafter in.
fn breaker(failed: usize, first: u32, longest: u32) -> Breaker {
    Breaker::new(limits(failed, first, longest), GATED).expect("a gated rule gives a breaker")
}

/// Ends `failed` failed answers in a row, the drafter leaving at the last.
fn leave(breaker: &mut Breaker, failed: usize) {
    for answer in 1..failed {
        assert_eq!(
            breaker.answered(FAILS, LONG),
            None,
            "failed answer {answer}"
        );
    }
    assert_eq!(
        breaker.answered(FAILS, LONG),
        Some(Due::Leave),
        "failed answer {failed}"
    );
}

/// What `breaker` returns at the end of each of `answers`, their counts and tokens.
fn ends(breaker: &mut Breaker, answers: &[(DraftCounts, TokenCount)]) -> Vec<Option<Due>> {
    (answers.iter())
        .map(|&(counts, tokens)| breaker.answered(counts, tokens))
        .collect()
}

/// The tokens `breaker` takes, one an answer, until a test is due; none within 2^16.
fn wait(mut breaker: Breaker) -> Option<TokenCount> {
    (1..=1 << 16)
        .find(|_| breaker.answered(FAILS, TokenCount(1)) == Some(Due::Test))
        .map(TokenCount)
}

/// Ends answers until a test of `breaker`'s drafter is due, then fails the test.
fn fail_a_test(breaker: &mut Breaker) {
    let wait = wait(breaker.clone()).expect("a test comes due");
    assert_eq!(breaker.answered(FAILS, wait), Some(Due::Test));
    assert!(
        !breaker.tested(FAILS),
        "a failed test leaves the drafter out"
    );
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

/// A breaker judges by a gated rule's least kept drafts: a gated rule gives one, with its drafter
/// in, and the other rules none.
#[test]
fn only_a_gated_rule_gives_a_breaker() {
    let limits = limits(3, 256, 4096);
    let breaker = Breaker::new(limits, GATED).expect("a gated rule gives a breaker");
    assert!(!breaker.out(), "a new breaker has its drafter in");
    assert_eq!(Breaker::new(limits, Verify::Fixed(3)), None);
    assert_eq!(Breaker::new(limits, Verify::Sure(0.3)), None);
}

/// The drafter leaves at exactly the `failed`-th failed answer in a row, whatever `failed` is.
#[test]
fn the_drafter_leaves_at_the_last_failed_answer_of_its_row() {
    for failed in 1..=4 {
        let mut breaker = breaker(failed, 256, 4096);
        for answer in 1..failed {
            assert_eq!(breaker.answered(FAILS, LONG), None, "{answer} of {failed}");
            assert!(!breaker.out(), "{answer} of {failed}");
        }
        assert_eq!(breaker.answered(FAILS, LONG), Some(Due::Leave), "{failed}");
        assert!(breaker.out(), "{failed}");
    }
}

/// An answer that pays starts the row of failed answers anew.
#[test]
fn a_paying_answer_starts_the_row_anew() {
    let mut breaker = breaker(3, 256, 4096);
    let answers = [(FAILS, LONG), (FAILS, LONG), (PAYS, LONG)];
    let row = [(FAILS, LONG), (FAILS, LONG), (FAILS, LONG)];
    let got = ends(&mut breaker, &[answers, row].concat());
    assert_eq!(got, [None, None, None, None, None, Some(Due::Leave)]);
}

/// An answer under 64 tokens is not judged: it neither adds to the failed answers in a row nor
/// starts the row anew. An answer of 64 tokens is judged.
#[test]
fn an_answer_under_64_tokens_is_not_judged() {
    let short = TokenCount(63);
    let mut breaker = breaker(3, 256, 4096);
    let answers = [
        (FAILS, LONG),
        (FAILS, short),
        (FAILS, LONG),
        (PAYS, short),
        (FAILS, short),
        (FAILS, LONG),
    ];
    let got = ends(&mut breaker, &answers);
    assert_eq!(got, [None, None, None, None, None, Some(Due::Leave)]);
    let mut breaker = self::breaker(1, 256, 4096);
    assert_eq!(breaker.answered(FAILS, TokenCount(64)), Some(Due::Leave));
}

/// An answer whose steps read no draft fails: the gated rule weighs the steps that read drafts.
#[test]
fn an_answer_whose_steps_read_no_draft_fails() {
    let none = DraftCounts {
        steps: 64,
        ..DraftCounts::default()
    };
    let mut breaker = breaker(2, 256, 4096);
    let got = ends(&mut breaker, &[(none, LONG), (none, LONG)]);
    assert_eq!(got, [None, Some(Due::Leave)]);
}

/// Counts pay from `least` kept drafts a step that read drafts: with `least` 2 and 8 steps that
/// read drafts, 16 kept pay and 15 do not.
#[test]
fn counts_pay_from_least_kept_drafts_a_step_that_read_drafts() {
    let counts = |kept| DraftCounts {
        steps: 40,
        read: 8,
        drafted: 24,
        kept,
    };
    let mut breaker = breaker(1, 256, 4096);
    assert_eq!(breaker.answered(counts(16), LONG), None, "16 kept");
    assert_eq!(
        breaker.answered(counts(15), LONG),
        Some(Due::Leave),
        "15 kept"
    );
}

/// Once the drafter left, a test comes due at the answer whose tokens bring those decoded since
/// to the wait, not one token earlier, and stays due answer after answer.
#[test]
fn a_test_comes_due_once_the_tokens_since_leaving_reach_the_wait() {
    let mut breaker = breaker(1, 256, 4096);
    leave(&mut breaker, 1);
    let answers = [100, 100, 55, 1, 1, 0].map(|tokens| (PAYS, TokenCount(tokens)));
    let due = Some(Due::Test);
    let got = ends(&mut breaker, &answers);
    assert_eq!(got, [None, None, None, due, due, due]);
    assert!(breaker.out(), "a due test leaves the drafter out");
}

/// Each failed test doubles the wait for the next, up to the longest: after `k` failed tests a
/// test comes due once `min(first * 2^k, longest)` tokens came.
#[test]
fn each_failed_test_doubles_the_wait_up_to_the_longest() {
    let mut breaker = breaker(1, 3, 20);
    leave(&mut breaker, 1);
    let mut waits = Vec::new();
    for _ in 0..6 {
        waits.push(wait(breaker.clone()).expect("a test comes due").0);
        fail_a_test(&mut breaker);
    }
    assert_eq!(waits, [3, 6, 12, 20, 20, 20]);
}

/// Tokens waited and waits near the largest count stay at it.
#[test]
fn waits_near_the_largest_count_stay_at_it() {
    let mut breaker = breaker(1, 3_000_000_000, u32::MAX);
    leave(&mut breaker, 1);
    let most = TokenCount(u32::MAX);
    assert_eq!(breaker.answered(FAILS, most), Some(Due::Test));
    assert_eq!(breaker.answered(FAILS, most), Some(Due::Test));
    assert!(
        !breaker.tested(FAILS),
        "a failed test leaves the drafter out"
    );
    let got = ends(
        &mut breaker,
        &[(FAILS, TokenCount(u32::MAX - 1)), (FAILS, TokenCount(1))],
    );
    assert_eq!(
        got,
        [None, Some(Due::Test)],
        "the wait is the largest count"
    );
}

/// A test that pays brings the drafter in, with no failed answer in its row; while the drafter is
/// in, a test changes nothing.
#[test]
fn a_test_that_pays_brings_the_drafter_in() {
    let mut breaker = breaker(2, 4, 64);
    assert!(!breaker.tested(PAYS), "the drafter is in");
    leave(&mut breaker, 2);
    assert_eq!(breaker.answered(FAILS, TokenCount(4)), Some(Due::Test));
    assert!(breaker.tested(PAYS));
    assert!(!breaker.out());
    assert!(!breaker.tested(PAYS), "the drafter is in");
    leave(&mut breaker, 2);
}

/// A test of fewer than [`Breaker::TEST`] steps counts neither way, whatever its counts say: the
/// drafter stays out and the next answer finds a test due again. A test of [`Breaker::TEST`]
/// steps is judged.
#[test]
fn a_test_cut_short_counts_neither_way() {
    let short = |counts| DraftCounts {
        steps: Breaker::TEST - 1,
        ..counts
    };
    let mut breaker = breaker(1, 4, 64);
    leave(&mut breaker, 1);
    assert_eq!(breaker.answered(FAILS, TokenCount(4)), Some(Due::Test));
    assert!(!breaker.tested(short(PAYS)), "a short test that pays");
    assert!(!breaker.tested(short(FAILS)), "a short test that fails");
    assert!(breaker.out());
    assert_eq!(breaker.answered(FAILS, TokenCount(1)), Some(Due::Test));
    let whole = DraftCounts {
        steps: Breaker::TEST,
        ..FAILS
    };
    assert!(!breaker.tested(whole));
    assert_eq!(
        wait(breaker.clone()),
        Some(TokenCount(8)),
        "a judged failed test doubles the wait"
    );
}

/// The wait goes back to the first only at an answer that pays: a drafter that came back and
/// leaves again before one waits as long as it last did, and after one the first wait.
#[test]
fn only_a_paying_answer_puts_the_wait_back_to_the_first() {
    let mut breaker = breaker(1, 4, 64);
    leave(&mut breaker, 1);
    fail_a_test(&mut breaker);
    fail_a_test(&mut breaker);
    let wait16 = Some(TokenCount(16));
    assert_eq!(wait(breaker.clone()), wait16);
    assert_eq!(breaker.answered(FAILS, TokenCount(16)), Some(Due::Test));
    assert!(breaker.tested(PAYS));
    assert_eq!(
        breaker.answered(PAYS, TokenCount(63)),
        None,
        "a short answer"
    );
    leave(&mut breaker, 1);
    assert_eq!(
        wait(breaker.clone()),
        wait16,
        "out again without a paying answer"
    );
    assert_eq!(breaker.answered(FAILS, TokenCount(16)), Some(Due::Test));
    assert!(breaker.tested(PAYS));
    assert_eq!(breaker.answered(PAYS, LONG), None);
    leave(&mut breaker, 1);
    assert_eq!(
        wait(breaker.clone()),
        Some(TokenCount(4)),
        "out again after a paying answer"
    );
}

/// A call on a breaker: the end of an answer or a test's verdict, with counts that pay or not.
#[derive(Clone, Copy, Debug)]
enum Call {
    Answer { pays: bool, tokens: u32 },
    Test { pays: bool, steps: usize },
}

/// Answers, some under 64 tokens, and tests, some cut short.
fn call() -> impl Strategy<Value = Call> {
    let answer =
        (any::<bool>(), 0..200_u32).prop_map(|(pays, tokens)| Call::Answer { pays, tokens });
    let test =
        (any::<bool>(), 0..2 * Breaker::TEST).prop_map(|(pays, steps)| Call::Test { pays, steps });
    prop_oneof![3 => answer, 1 => test]
}

/// Counts of `steps` steps that pay under [`GATED`] or not.
const fn counts(pays: bool, steps: usize) -> DraftCounts {
    DraftCounts {
        steps,
        ..if pays { PAYS } else { FAILS }
    }
}

/// Over any calls after the drafter first left: only an answer while in sends it out and only a
/// test that pays brings it back. A test comes due exactly at the answer that brings the tokens
/// decoded since the drafter left, or since a test failed, to the wait, however those tokens came
/// in answers: the wait counts tokens. The wait lies between the first and the longest, and a
/// failed test doubles it up to the longest, as it starts at the first and only doubles, capped.
#[test]
fn the_drafter_leaves_and_comes_back_only_by_its_counts_and_its_waits() {
    proptest!(|(
        failed in 1..4_usize,
        first in 1..32_u32,
        above in 0..200_u32,
        calls in vec(call(), 1..40),
    )| {
        let longest = first + above;
        let mut breaker = breaker(failed, first, longest);
        for _ in 1..failed {
            prop_assert_eq!(breaker.answered(FAILS, LONG), None);
        }
        prop_assert_eq!(breaker.answered(FAILS, LONG), Some(Due::Leave));
        let mut wait = wait(breaker.clone()).expect("a test comes due");
        prop_assert!((first..=longest).contains(&wait.0), "wait {wait:?}");
        let mut waited = TokenCount(0);
        for call in calls {
            let out = breaker.out();
            match call {
                Call::Answer { pays, tokens } => {
                    let due = breaker.answered(counts(pays, 32), TokenCount(tokens));
                    match due {
                        Some(Due::Leave) => {
                            prop_assert!(!out && breaker.out(), "left while out");
                            wait = self::wait(breaker.clone()).expect("a test comes due");
                            prop_assert!((first..=longest).contains(&wait.0), "wait {wait:?}");
                            waited = TokenCount(0);
                        }
                        Some(Due::Test) => prop_assert!(out && breaker.out(), "due while in"),
                        None => prop_assert_eq!(breaker.out(), out),
                    }
                    if out {
                        waited = waited + TokenCount(tokens);
                        prop_assert_eq!(due == Some(Due::Test), waited >= wait, "{:?}", waited);
                    }
                }
                Call::Test { pays, steps } => {
                    let back = breaker.tested(counts(pays, steps));
                    let judged = out && steps >= Breaker::TEST;
                    prop_assert_eq!(back, judged && pays);
                    prop_assert_eq!(breaker.out(), out && !back);
                    if judged && !pays {
                        let doubled = self::wait(breaker.clone()).expect("a test comes due");
                        prop_assert_eq!(doubled.0, (wait.0 * 2).min(longest));
                        (wait, waited) = (doubled, TokenCount(0));
                    }
                }
            }
        }
    });
}
