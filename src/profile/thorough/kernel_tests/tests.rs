use super::{Outcome, told};

/// What the test program prints tells how each test went, and which one it ended in.
#[test]
fn results_are_read_from_the_programs_output() {
    let text = "\nrunning 3 tests\ntest a::passes ... ok\ntest a::fails ... FAILED\ntest a::panics - should panic ... \
                ok\n\nfailures:\n\n---- a::fails stdout ----\nthread panicked at src/a.rs:1:1:\nleft: 1\n\n\
                failures:\n    a::fails\n";
    let tests = told(text);
    let outcomes: Vec<_> = tests
        .iter()
        .map(|test| (test.name.as_str(), test.outcome))
        .collect();
    assert_eq!(
        outcomes,
        [
            ("a::passes", Outcome::Passed),
            ("a::fails", Outcome::Failed),
            ("a::panics", Outcome::Passed),
        ]
    );
    assert_eq!(
        tests[1].printed,
        "thread panicked at src/a.rs:1:1:\nleft: 1"
    );
    let broken = told("running 2 tests\ntest a::passes ... ok\ntest a::ends ... ");
    assert_eq!(broken.last().unwrap().outcome, Outcome::Broke);
}
