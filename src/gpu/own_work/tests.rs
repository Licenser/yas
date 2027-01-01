use super::Stretches;
use proptest::bool;
use proptest::collection::vec;
use proptest::prelude::*;
use std::convert::Infallible;

proptest! {
    /// Stretches hold each moment between a begin and the next end once, and none of those between an end and the next
    /// begin, however often either comes in a row.
    #[test]
    fn stretches_hold_the_moments_with_work(steps in vec(bool::ANY, 0..60)) {
        let mut stretches = Stretches::default();
        let (mut works, mut worked) = (false, Vec::new());
        for (at, &begins) in steps.iter().enumerate() {
            let mark = || Ok::<_, Infallible>(at);
            let Ok(()) = if begins { stretches.begin(mark) } else { stretches.end(mark) };
            works = begins;
            worked.extend(works.then_some(at));
        }
        let Ok(()) = stretches.end(|| Ok::<_, Infallible>(steps.len()));
        prop_assert!(stretches.open.is_none());
        let held: Vec<usize> = stretches.done.iter().flat_map(|&[start, end]| start..end).collect();
        prop_assert_eq!(held, worked);
        prop_assert!(!works || stretches.done.last().is_some_and(|&[_, end]| end == steps.len()));
    }
}
