use super::{Lengths, SLACK};
use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::Bytes;
use proptest::prelude::*;
use proptest::sample::Index;

/// The bytes a token of a pass takes and one a sequence holds, and what each pass takes beside.
type Costs = (usize, usize, usize);

/// The tokens a sequence's memory counts at the least.
const LEAST: usize = 400;

/// Passes of at most `most` tokens at `costs`.
fn lengths(
    most: usize,
    (token, held, pass): Costs,
) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
    let pass = move |tokens| Bytes(tokens * token + pass);
    Lengths::new(most, LEAST, pass, move |tokens| Bytes(tokens * held))
}

/// Tokens of a pass cost many times what a sequence keeps of them.
fn costs() -> impl Strategy<Value = Costs> {
    (100_usize..1000, 1_usize..100, 0_usize..1000)
}

/// The passes `next` cuts `left` tokens into after `held`; none when a token does not fit.
fn cut(
    next: impl Fn(usize, usize) -> usize,
    mut held: usize,
    mut left: usize,
) -> Option<Vec<usize>> {
    let mut passes = Vec::new();
    while left > 0 {
        let tokens = next(held, left);
        if tokens == 0 {
            return None;
        }
        passes.push(tokens);
        held += tokens;
        left -= tokens;
    }
    Some(passes)
}

/// A prompt longer than a pass is read in even passes, one that a pass holds in one.
#[test]
fn a_prompt_is_cut_into_even_passes() {
    let lengths = lengths(64, (1000, 1, 0));
    let passes = |left| cut(|held, left| lengths.even(held, left), 0, left);
    assert_eq!(passes(80), Some(vec![40, 40]));
    assert_eq!(passes(150), Some(vec![50, 50, 50]));
    assert_eq!(passes(64), Some(vec![64]));
}

proptest! {
    /// A pass fits beside what its sequence keeps and takes every token that fits, at most as many as
    /// a sequence's first; that one takes at least as many as asked for, and all that fit the room.
    #[test]
    fn passes_take_what_fits_beside_what_is_kept(
        costs in costs(),
        most in 1_usize..80,
        held in 0_usize..6000,
        left in 1_usize..100,
    ) {
        let lengths = lengths(most, costs);
        let first = lengths.longest(0, 1 << 20);
        prop_assert!(first >= most);
        prop_assert!(lengths.fits(0, first) && !lengths.fits(0, first + 1));
        let (tokens, most) = (lengths.longest(held, left), first.min(left));
        prop_assert!(tokens <= most);
        prop_assert!(tokens == 0 || lengths.fits(held, tokens));
        prop_assert!(tokens == most || !lengths.fits(held, tokens + 1));
        prop_assert_eq!(lengths.longest(0, left), most);
    }

    /// Every pass fits beside the memory it leaves the experts, and so does each shorter one while the
    /// sequence holds no more tokens than that counts on.
    #[test]
    fn passes_fit_beside_the_memory_they_leave_the_experts(
        costs in costs(),
        most in 1_usize..20_000,
        held in 0_usize..40_000,
        tokens in 1_usize..20_000,
        shorter in 0_usize..20_000,
        more in 0_usize..10_000,
    ) {
        let lengths = lengths(most, costs);
        let left = lengths.unused(tokens, held + tokens + more).0;
        let pass = tokens.saturating_sub(shorter).max(1);
        let needs = lengths.needs(pass, held + pass).0;
        prop_assert!(left == 0 || needs + left <= lengths.room().0);
    }

    /// Passes too short to copy experts ahead leave the experts as much as each other, so that the
    /// loan stays as it is from one to the next.
    #[test]
    fn short_passes_leave_the_experts_alike(
        costs in costs(),
        held in 0_usize..40_000,
        tokens in 1_usize..PREFETCH_TOKENS,
    ) {
        let lengths = lengths(20_000, costs);
        prop_assert_eq!(lengths.unused(tokens, held), lengths.unused(1, held));
    }

    /// A sequence holds what its passes reach: below that each length takes a pass of a token, at
    /// it none; and at least the tokens its memory counts.
    #[test]
    fn a_sequence_holds_what_its_passes_reach(costs in costs(), most in 1_usize..80) {
        let lengths = lengths(most, costs);
        let held = lengths.context(1 << 30);
        prop_assert!(held >= LEAST);
        prop_assert_eq!(lengths.longest(held - 1, 1), 1);
        prop_assert_eq!(lengths.longest(held, 1), 0);
        prop_assert_eq!(lengths.context(LEAST), LEAST);
    }

    /// The longest sequence promised, and each pass on the way to it, fit in what the load left free,
    /// however much was asked for; one more token would not.
    #[test]
    fn what_is_promised_fits_in_what_the_load_left(
        costs in costs(),
        most in 1_usize..20_000,
        free in SLACK.0..1 << 31,
        held in any::<Index>(),
    ) {
        let lengths = lengths(most, costs).within(Bytes(free));
        let context = lengths.context(free);
        prop_assert!(lengths.needs(1, context + 1).0 > free);
        prop_assume!(context > 0);
        let held = held.index(context);
        let tokens = lengths.longest(held, context - held);
        prop_assert!(tokens > 0 && lengths.needs(tokens, held + tokens).0 <= free);
    }

    /// Beside memory that others took since the load a pass needs no more than what is free and what its sequence holds,
    /// and where as much is free as the load left, passes are as long as by that.
    #[test]
    fn passes_fit_in_what_is_free_when_they_start(
        costs in costs(),
        most in 1_usize..20_000,
        held in 0_usize..40_000,
        left in 1_usize..100_000,
        taken in any::<Index>(),
    ) {
        let room = lengths(most, costs).room().0;
        let holds = Bytes(held * costs.1);
        prop_assume!(holds.0 < room);
        let free = room - holds.0;
        let less = Bytes(free - taken.index(free));
        let now = lengths(most, costs).beside(less, holds);
        let tokens = now.even(held, left);
        prop_assert!(tokens == 0 || lengths(most, costs).needs(tokens, held + tokens).0 <= less.0 + holds.0);
        let whole = lengths(most, costs).beside(Bytes(free + taken.index(free)), holds);
        prop_assert_eq!(whole.even(held, left), lengths(most, costs).even(held, left));
    }

    /// Even passes cost no pass and leave no smaller rest: they read every token in as few passes
    /// as passes of all that fits, each fits beside what is kept, and the smallest is at least the
    /// smallest of those. Tokens that do not all fit start as such a pass does.
    #[test]
    fn even_passes_are_as_few_and_no_smaller(
        costs in costs(),
        most in 1_usize..80,
        held in 0_usize..6000,
        left in 1_usize..400,
    ) {
        let lengths = lengths(most, costs);
        let longest = |held, left| lengths.longest(held, left);
        let Some(full) = cut(longest, held, left) else {
            prop_assert_eq!(lengths.even(held, left), longest(held, left));
            return Ok(());
        };
        let even = cut(|held, left| lengths.even(held, left), held, left);
        let even = even.expect("passes for all the tokens");
        prop_assert_eq!(even.iter().sum::<usize>(), left);
        prop_assert_eq!(even.len(), full.len());
        let mut at = held;
        for &tokens in &even {
            prop_assert!(lengths.fits(at, tokens));
            at += tokens;
        }
        prop_assert!(even.iter().min() >= full.iter().min());
    }
}
