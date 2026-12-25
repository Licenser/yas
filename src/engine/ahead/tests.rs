use super::{FIRST, LEAST, Pace, WAIT};
use crate::gpu::Bytes;
use proptest::prelude::*;
use proptest::sample::select;
use std::time::Duration;

/// The time `copied` bytes take at `rate` bytes a millisecond.
fn time(copied: Bytes, rate: u64) -> Duration {
    Duration::from_nanos(copied.0 as u64 * 1_000_000 / rate)
}

proptest! {
    /// However fast copies of numbers of any size go, and however long one was held up, a few pieces find how many
    /// bytes take as long as a request may wait: no more, unless so few that the call takes longer, and no less than
    /// half as many.
    #[test]
    fn pieces_grow_to_what_a_request_may_wait_for(
        rate in 1_u64 << 10..1 << 36,
        size in select(vec![1_usize, 2, 4]),
        held_up in 0_u64..1000,
    ) {
        let mut pace = Pace { piece: FIRST };
        for n in 0..60 {
            let copied = Bytes(pace.piece.0 / size * size);
            let more = Duration::from_millis(if n == 30 { held_up } else { 0 });
            pace.took(copied, time(copied, rate) + more);
        }
        prop_assert!(pace.piece == LEAST || time(pace.piece, rate) <= WAIT);
        prop_assert!(time(Bytes(pace.piece.0 * 2), rate) >= WAIT);
    }

    /// After any piece the next has no fewer bytes than are worth a call, at most twice as many, and no more than fit
    /// at the rate of the last; one cut short never lets it have more, and one cut to few bytes changes nothing.
    #[test]
    fn a_piece_changes_the_next_by_its_own_time(
        piece in LEAST.0..1 << 30,
        share in 0_usize..=1 << 12,
        micros in 1_u64..100_000,
    ) {
        let (copied, took) = (Bytes((piece * share) >> 12), Duration::from_micros(micros));
        let mut pace = Pace { piece: Bytes(piece) };
        pace.took(copied, took);
        if copied < LEAST {
            prop_assert_eq!(pace.piece, Bytes(piece));
            return Ok(());
        }
        let most = if copied.0 < piece { piece } else { piece * 2 };
        prop_assert!(pace.piece >= LEAST && pace.piece.0 <= most);
        let fits = copied.0 as u128 * WAIT.as_nanos() / took.as_nanos();
        prop_assert!(pace.piece == LEAST || pace.piece.0 as u128 <= fits);
    }
}
