#[cfg(feature = "cuda")]
use super::joins;
use super::{Waited, Writes};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Turing};
use proptest::collection::vec;
use proptest::prelude::*;

/// The tokens from and up to which Mistral 5 Nano's and Flash's streams are written before their one read on each card.
#[cfg(feature = "cuda")]
#[test]
fn a_write_is_made_before_its_one_read_in_the_sizes_timed() {
    let widths = [3 * 3072, 3 * 5632];
    let apart = |backend: &dyn Backend, reads| {
        widths.map(|width| {
            let apart = |tokens: &usize| !joins(backend, tokens * width, reads);
            let tokens: Vec<usize> = (1..=2048).filter(apart).collect();
            tokens.first().copied().zip(tokens.last().copied())
        })
    };
    assert_eq!(apart(&Ampere, 1), [Some((121, 184)), Some((66, 100))]);
    assert_eq!(apart(&Turing, 1), [Some((107, 184)), Some((59, 100))]);
    assert_eq!([apart(&Ampere, 2), apart(&Turing, 2)], [[None; 2]; 2]);
}

/// A write waits for the reads after it: their launch makes it where they join it, else one before theirs.
#[test]
fn a_write_waits_for_the_reads_after_it() {
    let mut writes = Writes::default();
    assert_eq!(writes.write("first"), None);
    assert_eq!(writes.before_reads(true), Waited::Joined("first"));
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("second"), None);
    assert_eq!(writes.before_reads(false), Waited::First("second"));
    assert!(!writes.waits());
}

/// A write that no read follows is made when the next one comes, and the last when the streams are settled.
#[test]
fn a_write_that_no_read_follows_is_made_before_the_next() {
    let mut writes = Writes::default();
    assert_eq!(writes.write("first"), None);
    assert_eq!(writes.write("second"), Some("first"));
    assert_eq!(writes.settle(), Some("second"));
    assert_eq!(writes.settle(), None);
}

/// Writes made at once are each a launch as they come and leave none for a read, until they may wait again.
#[test]
fn writes_made_at_once_leave_none_waiting() {
    let mut writes = Writes::default();
    writes.make_at_once(true);
    assert_eq!(writes.write("first"), Some("first"));
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("second"), Some("second"));
    assert!(!writes.waits());
    writes.make_at_once(false);
    assert_eq!(writes.write("third"), None);
    assert_eq!(writes.before_reads(true), Waited::Joined("third"));
}

/// A write that already waits is for the reads after it, so making writes at once from then on is refused.
#[test]
#[should_panic(expected = "no write waits")]
fn a_waiting_write_is_not_made_at_once_afterwards() {
    let mut writes = Writes::default();
    assert_eq!(writes.write("first"), None);
    writes.make_at_once(true);
}

/// A block captured after one whose writes were made at once finds none waiting, and its own wait again.
#[test]
fn no_write_waits_for_a_block_after_one_captured_ahead() {
    let mut writes = Writes::default();
    // The first block is queued up to its routes: its mixer's write is made by the shared expert's read.
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("first mixer"), None);
    assert_eq!(writes.before_reads(true), Waited::Joined("first mixer"));
    // The second is captured while the first waits for its routes, and runs whole.
    writes.make_at_once(true);
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("second mixer"), Some("second mixer"));
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("second experts"), Some("second experts"));
    // The first block's routes are back: its experts' write is queued, then the capture is launched.
    assert_eq!(writes.write("first experts"), Some("first experts"));
    writes.make_at_once(false);
    // The third is captured after the second: its experts' read is a launch alone, its mixer's another.
    assert!(!writes.waits());
    assert_eq!(writes.before_reads(true), Waited::Nothing);
    assert_eq!(writes.write("third mixer"), None);
    assert_eq!(writes.before_reads(true), Waited::Joined("third mixer"));
    assert_eq!(writes.write("third experts"), None);
    // The fourth reads for its experts and its mixer in the launch that makes that write.
    assert!(writes.waits());
    assert_eq!(writes.before_reads(true), Waited::Joined("third experts"));
}

/// What a pass does with its streams, one step at a time.
#[derive(Clone, Copy, Debug)]
enum Step {
    Write,
    Reads { joins: bool },
    Settle,
    AtOnce(bool),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        3 => Just(Step::Write),
        3 => any::<bool>().prop_map(|joins| Step::Reads { joins }),
        1 => Just(Step::Settle),
        2 => any::<bool>().prop_map(Step::AtOnce),
    ]
}

proptest! {
    /// Each write is made once, in its order and before the next read, as the streams' values depend on both.
    #[test]
    fn every_write_is_made_once_in_its_order_before_the_next_read(steps in vec(step(), 0..40)) {
        let mut writes = Writes::default();
        let (mut written, mut made, mut at_once) = (0_usize, Vec::new(), false);
        for step in steps {
            match step {
                Step::Write => {
                    made.extend(writes.write(written));
                    written += 1;
                }
                Step::Reads { joins } => {
                    match writes.before_reads(joins) {
                        Waited::Joined(write) | Waited::First(write) => made.push(write),
                        Waited::Nothing => {}
                    }
                    prop_assert_eq!(made.len(), written, "a read sees every write before it");
                }
                Step::Settle => made.extend(writes.settle()),
                Step::AtOnce(now) if !(now && writes.waits()) => {
                    writes.make_at_once(now);
                    at_once = now;
                }
                Step::AtOnce(_) => {}
            }
            prop_assert!(!(at_once && writes.waits()), "a write made at once waits");
            prop_assert!(made.len() + usize::from(writes.waits()) == written, "a write is lost or made twice");
        }
        made.extend(writes.settle());
        prop_assert_eq!(made, (0..written).collect::<Vec<_>>());
    }
}
