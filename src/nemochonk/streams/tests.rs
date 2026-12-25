use super::{Waited, Writes};
use proptest::collection::vec;
use proptest::prelude::*;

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
