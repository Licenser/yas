use super::{WriteThenReads, Writes};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Turing};
use crate::experts::STEP_TOKENS;
use proptest::collection::vec;
use proptest::prelude::*;

/// A write to `count` tokens' three streams of `width` floats, on a GPU of `multiprocessors` that captures work.
fn then_a_read(multiprocessors: u32, width: usize, count: usize) -> WriteThenReads {
    WriteThenReads {
        captures: true,
        multiprocessors,
        tokens: count,
        streams: 3,
        floats: count * 3 * width,
        beside: false,
        reads: 1,
    }
}

/// The tokens from and up to which `apart` holds, all between them too, up to 2,048.
fn span(apart: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
    let tokens: Vec<usize> = (1..=2048).filter(|&count| apart(count)).collect();
    let ends = tokens.first().copied().zip(tokens.last().copied())?;
    assert_eq!(tokens.len(), ends.1 - ends.0 + 1, "one span");
    Some(ends)
}

/// The tokens up to which Mistral 5 Nano's and Flash's writes begin in a launch of their own in a captured pass: before a
/// lone read, rows beside or two reads, on an A40's and an RTX 2080 Ti's multiprocessors.
#[test]
fn a_few_tokens_writes_begin_apart_in_the_sizes_timed() {
    let up_to = |multiprocessors, beside, reads| {
        [3072, 5632].map(|width| {
            span(|count| {
                let write = then_a_read(multiprocessors, width, count);
                WriteThenReads {
                    beside,
                    reads,
                    ..write
                }
                .leaves_room()
            })
        })
    };
    let both = |multiprocessors| {
        assert_eq!(
            up_to(multiprocessors, true, 1),
            up_to(multiprocessors, false, 2)
        );
        [
            up_to(multiprocessors, false, 1),
            up_to(multiprocessors, true, 2),
        ]
    };
    let first = |most| Some((1, most));
    assert_eq!(both(84), [[first(7), first(3)], [first(8), first(7)]]);
    assert_eq!(both(68), [[first(5), first(3)], [first(8), first(6)]]);
}

/// Without captures nothing runs beside a pass's launches, so its few tokens' writes begin joined.
#[cfg(feature = "cuda")]
#[test]
fn a_few_tokens_writes_begin_joined_where_no_work_is_captured() {
    for (reads, beside) in [(1, false), (1, true), (2, false), (2, true)] {
        let write = WriteThenReads {
            captures: false,
            beside,
            reads,
            ..then_a_read(84, 3072, 1)
        };
        assert!(!write.begins_apart(&Ampere));
    }
}

/// The tokens from and up to which a prompt's streams are written before their one read on each card.
#[cfg(feature = "cuda")]
#[test]
fn a_write_is_made_before_its_one_read_in_the_sizes_timed() {
    let apart = |backend: &dyn Backend, reads| {
        [3072, 5632].map(|width| {
            span(|count| {
                let write = then_a_read(84, width, count);
                count > STEP_TOKENS && WriteThenReads { reads, ..write }.begins_apart(backend)
            })
        })
    };
    assert_eq!(apart(&Ampere, 1), [Some((121, 184)), Some((66, 100))]);
    assert_eq!(apart(&Turing, 1), [Some((107, 184)), Some((59, 100))]);
    assert_eq!([apart(&Ampere, 2), apart(&Turing, 2)], [[None; 2]; 2]);
}

/// A write waits for the reads after it, which take it once.
#[test]
fn a_write_waits_for_the_reads_after_it() {
    let mut writes = Writes::default();
    assert_eq!(writes.write("first"), None);
    assert_eq!(writes.settle(), Some("first"));
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("second"), None);
    assert_eq!(writes.settle(), Some("second"));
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
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("second"), Some("second"));
    assert!(!writes.waits());
    writes.make_at_once(false);
    assert_eq!(writes.write("third"), None);
    assert_eq!(writes.settle(), Some("third"));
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
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("first mixer"), None);
    assert_eq!(writes.settle(), Some("first mixer"));
    // The second is captured while the first waits for its routes, and runs whole.
    writes.make_at_once(true);
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("second mixer"), Some("second mixer"));
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("second experts"), Some("second experts"));
    // The first block's routes are back: its experts' write is queued, then the capture is launched.
    assert_eq!(writes.write("first experts"), Some("first experts"));
    writes.make_at_once(false);
    // The third is captured after the second: its experts' read is a launch alone, its mixer's another.
    assert!(!writes.waits());
    assert_eq!(writes.settle(), None);
    assert_eq!(writes.write("third mixer"), None);
    assert_eq!(writes.settle(), Some("third mixer"));
    assert_eq!(writes.write("third experts"), None);
    // The fourth reads for its experts and its mixer in the launch that makes that write.
    assert!(writes.waits());
    assert_eq!(writes.settle(), Some("third experts"));
}

/// What a pass does with its streams, one step at a time.
#[derive(Clone, Copy, Debug)]
enum Step {
    Write,
    Reads,
    Settle,
    AtOnce(bool),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        3 => Just(Step::Write),
        3 => Just(Step::Reads),
        1 => Just(Step::Settle),
        2 => any::<bool>().prop_map(Step::AtOnce),
    ]
}

proptest! {
    /// On any GPU a write that begins apart does so for fewer tokens too, and with other rows or reads to come if it does
    /// before a lone read, whose room is the least.
    #[test]
    fn a_write_that_leaves_room_does_so_for_fewer_tokens_and_other_reads(
        multiprocessors in 1_u32..200,
        steps in 1_usize..16,
        count in 2_usize..=STEP_TOKENS,
        beside in any::<bool>(),
        reads in 1_usize..=2,
    ) {
        let lone = |count| then_a_read(multiprocessors, steps * 512, count);
        let of = |count| WriteThenReads { beside, reads, ..lone(count) };
        prop_assert!(!of(count).leaves_room() || of(count - 1).leaves_room());
        prop_assert!(!lone(count).leaves_room() || of(count).leaves_room());
    }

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
                Step::Reads => {
                    made.extend(writes.settle());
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
