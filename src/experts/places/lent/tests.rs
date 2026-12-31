use super::{Change, Fill, Lent, Memory};
use crate::experts::limits::{LENT_PIECE, PREFETCH_TOKENS};
use crate::experts::places::Moves;
use crate::experts::{ExpertId, Owner};
use crate::gpu::Bytes;
use proptest::collection::vec;
use proptest::prelude::*;

const fn mib(count: usize) -> Bytes {
    Bytes::mib(count)
}

/// The expert at place `at` of the order of heat, one of three layers.
fn expert(at: usize) -> Owner {
    (at % 3, ExpertId(at / 3))
}

/// Experts of `sizes` MiB, the hottest first.
fn hottest(sizes: &[usize]) -> Vec<(Owner, Bytes)> {
    let experts = sizes.iter().enumerate();
    experts.map(|(at, &size)| (expert(at), mib(size))).collect()
}

/// The bytes of an expert of [`hottest`].
fn bytes(sizes: &[usize]) -> impl Fn(Owner) -> Bytes {
    |(row, id)| mib(sizes[3 * id.0 + row])
}

/// The memories of long passes on the card that runs the layers.
const LONG: usize = 3;

/// The next copies of `lent`, of experts of `sizes` MiB, on a card with memory to lend.
fn next(lent: &mut Lent, sizes: &[usize]) -> Vec<Fill> {
    lent.next(|_| true, bytes(sizes), Some)
}

/// The copies of `lent` until none are to come, by the passes that bring them.
fn passes(lent: &mut Lent, sizes: &[usize]) -> Vec<Vec<Fill>> {
    let mut passes = Vec::new();
    while lent.fills() {
        passes.push(next(lent, sizes));
    }
    passes
}

/// The hottest experts go into what is lent, then into the memories of long passes, until all are full.
#[test]
fn the_hottest_fill_what_is_lent_first() {
    let sizes = [100; 10];
    let mut lent = Lent::new([mib(100), mib(100), mib(300)].to_vec(), usize::MAX);
    lent.plan(mib(512), || hottest(&sizes));
    let experts = |range: std::ops::Range<usize>| range.map(expert).collect::<Vec<_>>();
    let want = [
        (Memory::Piece(0), experts(0..2)),
        (Memory::Piece(1), experts(2..4)),
        (Memory::Long(0), experts(4..5)),
        (Memory::Long(1), experts(5..6)),
        (Memory::Long(2), experts(6..9)),
    ];
    assert_eq!(next(&mut lent, &sizes), want);
    assert!(!lent.fills(), "no memory is left for the last");
    assert_eq!((lent.loan(), lent.bytes()), (mib(512), mib(1012)));
}

/// An expert that lies on a card by the time its copy is due is left out, and the next takes its room.
#[test]
fn experts_that_came_otherwise_are_left_out() {
    let sizes = [100; 4];
    let mut lent = Lent::new([mib(200), mib(0), mib(0)].to_vec(), usize::MAX);
    lent.plan(Bytes(0), || hottest(&sizes));
    let got = lent.next(|it| it != expert(0), bytes(&sizes), Some);
    assert_eq!(got[0], (Memory::Long(0), vec![expert(1), expert(2)]));
}

/// Where the card has no memory to lend, the copies go into the memories of long passes, and it is asked
/// once.
#[test]
fn a_card_that_cannot_lend_is_asked_once() {
    let sizes = [100; 4];
    let mut lent = Lent::new([mib(100); LONG].to_vec(), 1);
    lent.plan(mib(400), || hottest(&sizes));
    let mut asked = Vec::new();
    let mut filled = Vec::new();
    while lent.fills() {
        filled.extend(lent.next(
            |_| true,
            bytes(&sizes),
            |piece| {
                asked.push(piece);
                None
            },
        ));
    }
    assert_eq!(asked, [LENT_PIECE]);
    let want: Vec<Fill> = (0..LONG)
        .map(|at| (Memory::Long(at), vec![expert(at)]))
        .collect();
    assert_eq!(filled, want);
    assert_eq!(lent.loan(), Bytes(0));
}

/// The loan is counted anew once the conversation's room changes or is to grow, and before a long pass;
/// passes of more tokens than a step leave it to the next to count.
#[test]
fn the_loan_follows_the_room_of_the_conversation() {
    let mut lent = Lent::new([Bytes(0); LONG].to_vec(), 1);
    let passes = [
        (2, Some(1000), true),
        (2, Some(1000), false),
        (40, Some(1000), false),
        (2, None, true),
        (2, None, true),
        (2, Some(2000), true),
        (2, Some(2000), false),
        (40, Some(3000), true),
        (2, Some(3000), true),
        (PREFETCH_TOKENS, Some(3000), true),
        (2, Some(3000), true),
        (2, Some(3000), false),
    ];
    for (at, (tokens, room, anew)) in passes.into_iter().enumerate() {
        assert_eq!(lent.counts_anew(tokens, room), anew, "pass {at}");
    }
    lent.forget_room();
    assert!(lent.counts_anew(2, Some(3000)));
}

/// A loan changes by the difference alone, to more or to less.
#[test]
fn a_loan_changes_by_the_difference() {
    let sizes = [256; 2];
    let mut lent = Lent::new([Bytes(0); LONG].to_vec(), usize::MAX);
    lent.plan(mib(512), || hottest(&sizes));
    next(&mut lent, &sizes);
    let change = |back, more| Change {
        back: mib(back),
        more: mib(more),
    };
    assert_eq!(lent.change(mib(100)), change(412, 0));
    assert_eq!(lent.change(mib(512)), change(0, 0));
    assert_eq!(lent.change(mib(600)), change(0, 88));
}

/// A long pass takes its memories back and stops the copies still to come, and leaves the loan; the
/// copies planned after it fill the memories anew.
#[test]
fn a_long_pass_takes_its_memories_back() {
    let sizes = [256; 6];
    let mut lent = Lent::new([mib(256); LONG].to_vec(), 2);
    assert!(!lent.clear(0), "nothing lies there yet");
    lent.plan(mib(256), || hottest(&sizes));
    next(&mut lent, &sizes);
    assert!(lent.fills(), "more is to come");
    assert!(lent.clear(0));
    assert!(!lent.fills());
    assert_eq!(lent.loan(), mib(256));
    lent.plan(Bytes(0), || hottest(&sizes[1..]));
    assert_eq!(next(&mut lent, &sizes)[0].0, Memory::Long(0));
}

/// A shorter prompt takes the memories of the coldest alone, and the step after it plans copies into them anew;
/// where nothing lies there yet, the copies still to come go on after it.
#[test]
fn a_shorter_prompt_takes_the_memories_of_the_coldest() {
    let sizes = [256; 6];
    let room = Some(1000);
    let mut lent = Lent::new([mib(256); LONG].to_vec(), 1);
    lent.counts_anew(2, room);
    lent.plan(mib(256), || hottest(&sizes));
    for _ in 0..3 {
        next(&mut lent, &sizes);
    }
    assert!(!lent.clear(2), "nothing lies there yet");
    assert!(lent.fills());
    assert!(!lent.counts_anew(2, room));
    next(&mut lent, &sizes);
    assert!(lent.clear(2));
    assert_eq!(lent.loan(), mib(256));
    assert!(lent.counts_anew(2, room));
    lent.plan(Bytes(0), || hottest(&sizes[3..]));
    let fills = next(&mut lent, &sizes);
    assert_eq!(fills, [(Memory::Long(2), vec![expert(0)])]);
}

/// Copies still to come are lent no more once memory is to go back, and fill long passes' alone.
#[test]
fn nothing_is_lent_while_memory_goes_back() {
    let sizes = [256; 8];
    let mut lent = Lent::new([mib(256); LONG].to_vec(), 1);
    lent.plan(mib(1024), || hottest(&sizes));
    next(&mut lent, &sizes);
    lent.lend_no_more();
    let memories: Vec<Memory> = (passes(&mut lent, &sizes).concat().iter())
        .map(|fill| fill.0)
        .collect();
    assert_eq!(memories, [0, 1, 2].map(Memory::Long));
    assert_eq!(lent.loan(), mib(256));
}

/// Beside full memories of long passes a loan grows by whole pieces, and the order of heat is asked for
/// only then.
#[test]
fn a_loan_beside_full_memories_grows_by_whole_pieces() {
    let sizes = [100; 8];
    let mut lent = Lent::new([mib(100); LONG].to_vec(), usize::MAX);
    lent.plan(Bytes(0), || hottest(&sizes));
    next(&mut lent, &sizes);
    lent.plan(Bytes(LENT_PIECE.0 - 1), || {
        unreachable!("too little to lend")
    });
    assert!(!lent.fills());
    lent.plan(LENT_PIECE, || hottest(&sizes[3..]));
    assert_eq!(next(&mut lent, &sizes)[0].0, Memory::Piece(0));
}

/// After a plan the pieces without an expert go back, and copies fill the memories of long passes from
/// the one after the last that holds some.
#[test]
fn empty_pieces_go_back_after_a_plan() {
    let sizes = [256; 7];
    let mut lent = Lent::new([mib(256); LONG].to_vec(), usize::MAX);
    lent.plan(mib(1024), || hottest(&sizes));
    next(&mut lent, &sizes);
    let back = lent.give_back_empty(&[true, false, true, false], &[false, true, false]);
    assert_eq!(back, [3, 1]);
    assert_eq!(lent.loan(), mib(512));
    lent.plan(Bytes(0), || hottest(&sizes));
    let fills = next(&mut lent, &sizes);
    assert_eq!(fills, [(Memory::Long(2), vec![expert(0)])]);
}

/// What a plan cuts of the long passes' memories fits them after any long pass, a trial's too.
#[test]
fn a_plan_after_any_long_pass_cuts_what_its_memories_hold() {
    let sizes = [100; 9];
    let long = [mib(300); LONG];
    // A memory that copies still hold gives way to one of the bytes that the pass copies.
    let copied = mib(150);
    for moves in [Moves::Picks, Moves::Plans, Moves::Nothing, Moves::Unnoticed] {
        let mut lent = Lent::new(long.to_vec(), usize::MAX);
        lent.plan(Bytes(0), || hottest(&sizes));
        assert_eq!(next(&mut lent, &sizes).len(), LONG, "copies in each");
        let empty = (moves.before(PREFETCH_TOKENS).takes_from).is_some_and(|from| lent.clear(from));
        let holds = if empty { long } else { [copied; LONG] };
        lent.give_back_empty(&[], &[false; LONG]);
        lent.plan(Bytes(0), || hottest(&sizes));
        for (memory, experts) in lent.rest(|_| true, bytes(&sizes), Some) {
            let Memory::Long(at) = memory else {
                unreachable!("nothing is lent");
            };
            let cut: usize = experts.iter().map(|&it| bytes(&sizes)(it).0).sum();
            let holds = holds[at];
            assert!(
                cut <= holds.0,
                "{moves:?}: {cut} bytes of slots in {holds:?}"
            );
        }
    }
}

proptest! {
    /// Whatever the sizes, copies over several passes lie where they would at once, the hottest of all and
    /// each in one memory that holds them; a pass brings as many as it is to or all that are left, and no
    /// more is lent than the conversation leaves. A plan's empty places are cut for the same experts.
    #[test]
    fn copies_come_alike_over_passes_and_at_once(
        sizes in vec(1_usize..600, 1..24),
        long in [0_usize..900, 0..900, 0..900],
        more in 0_usize..4000,
        at_once in 1_usize..9,
    ) {
        let planned = |at_once| {
            let mut lent = Lent::new(long.map(mib).to_vec(), at_once);
            lent.plan(mib(more), || hottest(&sizes));
            lent
        };
        let mut by_passes = planned(at_once);
        let passes = passes(&mut by_passes, &sizes);
        let count = |fills: &[Fill]| fills.iter().map(|fill| fill.1.len()).sum::<usize>();
        for pass in passes.iter().rev().skip(1) {
            prop_assert!(count(pass) >= at_once);
        }
        let fills = passes.concat();
        prop_assert_eq!(&next(&mut planned(usize::MAX), &sizes), &fills);
        prop_assert_eq!(&planned(1).rest(|_| true, bytes(&sizes), Some), &fills);

        let came: Vec<Owner> = fills.iter().flat_map(|fill| fill.1.clone()).collect();
        prop_assert_eq!(&came, &(0..came.len()).map(expert).collect::<Vec<_>>());
        for (memory, experts) in &fills {
            let taken: usize = experts.iter().map(|&it| bytes(&sizes)(it).0).sum();
            let holds = match *memory {
                Memory::Piece(at) => by_passes.pieces[at],
                Memory::Long(at) => mib(long[at]),
            };
            prop_assert!(taken <= holds.0);
        }
        prop_assert!(by_passes.loan() <= mib(more));
    }

    /// The coldest pieces go back, no more of them than free the bytes, and all where those are too few.
    #[test]
    fn the_coldest_pieces_go_back(
        pieces in vec((1_usize..100, 0_u8..6), 0..12),
        bytes in 0_usize..700,
    ) {
        let (sizes, heats): (Vec<usize>, Vec<u8>) = pieces.into_iter().unzip();
        let mut lent = Lent::new([Bytes(0); LONG].to_vec(), 1);
        lent.pieces = sizes.iter().copied().map(Bytes).collect();
        let back = lent.give_back(Bytes(bytes), &heats);
        prop_assert!(back.is_sorted_by(|a, b| a > b), "from the last on");
        let freed: usize = back.iter().map(|&at| sizes[at]).sum();
        prop_assert!(freed >= bytes || back.len() == sizes.len());
        let stay = (0..sizes.len()).filter(|at| !back.contains(at));
        let kept: Vec<usize> = stay.clone().map(|at| sizes[at]).collect();
        prop_assert_eq!(&lent.pieces, &kept.into_iter().map(Bytes).collect::<Vec<_>>());
        if let Some(hottest) = back.iter().map(|&at| heats[at]).max() {
            prop_assert!(stay.clone().all(|at| heats[at] >= hottest));
            let of_hottest = back.iter().filter(|&&at| heats[at] == hottest);
            let least = of_hottest.map(|&at| sizes[at]).max().unwrap();
            prop_assert!(freed - least < bytes, "a piece more than needed");
        }
    }
}

/// A card without memory of long passes fills what it lends, and nothing is left to clear for a long pass.
#[test]
fn a_card_without_long_passes_fills_its_loan_alone() {
    let sizes = [200, 100, 300];
    let mut lent = Lent::new(Vec::new(), usize::MAX);
    lent.plan(mib(300), || hottest(&sizes));
    let want = [(Memory::Piece(0), vec![expert(0), expert(1)])];
    assert_eq!(next(&mut lent, &sizes), want);
    assert!(!lent.fills(), "no memory is left for the last");
    assert_eq!((lent.loan(), lent.bytes()), (mib(300), mib(300)));
    assert!(!lent.clear(0));
    assert_eq!(lent.give_back_empty(&[true], &[]), Vec::<usize>::new());
    assert_eq!(lent.change(Bytes(0)).back, mib(300));
}
