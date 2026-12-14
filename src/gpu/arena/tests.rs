use super::{Arena, Holes};
use crate::gguf::GgmlType;
use crate::gpu::{Bytes, Gpu, GpuMatrix, SPAN_ALIGN};
use crate::matrix::Matrix;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::ops::Range;
use std::sync::{Arc, LazyLock};

/// The GPU the tests run on.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// The bytes of a `Q8_0` row of 256 columns.
const ROW: usize = 256 / 32 * 34;

/// The bytes of three `Q8_0` matrices of 256 columns, of `rows` rows each, drawn from `seed`: sizes
/// apart from the alignment, so that their places in an arena show it.
fn expert(seed: u64, rows: usize) -> [Vec<u8>; 3] {
    let mut rng = StdRng::seed_from_u64(seed);
    [(); 3].map(|()| {
        let mut bytes = vec![0; rows * ROW];
        rng.fill(&mut bytes[..]);
        for block in bytes.as_chunks_mut::<34>().0 {
            let scale = f16::from_f32(rng.random_range(-1.0..1.0));
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        bytes
    })
}

/// `bytes` as the matrices of an expert.
fn matrices(bytes: &[Vec<u8>; 3]) -> [Matrix<'_>; 3] {
    bytes.each_ref().map(|bytes| {
        let rows = (bytes.len() / ROW) as u64;
        Matrix::new(GgmlType::Q8_0, &[256, rows], bytes).unwrap()
    })
}

/// Each matrix's products with one token, on the GPU.
fn products(copies: &[GpuMatrix]) -> Vec<Vec<f32>> {
    let x = GPU.upload(&vec![0.25_f32; 256]).unwrap();
    (copies.iter())
        .map(|copy| {
            let mut out = GPU.zeros(copy.rows()).unwrap();
            copy.apply(&GPU, &x, &mut out).unwrap();
            GPU.download(&out).unwrap()
        })
        .collect()
}

/// Experts copied into an arena lie in it back to back, each matrix aligned as its own memory
/// would be, read as they were and multiply as fresh copies do.
#[test]
fn experts_copied_into_an_arena_multiply_as_fresh_copies() {
    let [first, second] = [expert(1, 4), expert(2, 8)];
    let spans =
        [&first, &second].map(|bytes| Arena::span(matrices(bytes).map(|m| Bytes(m.bytes().len()))));
    let mut arena = GPU.arena(Bytes(spans[0].0 + spans[1].0)).unwrap();
    for (bytes, start, span) in [(&first, 0, spans[0]), (&second, spans[0].0, spans[1])] {
        // SAFETY: the bytes outlive the copies, done below.
        let copies = unsafe { arena.copy_in(&GPU, &matrices(bytes)) }
            .unwrap()
            .unwrap();
        GPU.synchronize().unwrap();
        let range = arena.range([&copies[0], &copies[1], &copies[2]]);
        assert_eq!(range, Some(start..start + span.0));
        for (copy, bytes) in copies.iter().zip(bytes) {
            assert!(copy.at.start.is_multiple_of(SPAN_ALIGN));
            assert_eq!(&GPU.stream.clone_dtoh(&copy.bytes()).unwrap(), bytes);
        }
        let fresh: Vec<GpuMatrix> = matrices(bytes)
            .iter()
            .map(|m| GPU.matrix(m).unwrap())
            .collect();
        assert_eq!(products(&copies), products(&fresh));
    }
    assert_eq!(arena.holes().free(), Bytes(0));
}

/// An expert freed from an arena leaves its range to one that fits it, and an expert no hole
/// holds gets no place; matrices from other memory have no range in it.
#[test]
fn freed_ranges_hold_the_experts_that_fit_them() {
    let [large, other, small] = [expert(3, 8), expert(4, 8), expert(5, 4)];
    let span = Arena::span(matrices(&large).map(|m| Bytes(m.bytes().len())));
    let mut arena = GPU.arena(Bytes(2 * span.0)).unwrap();
    // SAFETY: the bytes outlive the copies, done below.
    let placed = [&large, &other].map(|bytes| {
        unsafe { arena.copy_in(&GPU, &matrices(bytes)) }
            .unwrap()
            .unwrap()
    });
    let [first, _second] = placed;
    arena.free(first);
    // SAFETY: as above.
    let copies = unsafe { arena.copy_in(&GPU, &matrices(&small)) }
        .unwrap()
        .unwrap();
    GPU.synchronize().unwrap();
    assert_eq!(
        arena
            .range([&copies[0], &copies[1], &copies[2]])
            .map(|r| r.start),
        Some(0)
    );
    assert_eq!(
        products(&copies),
        products(&matrices(&small).map(|m| GPU.matrix(&m).unwrap()))
    );
    // SAFETY: as above.
    assert!(
        unsafe { arena.copy_in(&GPU, &matrices(&large)) }
            .unwrap()
            .is_none()
    );
    let mut other_arena = GPU.arena(span).unwrap();
    // SAFETY: as above.
    let elsewhere = unsafe { other_arena.copy_in(&GPU, &matrices(&small)) }
        .unwrap()
        .unwrap();
    assert_eq!(
        other_arena.range([&elsewhere[0], &elsewhere[1], &elsewhere[2]]),
        Some(0..Arena::span(matrices(&small).map(|m| Bytes(m.bytes().len()))).0)
    );
    assert_eq!(
        arena.range([&elsewhere[0], &elsewhere[1], &elsewhere[2]]),
        None
    );
}

/// The bytes each expert of `bytes` takes in an arena.
fn spans<const N: usize>(bytes: &[[Vec<u8>; 3]; N]) -> [usize; N] {
    bytes
        .each_ref()
        .map(|bytes| Arena::span(matrices(bytes).map(|m| Bytes(m.bytes().len()))).0)
}

/// `bytes`, each expert copied into `arena`, in turn.
fn copied_in<const N: usize>(arena: &mut Arena, bytes: &[[Vec<u8>; 3]; N]) -> [[GpuMatrix; 3]; N] {
    let copies = bytes.each_ref().map(|bytes| {
        // SAFETY: the bytes outlive the copies, done below.
        unsafe { arena.copy_in(&GPU, &matrices(bytes)) }
            .unwrap()
            .unwrap()
    });
    GPU.synchronize().unwrap();
    copies
}

/// Experts compacted in an arena lie back to back from its start in the order they lay, whichever
/// order they come in, read as they were and multiply as fresh copies do: one in place, one that
/// slides less than its span and one that slides more. Its free bytes form one hole at its end.
#[test]
fn compacted_experts_lie_back_to_back_from_the_start() {
    let bytes = [
        expert(6, 4),
        expert(7, 1),
        expert(8, 8192),
        expert(9, 6),
        expert(10, 3),
    ];
    let spans = spans(&bytes);
    let mut arena = GPU
        .arena(Bytes(spans.iter().sum::<usize>() + spans[0]))
        .unwrap();
    let [first, second, third, fourth, fifth] = copied_in(&mut arena, &bytes);
    arena.free(second);
    arena.free(fourth);
    assert!(spans[1] < spans[2] && spans[1] + spans[3] >= spans[4]);
    let free = arena.holes().free();
    let mut kept = [fifth, first, third];
    let copied = arena.compact(&GPU, kept.iter_mut().map(<[GpuMatrix; 3]>::each_mut));
    assert_eq!(copied.unwrap(), Bytes(spans[2] + spans[4]));
    let [fifth, first, third] = &kept;
    let mut at = 0;
    for (expert, e) in [(first, 0), (third, 2), (fifth, 4)] {
        assert_eq!(
            arena.range(expert.each_ref()),
            Some(at..at + spans[e]),
            "expert {e}"
        );
        at += spans[e];
        for (copy, bytes) in expert.iter().zip(&bytes[e]) {
            let read = GPU.stream.clone_dtoh(&copy.bytes()).unwrap();
            assert!(&read == bytes, "expert {e} reads as it was");
        }
        let fresh = matrices(&bytes[e]).map(|m| GPU.matrix(&m).unwrap());
        assert_eq!(products(expert), products(&fresh), "expert {e}");
    }
    assert_eq!(
        (arena.holes().free(), arena.holes().largest()),
        (free, free)
    );
}

/// An arena compacted without one of its experts would copy over it, so it refuses.
#[test]
#[should_panic(expected = "every expert in the arena")]
fn an_arena_compacted_without_one_of_its_experts_panics() {
    let bytes = [expert(11, 4), expert(12, 4)];
    let mut arena = GPU.arena(Bytes(spans(&bytes).iter().sum())).unwrap();
    let [_first, mut second] = copied_in(&mut arena, &bytes);
    let _ = arena.compact(&GPU, [second.each_mut()]);
}

/// `copies` read as `bytes` and multiply as fresh copies of them do.
fn assert_as_fresh(copies: &[GpuMatrix; 3], bytes: &[Vec<u8>; 3]) {
    for (copy, bytes) in copies.iter().zip(bytes) {
        let read = GPU.stream.clone_dtoh(&copy.bytes()).unwrap();
        assert!(&read == bytes, "a copy reads as it was");
    }
    let fresh = matrices(bytes).map(|m| GPU.matrix(&m).unwrap());
    assert_eq!(products(copies), products(&fresh));
}

/// An arena another joined holds experts in the extents of both, each expert within one: the
/// most free in one range is the larger extent, and an expert in the joined extent reads as it
/// was and multiplies as a fresh copy does.
#[test]
fn a_joined_arena_holds_each_expert_within_an_extent() {
    let bytes = [expert(13, 8), expert(14, 4)];
    let [large, small] = spans(&bytes);
    let mut arena = GPU.arena(Bytes(small)).unwrap();
    let joined = arena.join(GPU.arena(Bytes(large)).unwrap());
    assert_eq!(joined.len(), large);
    assert!(joined.start > small && joined.start.is_multiple_of(SPAN_ALIGN));
    let holes = arena.holes();
    assert_eq!(
        (holes.free(), holes.largest()),
        (Bytes(small + large), Bytes(large))
    );
    let [first, second] = copied_in(&mut arena, &bytes);
    assert_eq!(arena.range(first.each_ref()), Some(joined));
    assert_eq!(arena.range(second.each_ref()), Some(0..small));
    assert_as_fresh(&first, &bytes[0]);
    assert_as_fresh(&second, &bytes[1]);
    assert_eq!(arena.holes().free(), Bytes(0));
}

/// Experts compacted in an arena of two extents slide toward the start of their own, those that
/// joined in their extent too, and read as they were: each extent's free bytes form one hole at
/// its end.
#[test]
fn compacted_experts_stay_in_their_extents() {
    let own = [expert(15, 4), expert(16, 8)];
    let theirs = [expert(17, 4), expert(18, 8), expert(19, 6)];
    let (own_spans, their_spans) = (spans(&own), spans(&theirs));
    let mut arena = GPU.arena(Bytes(own_spans.iter().sum())).unwrap();
    let mut other = GPU.arena(Bytes(their_spans.iter().sum())).unwrap();
    let [first, mut second] = copied_in(&mut arena, &own);
    let [third, mut fourth, mut fifth] = copied_in(&mut other, &theirs);
    let joined = arena.join(other);
    let start = joined.start + their_spans[0];
    assert_eq!(
        arena.range(fourth.each_ref()),
        Some(start..start + their_spans[1])
    );
    arena.free(first);
    arena.free(third);
    let kept = [fifth.each_mut(), second.each_mut(), fourth.each_mut()];
    let moved = arena.compact(&GPU, kept).unwrap();
    assert_eq!(moved, Bytes(own_spans[1] + their_spans[1] + their_spans[2]));
    assert_eq!(arena.range(second.each_ref()), Some(0..own_spans[1]));
    let start = joined.start + their_spans[1];
    assert_eq!(arena.range(fourth.each_ref()), Some(joined.start..start));
    assert_eq!(
        arena.range(fifth.each_ref()),
        Some(start..start + their_spans[2])
    );
    assert_as_fresh(&second, &own[1]);
    assert_as_fresh(&fourth, &theirs[1]);
    assert_as_fresh(&fifth, &theirs[2]);
    let holes = arena.holes();
    assert_eq!(own_spans[0], their_spans[0]);
    assert_eq!(
        (holes.free(), holes.largest()),
        (Bytes(2 * own_spans[0]), Bytes(own_spans[0]))
    );
}

/// A closed extent gives experts no place, in a range one leaves either; with none left in it, it
/// parts as an arena whose bytes are free, which holds experts apart from the arena it left.
#[test]
fn a_closed_extent_parts_once_its_experts_left() {
    let [stays, leaves, returns] = [[expert(20, 4)], [expert(21, 4)], [expert(22, 4)]];
    let span = spans(&stays)[0];
    let mut arena = GPU.arena(Bytes(span)).unwrap();
    let joined = arena.join(GPU.arena(Bytes(span)).unwrap());
    let [first] = copied_in(&mut arena, &stays);
    let [second] = copied_in(&mut arena, &leaves);
    assert_eq!(arena.range(second.each_ref()), Some(joined.clone()));
    arena.close(&joined);
    arena.free(second);
    assert_eq!(arena.holes().free(), Bytes(0));
    // SAFETY: the bytes outlive the copies.
    let placed = unsafe { arena.copy_in(&GPU, &matrices(&returns[0])) };
    assert!(placed.unwrap().is_none());
    let mut parted = arena.part(&joined);
    let holes = parted.holes();
    assert_eq!((holes.free(), holes.largest()), (Bytes(span), Bytes(span)));
    let [third] = copied_in(&mut parted, &returns);
    assert_eq!(parted.range(third.each_ref()), Some(0..span));
    assert_eq!(arena.range(third.each_ref()), None);
    assert_as_fresh(&third, &returns[0]);
    assert_as_fresh(&first, &stays[0]);
    arena.free(first);
    assert_eq!(arena.holes().free(), Bytes(span));
}

/// Compaction leaves the experts of a closed extent where they lie, and its bytes out of the
/// holes.
#[test]
fn compaction_leaves_the_experts_of_a_closed_extent() {
    let own = [expert(23, 4), expert(24, 4)];
    let theirs = [expert(25, 4), expert(26, 4)];
    let span = spans(&own)[0];
    let mut arena = GPU.arena(Bytes(2 * span)).unwrap();
    let mut other = GPU.arena(Bytes(2 * span)).unwrap();
    let [first, mut second] = copied_in(&mut arena, &own);
    let [third, mut fourth] = copied_in(&mut other, &theirs);
    let joined = arena.join(other);
    arena.close(&joined);
    arena.free(first);
    arena.free(third);
    let kept = [fourth.each_mut(), second.each_mut()];
    assert_eq!(arena.compact(&GPU, kept).unwrap(), Bytes(span));
    assert_eq!(arena.range(second.each_ref()), Some(0..span));
    assert_eq!(
        arena.range(fourth.each_ref()),
        Some(joined.start + span..joined.end)
    );
    assert_as_fresh(&second, &own[1]);
    assert_as_fresh(&fourth, &theirs[1]);
    let holes = arena.holes();
    assert_eq!((holes.free(), holes.largest()), (Bytes(span), Bytes(span)));
}

/// An arena keeps the extents an expert lies in: parting them panics.
#[test]
#[should_panic(expected = "extents no expert lies in")]
fn extents_parted_with_an_expert_in_them_panic() {
    let bytes = [expert(27, 4)];
    let mut arena = GPU.arena(Bytes(0)).unwrap();
    let joined = arena.join(GPU.arena(Bytes(spans(&bytes)[0])).unwrap());
    let [_expert] = copied_in(&mut arena, &bytes);
    let _ = arena.part(&joined);
}

/// A matrix placed alone takes a range of its own beside an expert's, reads as it was and
/// multiplies as a fresh copy does, and gives its range back when freed.
#[test]
fn a_matrix_placed_alone_lies_beside_an_expert() {
    let alone = expert(28, 6);
    let three = [expert(29, 4)];
    let single = Arena::span([Bytes(alone[0].len())]).0;
    let triple = spans(&three)[0];
    let mut arena = GPU.arena(Bytes(single + triple)).unwrap();
    let matrix = matrices(&alone)[0];
    // SAFETY: the bytes outlive the copy, done below.
    let placed = unsafe { arena.copy_in(&GPU, &[matrix]) };
    let [copy] = placed.unwrap().unwrap();
    let [beside] = copied_in(&mut arena, &three);
    assert_eq!(arena.range([&copy]), Some(0..single));
    assert_eq!(
        arena.range(beside.each_ref()),
        Some(single..single + triple)
    );
    let read = GPU.stream.clone_dtoh(&copy.bytes()).unwrap();
    assert!(read == alone[0], "the matrix reads as it was");
    let fresh = GPU.matrix(&matrix).unwrap();
    assert_eq!(
        products(std::slice::from_ref(&copy)),
        products(std::slice::from_ref(&fresh))
    );
    assert_as_fresh(&beside, &three[0]);
    arena.free([copy]);
    assert_eq!(arena.holes().free(), Bytes(single));
}

/// What to do to the holes: take some bytes, or give back a taken range chosen by index.
#[derive(Clone, Debug)]
enum Step {
    Take(usize),
    Give(Index),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        (1..8 * SPAN_ALIGN).prop_map(Step::Take),
        any::<Index>().prop_map(Step::Give),
    ]
}

/// The runs of free units in `free`, as byte ranges.
fn runs(free: &[bool]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for (unit, _) in free.iter().enumerate().filter(|(_, free)| **free) {
        let at = unit * SPAN_ALIGN;
        match runs.last_mut() {
            Some(run) if run.end == at => run.end = at + SPAN_ALIGN,
            _ => runs.push(at..at + SPAN_ALIGN),
        }
    }
    runs
}

proptest! {
    /// Holes match a map of the arena's units free and taken through any steps: a take gets the
    /// shortest hole that holds its bytes rounded up to the alignment, from its start, or none when
    /// no hole does; a give frees its range; holes never touch, so all given back is one hole; the
    /// largest and the free bytes are those of the map.
    #[test]
    fn holes_follow_the_arenas_free_units(units in 1_usize..48, steps in vec(step(), 0..60)) {
        let mut holes = Holes::new(Bytes(units * SPAN_ALIGN));
        let mut free = vec![true; units];
        let mut taken: Vec<Range<usize>> = Vec::new();
        for step in steps {
            let before = runs(&free);
            match step {
                Step::Take(bytes) => {
                    let len = bytes.next_multiple_of(SPAN_ALIGN);
                    let shortest = before.iter().filter(|run| run.len() >= len).map(Range::len).min();
                    let got = holes.take(Bytes(bytes));
                    prop_assert_eq!(got.is_some(), shortest.is_some());
                    if let Some(range) = got {
                        prop_assert_eq!(range.len(), len);
                        prop_assert!(range.start.is_multiple_of(SPAN_ALIGN));
                        let hole = before.iter().find(|run| run.start == range.start);
                        prop_assert_eq!(hole.map(Range::len), shortest);
                        free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(false);
                        taken.push(range);
                    }
                }
                Step::Give(i) if !taken.is_empty() => {
                    let range = taken.swap_remove(i.index(taken.len()));
                    free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(true);
                    holes.give(range);
                }
                Step::Give(_) => {}
            }
            let after = runs(&free);
            let got: Vec<Range<usize>> = holes.ends.iter().map(|(&start, &end)| start..end).collect();
            prop_assert_eq!(&got, &after);
            let largest = after.iter().map(Range::len).max().unwrap_or(0);
            prop_assert_eq!(holes.largest(), Bytes(largest));
            prop_assert_eq!(holes.free(), Bytes(free.iter().filter(|f| **f).count() * SPAN_ALIGN));
        }
        for range in taken {
            holes.give(range);
        }
        let all: Vec<Range<usize>> = holes.ends.iter().map(|(&start, &end)| start..end).collect();
        prop_assert_eq!(all, vec![0..units * SPAN_ALIGN]);
    }
}

/// What to do to an arena of two extents: place an expert of some rows, free a placed one chosen
/// by index, or close the second extent.
#[derive(Clone, Debug)]
enum Change {
    Place(usize),
    Free(Index),
    Close,
}

fn change() -> impl Strategy<Value = Change> {
    prop_oneof![
        6 => (1_usize..5).prop_map(Change::Place),
        3 => any::<Index>().prop_map(Change::Free),
        1 => Just(Change::Close),
    ]
}

/// The holes of `arena`, as byte ranges.
fn holes_of(arena: &Arena) -> Vec<Range<usize>> {
    let ends = arena.holes().ends.iter();
    ends.map(|(&start, &end)| start..end).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// An arena of two extents matches a map of its units free and taken through any changes: an
    /// expert gets the shortest hole that holds it, its matrices at that place in the allocation
    /// of the hole's extent, so none shares bytes or lies across two allocations; the units
    /// between the extents and those of a closed extent are in no hole. With all experts gone
    /// each open extent is one hole, and a closed one parts as an arena that is one hole.
    #[test]
    fn extents_follow_their_free_units(
        units in [0_usize..40, 0_usize..40],
        changes in vec(change(), 0..60),
    ) {
        let zeros = vec![0_u8; 4 * ROW];
        let lens = units.map(|units| units * SPAN_ALIGN);
        let mut arena = GPU.arena(Bytes(lens[0])).unwrap();
        let joined = arena.join(GPU.arena(Bytes(lens[1])).unwrap());
        prop_assert!(joined.start > lens[0] && joined.start.is_multiple_of(SPAN_ALIGN));
        prop_assert_eq!(joined.len(), lens[1]);
        let mut free = vec![false; joined.end / SPAN_ALIGN];
        free[..units[0]].fill(true);
        free[joined.start / SPAN_ALIGN..].fill(true);
        let (mut placed, mut closed) = (Vec::new(), false);
        for change in changes {
            let before = runs(&free);
            match change {
                Change::Place(rows) => {
                    let size = rows * ROW;
                    let matrix = Matrix::new(GgmlType::Q8_0, &[256, rows as u64], &zeros[..size]);
                    let len = Arena::span([Bytes(size); 3]).0;
                    let shortest =
                        before.iter().filter(|run| run.len() >= len).map(Range::len).min();
                    let got = arena.place(&GPU, &[matrix.unwrap(); 3]).unwrap();
                    prop_assert_eq!(got.is_some(), shortest.is_some());
                    if let Some(copies) = got {
                        let range = arena.range(copies.each_ref()).unwrap();
                        prop_assert_eq!(range.len(), len);
                        let hole = before.iter().find(|run| run.start == range.start);
                        prop_assert_eq!(hole.map(Range::len), shortest);
                        let mut extents = arena.extents.iter();
                        let extent = extents.find(|extent| extent.at.contains(&range.start));
                        let extent = extent.unwrap();
                        let mut at = range.start - extent.at.start;
                        for copy in &copies {
                            prop_assert!(Arc::ptr_eq(&copy.memory, &extent.memory));
                            prop_assert_eq!(&copy.at, &(at..at + size));
                            at += size.next_multiple_of(SPAN_ALIGN);
                        }
                        prop_assert!(at <= extent.at.len());
                        free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(false);
                        placed.push((range, copies));
                    }
                }
                Change::Free(i) if !placed.is_empty() => {
                    let (range, copies) = placed.swap_remove(i.index(placed.len()));
                    arena.free(copies);
                    let open = !(closed && joined.contains(&range.start));
                    free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(open);
                }
                Change::Free(_) => {}
                Change::Close => {
                    arena.close(&joined);
                    closed = true;
                    free[joined.start / SPAN_ALIGN..].fill(false);
                }
            }
            let after = runs(&free);
            prop_assert_eq!(&holes_of(&arena), &after);
            let largest = after.iter().map(Range::len).max().unwrap_or(0);
            prop_assert_eq!(arena.holes().largest(), Bytes(largest));
            let count = free.iter().filter(|free| **free).count();
            prop_assert_eq!(arena.holes().free(), Bytes(count * SPAN_ALIGN));
        }
        for (_, copies) in placed {
            arena.free(copies);
        }
        let mut all = runs(&vec![true; units[0]]);
        if closed {
            prop_assert_eq!(holes_of(&arena.part(&joined)), runs(&vec![true; units[1]]));
        } else if units[1] > 0 {
            all.push(joined.clone());
        }
        prop_assert_eq!(holes_of(&arena), all);
    }
}
