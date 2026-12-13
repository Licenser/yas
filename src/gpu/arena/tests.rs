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
use std::sync::LazyLock;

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

/// What to do to the holes: take some bytes, give back a taken range, or cut a piece out of a
/// hole, the pieces chosen by index.
#[derive(Clone, Debug)]
enum Step {
    Take(usize),
    Give(Index),
    Cut(Index, Index, Index),
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        (1..8 * SPAN_ALIGN).prop_map(Step::Take),
        any::<Index>().prop_map(Step::Give),
        (any::<Index>(), any::<Index>(), any::<Index>()).prop_map(|(h, a, b)| Step::Cut(h, a, b)),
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
    /// no hole does; a give frees its range and a cut takes its own; holes never touch, so all given
    /// back is one hole; the largest and the free bytes are those of the map.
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
                Step::Cut(h, a, b) if !before.is_empty() => {
                    let hole = &before[h.index(before.len())];
                    let units = hole.len() / SPAN_ALIGN;
                    let (a, b) = (a.index(units + 1), b.index(units + 1));
                    let range = hole.start + a.min(b) * SPAN_ALIGN..hole.start + a.max(b) * SPAN_ALIGN;
                    free[range.start / SPAN_ALIGN..range.end / SPAN_ALIGN].fill(false);
                    holes.cut(range.clone());
                    taken.push(range);
                }
                Step::Give(_) | Step::Cut(..) => {}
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
