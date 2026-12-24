use super::{Slot, allocations};
use crate::gpu::{Buffer, Bytes, CopyMemory, Gpu, GpuMatrix, MATRIX_ALIGN, own_with_stand_ins};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use proptest::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread;

/// The little-endian bytes of `count` floats from `from` on, one apart.
fn bytes(from: f32, count: u16) -> Vec<u8> {
    (0..count)
        .flat_map(|i| (from + f32::from(i)).to_le_bytes())
        .collect()
}

/// The matrix of 4 columns in `bytes`.
fn matrix(bytes: &[u8]) -> Matrix<'_> {
    Matrix::new(NumberFormat::F32, &[4, bytes.len() as u64 / 16], bytes).unwrap()
}

/// The products of `matrix` with a token of ones, queued.
fn queued(gpu: &Gpu, matrix: &GpuMatrix) -> Buffer<f32> {
    let x = gpu.upload(&[1.0_f32; 4]).unwrap();
    let mut out = gpu.zeros(matrix.rows()).unwrap();
    matrix.apply(gpu, &x, &mut out).unwrap();
    out
}

fn products(gpu: &Gpu, matrix: &GpuMatrix) -> Vec<f32> {
    gpu.download(&queued(gpu, matrix)).unwrap()
}

/// Matrices take the place of larger ones in a slot and of the larger ones' in turn, beside another
/// slot whose matrices stay, and multiply as copies of their own; work queued before they do reads
/// the matrices the slot held.
#[test]
fn matrices_of_any_size_a_slot_holds_take_it_over() {
    for gpu in own_with_stand_ins() {
        let large = [bytes(1.0, 80), bytes(100.0, 8)];
        let small = [bytes(-3.0, 4), bytes(7.0, 12)];
        let [large, small] = [&large, &small].map(|two| two.each_ref().map(|b| matrix(b)));
        let span = Slot::span(large.map(|m| Bytes(m.bytes().len())));
        assert_eq!(span, Bytes(22 * MATRIX_ALIGN));
        let memory = CopyMemory::new(&gpu, 2 * span.0).unwrap();
        let slots = memory.slots([span, span]);
        // SAFETY: the bytes outlive the copies, which are done before work reads them.
        let fill = |slot: &Slot, from: &[Matrix; 2]| unsafe { slot.fill(&gpu, from) }.unwrap();
        let arrived = || {
            let marker = gpu.mark_copies().unwrap();
            while !marker.reached().unwrap() {
                thread::yield_now();
            }
        };
        let stays = fill(&slots[1], &large);
        arrived();
        let (mut before, mut held) = (queued(&gpu, &stays[0]), large[0]);
        for matrices in [large, small, large] {
            let copies = fill(&slots[0], &matrices);
            assert!(Slot::of(&copies).size() <= slots[0].size());
            arrived();
            let each = copies.iter().zip(&matrices).chain(stays.iter().zip(&large));
            for (copy, matrix) in each {
                let alone = gpu.matrix(matrix).unwrap();
                assert_eq!(products(&gpu, copy), products(&gpu, &alone));
            }
            let alone = products(&gpu, &gpu.matrix(&held).unwrap());
            assert_eq!(gpu.download(&before).unwrap(), alone);
            (before, held) = (queued(&gpu, &copies[0]), matrices[0]);
        }
    }
}

/// A slot refuses matrices that take more than its bytes.
#[test]
fn a_slot_holds_no_more_than_its_bytes() {
    let bytes = bytes(0.0, 80);
    for gpu in own_with_stand_ins() {
        let memory = CopyMemory::new(&gpu, MATRIX_ALIGN).unwrap();
        let slots = memory.slots([Bytes(MATRIX_ALIGN)]);
        let reserve = || slots[0].reserve(&gpu, &[matrix(&bytes)]).map(drop);
        let refusal = catch_unwind(AssertUnwindSafe(reserve)).unwrap_err();
        assert_eq!(refusal.downcast_ref(), Some(&"matrices the slot holds"));
    }
}

proptest! {
    /// Slots lie in order, in allocations no larger than a device gives, and in no more of them than
    /// that takes: one allocation ends only where the next slot would not fit.
    #[test]
    fn slots_lie_in_as_few_allocations_as_hold_them(
        sizes in prop::collection::vec((1..40_usize).prop_map(|n| Bytes(n * MATRIX_ALIGN)), 0..60),
        most in (1..200_usize).prop_map(|n| Bytes(n * MATRIX_ALIGN)),
    ) {
        let runs = allocations(&sizes, most);
        prop_assert_eq!(&runs.concat(), &sizes);
        let total = |run: &[Bytes]| run.iter().map(|size| size.0).sum::<usize>();
        for run in &runs {
            prop_assert!(total(run) <= most.0 || run.len() == 1, "{run:?}");
        }
        for pair in runs.windows(2) {
            prop_assert!(total(pair[0]) + pair[1][0].0 > most.0, "{pair:?}");
        }
    }
}
