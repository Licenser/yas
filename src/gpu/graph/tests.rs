use crate::gpu::{Buffer, Bytes, Gpu, Graph, int8_row_bytes};
use cudarc::driver::DevicePtr;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

/// A GPU of its own, as a capture takes its stream from every other thread.
fn own_gpu() -> Gpu {
    Gpu::new(Gpu::roomiest().unwrap()).unwrap()
}

/// The GPU of the property's cases, which run one after another.
static CASES_GPU: LazyLock<Gpu> = LazyLock::new(own_gpu);

/// `tokens` rows of `cols` floats drawn from `seed`.
fn drawn(seed: u64, tokens: usize, cols: usize) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..tokens * cols)
        .map(|_| rng.random_range(-4.0..4.0))
        .collect()
}

/// Work of a kernel and copies, rounding the rows of `x` and copying them into `into`.
fn rounded_into(gpu: &Gpu, x: &[f32], cols: usize, into: &mut Buffer<u8>) {
    let x = gpu.upload(x).unwrap();
    let rounded = gpu.rounded_to_int8(&x, cols).unwrap();
    gpu.copy_into(&rounded.slice(..), &mut into.slice_mut(..))
        .unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A capture, updated by each new one, gives at its launches the bytes of the same work queued
    /// directly; the uploads copy the values as they were at the capture.
    #[test]
    fn launches_give_the_work_queued_directly(
        seeds in prop::collection::vec(any::<u64>(), 1..4),
        tokens in 1_usize..4,
    ) {
        const COLS: usize = 256;
        let gpu = &*CASES_GPU;
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let bytes = tokens * int8_row_bytes(COLS);
        let mut graph = Graph::default();
        for seed in seeds {
            let x = drawn(seed, tokens, COLS);
            let mut queued = gpu.zeroed::<u8>(bytes).unwrap();
            rounded_into(gpu, &x, COLS, &mut queued);
            let mut launched = gpu.zeroed::<u8>(bytes).unwrap();
            let mut later = x.clone();
            gpu.capture(&mut graph, || {
                rounded_into(gpu, &later, COLS, &mut launched);
                Ok(())
            })
            .unwrap();
            later.fill(0.0);
            gpu.launch(&mut graph).unwrap();
            prop_assert!(gpu.download(&launched).unwrap() == gpu.download(&queued).unwrap());
        }
    }
}

/// A capture queues nothing: its work runs at the launch.
#[test]
fn work_captured_waits_for_its_launch() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let mut graph = Graph::default();
    let mut ones = gpu.zeros(64).unwrap();
    gpu.capture(&mut graph, || {
        let values = gpu.upload(&[1.0_f32; 64])?;
        gpu.copy_into(&values.slice(..), &mut ones.slice_mut(..))
    })
    .unwrap();
    assert_eq!(gpu.download(&ones).unwrap(), [0.0; 64], "nothing ran");
    gpu.launch(&mut graph).unwrap();
    assert_eq!(gpu.download(&ones).unwrap(), [1.0; 64], "ran at the launch");
}

/// Downloads captured give, at each launch, the values the work before them wrote at that launch.
#[test]
fn downloads_captured_land_at_each_launch() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let mut graph = Graph::default();
    for round in 0..3_u32 {
        let values: Vec<u32> = (0..100).map(|v| v * 3 + round).collect();
        let download = gpu
            .capture(&mut graph, || gpu.queue_download(&*gpu.upload(&values)?))
            .unwrap();
        gpu.launch(&mut graph).unwrap();
        assert_eq!(download.values().unwrap(), values, "round {round}");
    }
}

/// Memory a capture's work reads and frees goes to no work queued before the launch, which would
/// write it first; work queued after the launch takes it.
#[test]
fn memory_freed_in_a_capture_waits_for_its_launch() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let at = |buffer: &Buffer<u32>| buffer.device_ptr(&gpu.stream).0;
    let mut graph = Graph::default();
    let values: Vec<u32> = (0..256).collect();
    let read = gpu.upload(&values).unwrap();
    let freed = at(&read);
    let mut copied = gpu.zeroed::<u32>(256).unwrap();
    gpu.capture(&mut graph, || {
        gpu.copy_into(&read.slice(..), &mut copied.slice_mut(..))?;
        drop(read);
        Ok(())
    })
    .unwrap();
    let between = gpu.upload(&[7_u32; 256]).unwrap();
    assert_ne!(at(&between), freed, "the read memory, before the launch");
    gpu.launch(&mut graph).unwrap();
    assert_eq!(gpu.download(&copied).unwrap(), values, "the values read");
    let after = gpu.upload(&[0_u32; 256]).unwrap();
    assert_eq!(at(&after), freed, "the read memory, after the launch");
}

/// Work of another shape than the capture before makes the graph anew.
#[test]
fn a_capture_of_other_work_replaces_the_graph() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let mut graph = Graph::default();
    for copies in [1, 3, 2] {
        let mut sum = gpu.zeros(16).unwrap();
        gpu.capture(&mut graph, || {
            for copy in 0..copies {
                let value = f32::from(u8::try_from(copy).unwrap());
                let values = gpu.upload(&[value; 16])?;
                gpu.copy_into(&values.slice(..), &mut sum.slice_mut(..))?;
            }
            Ok(())
        })
        .unwrap();
        gpu.launch(&mut graph).unwrap();
        let last = f32::from(u8::try_from(copies - 1).unwrap());
        assert_eq!(gpu.download(&sum).unwrap(), [last; 16], "{copies} copies");
    }
}

/// Memory a capture's work takes anew outlasts the capture, lasting buffers too.
#[test]
fn memory_taken_in_a_capture_outlasts_it() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let mut graph = Graph::default();
    let (zeros, lasting) = gpu
        .capture(&mut graph, || {
            Ok((gpu.zeros(1000)?, gpu.lasting_zeros::<f32>(1000)?))
        })
        .unwrap();
    gpu.launch(&mut graph).unwrap();
    assert_eq!(gpu.download(&zeros).unwrap(), [0.0; 1000]);
    assert_eq!(gpu.download(&lasting).unwrap(), [0.0; 1000]);
}

/// A capture of synced work is refused.
#[test]
#[should_panic(expected = "a capture of unsynced work")]
fn synced_work_is_not_captured() {
    let gpu = own_gpu();
    let mut graph = Graph::default();
    gpu.capture(&mut graph, || Ok(())).unwrap();
}

/// Another GPU on the same device opens, hands memory back and compacts an arena while a capture
/// runs, and the capture still gives its work at its launch.
#[test]
fn another_gpus_work_leaves_a_capture_whole() {
    let gpu = own_gpu();
    // SAFETY: the test's work is on the work's queue alone.
    let _untracked = unsafe { gpu.untracked() };
    let ordinal = gpu.stream.context().ordinal();
    let mut graph = Graph::default();
    let mut ones = gpu.zeros(64).unwrap();
    gpu.capture(&mut graph, || {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let other = Gpu::new(ordinal).expect("opened");
                other.hand_back().expect("handed back");
                let mut arena = other.arena(Bytes(256)).unwrap();
                arena.compact(&other, []).expect("compacted");
            });
        });
        let values = gpu.upload(&[1.0_f32; 64])?;
        gpu.copy_into(&values.slice(..), &mut ones.slice_mut(..))
    })
    .unwrap();
    gpu.launch(&mut graph).unwrap();
    assert_eq!(gpu.download(&ones).unwrap(), [1.0; 64]);
}
