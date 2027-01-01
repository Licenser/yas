use super::{CAPTURES_EACH, Taken, take_alike};
#[cfg(feature = "cuda")]
use crate::gpu::own_of_each_cuda_architecture;
use crate::gpu::{
    Buffer, Bytes, CopyMemory, Gpu, GpuError, Graph, INLINE_FILLED, INLINE_PIECE, STAGED, Slot,
    int8_row_bytes, opened, own_that_capture,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use proptest::collection::vec;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cell::Cell;
#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;
use std::sync::LazyLock;
#[cfg(feature = "cuda")]
use std::{mem, ptr};

/// The GPUs that capture, of a property's cases, which run one after another: each property's own, as a
/// capture takes its stream from every other thread.
static LAUNCHED: LazyLock<Vec<Gpu>> = LazyLock::new(capturing);
static ASIDE: LazyLock<Vec<Gpu>> = LazyLock::new(capturing);

fn capturing() -> Vec<Gpu> {
    opened().into_iter().filter(Gpu::captures).collect()
}

/// `tokens` rows of `cols` floats drawn from `seed`.
fn drawn(seed: u64, tokens: usize, cols: usize) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..tokens * cols)
        .map(|_| rng.random_range(-4.0..4.0))
        .collect()
}

proptest! {
    /// Whatever the captures hold, those kept are of the last different numbers of pieces of work, the last used last, and
    /// one of a number that is kept is found.
    #[test]
    fn the_executable_graphs_used_last_are_kept(captures in vec(0..6_usize, 0..60)) {
        let mut execs = Vec::new();
        for (at, &nodes) in captures.iter().enumerate() {
            let mut last: Vec<usize> = Vec::new();
            for &before in captures[..at].iter().rev() {
                if last.len() < CAPTURES_EACH && !last.contains(&before) {
                    last.insert(0, before);
                }
            }
            let kept: Vec<usize> = execs.iter().map(|&(nodes, ())| nodes).collect();
            prop_assert_eq!(&kept, &last);
            prop_assert_eq!(take_alike(&mut execs, nodes).is_some(), last.contains(&nodes));
            execs.push((nodes, ()));
        }
    }

    /// Before the first graphs are made nothing is kept for later ones; then it is what their other captures take, less
    /// by what each later one took, down to nothing.
    #[test]
    fn graphs_to_come_are_left_what_those_made_did_not_take(
        first in vec(0..1_000_usize, 0..20),
        later in vec(0..1_000_usize, 0..60),
    ) {
        let taken = Taken::default();
        for &bytes in &first {
            taken.add(Bytes(bytes));
            prop_assert_eq!(taken.to_come(), Bytes(0));
        }
        taken.first_are_made();
        let mut left = (CAPTURES_EACH - 1) * first.iter().sum::<usize>();
        prop_assert_eq!(taken.to_come(), Bytes(left));
        for bytes in later {
            taken.add(Bytes(bytes));
            left = left.saturating_sub(bytes);
            prop_assert_eq!(taken.to_come(), Bytes(left));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A capture, updated by each new one, of more or less work than those before, gives at its launches the bytes
    /// of the same work queued directly; the uploads copy the values as they were at the capture.
    #[test]
    fn launches_give_the_work_queued_directly(
        on in 0..LAUNCHED.len(),
        captures in prop::collection::vec((any::<u64>(), 1_usize..3), 1..7),
        tokens in 1_usize..4,
    ) {
        const COLS: usize = 256;
        let gpu = &LAUNCHED[on];
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let bytes = tokens * int8_row_bytes(COLS);
        let mut graph = Graph::default();
        for (seed, times) in captures {
            let x = drawn(seed, tokens, COLS);
            let mut queued = gpu.zeroed::<u8>(times * bytes).unwrap();
            let rounded = |x: &[f32], into: &mut Buffer<u8>| {
                for at in 0..times {
                    let rounded = gpu.rounded_to_int8(&gpu.upload(x).unwrap(), COLS).unwrap();
                    let into = &mut into.slice_mut(at * bytes..(at + 1) * bytes);
                    gpu.copy_into(&rounded.slice(..), into).unwrap();
                }
            };
            rounded(&x, &mut queued);
            let mut launched = gpu.zeroed::<u8>(times * bytes).unwrap();
            let mut later = x.clone();
            gpu.capture(&mut graph, || {
                rounded(&later, &mut launched);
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
    for gpu in own_that_capture() {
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
}

/// Downloads captured give, at each launch, the values the work before them wrote at that launch.
#[test]
fn downloads_captured_land_at_each_launch() {
    for gpu in own_that_capture() {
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
}

/// Uploads captured hold, at each launch, the values they had at the capture, whatever their size.
#[test]
fn uploads_captured_come_whole_at_each_launch() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut graph = Graph::default();
        let piece = u32::try_from(INLINE_PIECE / size_of::<u32>()).unwrap();
        let lens = [1, piece - 1, piece, 2 * piece + 7];
        let downloads = gpu
            .capture(&mut graph, || {
                let sent =
                    |len| gpu.queue_download(&*gpu.upload(&(len..2 * len).collect::<Vec<u32>>())?);
                lens.map(sent).into_iter().collect::<Result<Vec<_>, _>>()
            })
            .unwrap();
        gpu.launch(&mut graph).unwrap();
        gpu.launch(&mut graph).unwrap();
        for (len, download) in lens.into_iter().zip(downloads) {
            let got = download.values().unwrap();
            assert!(got.iter().copied().eq(len..2 * len), "{len} values");
        }
    }
}

/// Values written for uploads captured are the graph's own: each launch sends them all, however
/// many, whatever is written for uploads since.
#[test]
fn filled_uploads_captured_come_whole_at_each_launch() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut graph = Graph::default();
        let len = INLINE_FILLED / size_of::<f32>() + 1;
        let sent = |value| gpu.queue_download(&*gpu.upload_filled(len, |to| to.fill(value))?);
        let [first, second] = (gpu.capture(&mut graph, || Ok([sent(1.0)?, sent(2.0)?]))).unwrap();
        assert_eq!(sent(3.0).unwrap().values().unwrap(), vec![3.0; len]);
        gpu.launch(&mut graph).unwrap();
        gpu.launch(&mut graph).unwrap();
        assert_eq!(first.values().unwrap(), vec![1.0; len]);
        assert_eq!(second.values().unwrap(), vec![2.0; len]);
    }
}

/// An upload captured leaves the memory alone that the work captured before it read and freed.
#[test]
fn uploads_captured_leave_the_memory_of_earlier_work() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut graph = Graph::default();
        let downloads = gpu
            .capture(&mut graph, || {
                let sent = |value: u32| gpu.queue_download(&*gpu.upload(&[value; 256])?);
                [1, 2, 3]
                    .map(sent)
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
            })
            .unwrap();
        gpu.launch(&mut graph).unwrap();
        for (value, download) in [1, 2, 3].into_iter().zip(downloads) {
            assert_eq!(download.values().unwrap(), [value; 256]);
        }
    }
}

/// Memory a capture's work reads and frees goes to no work queued before the launch, which would
/// write it first; work queued after the launch takes it.
#[test]
fn memory_freed_in_a_capture_waits_for_its_launch() {
    for gpu in own_that_capture() {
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
}

/// Work of another shape than the capture before makes the graph anew.
#[test]
fn a_capture_of_other_work_replaces_the_graph() {
    for gpu in own_that_capture() {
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
}

/// Memory a capture's work takes anew outlasts the capture, lasting buffers too.
#[test]
fn memory_taken_in_a_capture_outlasts_it() {
    for gpu in own_that_capture() {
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
}

/// A capture of synced work is refused.
#[test]
#[should_panic(expected = "a capture of unsynced work")]
fn synced_work_is_not_captured() {
    for gpu in own_that_capture() {
        let mut graph = Graph::default();
        gpu.capture(&mut graph, || Ok(())).unwrap();
    }
}

/// Another GPU on the same device opens, hands memory back and copies into a slot while a capture
/// runs, and the capture still gives its work at its launch.
#[test]
fn another_gpus_work_leaves_a_capture_whole() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let ordinal = gpu.ordinal();
        let mut graph = Graph::default();
        let mut ones = gpu.zeros(64).unwrap();
        gpu.capture(&mut graph, || {
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let other = Gpu::new(ordinal).expect("opened");
                    other.hand_back().expect("handed back");
                    let memory = CopyMemory::new(&other, 256).expect("memory");
                    let [slot]: [Slot; 1] = memory.slots([Bytes(256)]).try_into().unwrap();
                    let values = [0; 256];
                    let matrix = Matrix::new(NumberFormat::F32, &[16, 4], &values).unwrap();
                    // SAFETY: `values` outlives the copy, done below.
                    unsafe { slot.fill(&other, &[matrix]) }.expect("copied");
                    other.synchronize().expect("done");
                });
            });
            let values = gpu.upload(&[1.0_f32; 64])?;
            gpu.copy_into(&values.slice(..), &mut ones.slice_mut(..))
        })
        .unwrap();
        gpu.launch(&mut graph).unwrap();
        assert_eq!(gpu.download(&ones).unwrap(), [1.0; 64]);
    }
}

#[cfg(feature = "cuda")]
/// The memsets of `graph` by their bytes, each with the bytes of the memsets it depends on.
fn memsets(graph: sys::CUgraph) -> BTreeMap<usize, BTreeSet<usize>> {
    let mut count = 0;
    // SAFETY: the driver writes the graph's count of nodes.
    unsafe { sys::cuGraphGetNodes(graph, ptr::null_mut(), &raw mut count) }
        .result()
        .unwrap();
    let mut nodes = vec![ptr::null_mut(); count];
    // SAFETY: the driver writes `count` nodes.
    unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &raw mut count) }
        .result()
        .unwrap();
    let bytes = |node: sys::CUgraphNode| {
        // SAFETY: the driver fills in the params, all of whose fields may be zero.
        let mut params: sys::CUDA_MEMSET_NODE_PARAMS = unsafe { mem::zeroed() };
        // SAFETY: `node` is a memset of the live graph.
        unsafe { sys::cuGraphMemsetNodeGetParams(node, &raw mut params) }
            .result()
            .unwrap();
        params.width * params.height * params.elementSize as usize
    };
    let before = |node: sys::CUgraphNode| {
        let mut count = 0;
        // SAFETY: the driver writes the node's count of dependencies.
        let counted = unsafe {
            sys::cuGraphNodeGetDependencies_v2(
                node,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut count,
            )
        };
        counted.result().unwrap();
        if count == 0 {
            return BTreeSet::new();
        }
        let mut dependencies = vec![ptr::null_mut(); count];
        // SAFETY: the driver writes `count` dependencies.
        let written = unsafe {
            sys::cuGraphNodeGetDependencies_v2(
                node,
                dependencies.as_mut_ptr(),
                ptr::null_mut(),
                &raw mut count,
            )
        };
        written.result().unwrap();
        dependencies.into_iter().map(bytes).collect()
    };
    nodes.into_iter().map(|n| (bytes(n), before(n))).collect()
}

/// Work beside other work starts with it, after the work queued before both, if any, and the
/// work queued after both waits for the last of each.
#[cfg(feature = "cuda")]
#[test]
fn work_beside_starts_and_ends_with_the_other() {
    for gpu in own_of_each_cuda_architecture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut buffers = [16, 32, 40, 48, 56, 64].map(|floats| gpu.zeros(floats).unwrap());
        let [before, side, side_after, main, main_after, after] = &mut buffers;
        let zero = |buffer: &mut Buffer<f32>| -> Result<(), GpuError> {
            gpu.stream.zero(&mut buffer.slice_mut(..))
        };
        let set = |bytes: &[usize]| bytes.iter().copied().collect::<BTreeSet<_>>();
        for first in [true, false] {
            let ((), captured) = gpu
                .stream
                .cuda()
                .captured(|| {
                    if first {
                        zero(before)?;
                    }
                    let both = || {
                        zero(side)?;
                        zero(side_after)
                    };
                    gpu.beside(both, || {
                        zero(main)?;
                        zero(main_after)
                    })?;
                    zero(after)
                })
                .unwrap();
            let start = if first { set(&[64]) } else { set(&[]) };
            let mut expected = BTreeMap::from([
                (128, start.clone()),
                (160, set(&[128])),
                (192, start),
                (224, set(&[192])),
                (256, set(&[160, 224])),
            ]);
            if first {
                expected.insert(64, set(&[]));
            }
            assert_eq!(memsets(captured.0), expected, "work before: {first}");
        }
    }
}

/// Work forked off while other work is beside it starts where the fork was, and the work queued
/// after a join waits for the work joined alone, not for work left.
#[cfg(feature = "cuda")]
#[test]
fn forks_join_one_at_a_time() {
    for gpu in own_of_each_cuda_architecture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut buffers = [16, 24, 32, 40, 48, 56].map(|floats| gpu.zeros(floats).unwrap());
        let [first, left, main, second, between, after] = &mut buffers;
        let zero = |buffer: &mut Buffer<f32>| -> Result<(), GpuError> {
            gpu.stream.zero(&mut buffer.slice_mut(..))
        };
        let set = |bytes: &[usize]| bytes.iter().copied().collect::<BTreeSet<_>>();
        let ((), captured) = gpu
            .stream
            .cuda()
            .captured(|| {
                let first = gpu.fork(|| zero(first))?;
                gpu.fork(|| zero(left))?.leave();
                zero(main)?;
                let second = gpu.fork(|| zero(second))?;
                first.join()?;
                zero(between)?;
                second.join()?;
                zero(after)
            })
            .unwrap();
        let expected = BTreeMap::from([
            (64, set(&[])),
            (96, set(&[])),
            (128, set(&[])),
            (160, set(&[128])),
            (192, set(&[64, 128])),
            (224, set(&[160, 192])),
        ]);
        assert_eq!(memsets(captured.0), expected);
    }
}

/// Work forked off from a point waits for what was queued before the point alone, the work queued next for
/// all before it but the work forked off, and the work after the join for both.
#[cfg(feature = "cuda")]
#[test]
fn work_forked_from_a_point_starts_there() {
    for gpu in own_of_each_cuda_architecture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut buffers = [16, 24, 32, 40, 48].map(|floats| gpu.zeros(floats).unwrap());
        let [before, between, forked, main, after] = &mut buffers;
        let zero = |buffer: &mut Buffer<f32>| -> Result<(), GpuError> {
            gpu.stream.zero(&mut buffer.slice_mut(..))
        };
        let set = |bytes: &[usize]| bytes.iter().copied().collect::<BTreeSet<_>>();
        let ((), captured) = gpu
            .stream
            .cuda()
            .captured(|| {
                zero(before)?;
                let point = gpu.fork_point()?;
                zero(between)?;
                let forked = gpu.fork_from(point, || zero(forked))?;
                zero(main)?;
                forked.join()?;
                zero(after)
            })
            .unwrap();
        let expected = BTreeMap::from([
            (64, set(&[])),
            (96, set(&[64])),
            (128, set(&[64])),
            (160, set(&[96])),
            (192, set(&[128, 160])),
        ]);
        assert_eq!(memsets(captured.0), expected);
    }
}

/// Memory freed since a point goes to no work before that forked off from it is joined, or the point dropped.
#[test]
fn memory_freed_since_a_point_waits_for_the_join() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let at = |buffer: &Buffer<u32>| buffer.device_ptr(&gpu.stream).0;
        for forks in [true, false] {
            gpu.capture(&mut Graph::default(), || {
                let read = gpu.zeroed::<u32>(256)?;
                let point = gpu.fork_point()?;
                let freed = at(&read);
                drop(read);
                let taken = if forks {
                    let own = gpu.fork_from(point, || gpu.zeroed::<u32>(256))?;
                    let main = gpu.zeroed::<u32>(256)?;
                    let own = own.join()?;
                    vec![own, main]
                } else {
                    let main = gpu.zeroed::<u32>(256)?;
                    drop(point);
                    vec![main]
                };
                assert!(
                    taken.iter().all(|taken| at(taken) != freed),
                    "forks: {forks}"
                );
                assert_eq!(at(&gpu.zeroed::<u32>(256)?), freed, "forks: {forks}");
                Ok(())
            })
            .unwrap();
        }
    }
}

/// Memory freed while work runs beside other work goes to neither, which may still read it, but to
/// the work queued after both; each gives its values at the launch.
#[test]
fn memory_freed_beside_waits_for_both() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let at = |buffer: &Buffer<u32>| buffer.device_ptr(&gpu.stream).0;
        let mut graph = Graph::default();
        let values: Vec<u32> = (0..256).collect();
        let mut copies = [0, 1].map(|_| gpu.zeroed::<u32>(256).unwrap());
        let [side_copy, main_copy] = &mut copies;
        gpu.capture(&mut graph, || {
            let read = gpu.upload(&values)?;
            let (side_at, mut freed) = (Cell::new(0), [0; 3]);
            let side = || {
                let own = gpu.upload(&values)?;
                gpu.copy_into(&own.slice(..), &mut side_copy.slice_mut(..))?;
                side_at.set(at(&own));
                Ok(())
            };
            gpu.beside(side, || {
                gpu.copy_into(&read.slice(..), &mut main_copy.slice_mut(..))?;
                let read_at = at(&read);
                drop(read);
                let fresh = gpu.zeroed::<u32>(256)?;
                let taken = at(&fresh);
                assert!(
                    ![side_at.get(), read_at].contains(&taken),
                    "freed beside, taken before both end"
                );
                freed = [side_at.get(), read_at, taken];
                Ok(())
            })?;
            let after = gpu.zeroed::<u32>(256)?;
            assert!(
                freed.contains(&at(&after)),
                "freed beside, taken after both"
            );
            Ok(())
        })
        .unwrap();
        gpu.launch(&mut graph).unwrap();
        assert_eq!(
            gpu.download(&*side_copy).unwrap(),
            values,
            "the side's copy"
        );
        assert_eq!(gpu.download(&*main_copy).unwrap(), values, "main's copy");
    }
}

/// A stretch of work to run beside other work: how often it rounds rows drawn from `seed`, each time from
/// an upload of its own that it frees.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    seed: u64,
    times: usize,
}

fn stretches() -> impl Strategy<Value = Stretch> {
    (any::<u64>(), 1_usize..12).prop_map(|(seed, times)| Stretch { seed, times })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Outside a capture, work forked off, also inside other such work and while other such work runs, gives the
    /// bytes it gives in turn, and so does the work beside it, whatever memory each frees and takes meanwhile, and
    /// whether each stretch runs aside or one at a time.
    #[test]
    fn work_aside_gives_the_bytes_of_work_in_turn(
        on in 0..ASIDE.len(),
        rounds in prop::collection::vec([stretches(), stretches(), stretches(), stretches()], 1..4),
        tokens in 1_usize..4,
        leaves in any::<bool>(),
        all in any::<bool>(),
    ) {
        const COLS: usize = 256;
        let gpu = &ASIDE[on];
        gpu.stream.fork_all(all);
        let bytes = tokens * int8_row_bytes(COLS);
        let run = |stretch: Stretch| {
            let mut all = gpu.zeroed::<u8>(stretch.times * bytes)?;
            for at in 0..stretch.times {
                let x = drawn(stretch.seed ^ at as u64, tokens, COLS);
                let x = gpu.upload(&x)?;
                let rounded = gpu.rounded_to_int8(&x, COLS)?;
                gpu.copy_into(&rounded.slice(..), &mut all.slice_mut(at * bytes..(at + 1) * bytes))?;
            }
            Ok::<_, GpuError>(all)
        };
        let given = |aside: bool| {
            gpu.set_captures(aside);
            // SAFETY: the test's work is on the work's queue alone.
            let _untracked = unsafe { gpu.untracked() };
            let mut landed = Vec::new();
            for &[first, within, main, second] in &rounds {
                let forked = gpu.fork(|| Ok((run(first)?, gpu.fork(|| run(within))?.join()?))).unwrap();
                let main = run(main).unwrap();
                let second = gpu.fork(|| gpu.queue_download(&*run(second)?)).unwrap();
                let (first, within) = forked.join().unwrap();
                let second = if leaves { second.leave() } else { second.join().unwrap() };
                landed.push(second.values().unwrap());
                landed.extend([first, within, main].map(|bytes| gpu.download(&bytes).unwrap()));
            }
            landed
        };
        let in_turn = given(false);
        prop_assert!(given(true) == in_turn);
    }
}

/// Outside a capture, memory that work beside other work frees goes to none of either, but to the work
/// after both.
#[test]
fn memory_freed_beside_work_waits_for_the_join() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let at = |buffer: &Buffer<u32>| buffer.device_ptr(&gpu.stream).0;
        let mut copied = gpu.zeroed::<u32>(256).unwrap();
        let read = gpu.upload(&[5_u32; 256]).unwrap();
        let freed = at(&read);
        let copy = || {
            let read = read;
            gpu.copy_into(&read.slice(..), &mut copied.slice_mut(..))
        };
        let forked = gpu.fork(copy).unwrap();
        let beside = gpu.upload(&[7_u32; 256]).unwrap();
        assert_ne!(at(&beside), freed, "the memory read, before the join");
        forked.join().unwrap();
        let after = gpu.upload(&[0_u32; 256]).unwrap();
        assert_eq!(at(&after), freed, "the memory read, after the join");
        assert_eq!(gpu.download(&copied).unwrap(), [5; 256]);
    }
}

/// A marker, copies that wait for the work, and the work after a stretch that is left come after the stretch aside.
#[test]
fn what_waits_for_the_work_waits_for_that_aside() {
    const BYTES: usize = 1 << 26;
    let gpu = own_that_capture().next().expect("a GPU");
    // SAFETY: the test's work is on the work's queue but for one copy, waited for before its memory is used again.
    let _untracked = unsafe { gpu.untracked() };
    let mut filled = gpu.zeroed::<u8>(BYTES).unwrap();
    let mut last = gpu.zeroed::<u8>(16).unwrap();
    // Fills long enough that work which does not wait for them reads one before the last.
    let fill = |filled: &mut Buffer<u8>, mut values: RangeInclusive<u8>| {
        let (at, _written) = filled.device_ptr_mut(&gpu.stream);
        // SAFETY: the bytes lie within the buffer.
        values.try_for_each(|value| unsafe { gpu.stream.fill_raw(at, value, BYTES) })
    };

    let aside = || {
        fill(&mut filled, 1..=8)?;
        gpu.stream.record(STAGED)
    };
    let aside = gpu.fork(aside).unwrap();
    gpu.mark().unwrap().wait().unwrap();
    assert!(aside.join().unwrap().is_complete().unwrap(), "a marker");

    let aside = gpu.fork(|| fill(&mut filled, 9..=16)).unwrap();
    gpu.copies_wait_for_work().unwrap();
    let from = filled.slice(BYTES - 16..);
    (gpu.copies.copy(&from, &mut last.slice_mut(..))).unwrap();
    gpu.copies.synchronize().unwrap();
    aside.join().unwrap();
    assert_eq!(gpu.download(&last).unwrap(), [16; 16], "a copy");

    gpu.fork(|| fill(&mut filled, 17..=24)).unwrap().leave();
    let from = filled.slice(BYTES - 16..);
    gpu.copy_into(&from, &mut last.slice_mut(..)).unwrap();
    assert_eq!(
        gpu.download(&last).unwrap(),
        [24; 16],
        "work after one left"
    );
}

/// Work forked off that fails leaves the queue as it was: later work runs, aside too.
#[test]
fn work_aside_that_fails_ends_there() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let failed = gpu.fork(|| Err::<(), _>(GpuError::NotOnOpenCl("a test")));
        assert!(failed.is_err());
        assert!(!gpu.is_aside());
        let ones = gpu.fork(|| gpu.upload(&[1_u32; 16])).unwrap();
        assert_eq!(gpu.download(&ones.join().unwrap()).unwrap(), [1; 16]);
    }
}

/// A GPU too full for an allocation hands back the memory kept from earlier work before it gives up, also for work aside.
#[test]
fn work_aside_hands_memory_back_on_a_full_gpu() {
    let gpu = own_that_capture().next().expect("a GPU");
    let more_than_all = gpu.memory().unwrap().total.0;
    let kept = || gpu.spare().kept.bytes();
    let ask = || Ok::<_, GpuError>(gpu.zeroed::<u32>(more_than_all).err());
    for aside in [false, true] {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        drop(gpu.zeroed::<u32>(256).unwrap());
        assert!(kept() > Bytes(0), "aside: {aside}");
        let refused = if aside {
            gpu.fork(ask).unwrap().join()
        } else {
            ask()
        };
        assert!(refused.unwrap().is_some_and(|error| error.is_full()));
        assert_eq!(kept(), Bytes(0), "aside: {aside}");
    }
}

/// Work forked off queues no capture, whose launch would not wait for it.
#[test]
#[should_panic(expected = "a capture starts outside forked work")]
fn work_aside_is_not_captured() {
    for gpu in own_that_capture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let mut graph = Graph::default();
        let captured = gpu.fork(|| gpu.capture(&mut graph, || Ok(())));
        drop(captured);
    }
}
