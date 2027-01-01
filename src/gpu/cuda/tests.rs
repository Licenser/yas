use super::{Capability, Device, Queue, passes_pool, pooled};
use crate::gpu::tests::{WHOLE, copied_within, two_matrices};
use crate::gpu::{
    self, Api, Architecture, Bytes, CopyMemory, Gpu, GpuError, Moved, Ordinal, OwnKernels, Slice,
    Timing, cuda_in_turn, on_api, own_of_each_cuda_architecture, retrying,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use cudarc::driver::sys::{self, CUpointer_attribute};
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DriverError, result};
use proptest::prelude::*;
use std::cell::RefCell;
use std::ffi::CStr;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{env, ptr, thread};

/// Set in a process that runs one test alone.
const ALONE: &str = "YAS_TEST_ALONE";

/// Runs `test` with no other test in its process, in a process of its own unless this one runs one
/// test at a time: the driver's calls that wait for every stream keep the other calls waiting.
fn alone(test: impl FnOnce()) {
    let one_each = env::var("NEXTEST_EXECUTION_MODE").is_ok_and(|mode| mode == "process-per-test");
    let thread = thread::current();
    // The test harness runs the tests on threads of their names when it runs several at once.
    let several = thread.name().filter(|name| *name != "main");
    match several {
        Some(name) if !one_each && env::var_os(ALONE).is_none() => run_alone(name),
        _ => test(),
    }
}

/// Runs the test `name` in a process of its own, where it runs [`alone`].
fn run_alone(name: &str) {
    let mut process = Command::new(env::current_exe().unwrap());
    process
        .args([name, "--exact", "--test-threads=1"])
        .env(ALONE, "1");
    let run = process.output().unwrap();
    let out = String::from_utf8_lossy(&run.stdout);
    let passed = run.status.success() && out.contains(" 1 passed");
    assert!(passed, "{name} alone:\n{out}");
}

/// Every compute capability gets the kernels that run on it: machine code of its own major version
/// up to its minor one, or PTX of an older version.
#[test]
fn capabilities_get_kernels_that_run_on_them() {
    let of = |major, minor| Architecture::of(Capability { major, minor }).ok();
    let runs = [
        ((7, 5), Architecture::Turing),
        ((8, 6), Architecture::Ampere),
        ((8, 7), Architecture::Ampere),
        ((8, 9), Architecture::Ada),
        ((9, 0), Architecture::Ampere),
        ((10, 3), Architecture::Ampere),
        ((12, 0), Architecture::Blackwell),
        ((12, 1), Architecture::Blackwell),
        ((13, 0), Architecture::Ampere),
    ];
    for ((major, minor), architecture) in runs {
        assert_eq!(of(major, minor), Some(architecture), "{major}.{minor}");
    }
    for (major, minor) in [(6, 1), (7, 0), (8, 0)] {
        assert_eq!(of(major, minor), None, "{major}.{minor}");
    }
}

/// Cards whose architecture has kernels of its own name the option that turns them off, and say with it why they never
/// multiply in FP8; an option for another architecture changes nothing.
#[test]
fn kernels_turned_off_say_what_they_leave_undone() {
    let on = OwnKernels::default();
    let no_ada = OwnKernels { ada: false, ..on };
    assert_eq!(Architecture::Ampere.opt_out(), None);
    assert_eq!(Architecture::Ada.opt_out(), Some("--no-ada"));
    assert_eq!(Architecture::Blackwell.opt_out(), Some("--no-blackwell"));
    let no_blackwell = OwnKernels {
        blackwell: false,
        ..on
    };
    let cards = [
        (Architecture::Ada, no_ada, no_blackwell),
        (Architecture::Blackwell, no_blackwell, no_ada),
    ];
    for (architecture, off, of_others) in cards {
        assert_eq!(architecture.without_fp8(on), None, "{architecture:?}");
        assert_eq!(
            architecture.without_fp8(of_others),
            None,
            "{architecture:?}"
        );
        let why = architecture.without_fp8(off).unwrap();
        assert!(why.contains("turned off"), "{why}");
    }
    let never = Architecture::Ampere.without_fp8(on);
    assert!(never.is_some());
    assert_eq!(Architecture::Ampere.without_fp8(no_ada), never);
}

/// Memory stays page-locked for CUDA's GPUs while its lock lives, and is let go when it drops.
#[test]
fn memory_is_locked_while_its_lock_lives() {
    for gpu in cuda_in_turn() {
        let mut bytes = vec![7_u8; 3 * 4096 + 5];
        assert!(!gpu.is_locked(&bytes));
        let lock = gpu.lock(&mut bytes).unwrap();
        assert!(gpu.is_locked(&bytes) && gpu.is_locked(&bytes[4096..]));
        drop(lock);
        assert!(!gpu.is_locked(&bytes));
    }
}

/// A stream's wait on the GPU for a word in pinned memory that the hold's drop sets; only a test
/// run [`alone`] holds a stream, as a driver call that waits for every stream waits for the hold.
struct Hold {
    context: Arc<CudaContext>,
    word: *mut u32,
    passed: CudaEvent,
}

impl Drop for Hold {
    fn drop(&mut self) {
        // SAFETY: the word stays allocated until the stream is past its wait.
        unsafe { self.word.write_volatile(1) };
        self.passed.synchronize().unwrap();
        self.context.bind_to_thread().unwrap();
        // SAFETY: `held` allocated the word, which the wait no longer reads.
        unsafe { result::free_host(self.word.cast()) }.unwrap();
    }
}

/// Holds the work queued on `stream` after this until the hold drops, the GPU waiting so that the
/// driver's threads go on.
fn held(stream: &CudaStream) -> Hold {
    let context = stream.context().clone();
    context.bind_to_thread().unwrap();
    // SAFETY: the word is set below before the wait can read it.
    let word = unsafe { result::malloc_host(size_of::<u32>(), sys::CU_MEMHOSTALLOC_DEVICEMAP) };
    let word = word.unwrap().cast::<u32>();
    // SAFETY: the word was just allocated, and nothing reads it yet.
    unsafe { word.write_volatile(0) };
    let mut on_gpu = 0;
    // SAFETY: the word is pinned memory mapped for the GPU.
    unsafe { sys::cuMemHostGetDevicePointer_v2(&raw mut on_gpu, word.cast(), 0) }
        .result()
        .unwrap();
    let at_least = sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32;
    // SAFETY: the word outlives the wait, as the hold frees it only once the stream is past it.
    unsafe { sys::cuStreamWaitValue32_v2(stream.cu_stream(), on_gpu, 1, at_least) }
        .result()
        .unwrap();
    let passed = stream.record_event(None).unwrap();
    Hold {
        context,
        word,
        passed,
    }
}

/// Far longer than any test's work takes, so a wait for it ends only where the work hangs.
const HANG: Duration = Duration::from_secs(20);

/// Whether `done` comes true within [`HANG`].
fn within_hang(done: impl Fn() -> bool) -> bool {
    let until = Instant::now() + HANG;
    while !done() {
        if Instant::now() > until {
            return false;
        }
        thread::yield_now();
    }
    true
}

/// The names of the spans in two reports on `gpu`, one while the work `running` is held and one once
/// it is done.
fn reported_around_a_hold(gpu: &Gpu) -> [Vec<&'static CStr>; 2] {
    // A stream of its own, so other tests' work waits for none of this.
    let context = gpu.stream.cuda().stream().context();
    let stream = gpu::Queue::from(Queue::of(context.new_stream().unwrap()));
    let mut buffer = gpu.zeros(1).unwrap();
    let mut timing = Timing::default();
    let mut zeroed = || stream.zero(&mut buffer.slice_mut(..));
    timing
        .time(&stream, c"done", Moved::Bytes(4), &mut zeroed)
        .unwrap();
    stream.synchronize().unwrap();
    let running = || {
        let hold = held(stream.cuda().stream());
        zeroed()?;
        Ok(hold)
    };
    let hold = timing
        .time(&stream, c"running", Moved::Bytes(4), running)
        .unwrap();
    let first = timing.spans().unwrap();
    drop(hold);
    stream.synchronize().unwrap();
    [first, timing.spans().unwrap()].map(|spans| spans.iter().map(|span| span.name).collect())
}

/// A report takes the work the stream has done and leaves the rest, unfinished, to a later one.
#[test]
fn spans_wait_for_a_report_after_their_work() {
    alone(|| {
        for gpu in cuda_in_turn() {
            assert_eq!(reported_around_a_hold(gpu), [[c"done"], [c"running"]]);
        }
    });
}

/// What is free of a GPU's memory is some of all there is, and asking for it leaves the thread
/// in the CUDA context of another GPU it was in, as its work there counts on.
#[test]
fn asking_for_memory_leaves_the_thread_in_its_context() {
    for gpu in cuda_in_turn() {
        let memory = gpu.memory().unwrap();
        let some = Bytes(0) < memory.free && memory.free <= memory.total;
        assert!(some, "{memory:?}");
        assert_ne!(gpu.name().unwrap(), "");
        let count = usize::try_from(result::device::get_count().unwrap()).unwrap();
        for ordinal in (0..count)
            .map(Ordinal)
            .filter(|&ordinal| ordinal != gpu.ordinal())
        {
            let working = Gpu::new(ordinal).unwrap();
            let context = working.stream.cuda().stream().context();
            context.bind_to_thread().unwrap();
            gpu.memory().unwrap();
            let current = result::ctx::get_current().unwrap();
            assert_eq!(current, Some(context.cu_ctx()), "GPU {ordinal}");
        }
    }
}

/// Values uploaded ahead reach the work that reads them, and neither they nor the copies queued
/// after wait for the work before, also once their memory is freed.
#[test]
fn values_uploaded_ahead_pass_the_work_before() {
    let values: Vec<f32> = (0..8).flat_map(|_| 0..=u16::MAX).map(f32::from).collect();
    alone(|| {
        for gpu in own_of_each_cuda_architecture() {
            let hold = held(gpu.stream.cuda().stream());
            let mut ahead = gpu.filling(values.len()).unwrap();
            ahead.values().unwrap().copy_from_slice(&values);
            let read = gpu.queue_download(&ahead.sent().unwrap()).unwrap();
            gpu.copy_filled(4, |to| to.fill(1.0)).unwrap();
            let copied = gpu.mark_copies().unwrap();
            let passed = within_hang(|| copied.reached().unwrap());
            drop(hold);
            assert!(passed, "the copies waited for the work");
            assert!(read.values().unwrap() == values, "the values as filled");
        }
    });
}

/// What only CUDA has of `gpu`, one that CUDA runs.
fn device(gpu: &Gpu) -> &Device {
    on_api!(Api = &gpu.api =>
        Cuda(device) { device }
        Hip(_) { unreachable!("a CUDA GPU") }
        OpenCl(_) { unreachable!("a CUDA GPU") }
    )
}

/// Copies are lent the memory a pass left, and the next pass takes it once the matrices copied into
/// it are gone: the passes' pool grows for neither.
#[test]
fn memory_goes_from_passes_to_copies_and_back_within_their_pool() {
    let size = Bytes::mib(64);
    alone(|| {
        for own in own_of_each_cuda_architecture() {
            let gpu: &Gpu = &own;
            let pool = passes_pool(&device(gpu).context).unwrap();
            // SAFETY: nothing reads the memory.
            let pass = || unsafe { gpu.unwritten::<u8>(size.0) }.unwrap();
            drop(pass());
            gpu.synchronize().unwrap();
            let [held, unused] = pooled(pool).unwrap();
            assert!(unused >= size.0, "the pass left its memory");

            let (dims, [bytes, _]) = two_matrices(13);
            let matrix = Matrix::new(NumberFormat::BF16, &dims, &bytes).unwrap();
            let mut memory = CopyMemory::lent(gpu, size).unwrap();
            assert_eq!(memory.size(), size);
            assert_eq!(pooled(pool).unwrap(), [held, unused - size.0]);
            // SAFETY: `bytes` outlives the copy.
            let copies = unsafe { copied_within(gpu, &[&bytes], &[matrix], &mut memory, WHOLE) };
            drop(memory);
            gpu.synchronize().unwrap();
            assert_eq!(pooled(pool).unwrap()[1], unused - size.0, "a copy holds it");
            let kept = gpu.download_view(&copies[0].bytes()).unwrap();
            assert_eq!(kept, bytes);

            drop(copies);
            gpu.synchronize().unwrap();
            assert_eq!(pooled(pool).unwrap(), [held, unused]);
            let next = pass();
            assert_eq!(pooled(pool).unwrap()[0], held);
            drop(next);
        }
    });
}

/// The pool the memory of `values` comes from.
fn pool_of(gpu: &'static Gpu, values: &Slice<f32>) -> sys::CUmemoryPool {
    let (at, _read) = values.device_ptr(&gpu.stream);
    let mut pool: sys::CUmemoryPool = ptr::null_mut();
    let attribute = CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE;
    // SAFETY: the driver writes the pool's handle to `pool`.
    unsafe { sys::cuPointerGetAttribute((&raw mut pool).cast(), attribute, at) }
        .result()
        .unwrap();
    pool
}

/// Lasting buffers come zeroed from the GPU's pool for them, apart from the passes' buffers.
#[test]
fn lasting_buffers_come_zeroed_from_a_pool_of_their_own() {
    for gpu in cuda_in_turn() {
        let pool = &device(gpu).lasting;
        let lasting = gpu.lasting_zeros(1000).unwrap();
        assert_eq!(gpu.download(&lasting).unwrap(), vec![0.0; 1000]);
        let passing = gpu.zeros(1000).unwrap();
        assert_eq!(pool_of(gpu, &lasting), pool.0);
        assert_ne!(pool_of(gpu, &passing), pool.0);
    }
}

/// The driver's answer to an allocation on a full GPU.
const FULL: DriverError = DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY);

/// A driver error other than a full GPU.
const OTHER: DriverError = DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE);

/// What `retrying` does, in the order it does it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    Try,
    Wait,
    HandBack,
}

/// Allocates with `outcomes` in turn: the result, and the tries and steps taken.
fn retried(outcomes: &[Result<u32, DriverError>]) -> (Result<u32, DriverError>, Vec<Event>) {
    let mut outcomes = outcomes.iter().copied();
    let events = RefCell::new(Vec::new());
    let step = |event| {
        events.borrow_mut().push(event);
        Ok(())
    };
    let got = retrying(
        || {
            events.borrow_mut().push(Event::Try);
            (outcomes.next().expect("an outcome per try")).map_err(GpuError::Driver)
        },
        || step(Event::Wait),
        || step(Event::HandBack),
    );
    let got = got.map_err(|error| match error {
        GpuError::Driver(error) => error,
        error => panic!("{error}"),
    });
    (got, events.into_inner())
}

/// A full GPU tries again after the wait, then a last time after the hand-back; any other outcome
/// is the result.
#[test]
fn a_full_gpu_tries_again_after_the_wait_then_after_the_hand_back() {
    use Event::{HandBack, Try, Wait};
    assert_eq!(retried(&[Ok(7)]), (Ok(7), vec![Try]));
    assert_eq!(retried(&[Err(FULL), Ok(7)]), (Ok(7), vec![Try, Wait, Try]));
    let ladder = vec![Try, Wait, Try, HandBack, Try];
    assert_eq!(
        retried(&[Err(FULL), Err(FULL), Ok(7)]),
        (Ok(7), ladder.clone())
    );
    assert_eq!(
        retried(&[Err(FULL), Err(FULL), Err(FULL)]),
        (Err(FULL), ladder)
    );
    assert_eq!(retried(&[Err(OTHER)]), (Err(OTHER), vec![Try]));
    assert_eq!(
        retried(&[Err(FULL), Err(OTHER)]),
        (Err(OTHER), vec![Try, Wait, Try])
    );
}

/// An allocation's outcome: memory, a full GPU or another error.
fn outcome() -> impl Strategy<Value = Result<u32, DriverError>> {
    prop_oneof![any::<u32>().prop_map(Ok), Just(Err(FULL)), Just(Err(OTHER))]
}

proptest! {
    /// Covers every mix of outcomes the driver can give, beyond the six cases: at most three tries,
    /// the steps in order between them, and the last outcome tried as the result.
    #[test]
    fn tries_end_at_the_first_outcome_but_full_or_after_three(
        outcomes in proptest::collection::vec(outcome(), 4),
    ) {
        let tries = outcomes.iter().position(|o| *o != Err(FULL)).map_or(3, |at| at.min(2) + 1);
        let ladder = [Event::Try, Event::Wait, Event::Try, Event::HandBack, Event::Try];
        let (got, events) = retried(&outcomes);
        prop_assert_eq!(events, &ladder[..2 * tries - 1]);
        prop_assert_eq!(got, outcomes[tries - 1]);
    }
}
