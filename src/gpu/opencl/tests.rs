use super::{Arg, Context, Device, Program, Queue, Tracking, devices};
use std::ffi::c_void;
use std::sync::Arc;

/// A kernel that adds `step` and the work-group's sum, gathered in local memory, to each value.
const SOURCE: &str = "
__kernel void add(__global float* values, float step, ulong out, __local float* sums) {
    const int i = get_global_id(0), lane = get_local_id(0);
    sums[lane] = values[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int l = 0; l < (int)get_local_size(0); ++l) {
        sum += sums[l];
    }
    values[i] += step + sum;
    if (i == 0) {
        *(__global float*)out = sum;
    }
}
";

/// The first OpenCL GPU of the machine, where it has one.
fn device() -> Option<Device> {
    devices().ok()?.into_iter().next()
}

/// `values` uploaded to fresh memory of `queue`, at their address.
fn uploaded(queue: &Queue, values: &[f32]) -> u64 {
    let bytes = size_of_val(values);
    let at = queue.context().alloc(bytes).unwrap();
    let to = std::ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(at).unwrap());
    // SAFETY: `at` holds the values' bytes; the copy finishes before it returns.
    unsafe { queue.copy_raw(to, values.as_ptr().cast(), bytes, true) }.unwrap();
    at
}

/// The `len` floats at `at`, once the queue's work is done.
fn downloaded(queue: &Queue, at: u64, len: usize) -> Vec<f32> {
    let mut values = vec![0.0_f32; len];
    let from = std::ptr::with_exposed_provenance::<c_void>(usize::try_from(at).unwrap());
    // SAFETY: `at` holds `len` floats; the copy finishes before it returns.
    unsafe { queue.copy_raw(values.as_mut_ptr().cast(), from, len * 4, true) }.unwrap();
    values
}

/// Memory, plain values, an address as a value and local memory reach the kernel as it takes them.
#[test]
fn a_launch_gives_the_kernel_its_arguments() {
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let queue = Queue::new(&context, &Tracking::on(), false).unwrap();
    let program = Arc::new(Program::build(&context, SOURCE, "").unwrap());
    let kernel = program.kernel(c"add").unwrap();
    let values: Vec<f32> = (0..64_u8).map(f32::from).collect();
    let at = uploaded(&queue, &values);
    let out = uploaded(&queue, &[0.0]);
    let args = [
        Arg::Memory(at),
        Arg::Value(2.5_f32.to_le_bytes().to_vec()),
        Arg::Value(out.to_le_bytes().to_vec()),
    ];
    // SAFETY: the arguments are the kernel's, its memory 64 floats and one.
    unsafe { queue.launch(&kernel, &args, [2, 1, 1], [32, 1, 1], 32 * 4) }.unwrap();
    let got = downloaded(&queue, at, 64);
    let sum = |group: usize| values[group * 32..(group + 1) * 32].iter().sum::<f32>();
    let want: Vec<f32> = (values.iter().enumerate())
        .map(|(i, v)| v + 2.5 + sum(i / 32))
        .collect();
    assert_eq!(got, want);
    assert_eq!(downloaded(&queue, out, 1), [sum(0)]);
}

/// A pointer takes memory, its address as a number and null in any order, as kernels test for null.
#[test]
fn pointers_take_memory_addresses_and_null_in_any_order() {
    const PICK: &str = "__kernel void pick(__global float* out, __global const float* maybe) {
        out[0] = maybe != 0 ? maybe[0] : 7.0f;
    }";
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let queue = Queue::new(&context, &Tracking::on(), false).unwrap();
    let program = Arc::new(Program::build(&context, PICK, "").unwrap());
    let kernel = program.kernel(c"pick").unwrap();
    let (out, held) = (uploaded(&queue, &[0.0]), uploaded(&queue, &[3.0]));
    let number = |at: u64| Arg::Value(at.to_le_bytes().to_vec());
    let given = [
        Arg::Memory(held),
        number(0),
        number(held),
        number(0),
        Arg::Memory(held),
    ];
    for (round, given) in given.into_iter().enumerate() {
        let null = matches!(&given, Arg::Value(bytes) if bytes.iter().all(|&b| b == 0));
        // SAFETY: the kernel takes memory of a float and memory or null.
        unsafe { queue.launch(&kernel, &[Arg::Memory(out), given], [1; 3], [1; 3], 0) }.unwrap();
        let want = if null { 7.0 } else { 3.0 };
        assert_eq!(downloaded(&queue, out, 1), [want], "round {round}");
    }
}

/// Memory freed while work still reads it stays until the queue is past that work.
#[test]
fn memory_is_freed_once_the_queues_are_past_it() {
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let queue = Queue::new(&context, &Tracking::on(), false).unwrap();
    let held = || context.allocated() - context.unused();
    let before = held();
    let at = uploaded(&queue, &[1.0; 256]);
    assert_eq!(held(), before + 1024);
    context.free(at, 1024, vec![queue.record().unwrap()]);
    queue.synchronize().unwrap();
    assert_eq!(held(), before);
}

/// Large memory freed serves the next that asks for as much, with no call to the driver.
#[test]
fn large_memory_is_taken_from_the_driver_once() {
    const LARGE: usize = 32 << 20;
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let first = context.alloc(LARGE).unwrap();
    let taken = context.allocated();
    context.free(first, LARGE, Vec::new());
    assert_eq!(context.unused(), LARGE);
    assert_eq!(context.alloc(LARGE).unwrap(), first);
    assert_eq!((context.allocated(), context.unused()), (taken, 0));
}

/// A queue waits for the work another queued before the wait.
#[test]
fn a_queue_waits_for_another() {
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let (first, second) = (
        Queue::new(&context, &Tracking::on(), false).unwrap(),
        Queue::new(&context, &Tracking::on(), false).unwrap(),
    );
    let at = uploaded(&first, &vec![0.0; 1 << 16]);
    // SAFETY: the memory holds as many bytes.
    unsafe { first.fill_raw(at, &3.0_f32.to_le_bytes(), 4 << 16) }.unwrap();
    let filled = first.record().unwrap();
    second.wait(&[&filled]).unwrap();
    assert_eq!(downloaded(&second, at, 1 << 16), vec![3.0; 1 << 16]);
}

/// Two kernels, `late` writing a one after `steps` steps of a generator, `copy` copying a value.
const LATE: &str = "
__kernel void late(__global float* value, uint steps) {
    uint next = 1u;
    for (uint i = 0u; i < steps; ++i) {
        next = next * 1664525u + 1013904223u;
    }
    *value = next == 0u ? 2.0f : 1.0f;
}
__kernel void copy(__global const float* from, __global float* to) { *to = *from; }
";

/// A launch alone starts once the last one of another queue has ended: it reads what that one wrote last.
#[test]
fn launches_alone_run_one_after_another() {
    let Some(device) = device() else { return };
    let context = Context::new(&device).unwrap();
    let [first, second] = [(); 2].map(|()| Queue::new(&context, &Tracking::on(), false).unwrap());
    let program = Arc::new(Program::build(&context, LATE, "").unwrap());
    let [late, copy] = [c"late", c"copy"].map(|name| program.kernel(name).unwrap());
    let [value, copied] = [&first, &second].map(|queue| uploaded(queue, &[0.0]));
    let steps = Arg::Value((1_u32 << 22).to_le_bytes().to_vec());
    // SAFETY: the arguments are the kernel's, its memory a float.
    unsafe { first.launch_alone(&late, &[Arg::Memory(value), steps], [1; 3], [1; 3], 0) }.unwrap();
    first.flush().unwrap();
    let args = [Arg::Memory(value), Arg::Memory(copied)];
    // SAFETY: as above.
    unsafe { second.launch_alone(&copy, &args, [1; 3], [1; 3], 0) }.unwrap();
    assert_eq!(downloaded(&second, copied, 1), [1.0]);
}
