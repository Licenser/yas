//! The engine's threads: one per physical core the process may use, each pinned to it. The fastest
//! core is the engine thread's, which runs the model's passes; the others are its crew's.

#[cfg(test)]
mod tests;
pub mod waits;

use crate::host;
use crate::instructions;
use crate::timings::Timings;
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::hint::spin_loop;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{fs, io, mem};

/// Bytes a thread of the crew copies at a time.
const COPIED: usize = 2 << 20;

/// How long a thread of the crew looks for jobs before it gives way to the other threads on its CPU.
// TODO: have yas find it: 2 us take 0.015 to 0.026 ms off a token, 10 us add 0.013 on Flash-Next (Threadripper 3960X).
const TURN: Duration = Duration::from_micros(2);

/// A logical CPU, numbered as the kernel numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cpu(pub usize);

/// Why the engine's threads could not start.
#[derive(Debug, thiserror::Error)]
pub enum ThreadsError {
    #[error("cannot read the CPU topology: {0}")]
    Topology(#[source] io::Error),
    #[error("malformed CPU sibling list {0:?}")]
    Siblings(String),
    #[error("the system does not tell which CPUs the process may use")]
    NoCpus,
    #[error("the engine's threads have already started")]
    Started,
}

/// What the system tells of a CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Told {
    cpu: Cpu,
    /// The lowest CPU of its core, whether or not the process may use it.
    core: Cpu,
    /// How fast it is beside the others, in no unit.
    speed: usize,
    /// Whether it serves the interrupts of a GPU, which stop the thread that runs on it.
    interrupted: bool,
}

/// The CPUs the engine's threads keep to, each on a core of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cpus {
    engine: Cpu,
    crew: Vec<Cpu>,
    /// All that the process may use but those of the engine thread's core.
    elsewhere: Vec<Cpu>,
}

impl Cpus {
    /// The CPUs of this machine for the process, as many as it may keep busy.
    fn of_machine() -> Result<Self, ThreadsError> {
        let allowed = core_affinity::get_core_ids().ok_or(ThreadsError::NoCpus)?;
        // TODO: tell them again once the cards are open, as a driver may ask for its interrupts only then and irqbalance may move them.
        let interrupted = interrupted(Path::new("/sys/bus/pci/devices"), Path::new("/proc/irq"));
        let told = (allowed.iter())
            .map(|core| Told::of(Cpu(core.id), &interrupted))
            .collect::<Result<Vec<_>, _>>()?;
        // A control group may grant less time than its CPUs have.
        let most = thread::available_parallelism().map_or(told.len(), usize::from);
        Self::among(&told, most).ok_or(ThreadsError::NoCpus)
    }

    /// A CPU of each core of `told`, the lowest that no GPU interrupts where there is one, the fastest cores first and
    /// at most `most`: the first is the engine thread's. `None` without a CPU.
    // TODO: have yas time a second thread on each core, which some weight types gain by and others lose by.
    // TODO: have yas time a launch from each core for the engine thread's: a Threadripper 3960X launches to an A40 in 2.10 us from CPUs 6 to 11 and 2.14 from CPU 0, at most 0.04 ms a token on Flash-Next (calculated).
    fn among(told: &[Told], most: usize) -> Option<Self> {
        let mut cores: BTreeMap<Cpu, Told> = BTreeMap::new();
        for told in told {
            let first = cores.entry(told.core).or_insert(*told);
            if (told.interrupted, told.cpu) < (first.interrupted, first.cpu) {
                *first = *told;
            }
        }
        let mut cores: Vec<Told> = cores.into_values().collect();
        cores.sort_by_key(|core| (Reverse(core.speed), core.interrupted, core.cpu));
        let mut cpus = cores.into_iter().map(|core| core.cpu).take(most.max(1));
        let engine = cpus.next()?;
        let core = |cpu| {
            told.iter()
                .find(|told| told.cpu == cpu)
                .map(|told| told.core)
        };
        let elsewhere = told.iter().filter(|told| Some(told.core) != core(engine));
        Some(Self {
            engine,
            crew: cpus.collect(),
            elsewhere: elsewhere.map(|told| told.cpu).collect(),
        })
    }
}

/// The CPUs that serve the interrupts of the GPUs among the PCI devices in `devices`, as far as the folder of each
/// interrupt in `interrupts` tells.
fn interrupted(devices: &Path, interrupts: &Path) -> BTreeSet<Cpu> {
    let entries = |folder: &Path| fs::read_dir(folder).into_iter().flatten().flatten();
    let is_gpu = |device: &Path| {
        // The class of display controllers.
        fs::read_to_string(device.join("class")).is_ok_and(|class| class.starts_with("0x03"))
    };
    let gpus = entries(devices).map(|device| device.path());
    let of_gpus = gpus.filter(|device| is_gpu(device)).flat_map(|device| {
        let messages = entries(&device.join("msi_irqs")).map(|irq| irq.file_name());
        messages.collect::<Vec<_>>()
    });
    of_gpus
        .filter_map(|irq| {
            let serving = interrupts.join(irq).join("effective_affinity_list");
            host::list(fs::read_to_string(serving).ok()?.trim())
        })
        .flatten()
        .map(Cpu)
        .collect()
}

impl Told {
    fn of(cpu: Cpu, interrupted: &BTreeSet<Cpu>) -> Result<Self, ThreadsError> {
        let folder = format!("/sys/devices/system/cpu/cpu{}", cpu.0);
        let read = |name: &str| fs::read_to_string(Path::new(&folder).join(name));
        let list = read("topology/thread_siblings_list").map_err(ThreadsError::Topology)?;
        let siblings = host::list(list.trim()).ok_or(ThreadsError::Siblings(list))?;
        // The kernel's own measure, which not every one tells, else the highest clock.
        let speed = ["cpu_capacity", "cpufreq/cpuinfo_max_freq"]
            .iter()
            .find_map(|name| read(name).ok()?.trim().parse().ok());
        Ok(Self {
            cpu,
            core: siblings.first().copied().map_or(cpu, Cpu),
            speed: speed.unwrap_or(0),
            interrupted: interrupted.contains(&cpu),
        })
    }
}

/// The engine thread's CPU and the crew beside it.
struct Engine {
    cpu: Option<Cpu>,
    crew: Crew,
    /// The crew's CPUs.
    others: Vec<Cpu>,
    /// [`Cpus::elsewhere`].
    elsewhere: Vec<Cpu>,
}

impl Engine {
    fn new(cpus: &Cpus) -> Self {
        Self {
            cpu: Some(cpus.engine),
            crew: Crew::new(&cpus.crew),
            others: cpus.crew.clone(),
            elsewhere: cpus.elsewhere.clone(),
        }
    }
}

/// What [`start`] starts, else started at first use.
static ENGINE: OnceLock<Engine> = OnceLock::new();

fn engine() -> &'static Engine {
    ENGINE.get_or_init(|| match Cpus::of_machine() {
        Ok(cpus) => Engine::new(&cpus),
        Err(error) => {
            tracing::warn!("{error}: the CPU's work runs on one thread");
            Engine {
                cpu: None,
                crew: Crew::new(&[]),
                others: Vec::new(),
                elsewhere: Vec::new(),
            }
        }
    })
}

/// Starts the [`crew`], a thread pinned to each core the process may use but the engine thread's, and
/// logs which instruction set the CPU's kernels run in. The calling thread keeps every CPU the process may
/// use, as do the threads it starts later, which take that CPU mask.
///
/// # Errors
///
/// [`ThreadsError`] when the topology cannot be read or the crew has already started.
pub fn start() -> Result<(), ThreadsError> {
    let cpus = Cpus::of_machine()?;
    tracing::debug!(
        "the engine thread on CPU {}, its crew on {:?}",
        cpus.engine.0,
        cpus.crew
    );
    instructions::tell();
    ENGINE
        .set(Engine::new(&cpus))
        .map_err(|_| ThreadsError::Started)
}

/// Keeps the calling thread, which runs the model's passes, on the core the crew leaves free, as
/// it does the threads it starts later.
pub fn keep_engine_core() {
    if let Some(cpu) = engine().cpu {
        pin(cpu);
    }
}

/// Has the calling thread run on the crew's cores, where there are any, so that the engine thread, which
/// may have started it, goes on beside it.
pub fn leave_engine_core() {
    run_on(&engine().others);
}

/// As [`leave_engine_core`], also on the CPUs that the crew's cores have beside its threads: the system finds one
/// that no thread of the crew works on, so that jobs go on too.
pub fn leave_engine_threads() {
    run_on(&engine().elsewhere);
}

/// Has the calling thread run on `cpus`, where there are any.
fn run_on(cpus: &[Cpu]) {
    if cpus.is_empty() {
        return;
    }
    // SAFETY: a set of no CPUs is all zeros, and the call only reads it.
    let left = unsafe {
        let mut set: libc::cpu_set_t = mem::zeroed();
        for cpu in cpus {
            libc::CPU_SET(cpu.0, &mut set);
        }
        libc::sched_setaffinity(0, size_of_val(&set), &raw const set)
    };
    if left != 0 {
        let err = io::Error::last_os_error();
        tracing::warn!("cannot move a thread off the engine's core: {err}");
    }
}

/// The engine's crew.
#[must_use]
pub fn crew() -> &'static Crew {
    &engine().crew
}

/// Has the calling thread run only while a CPU has nothing else to do, unlike the threads it starts later.
pub fn give_way() {
    let policy = libc::SCHED_IDLE | libc::SCHED_RESET_ON_FORK;
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: `param` is a `sched_param` to read, and 0 stands for the calling thread.
    if unsafe { libc::sched_setscheduler(0, policy, &raw const param) } != 0 {
        tracing::warn!("a thread cannot give way: {}", io::Error::last_os_error());
    }
}

/// Keeps the calling thread on `cpu`.
fn pin(cpu: Cpu) {
    if !core_affinity::set_for_current(core_affinity::CoreId { id: cpu.0 }) {
        tracing::warn!("cannot pin a thread to CPU {}", cpu.0);
    }
}

/// Threads pinned one to a CPU that run a job's tasks together with the thread that asks for it,
/// looking for jobs between their cores' other threads while kept [`awake`](Crew::awake) and for a
/// moment after each job, and sleeping otherwise.
pub struct Crew {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held while a job runs, so jobs run one at a time.
    job: Mutex<()>,
}

/// A job's tasks, run by index.
type Task<'a> = &'a (dyn Fn(usize) + Sync);

/// What the crew's threads share, each value often written on a cache line of its own.
#[derive(Default)]
struct Shared {
    /// Counts jobs opened and closed: odd while a job is open.
    generation: Line<AtomicU64>,
    /// The open job's tasks: a [`Task`] on the stack of the thread that asked.
    job: AtomicPtr<()>,
    /// The open job's count of tasks.
    count: AtomicUsize,
    /// The open job's next task to claim.
    next: Line<AtomicUsize>,
    /// For each worker, whether it is inside a job, claiming or running its tasks.
    inside: Vec<Line<AtomicBool>>,
    /// Whether a task of the job panicked.
    panicked: AtomicBool,
    /// The guards keeping the crew awake.
    awake: Line<AtomicUsize>,
    /// Workers waiting on `wake`.
    sleeping: AtomicUsize,
    /// Set when the crew ends.
    stop: AtomicBool,
    /// When the workers were last woken.
    woken: Mutex<Option<Instant>>,
    wake: Condvar,
}

/// A value on a cache line of its own, so the crew's threads contend only for what they share.
#[derive(Default)]
#[repr(align(128))]
struct Line<T>(T);

/// A job's items, each taken out by the thread that claims its task.
struct Items<T> {
    /// Their memory, in a vector of length 0 so that each is dropped by the thread that took it.
    memory: Vec<T>,
    count: usize,
}

// SAFETY: threads share the items only to move each out, once.
unsafe impl<T: Send> Sync for Items<T> {}

impl<T> Items<T> {
    fn new(mut memory: Vec<T>) -> Self {
        let count = memory.len();
        // SAFETY: every vector may be shortened to no elements.
        unsafe { memory.set_len(0) };
        Self { memory, count }
    }

    /// Moves out the item at `index`.
    ///
    /// # Safety
    ///
    /// `index` is below `count`, and taken only once.
    unsafe fn take(&self, index: usize) -> T {
        // SAFETY: the vector held an item there, which no one else moves out.
        unsafe { self.memory.as_ptr().add(index).read() }
    }
}

/// Keeps the crew looking for jobs until dropped.
pub struct Awake<'c>(&'c Crew);

impl Crew {
    /// A crew of a thread pinned to each of `cpus`.
    ///
    /// # Panics
    ///
    /// When the system cannot start a thread.
    #[must_use]
    pub fn new(cpus: &[Cpu]) -> Self {
        let shared = Arc::new(Shared {
            inside: cpus.iter().map(|_| Line::default()).collect(),
            ..Shared::default()
        });
        let workers = (cpus.iter().enumerate())
            .map(|(worker, &cpu)| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("crew-{}", cpu.0))
                    .spawn(move || {
                        pin(cpu);
                        shared.work(&shared.inside[worker].0);
                    })
                    .expect("the crew's threads start")
            })
            .collect();
        Crew {
            shared,
            workers,
            job: Mutex::new(()),
        }
    }

    /// The threads that run a job: the crew's and the one that asks.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Whether jobs the calling thread asks spread over the crew, which they do unless it has a part
    /// in one already.
    #[must_use]
    pub fn spreads(&self) -> bool {
        !self.workers.is_empty() && !BUSY.get()
    }

    /// Runs `task` on each of `items`, spread over the crew and the calling thread; returns once
    /// every item is done. The jobs a task asks run on its thread alone.
    ///
    /// # Panics
    ///
    /// When a task panics, once the others are done.
    pub fn for_each<T: Send>(&self, items: Vec<T>, task: impl Fn(T) + Sync) {
        self.for_each_beside(items, task, || ());
    }

    /// [`Crew::for_each`], the crew starting on the items while the calling thread runs `beside`;
    /// gives what `beside` gives. The jobs `beside` asks run on the calling thread alone.
    ///
    /// # Panics
    ///
    /// As [`Crew::for_each`], and when `beside` panics, once the crew's threads are out of the
    /// job; items that no thread took by then are leaked.
    pub fn for_each_beside<T: Send, R>(
        &self,
        items: Vec<T>,
        task: impl Fn(T) + Sync,
        beside: impl FnOnce() -> R,
    ) -> R {
        let items = Items::new(items);
        // SAFETY: a job runs each task below its count once.
        let task = |i: usize| task(unsafe { items.take(i) });
        self.run_beside(items.count, &task, beside)
    }

    /// `task` of each of `items`, in their order, each run as [`Crew::for_each`] runs it.
    ///
    /// # Panics
    ///
    /// As [`Crew::for_each`].
    pub fn map<T: Send, U: Send>(&self, items: Vec<T>, task: impl Fn(T) -> U + Sync) -> Vec<U> {
        let mut values: Vec<Option<U>> = items.iter().map(|_| None).collect();
        let slots = items.into_iter().zip(&mut values).collect();
        self.for_each(slots, |(item, slot)| *slot = Some(task(item)));
        values
            .into_iter()
            .map(|value| value.expect("each item has its value"))
            .collect()
    }

    /// Copies each of `copies`, the bytes after the place they go to.
    ///
    /// # Panics
    ///
    /// When bytes and their place differ in length.
    pub fn copy<'b>(&self, copies: impl IntoIterator<Item = (&'b mut [u8], &'b [u8])>) {
        let pieces = copies.into_iter().flat_map(|(to, from)| {
            assert_eq!(to.len(), from.len(), "a place for the bytes");
            to.chunks_mut(COPIED).zip(from.chunks(COPIED))
        });
        self.for_each(pieces.collect(), |(to, from)| to.copy_from_slice(from));
    }

    /// Keeps the crew looking for jobs, for jobs that follow each other closely.
    #[must_use]
    pub fn awake(&self) -> Awake<'_> {
        self.shared.awake.0.fetch_add(1, Ordering::SeqCst);
        self.shared.wake_all();
        Awake(self)
    }

    /// Runs `task(i)` once for each `i` below `count`, as [`Crew::for_each_beside`] does.
    fn run_beside<R>(&self, count: usize, task: Task, beside: impl FnOnce() -> R) -> R {
        if count == 0 {
            return beside();
        }
        if BUSY.get() {
            let value = beside();
            (0..count).for_each(task);
            return value;
        }
        let _job = self.job.lock().unwrap_or_else(PoisonError::into_inner);
        let shared = &*self.shared;
        shared.job.store(
            std::ptr::from_ref(&task).cast_mut().cast(),
            Ordering::Relaxed,
        );
        shared.count.store(count, Ordering::Relaxed);
        shared.next.0.store(0, Ordering::Relaxed);
        shared.panicked.store(false, Ordering::Relaxed);
        shared.generation.0.fetch_add(1, Ordering::SeqCst);
        if shared.sleeping.load(Ordering::SeqCst) > 0 {
            shared.wake_all();
        }
        let open = Open(shared);
        let value = {
            let _busy = Busy::enter();
            beside()
        };
        shared.claim();
        drop(open);
        assert!(
            !shared.panicked.load(Ordering::Acquire),
            "a task of the crew panicked"
        );
        value
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.wake_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

thread_local! {
    /// Whether the thread has a part in an open job, whose end a further job would wait for.
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

/// Marks the thread as having a part in a job until dropped.
struct Busy;

impl Busy {
    fn enter() -> Self {
        BUSY.set(true);
        Busy
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        BUSY.set(false);
    }
}

/// An open job of the crew, closed once dropped, also while a panic unwinds.
struct Open<'s>(&'s Shared);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        // Closed, the job turns away workers yet to enter it and waits for those inside.
        self.0.generation.0.fetch_add(1, Ordering::SeqCst);
        for inside in &self.0.inside {
            while inside.0.load(Ordering::SeqCst) {
                spin_loop();
            }
        }
    }
}

impl Drop for Awake<'_> {
    fn drop(&mut self) {
        self.0.shared.awake.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Shared {
    /// A worker's life: the tasks of each job it finds open, until the crew ends, while it is in one
    /// telling so in `inside`. Out of work, it looks on for as long as waking it takes, so it never
    /// loses more than twice what it must.
    fn work(&self, inside: &AtomicBool) {
        let mut seen = self.generation.0.load(Ordering::Acquire);
        let mut wakes = Timings::<1, 31>::default();
        let mut look_on = Duration::ZERO;
        let mut idle = None;
        let mut turn = Instant::now();
        loop {
            let latest = self.generation.0.load(Ordering::Acquire);
            if latest != seen {
                seen = latest;
                idle = None;
                if latest % 2 == 1 {
                    inside.store(true, Ordering::SeqCst);
                    if self.generation.0.load(Ordering::SeqCst) == latest {
                        self.claim();
                    }
                    inside.store(false, Ordering::Release);
                }
            } else if self.stop.load(Ordering::Acquire) {
                return;
            } else if self.awake.0.load(Ordering::Acquire) > 0
                || idle.get_or_insert_with(Instant::now).elapsed() < look_on
            {
                // The engine's other threads on the CPU wait no longer than a turn, as its jobs wait on them.
                if Instant::now() < turn {
                    spin_loop();
                } else {
                    thread::yield_now();
                    turn = Instant::now() + TURN;
                }
            } else if let Some(took) = self.sleep(seen) {
                wakes.push(took.as_secs_f64());
                look_on = wakes.typical().map_or(look_on, Duration::from_secs_f64);
            }
        }
    }

    /// Waits for a job after `seen`, the crew's waking or its end; how long waking took where it
    /// slept.
    fn sleep(&self, seen: u64) -> Option<Duration> {
        let mut slept = false;
        let mut woken = self.woken.lock().unwrap_or_else(PoisonError::into_inner);
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        while self.generation.0.load(Ordering::SeqCst) == seen
            && self.awake.0.load(Ordering::SeqCst) == 0
            && !self.stop.load(Ordering::SeqCst)
        {
            woken = (self.wake.wait(woken)).unwrap_or_else(PoisonError::into_inner);
            slept = true;
        }
        self.sleeping.fetch_sub(1, Ordering::SeqCst);
        woken.filter(|_| slept).map(|woken| woken.elapsed())
    }

    /// Wakes the workers that sleep.
    fn wake_all(&self) {
        let mut woken = self.woken.lock().unwrap_or_else(PoisonError::into_inner);
        *woken = Some(Instant::now());
        self.wake.notify_all();
    }

    /// Runs the open job's tasks that are left, one claim at a time.
    fn claim(&self) {
        let _busy = Busy::enter();
        let count = self.count.load(Ordering::Relaxed);
        // SAFETY: the job's `run` waits for every thread inside it, so its task outlives them.
        let task = unsafe { *self.job.load(Ordering::Relaxed).cast::<Task>() };
        loop {
            let next = self.next.0.fetch_add(1, Ordering::Relaxed);
            if next >= count {
                return;
            }
            if panic::catch_unwind(AssertUnwindSafe(|| task(next))).is_err() {
                self.panicked.store(true, Ordering::Release);
            }
        }
    }
}
