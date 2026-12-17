//! The engine's worker threads: one per physical core, each pinned to it, leaving the core of
//! CPU 0 to the engine thread and the HTTP layer.

#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::collections::BTreeSet;
use std::fs;
use std::hint::spin_loop;
use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

/// Bytes a thread of the crew copies at a time.
const COPIED: usize = 2 << 20;

/// A logical CPU, numbered as the kernel numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cpu(pub usize);

/// The CPU of the thread that runs the model's passes, on the core the workers leave free.
pub const ENGINE_CPU: Cpu = Cpu(0);

/// Why the engine's threads could not start.
#[derive(Debug, thiserror::Error)]
pub enum ThreadsError {
    #[error("cannot read the CPU topology: {0}")]
    Topology(#[source] io::Error),
    #[error("malformed CPU sibling list {0:?}")]
    Siblings(String),
    #[error("no core is left for the engine")]
    NoCores,
    #[error("the engine's crew has already started")]
    Started,
}

/// The first logical CPU of each physical core this process may run on, but CPU 0's core.
///
/// # Errors
///
/// [`ThreadsError`] when the topology cannot be read or leaves no core.
pub fn engine_cpus() -> Result<Vec<Cpu>, ThreadsError> {
    let allowed: BTreeSet<usize> = core_affinity::get_core_ids()
        .unwrap_or_default()
        .into_iter()
        .map(|core| core.id)
        .collect();
    let lists = allowed
        .iter()
        .map(|cpu| {
            fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(ThreadsError::Topology)?;
    let cpus: Vec<Cpu> = first_of_each_core(lists.iter().map(|list| list.trim()))?
        .into_iter()
        .filter(|cpu| allowed.contains(&cpu.0))
        .collect();
    if cpus.is_empty() {
        return Err(ThreadsError::NoCores);
    }
    Ok(cpus)
}

/// Starts the [`crew`], with a thread pinned to each of `cpus`. The calling thread keeps every CPU
/// the process may use, as do the threads it starts later, which take that CPU mask.
///
/// # Errors
///
/// [`ThreadsError`] when `cpus` is empty or the crew has already started.
pub fn start(cpus: &[Cpu]) -> Result<(), ThreadsError> {
    if cpus.is_empty() {
        return Err(ThreadsError::NoCores);
    }
    CREW.set(Crew::new(cpus)).map_err(|_| ThreadsError::Started)
}

/// Keeps the calling thread on `cpu`, as it does the threads it starts later.
pub fn pin(cpu: Cpu) {
    if !core_affinity::set_for_current(core_affinity::CoreId { id: cpu.0 }) {
        tracing::warn!("cannot pin a thread to CPU {}", cpu.0);
    }
}

/// The lowest CPU of each core in `lists`, every CPU's sibling list, but the core of CPU 0.
fn first_of_each_core<'a>(
    lists: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<Cpu>, ThreadsError> {
    let mut firsts = BTreeSet::new();
    for list in lists {
        let siblings = siblings(list)?;
        if let Some(&first) = siblings.iter().min()
            && first != 0
        {
            firsts.insert(Cpu(first));
        }
    }
    Ok(firsts.into_iter().collect())
}

/// The CPUs of a kernel CPU list such as `0,24` or `0-1`.
fn siblings(text: &str) -> Result<Vec<usize>, ThreadsError> {
    let malformed = || ThreadsError::Siblings(text.to_owned());
    let number = |text: &str| text.parse::<usize>().map_err(|_| malformed());
    let mut cpus = Vec::new();
    for item in text.split(',') {
        match item.split_once('-') {
            Some((first, last)) => {
                let (first, last) = (number(first)?, number(last)?);
                if first > last {
                    return Err(malformed());
                }
                cpus.extend(first..=last);
            }
            None => cpus.push(number(item)?),
        }
    }
    Ok(cpus)
}

/// The engine's crew, which [`start`] starts; else one on [`engine_cpus`], started at first use.
static CREW: OnceLock<Crew> = OnceLock::new();

/// The engine's crew.
pub fn crew() -> &'static Crew {
    CREW.get_or_init(|| Crew::new(&engine_cpus().unwrap_or_default()))
}

/// Threads pinned one to a CPU that run a job's tasks together with the thread that asks for it,
/// looking for jobs between their cores' other threads while kept [`awake`](Crew::awake), and
/// sleeping otherwise.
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
    /// Workers inside a job, claiming or running its tasks.
    active: Line<AtomicUsize>,
    /// Whether a task of the job panicked.
    panicked: AtomicBool,
    /// The guards keeping the crew awake.
    awake: Line<AtomicUsize>,
    /// Workers waiting on `wake`.
    sleeping: AtomicUsize,
    /// Set when the crew ends.
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

/// A value on a cache line of its own, so the crew's threads contend only for what they share.
#[derive(Default)]
#[repr(align(128))]
struct Line<T>(T);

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
        let shared = Arc::new(Shared::default());
        let workers = cpus
            .iter()
            .map(|&cpu| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("crew-{}", cpu.0))
                    .spawn(move || {
                        pin(cpu);
                        shared.work();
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
    /// job.
    pub fn for_each_beside<T: Send, R>(
        &self,
        items: Vec<T>,
        task: impl Fn(T) + Sync,
        beside: impl FnOnce() -> R,
    ) -> R {
        let items: Vec<Mutex<Option<T>>> = items
            .into_iter()
            .map(|item| Mutex::new(Some(item)))
            .collect();
        let task = |i: usize| {
            let item = items[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            task(item.expect("each task runs once"));
        };
        self.run_beside(items.len(), &task, beside)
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

    /// Runs `task(i)` for each `i` below `count`, as [`Crew::for_each_beside`] does.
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
        while self.0.active.0.load(Ordering::SeqCst) > 0 {
            spin_loop();
        }
    }
}

impl Drop for Awake<'_> {
    fn drop(&mut self) {
        self.0.shared.awake.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Shared {
    /// A worker's life: the tasks of each job it finds open, until the crew ends.
    fn work(&self) {
        let mut seen = self.generation.0.load(Ordering::Acquire);
        loop {
            let latest = self.generation.0.load(Ordering::Acquire);
            if latest != seen {
                seen = latest;
                if latest % 2 == 1 {
                    self.active.0.fetch_add(1, Ordering::SeqCst);
                    if self.generation.0.load(Ordering::SeqCst) == latest {
                        self.claim();
                    }
                    self.active.0.fetch_sub(1, Ordering::Release);
                }
            } else if self.stop.load(Ordering::Acquire) {
                return;
            } else if self.awake.0.load(Ordering::Acquire) > 0 {
                // The engine's other threads on the core run first, as its jobs wait on them.
                thread::yield_now();
            } else {
                self.sleep(seen);
            }
        }
    }

    /// Waits for a job after `seen`, the crew's waking or its end.
    fn sleep(&self, seen: u64) {
        let mut lock = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        while self.generation.0.load(Ordering::SeqCst) == seen
            && self.awake.0.load(Ordering::SeqCst) == 0
            && !self.stop.load(Ordering::SeqCst)
        {
            lock = self.wake.wait(lock).unwrap_or_else(PoisonError::into_inner);
        }
        self.sleeping.fetch_sub(1, Ordering::SeqCst);
    }

    /// Wakes the workers that sleep.
    fn wake_all(&self) {
        let _lock = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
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
