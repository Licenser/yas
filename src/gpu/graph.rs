//! Work captured from a GPU's stream into a graph, which the GPU runs as one launch, without the gap
//! each kernel launched alone leaves after the one before.

#[cfg(all(test, feature = "warps"))]
mod tests;

use crate::gpu::handles::{Captured, Exec, Stretch};
use crate::gpu::{
    Bytes, Choice, Event, Freed, Gpu, GpuError, INLINE_PIECE, LANDED, Queue, Spare, Way,
};
use std::ffi::c_void;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{fmt, mem};

/// Work captured from a GPU's stream, to be launched as one; each capture updates it.
#[derive(Default)]
pub struct Graph {
    /// The executable graphs of its captures, one for each of the last [`CAPTURES_EACH`] numbers of pieces of work they
    /// held, as captures may alternate between them; the last capture's is the last.
    execs: Vec<(usize, Exec)>,
    held: Held,
    /// Memory its capture's work freed, which its launch may still read, for the work after it.
    freed: Option<(Arc<Mutex<Spare>>, Freed)>,
    /// Reached once its last launch is done.
    launched: Option<Arc<Event>>,
}

impl fmt::Debug for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("captured", &self.is_captured())
            .finish_non_exhaustive()
    }
}

impl Graph {
    /// Whether work was captured into it.
    pub(crate) fn is_captured(&self) -> bool {
        !self.execs.is_empty()
    }
}

impl Drop for Graph {
    /// Waits for its last launch, which reads the memory it holds.
    fn drop(&mut self) {
        if let Some(launched) = &self.launched {
            launched.synchronize().ok();
        }
        self.give_freed();
    }
}

/// The executable graphs that each graph keeps and is left memory for: 14.2% of Hy4.1 Flash's captures make one anew, and
/// 12.5% where all are kept, which took 8 GiB (BF16 heads, A40).
const CAPTURES_EACH: usize = 3;

/// Takes the one of `nodes` pieces of work from `execs`, the last used last; where there is none and
/// [`CAPTURES_EACH`] are held the first is dropped, whose memory the driver then has for a new one.
fn take_alike<E>(execs: &mut Vec<(usize, E)>, nodes: usize) -> Option<E> {
    let alike = execs.iter().position(|&(held, _)| held == nodes);
    if alike.is_none() && execs.len() == CAPTURES_EACH {
        execs.remove(0);
    }
    alike.map(|at| execs.remove(at).1)
}

/// The GPU memory that executable graphs take beside all buffers; the driver keeps a dropped one's for later ones.
#[derive(Default)]
struct Taken {
    /// What making them took.
    all: AtomicUsize,
    /// What the first ones of a model's steps took of that.
    first: AtomicUsize,
}

impl Taken {
    fn add(&self, bytes: Bytes) {
        self.all.fetch_add(bytes.0, Ordering::Relaxed);
    }

    /// Takes those made until now as the first of each.
    fn first_are_made(&self) {
        let all = self.all.load(Ordering::Relaxed);
        self.first.store(all, Ordering::Relaxed);
    }

    /// What later ones may still take.
    fn to_come(&self) -> Bytes {
        let most = CAPTURES_EACH * self.first.load(Ordering::Relaxed);
        Bytes(most.saturating_sub(self.all.load(Ordering::Relaxed)))
    }
}

/// A GPU's means to capture its work.
pub(super) struct Capture {
    taken: Taken,
    /// What the launches of the running capture upload and record, while one runs.
    held: Mutex<Option<Held>>,
    /// A stream that allocates the memory a capture's work uses, outside the capture.
    pub(super) allocating: Queue,
    /// Whether work may be captured, for tests to compare work captured and queued.
    #[cfg(test)]
    on: AtomicBool,
}

impl Capture {
    /// The means to capture, its memory allocated on `allocating`.
    pub(super) fn new(allocating: Queue) -> Self {
        Self {
            taken: Taken::default(),
            held: Mutex::default(),
            allocating,
            #[cfg(test)]
            on: AtomicBool::new(true),
        }
    }
}

/// What the launches of a graph upload and record, filled anew by each capture.
#[derive(Default)]
pub(super) struct Held {
    /// The values to upload, back to back.
    values: Vec<u8>,
    /// Where each upload goes in the GPU's memory, and its bytes of `values`.
    uploads: Vec<(u64, Range<usize>)>,
    /// The events the graph's downloads record, in the order captured.
    events: Vec<Arc<Event>>,
    /// Reached once its launch is done.
    end: Option<Arc<Event>>,
    /// Events of `events` the capture has recorded.
    recorded: usize,
    /// Whether the work captured now is that of a [`Gpu::fork`].
    aside: bool,
}

impl Held {
    /// Empties it for a new capture, once the graph's launches are done.
    fn restart(&mut self) {
        self.values.clear();
        self.uploads.clear();
        self.recorded = 0;
        self.aside = false;
    }

    /// Has each launch copy `bytes` to `to` ahead of the graph.
    pub(super) fn upload(&mut self, to: u64, bytes: &[u8]) {
        let start = self.values.len();
        self.values.extend_from_slice(bytes);
        self.uploads.push((to, start..self.values.len()));
    }

    /// The event the next download of the capture records, the same at each capture.
    pub(super) fn event(&mut self, queue: &Queue) -> Result<Arc<Event>, GpuError> {
        if self.recorded == self.events.len() {
            self.events.push(Arc::new(queue.event(LANDED)?));
        }
        self.recorded += 1;
        Ok(Arc::clone(&self.events[self.recorded - 1]))
    }

    /// The event of the graph's end.
    pub(super) fn end(&self) -> Arc<Event> {
        Arc::clone(self.end.as_ref().expect("a capture's graph ends"))
    }
}

/// Work in a graph, which other work may wait for, by its API's handle.
pub(super) type Node = *mut c_void;

/// What becomes of the nodes the next captured work waits for, where it is told others.
#[derive(Clone, Copy, Debug)]
pub(super) enum After {
    /// It waits for the others alone.
    These,
    /// It waits for the others too.
    TheseToo,
}

impl Graph {
    /// Gives the memory its capture's work freed to the work queued from now on.
    fn give_freed(&mut self) {
        if let Some((spare, freed)) = self.freed.take() {
            let mut spare = spare.lock().unwrap_or_else(PoisonError::into_inner);
            spare.kept.give(freed);
        }
    }

    /// Takes the work of `captured`: where it `updates`, the driver changes the executable graph of as many pieces of
    /// work if it can, else `make` makes it anew.
    fn take(
        &mut self,
        captured: &Captured,
        updates: bool,
        make: impl FnOnce() -> Result<Exec, GpuError>,
    ) -> Result<(), GpuError> {
        let nodes = captured.nodes()?;
        let exec = match take_alike(&mut self.execs, nodes) {
            // TODO: on a Blackwell card, time graphs made anew: no update turns a plain launch into a dependent one.
            Some(exec) if updates && exec.update(captured)? => exec,
            _ => make()?,
        };
        self.execs.push((nodes, exec));
        Ok(())
    }
}

/// What work queued beside other work gives, until [`Beside::join`] or [`Beside::leave`].
#[must_use = "the work after both waits for neither before the join"]
pub struct Beside<'g, T> {
    /// The GPU on which the work runs beside other work, where it does.
    gpu: Option<&'g Gpu>,
    /// The work's last nodes, in a capture.
    end: Option<Vec<Node>>,
    /// The work, where it runs aside outside a capture.
    stretch: Option<Stretch>,
    value: Option<T>,
}

impl<T> Beside<'_, T> {
    /// The work's value; the work queued from now on waits for it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work.
    pub fn join(mut self) -> Result<T, GpuError> {
        match (self.gpu, &mut self.end) {
            (Some(gpu), Some(end)) => {
                let after = gpu.stream.dependencies()?.unwrap_or_default();
                end.retain(|node| !after.contains(node));
                gpu.stream.depend_on(end, After::TheseToo)?;
            }
            (Some(gpu), None) => {
                (self.stretch).map_or(Ok(()), |stretch| gpu.stream.rejoin_stretch(stretch))?;
            }
            (None, _) => {}
        }
        Ok(self.value.take().expect("the value of work that ran"))
    }

    /// The work's value; no work captured with it waits for it, only the work queued after the launch.
    /// The rest of the capture leaves the memory it reads as it is. Outside a capture the work queued
    /// from now on waits for it.
    pub fn leave(mut self) -> T {
        if let Some(gpu) = self.gpu.filter(|_| self.end.is_some()) {
            gpu.spare().kept.leave();
        }
        self.value.take().expect("the value of work that ran")
    }
}

impl<T> Drop for Beside<'_, T> {
    /// Gives the memory freed beside other work to the work queued from now on, which waits for the work
    /// aside.
    fn drop(&mut self) {
        let Some(gpu) = self.gpu else {
            return;
        };
        if let Some(stretch) = self.stretch
            && gpu.stream.rejoin_stretch(stretch).is_err()
        {
            gpu.stream.synchronize().ok();
        }
        gpu.spare().kept.rejoin();
    }
}

/// A graph launched last on a GPU, beside whose end work may run while this lives.
#[derive(Debug)]
pub(crate) struct Running<'g> {
    gpu: &'g Gpu,
    /// Reached once the graph is done.
    end: Arc<Event>,
}

impl Running<'_> {
    /// Runs `work`, whose work on the GPU waits for none of the graph's where that still runs and a second queue takes
    /// it, so it reads of what the graph writes only what the host knows is there and joins no fork from before. Work
    /// queued later waits for both.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and `work`'s own errors.
    pub(crate) fn beside<T>(
        self,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let gpu = self.gpu;
        // Two queues that wait for each other cost more than a graph already done.
        let stretch = if self.end.is_complete()? || !gpu.runs_aside() {
            None
        } else {
            gpu.stream.step_beside()
        };
        let Some(stretch) = stretch else {
            drop(self);
            return work();
        };
        gpu.spare().kept.set_aside();
        let mut beside = Beside {
            gpu: Some(gpu),
            end: None,
            stretch: Some(stretch),
            value: None,
        };
        let value = work();
        gpu.stream.end(stretch);
        beside.value = Some(value?);
        beside.join()
    }
}

impl Drop for Running<'_> {
    /// Gives the memory the graph's work freed, and all freed since, to the work queued from now on.
    fn drop(&mut self) {
        self.gpu.spare().kept.ran();
    }
}

/// A point in the work captured, for [`Gpu::fork_from`] to have later work start at.
#[must_use = "memory freed since is kept from all work while it lives"]
pub struct ForkPoint<'g> {
    /// The GPU and the last nodes at the point, in a capture.
    at: Option<(&'g Gpu, Vec<Node>)>,
}

impl Drop for ForkPoint<'_> {
    /// Gives the memory freed since to the work queued from now on.
    fn drop(&mut self) {
        if let Some((gpu, _)) = &self.at {
            gpu.spare().kept.rejoin();
        }
    }
}

impl Gpu {
    /// Whether work may be captured: on CUDA's GPUs, while the work on the GPU is not timed.
    #[must_use]
    pub fn captures(&self) -> bool {
        #[cfg(test)]
        if !self.capture.on.load(Ordering::Relaxed) {
            return false;
        }
        self.stream.captures() && !self.times_work()
    }

    /// Lets work be captured or not.
    #[cfg(test)]
    pub(crate) fn set_captures(&self, captures: bool) {
        self.capture.on.store(captures, Ordering::Relaxed);
    }

    /// Runs `work`, whose work on the GPU's stream goes into `graph`, to be launched by
    /// [`Gpu::launch`] rather than queued; the stream takes no work from other threads meanwhile.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot capture the work, and `work`'s own errors.
    ///
    /// # Panics
    ///
    /// When the GPU's queues are synced, outside [`Gpu::untracked`], or in the work of a [`Gpu::fork`].
    pub fn capture<R>(
        &self,
        graph: &mut Graph,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if !self.stream.captures() {
            return Err(GpuError::NotOnOpenCl("capturing work into a graph"));
        }
        // Synced queues record events around each use of a buffer, which a capture cannot hold.
        assert!(!self.tracks(), "a capture of unsynced work");
        // The launch goes to the queue's own stream.
        assert!(
            !self.stream.is_aside(),
            "a capture starts outside forked work"
        );
        self.stream.rejoin()?;
        let end = match graph.launched.take() {
            Some(end) => end,
            None => Arc::new(self.stream.event(LANDED)?),
        };
        end.synchronize()?;
        graph.launched = Some(Arc::clone(&end));
        // Memory freed by a capture never launched is read by none.
        graph.give_freed();
        let mut held = mem::take(&mut graph.held);
        held.restart();
        held.end = Some(end);
        *self.capturing() = Some(held);
        self.spare().kept.hold();
        self.timing.capture(true);
        let captured = self.stream.captured(work);
        self.timing.capture(false);
        graph.freed = Some((Arc::clone(&self.spare), self.spare().kept.held()));
        graph.held = self.capturing().take().expect("held while capturing");
        let (value, captured) = captured?;
        let updates = self.backend().updates_graphs();
        graph.take(&captured, updates, || self.executable(&captured))?;
        // Sent here, while the host waits for the GPU anyway, the changes do not hold up the launch.
        if let Some((_, exec)) = graph.execs.last() {
            self.stream.send_changes(exec)?;
        }
        Ok(value)
    }

    /// The executable graph of `captured`, whose memory counts as taken.
    fn executable(&self, captured: &Captured) -> Result<Exec, GpuError> {
        let before = self.memory()?.free;
        let exec = Exec::of(captured)?;
        let after = self.memory()?.free;
        (self.capture.taken).add(Bytes(before.0.saturating_sub(after.0)));
        Ok(exec)
    }

    /// Takes the graphs made until now as the first of each layer and size of a step.
    pub(crate) fn first_graphs_are_made(&self) {
        self.capture.taken.first_are_made();
    }

    /// The memory that later graphs of a model's steps may still take.
    pub(crate) fn graphs_to_come(&self) -> Bytes {
        self.capture.taken.to_come()
    }

    /// Queues the work `graph` captured last, after its uploads. The memory its work freed is kept from the work
    /// queued next while what this gives lives.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the work.
    ///
    /// # Panics
    ///
    /// When `graph` holds no capture.
    pub(crate) fn launch(&self, graph: &mut Graph) -> Result<Running<'_>, GpuError> {
        let (_, exec) = graph.execs.last().expect("a capture to launch");
        self.stream.bind()?;
        // Ahead of the graph, as a graph's own copies wait for those queued on the copy engine.
        for (to, values) in &graph.held.uploads {
            let mut to = *to;
            for piece in graph.held.values[values.clone()].chunks(INLINE_PIECE) {
                // SAFETY: the capture's work holds the memory at `to`, of as many bytes.
                unsafe { self.stream.upload_raw(to, piece) }?;
                to += piece.len() as u64;
            }
        }
        self.gets_work()?;
        // SAFETY: the graph's memory is held until its launch is done.
        unsafe { self.stream.launch(exec) }?;
        let end = Arc::clone(graph.launched.as_ref().expect("a capture gave it one"));
        end.record(&self.stream)?;
        let freed = graph.freed.take().map(|(_, freed)| freed);
        self.spare().kept.run(freed.unwrap_or_default());
        Ok(Running { gpu: self, end })
    }

    /// Runs `side`, then `main`; where [`Gpu::fork`] runs work beside other work, the work each queues
    /// runs at once, both after the work queued before, and the work queued after waits for both. `side`
    /// is the shorter: its kernels leave room for those of `main` where they can.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and the closures' own errors.
    pub fn beside<S, M>(
        &self,
        side: impl FnOnce() -> Result<S, GpuError>,
        main: impl FnOnce() -> Result<M, GpuError>,
    ) -> Result<(S, M), GpuError> {
        let side = self.fork(side)?;
        let main = main()?;
        Ok((side.join()?, main))
    }

    /// Runs `work`; in a capture and in an untracked pass of a CUDA GPU, the work it queues runs beside the
    /// work queued from now on, both after the work queued before, until [`Beside::join`] or
    /// [`Beside::leave`]. Outside a capture, work forked while every stream aside is taken runs in turn.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and `work`'s own errors.
    pub fn fork<T>(
        &self,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<Beside<'_, T>, GpuError> {
        let start = self.stream.dependencies()?;
        let stretch = if start.is_none() && self.runs_aside() {
            self.stream.step_aside()?
        } else {
            None
        };
        let mut beside = Beside {
            gpu: (start.is_some() || stretch.is_some()).then_some(self),
            end: start.is_some().then(Vec::new),
            stretch,
            value: None,
        };
        if beside.gpu.is_some() {
            // Either work may still read memory the other frees, until both are done.
            self.spare().kept.set_aside();
        }
        let within = self.set_aside(true);
        let value = work();
        self.set_aside(within);
        if let Some(stretch) = stretch {
            self.stream.end(stretch);
        }
        beside.value = Some(value?);
        if let Some(start) = start {
            beside.end = self.stream.dependencies()?;
            self.stream.depend_on(&start, After::These)?;
        }
        Ok(beside)
    }

    /// Runs `work`, which queues a layer of a few `tokens`; where [`Gpu::fork`] runs its work aside outside a capture,
    /// with as much of it aside as is timed as the soonest for `choice`. Until then one stretch at a time runs aside, or
    /// all where the architecture gains by it and the layer is `within` a fork.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it in a trial, and `work`'s own errors.
    // TODO: choose for the drafting layers too, once the passes between answers draft: they go by the architecture's rule,
    // and all aside takes three drafts 5 us less with Qwen4-35B but 16 more with Mistral 5 Nano (RTX 2080 Ti).
    pub(crate) fn forking<T>(
        &self,
        choice: Option<Choice>,
        tokens: usize,
        within: bool,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        if !self.runs_aside() || self.is_capturing() {
            return work();
        }
        let with = |way| {
            let before = self.stream.fork_all(way == Way::AllAside);
            let done = work();
            self.stream.fork_all(before);
            done
        };
        // A layer's own time promises more than passes gain, and only a way unlike the first is timed by whole passes.
        let begun = if within && self.backend().forks_all_aside() {
            Way::AllAside
        } else {
            Way::OneAside
        };
        match choice {
            Some(choice) => self.choose(choice, tokens, begun, |_| true, with),
            None => with(begun),
        }
    }

    /// The point after the work captured so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell what the next work waits for.
    pub fn fork_point(&self) -> Result<ForkPoint<'_>, GpuError> {
        let nodes = self.stream.dependencies()?;
        if nodes.is_some() {
            // The work to start here may run while work queued since reads memory it frees.
            self.spare().kept.set_aside();
        }
        Ok(ForkPoint {
            at: nodes.map(|nodes| (self, nodes)),
        })
    }

    /// Runs `work`; in a capture, the work it queues starts after the work before `point`, beside all queued
    /// since and from now on, until [`Beside::join`]. Outside a capture it runs in turn.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and `work`'s own errors.
    pub fn fork_from<'g, T>(
        &'g self,
        mut point: ForkPoint<'g>,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<Beside<'g, T>, GpuError> {
        let Some((_, nodes)) = point.at.take() else {
            return Ok(Beside {
                gpu: None,
                end: None,
                stretch: None,
                value: Some(work()?),
            });
        };
        // From here on its drop gives the memory freed since the point.
        let mut beside = Beside {
            gpu: Some(self),
            end: Some(Vec::new()),
            stretch: None,
            value: None,
        };
        let since = self.stream.dependencies()?.unwrap_or_default();
        self.stream.depend_on(&nodes, After::These)?;
        let within = self.set_aside(true);
        let value = work();
        self.set_aside(within);
        beside.value = Some(value?);
        beside.end = self.stream.dependencies()?;
        self.stream.depend_on(&since, After::These)?;
        Ok(beside)
    }

    /// Runs `work` for each number below `count` and gives their values, the work of each beside the others' as
    /// [`Gpu::fork`] runs it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and `work`'s own errors.
    pub fn each_beside<T>(
        &self,
        count: usize,
        mut work: impl FnMut(usize) -> Result<T, GpuError>,
    ) -> Result<Vec<T>, GpuError> {
        let Some(last) = count.checked_sub(1) else {
            return Ok(Vec::new());
        };
        let forks = (0..last).map(|at| self.fork(|| work(at)));
        let forks = forks.collect::<Result<Vec<_>, _>>()?;
        let last = work(last)?;
        let mut given = Vec::with_capacity(count);
        for fork in forks {
            given.push(fork.join()?);
        }
        given.push(last);
        Ok(given)
    }

    /// What the running capture holds, while one runs.
    pub(super) fn capturing(&self) -> MutexGuard<'_, Option<Held>> {
        (self.capture.held.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the work queued now is that of a [`Gpu::fork`] that runs it beside other work.
    pub(super) fn is_aside(&self) -> bool {
        self.stream.is_aside() || self.capturing().as_ref().is_some_and(|held| held.aside)
    }

    /// Has a point after the work queued last lie after all queued so far, also what runs aside.
    pub(super) fn wait_aside(&self) -> Result<(), GpuError> {
        self.stream.rejoin()
    }

    /// Whether the work queued now may run beside other work of the queue: while nothing times it and the
    /// API records no use of memory by its queues.
    fn runs_aside(&self) -> bool {
        self.captures() && !self.tracks()
    }

    /// Sets what [`Gpu::is_aside`] gives in a capture, and gives what it gave.
    fn set_aside(&self, aside: bool) -> bool {
        (self.capturing().as_mut()).is_some_and(|held| mem::replace(&mut held.aside, aside))
    }

    /// Whether a capture runs.
    pub(crate) fn is_capturing(&self) -> bool {
        self.capturing().is_some()
    }

    fn spare(&self) -> MutexGuard<'_, Spare> {
        self.spare.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
