//! Work captured from a GPU's stream into a graph, which the GPU runs as one launch, without the gap
//! each kernel launched alone leaves after the one before.

#[cfg(test)]
mod tests;

use crate::gpu::{Event, Freed, Gpu, GpuError, INLINE_PIECE, LANDED, Queue, Spare};
use crate::probes;
use cudarc::driver::sys::CUstreamUpdateCaptureDependencies_flags::{
    self, CU_STREAM_ADD_CAPTURE_DEPENDENCIES, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
};
use cudarc::driver::sys::{self, CUstreamCaptureMode, CUstreamCaptureStatus};
use cudarc::driver::{CudaStream, DriverError, result};
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{fmt, mem, ptr, slice};

/// Work captured from a GPU's stream, to be launched as one; each capture updates it.
#[derive(Default)]
pub struct Graph {
    exec: Option<Exec>,
    held: Held,
    /// Memory its capture's work freed, which its launch may still read, for the work after it.
    freed: Option<(Arc<Mutex<Spare>>, Freed)>,
    /// Reached once its last launch is done.
    launched: Option<Event>,
}

impl fmt::Debug for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("captured", &self.exec.is_some())
            .finish_non_exhaustive()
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

/// A GPU's means to capture its work.
pub(super) struct Capture {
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
    uploads: Vec<(sys::CUdeviceptr, Range<usize>)>,
    /// The events the graph's downloads record, in the order captured.
    events: Vec<Arc<Event>>,
    /// Events of `events` the capture has recorded.
    recorded: usize,
}

impl Held {
    /// Empties it for a new capture, once the graph's launches are done.
    fn restart(&mut self) {
        self.values.clear();
        self.uploads.clear();
        self.recorded = 0;
    }

    /// Has each launch copy `bytes` to `to` ahead of the graph.
    pub(super) fn upload(&mut self, to: sys::CUdeviceptr, bytes: &[u8]) {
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
}

/// An executable graph, destroyed when dropped.
struct Exec(sys::CUgraphExec);

// SAFETY: the driver takes an executable graph from any thread; its owner uses it from one at a time.
unsafe impl Send for Exec {}

impl Drop for Exec {
    fn drop(&mut self) {
        // SAFETY: the graph is this one's, used no more.
        unsafe { sys::cuGraphExecDestroy(self.0) };
    }
}

/// A graph a capture made, destroyed when dropped.
struct Captured(sys::CUgraph);

impl Drop for Captured {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the graph is this one's, used no more.
            unsafe { sys::cuGraphDestroy(self.0) };
        }
    }
}

impl Graph {
    /// Gives the memory its capture's work freed to the work queued from now on.
    fn give_freed(&mut self) {
        if let Some((spare, freed)) = self.freed.take() {
            (spare.lock().unwrap_or_else(PoisonError::into_inner)).give(freed);
        }
    }

    /// Takes the work of `captured`: updates the executable graph where the driver can, else
    /// makes it anew.
    fn take(&mut self, captured: &Captured) -> Result<(), GpuError> {
        if let Some(exec) = &self.exec {
            // SAFETY: the driver fills in the result, all of whose fields may be zero.
            let mut result: sys::CUgraphExecUpdateResultInfo = unsafe { mem::zeroed() };
            // SAFETY: both graphs are live.
            match unsafe { sys::cuGraphExecUpdate_v2(exec.0, captured.0, &raw mut result) } {
                sys::CUresult::CUDA_SUCCESS => return Ok(()),
                sys::CUresult::CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE => {}
                error => return Err(DriverError(error).into()),
            }
        }
        let mut exec = ptr::null_mut();
        // SAFETY: the driver writes the executable graph of the live `captured` to `exec`.
        unsafe { sys::cuGraphInstantiateWithFlags(&raw mut exec, captured.0, 0) }.result()?;
        self.exec = Some(Exec(exec));
        Ok(())
    }
}

/// What work queued beside other work gives, until [`Beside::join`].
#[must_use = "the work after both waits for neither before the join"]
pub struct Beside<'g, T> {
    /// The GPU whose capture holds the work, where one runs.
    gpu: Option<&'g Gpu>,
    /// The work's last nodes.
    end: Vec<sys::CUgraphNode>,
    value: Option<T>,
}

impl<T> Beside<'_, T> {
    /// The work's value; the work queued from now on waits for it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work.
    pub fn join(mut self) -> Result<T, GpuError> {
        if let Some(gpu) = self.gpu {
            let after = gpu.dependencies()?.unwrap_or_default();
            self.end.retain(|node| !after.contains(node));
            gpu.depend_on(&self.end, CU_STREAM_ADD_CAPTURE_DEPENDENCIES)?;
        }
        Ok(self.value.take().expect("the value of work that ran"))
    }
}

impl<T> Drop for Beside<'_, T> {
    /// Gives the memory freed beside other work to the work queued from now on.
    fn drop(&mut self) {
        if let Some(gpu) = self.gpu {
            gpu.spare().rejoin();
        }
    }
}

impl Gpu {
    /// Whether work may be captured: on CUDA's GPUs, while no tracer times the work on the GPU.
    #[must_use]
    pub fn captures(&self) -> bool {
        #[cfg(test)]
        if !self.capture.on.load(Ordering::Relaxed) {
            return false;
        }
        self.stream.cuda().is_some() && !probes::gpu_timing()
    }

    /// The CUDA stream of the GPU's work, for what only CUDA captures.
    fn cuda_stream(&self) -> Result<&Arc<CudaStream>, GpuError> {
        self.stream
            .cuda()
            .ok_or(GpuError::CudaOnly("capturing work into a graph"))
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
    /// When the GPU's queues are synced, outside [`Gpu::untracked`].
    pub fn capture<R>(
        &self,
        graph: &mut Graph,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        // Synced queues record events around each use of a buffer, which a capture cannot hold.
        let context = self.cuda_stream()?.context();
        assert!(!context.is_event_tracking(), "a capture of unsynced work");
        if let Some(launched) = &graph.launched {
            launched.synchronize()?;
        }
        // Memory freed by a capture never launched is read by none.
        graph.give_freed();
        let mut held = mem::take(&mut graph.held);
        held.restart();
        *self.capturing() = Some(held);
        self.spare().hold();
        let captured = self.captured(work);
        graph.freed = Some((Arc::clone(&self.spare), self.spare().held()));
        graph.held = self.capturing().take().expect("held while capturing");
        let (value, captured) = captured?;
        graph.take(&captured)?;
        Ok(value)
    }

    /// Runs `work` while the stream captures, giving its value and what it queued.
    fn captured<R>(
        &self,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, Captured), GpuError> {
        // Relaxed, as memory for the capture's buffers and uploads comes from outside it.
        let stream = self.cuda_stream()?;
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let value = work();
        let mut graph = ptr::null_mut();
        // SAFETY: the stream captures; the driver writes what it captured to `graph`.
        let ended = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &raw mut graph) };
        let captured = Captured(graph);
        let value = value?;
        ended.result()?;
        Ok((value, captured))
    }

    /// Queues the work `graph` captured last, after its uploads.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the work.
    ///
    /// # Panics
    ///
    /// When `graph` holds no capture.
    pub fn launch(&self, graph: &mut Graph) -> Result<(), GpuError> {
        let exec = graph.exec.as_ref().expect("a capture to launch");
        let stream = self.cuda_stream()?;
        stream.context().bind_to_thread()?;
        // Ahead of the graph, as a graph's own copies wait for those queued on the copy engine.
        for (to, values) in &graph.held.uploads {
            let mut to = *to;
            for piece in graph.held.values[values.clone()].chunks(INLINE_PIECE) {
                // SAFETY: the capture's work holds the memory at `to`, of as many bytes.
                unsafe { result::memcpy_htod_async(to, piece, stream.cu_stream()) }?;
                to += piece.len() as u64;
            }
        }
        // SAFETY: the graph is live, its memory held until its launch is done.
        unsafe { sys::cuGraphLaunch(exec.0, stream.cu_stream()) }.result()?;
        match &graph.launched {
            Some(launched) => launched.record(&self.stream)?,
            None => graph.launched = Some(self.stream.record(LANDED)?),
        }
        graph.give_freed();
        Ok(())
    }

    /// Runs `side`, then `main`; in a capture, the work each queues runs at once, both after the
    /// work queued before, and the work queued after waits for both.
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

    /// Runs `work`; in a capture, the work it queues runs beside the work queued from now on, both
    /// after the work queued before, until [`Beside::join`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot order the work, and `work`'s own errors.
    pub fn fork<T>(
        &self,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<Beside<'_, T>, GpuError> {
        let start = self.dependencies()?;
        let mut beside = Beside {
            gpu: start.is_some().then_some(self),
            end: Vec::new(),
            value: None,
        };
        if start.is_some() {
            // Either work may still read memory the other frees, until both are done.
            self.spare().set_aside();
        }
        beside.value = Some(work()?);
        if let Some(start) = start {
            beside.end = self.dependencies()?.unwrap_or_default();
            self.depend_on(&start, CU_STREAM_SET_CAPTURE_DEPENDENCIES)?;
        }
        Ok(beside)
    }

    /// The nodes the stream's next captured work depends on, while the stream captures.
    fn dependencies(&self) -> Result<Option<Vec<sys::CUgraphNode>>, GpuError> {
        let Some(stream) = self.stream.cuda() else {
            return Ok(None);
        };
        let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let (mut nodes, mut count) = (ptr::null(), 0);
        // SAFETY: the driver writes the stream's status and, while it captures, where its
        // dependencies lie, until the next call on the stream.
        let found = unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                stream.cu_stream(),
                &raw mut status,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut nodes,
                ptr::null_mut(),
                &raw mut count,
            )
        };
        found.result()?;
        if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE {
            return Ok(None);
        }
        if count == 0 {
            return Ok(Some(Vec::new()));
        }
        // SAFETY: the driver gave `count` nodes at `nodes`.
        Ok(Some(
            unsafe { slice::from_raw_parts(nodes, count) }.to_vec(),
        ))
    }

    /// Sets the dependencies of the stream's next captured work to `nodes`, or adds `nodes` to
    /// them, as `how` says.
    fn depend_on(
        &self,
        nodes: &[sys::CUgraphNode],
        how: CUstreamUpdateCaptureDependencies_flags,
    ) -> Result<(), GpuError> {
        let at = if nodes.is_empty() {
            ptr::null_mut()
        } else {
            nodes.as_ptr().cast_mut()
        };
        let stream = self.cuda_stream()?;
        // SAFETY: the nodes are of the stream's capture; the driver reads `nodes.len()` of them.
        let updated = unsafe {
            sys::cuStreamUpdateCaptureDependencies_v2(
                stream.cu_stream(),
                at,
                ptr::null(),
                nodes.len(),
                how as u32,
            )
        };
        Ok(updated.result()?)
    }

    /// What the running capture holds, while one runs.
    pub(super) fn capturing(&self) -> MutexGuard<'_, Option<Held>> {
        (self.capture.held.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a capture runs.
    pub(super) fn is_capturing(&self) -> bool {
        self.capturing().is_some()
    }

    fn spare(&self) -> MutexGuard<'_, Spare> {
        self.spare.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
