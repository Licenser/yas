//! Work captured from a GPU's stream into a graph, which the GPU runs as one launch, without the gap
//! each kernel launched alone leaves after the one before.

#[cfg(test)]
mod tests;

use crate::gpu::{Freed, Gpu, GpuError, LANDED, Spare};
use crate::probes;
use cudarc::driver::sys::CUstreamUpdateCaptureDependencies_flags::{
    self, CU_STREAM_ADD_CAPTURE_DEPENDENCIES, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
};
use cudarc::driver::sys::{self, CUstreamCaptureMode, CUstreamCaptureStatus};
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DriverError, PinnedHostSlice};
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
    launched: Option<CudaEvent>,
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
    /// What the copies of the running capture read and record, while one runs.
    held: Mutex<Option<Held>>,
    /// A stream that allocates the memory a capture's work uses, outside the capture.
    pub(super) allocating: Arc<CudaStream>,
    /// Whether work may be captured, for tests to compare work captured and queued.
    #[cfg(test)]
    on: AtomicBool,
}

impl Capture {
    pub(super) fn new(context: &Arc<CudaContext>) -> Result<Self, DriverError> {
        Ok(Self {
            held: Mutex::default(),
            allocating: context.new_stream()?,
            #[cfg(test)]
            on: AtomicBool::new(true),
        })
    }
}

/// What the copies of a graph read and record, filled anew by each capture.
#[derive(Default)]
pub(super) struct Held {
    /// Page-locked memory holding the values the graph uploads, back to back.
    uploads: Option<PinnedHostSlice<u8>>,
    /// Bytes of `uploads` the capture has filled.
    filled: usize,
    /// Memory of uploads an earlier part of the capture filled before `uploads` grew.
    outgrown: Vec<PinnedHostSlice<u8>>,
    /// The events the graph's downloads record, in the order captured.
    events: Vec<Arc<CudaEvent>>,
    /// Events of `events` the capture has recorded.
    recorded: usize,
}

/// Where each upload of a capture starts in its memory: a multiple of the largest value's size.
const UPLOAD_ALIGN: usize = 16;

/// The least page-locked memory a graph's uploads take.
const UPLOADS: usize = 16 << 10;

impl Held {
    /// Empties it for a new capture, once the graph's launches are done.
    fn restart(&mut self) {
        self.filled = 0;
        self.recorded = 0;
        self.outgrown.clear();
    }

    /// `bytes` copied into the page-locked memory of the uploads, which stays as long as the graph.
    pub(super) fn staged(
        &mut self,
        context: &Arc<CudaContext>,
        bytes: &[u8],
    ) -> Result<&[u8], GpuError> {
        let start = self.filled.next_multiple_of(UPLOAD_ALIGN);
        let room = self.uploads.as_ref().map_or(0, PinnedHostSlice::len);
        let start = if start + bytes.len() <= room {
            start
        } else {
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
            let len = (2 * room).max(bytes.len()).max(UPLOADS);
            // SAFETY: each upload writes its bytes before the graph copies them.
            let grown = unsafe { context.alloc_pinned_with_flags::<u8>(len, flags) }?;
            self.outgrown.extend(self.uploads.replace(grown));
            0
        };
        let memory = self.uploads.as_mut().expect("grown above");
        let to = &mut memory.as_mut_slice()?[start..start + bytes.len()];
        to.copy_from_slice(bytes);
        self.filled = start + bytes.len();
        Ok(to)
    }

    /// The event the next download of the capture records, the same at each capture.
    pub(super) fn event(&mut self, context: &Arc<CudaContext>) -> Result<Arc<CudaEvent>, GpuError> {
        if self.recorded == self.events.len() {
            self.events.push(Arc::new(context.new_event(LANDED)?));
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

impl Gpu {
    /// Whether work may be captured: not while a tracer times the work on the GPU.
    #[must_use]
    pub fn captures(&self) -> bool {
        #[cfg(test)]
        if !self.capture.on.load(Ordering::Relaxed) {
            return false;
        }
        !probes::gpu_timing()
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
        let context = self.stream.context();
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
        (self.stream).begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let value = work();
        let mut graph = ptr::null_mut();
        // SAFETY: the stream captures; the driver writes what it captured to `graph`.
        let ended = unsafe { sys::cuStreamEndCapture(self.stream.cu_stream(), &raw mut graph) };
        let captured = Captured(graph);
        let value = value?;
        ended.result()?;
        Ok((value, captured))
    }

    /// Queues the work `graph` captured last.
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
        self.stream.context().bind_to_thread()?;
        // SAFETY: the graph is live, its memory held until its launch is done.
        unsafe { sys::cuGraphLaunch(exec.0, self.stream.cu_stream()) }.result()?;
        match &graph.launched {
            Some(launched) => launched.record(&self.stream)?,
            None => graph.launched = Some(self.stream.record_event(LANDED)?),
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
        let Some(start) = self.dependencies()? else {
            return Ok((side()?, main()?));
        };
        // Each may still read memory the other frees, until both are done.
        self.spare().set_aside();
        let both = (|| {
            let side = side()?;
            let end = self.dependencies()?.unwrap_or_default();
            self.depend_on(&start, CU_STREAM_SET_CAPTURE_DEPENDENCIES)?;
            let main = main()?;
            let after_main = self.dependencies()?.unwrap_or_default();
            let joining: Vec<_> = (end.into_iter())
                .filter(|node| !after_main.contains(node))
                .collect();
            self.depend_on(&joining, CU_STREAM_ADD_CAPTURE_DEPENDENCIES)?;
            Ok((side, main))
        })();
        self.spare().rejoin();
        both
    }

    /// The nodes the stream's next captured work depends on, while the stream captures.
    fn dependencies(&self) -> Result<Option<Vec<sys::CUgraphNode>>, GpuError> {
        let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let (mut nodes, mut count) = (ptr::null(), 0);
        // SAFETY: the driver writes the stream's status and, while it captures, where its
        // dependencies lie, until the next call on the stream.
        let found = unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                self.stream.cu_stream(),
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
        // SAFETY: the nodes are of the stream's capture; the driver reads `nodes.len()` of them.
        let updated = unsafe {
            sys::cuStreamUpdateCaptureDependencies_v2(
                self.stream.cu_stream(),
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
