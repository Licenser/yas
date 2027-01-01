//! Work captured from a stream into CUDA's graphs.

use super::{Event, Queue};
use crate::gpu::GpuError;
use crate::gpu::graph::{After, Node};
use cudarc::driver::DriverError;
use cudarc::driver::sys::CUstreamUpdateCaptureDependencies_flags::{
    CU_STREAM_ADD_CAPTURE_DEPENDENCIES, CU_STREAM_SET_CAPTURE_DEPENDENCIES,
};
use cudarc::driver::sys::{self, CUstreamCaptureMode, CUstreamCaptureStatus};
use std::{mem, ptr, slice};

/// An executable graph, destroyed when dropped.
pub(crate) struct Exec(sys::CUgraphExec);

// SAFETY: the driver takes an executable graph from any thread; its owner uses it from one at a time.
unsafe impl Send for Exec {}

impl Drop for Exec {
    fn drop(&mut self) {
        // SAFETY: the graph is this one's, used no more.
        unsafe { sys::cuGraphExecDestroy(self.0) };
    }
}

impl Exec {
    /// The graph that runs the work of `captured`.
    pub(crate) fn of(captured: &Captured) -> Result<Self, DriverError> {
        let mut exec = ptr::null_mut();
        // SAFETY: the driver writes the executable graph of the live `captured` to `exec`.
        unsafe { sys::cuGraphInstantiateWithFlags(&raw mut exec, captured.0, 0) }.result()?;
        Ok(Self(exec))
    }

    /// Makes it run the work of `captured`, where the driver can; whether it could.
    pub(crate) fn update(&self, captured: &Captured) -> Result<bool, DriverError> {
        // SAFETY: the driver fills in the result, all of whose fields may be zero.
        let mut result: sys::CUgraphExecUpdateResultInfo = unsafe { mem::zeroed() };
        // SAFETY: both graphs are live.
        match unsafe { sys::cuGraphExecUpdate_v2(self.0, captured.0, &raw mut result) } {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE => Ok(false),
            error => Err(DriverError(error)),
        }
    }
}

/// A graph a capture made, destroyed when dropped.
pub(crate) struct Captured(pub(in crate::gpu) sys::CUgraph);

impl Captured {
    /// How many pieces of work it holds.
    pub(crate) fn nodes(&self) -> Result<usize, DriverError> {
        let mut nodes = 0;
        // SAFETY: without a place for the nodes of the live graph the driver writes their number alone.
        unsafe { sys::cuGraphGetNodes(self.0, ptr::null_mut(), &raw mut nodes) }.result()?;
        Ok(nodes)
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the graph is this one's, used no more.
            unsafe { sys::cuGraphDestroy(self.0) };
        }
    }
}

impl Queue {
    /// Runs `work` while the stream captures, giving its value and what it queued.
    pub(crate) fn captured<R>(
        &self,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, Captured), GpuError> {
        // Relaxed, as memory for the capture's buffers and uploads comes from outside it.
        (self.0).begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let value = work();
        let mut graph = ptr::null_mut();
        // SAFETY: the stream captures; the driver writes what it captured to `graph`.
        let ended = unsafe { sys::cuStreamEndCapture(self.0.cu_stream(), &raw mut graph) };
        let captured = Captured(graph);
        let value = value?;
        ended.result()?;
        Ok((value, captured))
    }

    /// Sends the GPU what an update of `exec` changed, which its next launch would send otherwise.
    pub(crate) fn send_changes(&self, exec: &Exec) -> Result<(), DriverError> {
        // SAFETY: the graph and the stream are live.
        unsafe { sys::cuGraphUpload(exec.0, self.0.cu_stream()) }.result()
    }

    /// Queues the work of `exec`.
    ///
    /// # Safety
    ///
    /// The memory its work uses stays until the launch is done.
    pub(crate) unsafe fn launch(&self, exec: &Exec) -> Result<(), DriverError> {
        // SAFETY: the graph is live, and its memory as the caller ensures.
        unsafe { sys::cuGraphLaunch(exec.0, self.0.cu_stream()) }.result()
    }

    /// Records `event` as a node of the running capture, for the host to wait on at each launch.
    pub(crate) fn record_captured(&self, event: &Event) -> Result<(), DriverError> {
        let external = sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as u32;
        let (event, stream) = (event.0.cu_event(), self.0.cu_stream());
        // SAFETY: both are live.
        unsafe { sys::cuEventRecordWithFlags(event, stream, external) }.result()
    }

    /// The nodes the stream's next captured work depends on, while the stream captures.
    pub(crate) fn dependencies(&self) -> Result<Option<Vec<Node>>, DriverError> {
        let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let (mut nodes, mut count) = (ptr::null(), 0);
        // SAFETY: the driver writes the stream's status and, while it captures, where its
        // dependencies lie, until the next call on the stream.
        let found = unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                self.0.cu_stream(),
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
            unsafe { slice::from_raw_parts(nodes.cast::<Node>(), count) }.to_vec(),
        ))
    }

    /// Makes the stream's next captured work depend on `nodes`, as `after` says.
    pub(in crate::gpu) fn depend_on(
        &self,
        nodes: &[Node],
        after: After,
    ) -> Result<(), DriverError> {
        let at = if nodes.is_empty() {
            ptr::null_mut()
        } else {
            nodes.as_ptr().cast_mut().cast()
        };
        let how = match after {
            After::These => CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            After::TheseToo => CU_STREAM_ADD_CAPTURE_DEPENDENCIES,
        };
        // SAFETY: the nodes are of the stream's capture; the driver reads `nodes.len()` of them.
        let updated = unsafe {
            sys::cuStreamUpdateCaptureDependencies_v2(
                self.0.cu_stream(),
                at,
                ptr::null(),
                nodes.len(),
                how as u32,
            )
        };
        updated.result()
    }
}
