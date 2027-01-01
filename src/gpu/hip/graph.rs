//! Work captured from a stream into HIP's graphs.

use super::api::{Code, Handle, HipError, hip};
use super::{Event, Queue};
use crate::gpu::GpuError;
use crate::gpu::graph::{After, Node};
use std::{ptr, slice};

/// An executable graph, destroyed when dropped.
pub(crate) struct Exec(Handle);

// SAFETY: HIP takes an executable graph from any thread; its owner uses it from one at a time.
unsafe impl Send for Exec {}

impl Drop for Exec {
    fn drop(&mut self) {
        // SAFETY: the graph is this one's, used no more.
        unsafe { hip!(hipGraphExecDestroy(self.0)) }.ok();
    }
}

impl Exec {
    /// The graph that runs the work of `captured`.
    pub(crate) fn of(captured: &Captured) -> Result<Self, HipError> {
        let mut exec = ptr::null_mut();
        // SAFETY: HIP writes the executable graph of the live `captured` to `exec`.
        unsafe { hip!(hipGraphInstantiateWithFlags(&raw mut exec, captured.0, 0)) }?;
        Ok(Self(exec))
    }

    /// Makes it run the work of `captured`, where HIP can; whether it could.
    pub(crate) fn update(&self, captured: &Captured) -> Result<bool, HipError> {
        let (mut node, mut result) = (ptr::null_mut(), 0);
        // SAFETY: both graphs are live; HIP writes why it could not to `node` and `result`.
        match unsafe {
            hip!(hipGraphExecUpdate(
                self.0,
                captured.0,
                &raw mut node,
                &raw mut result
            ))
        } {
            Ok(()) => Ok(true),
            Err(HipError { code, .. }) if code == Code::GRAPH_EXEC_UPDATE_FAILURE => Ok(false),
            Err(error) => Err(error),
        }
    }
}

/// A graph a capture made, destroyed when dropped.
pub(crate) struct Captured(Handle);

impl Captured {
    /// How many pieces of work it holds.
    pub(crate) fn nodes(&self) -> Result<usize, HipError> {
        let mut nodes = 0;
        // SAFETY: without a place for the nodes of the live graph HIP writes their number alone.
        unsafe { hip!(hipGraphGetNodes(self.0, ptr::null_mut(), &raw mut nodes)) }?;
        Ok(nodes)
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the graph is this one's, used no more.
            unsafe { hip!(hipGraphDestroy(self.0)) }.ok();
        }
    }
}

impl Queue {
    /// Runs `work` while the stream captures, giving its value and what it queued.
    pub(crate) fn captured<R>(
        &self,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, Captured), GpuError> {
        /// `hipStreamCaptureModeRelaxed`, as memory for the capture's buffers and uploads comes from outside it.
        const RELAXED: i32 = 2;
        let stream = self.own().at();
        self.bind()?;
        // SAFETY: the stream is live.
        unsafe { hip!(hipStreamBeginCapture(stream, RELAXED)) }?;
        let value = work();
        let mut graph = ptr::null_mut();
        // SAFETY: the stream captures; HIP writes what it captured to `graph`.
        let ended = unsafe { hip!(hipStreamEndCapture(stream, &raw mut graph)) };
        let captured = Captured(graph);
        let value = value?;
        ended?;
        Ok((value, captured))
    }

    /// Queues the work of `exec`.
    ///
    /// # Safety
    ///
    /// The memory its work uses stays until the launch is done.
    pub(crate) unsafe fn launch(&self, exec: &Exec) -> Result<(), HipError> {
        self.bind()?;
        // SAFETY: the graph is live, and its memory as the caller ensures.
        unsafe { hip!(hipGraphLaunch(exec.0, self.own().at())) }
    }

    /// Records `event` as a node of the running capture, for the host to wait on at each launch.
    pub(crate) fn record_captured(&self, event: &Event) -> Result<(), HipError> {
        /// `hipEventRecordExternal`.
        const EXTERNAL: u32 = 1;
        // SAFETY: both are live.
        unsafe {
            hip!(hipEventRecordWithFlags(
                event.at(),
                self.own().at(),
                EXTERNAL
            ))
        }
    }

    /// The nodes the stream's next captured work depends on, while the stream captures.
    pub(crate) fn dependencies(&self) -> Result<Option<Vec<Node>>, HipError> {
        /// `hipStreamCaptureStatusActive`.
        const ACTIVE: i32 = 1;
        let mut status = 0;
        let (mut nodes, mut count) = (ptr::null(), 0);
        // SAFETY: HIP writes the stream's status and, while it captures, where its dependencies lie, until the next
        // call on the stream.
        unsafe {
            hip!(hipStreamGetCaptureInfo_v2(
                self.own().at(),
                &raw mut status,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut nodes,
                &raw mut count,
            ))
        }?;
        if status != ACTIVE {
            return Ok(None);
        }
        if count == 0 {
            return Ok(Some(Vec::new()));
        }
        // SAFETY: HIP gave `count` nodes at `nodes`.
        Ok(Some(
            unsafe { slice::from_raw_parts(nodes.cast::<Node>(), count) }.to_vec(),
        ))
    }

    /// Makes the stream's next captured work depend on `nodes`, as `after` says.
    pub(in crate::gpu) fn depend_on(&self, nodes: &[Node], after: After) -> Result<(), HipError> {
        let at = if nodes.is_empty() {
            ptr::null()
        } else {
            nodes.as_ptr()
        };
        // `hipStreamSetCaptureDependencies` and `hipStreamAddCaptureDependencies`.
        let how = match after {
            After::These => 1,
            After::TheseToo => 0,
        };
        let stream = self.own().at();
        // SAFETY: the nodes are of the stream's capture; HIP reads `nodes.len()` of them.
        unsafe {
            hip!(hipStreamUpdateCaptureDependencies(
                stream,
                at,
                nodes.len(),
                how
            ))
        }
    }
}
