//! What the general code holds of a GPU's memory, queues and kernels: the same handles whatever API
//! runs the GPU, each a variant for that API.

use super::GpuError;
use cudarc::driver::sys::{CU_MEMHOSTALLOC_PORTABLE, CUevent_flags};
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceRepr, LaunchArgs, LaunchConfig, PinnedHostSlice, PushKernelArg, SyncOnDrop,
    ValidAsZeroBits, result,
};
use std::ops::RangeBounds;
use std::sync::Arc;

/// Values in a GPU's memory, freed when dropped.
#[derive(Debug)]
pub struct Slice<T>(SliceOf<T>);

#[derive(Debug)]
enum SliceOf<T> {
    Cuda(CudaSlice<T>),
}

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub struct View<'a, T>(ViewOf<'a, T>);

#[derive(Debug)]
enum ViewOf<'a, T> {
    Cuda(CudaView<'a, T>),
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub struct ViewMut<'a, T>(ViewMutOf<'a, T>);

#[derive(Debug)]
enum ViewMutOf<'a, T> {
    Cuda(CudaViewMut<'a, T>),
}

/// A queue of a GPU, which runs its work in order.
#[derive(Clone, Debug)]
pub struct Queue(QueueOf);

#[derive(Clone, Debug)]
enum QueueOf {
    Cuda(Arc<CudaStream>),
}

impl Queue {
    pub(super) fn of_cuda(stream: Arc<CudaStream>) -> Self {
        Self(QueueOf::Cuda(stream))
    }

    pub(super) fn cuda(&self) -> &Arc<CudaStream> {
        match &self.0 {
            QueueOf::Cuda(stream) => stream,
        }
    }

    /// Whether `other` is this queue.
    pub(super) fn is(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (QueueOf::Cuda(stream), QueueOf::Cuda(other)) => Arc::ptr_eq(stream, other),
        }
    }

    /// Makes the queue's device current on this thread.
    pub(super) fn bind(&self) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.context().bind_to_thread()?),
        }
    }

    /// `len` values of memory for the queue's work.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(super) unsafe fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<Slice<T>, GpuError> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => Ok(Slice::of_cuda(unsafe { stream.alloc(len) }?)),
        }
    }

    /// `len` zeros, in memory for the queue's work.
    pub(super) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Slice::of_cuda(stream.alloc_zeros(len)?)),
        }
    }

    /// The `len` values at `at`, as a slice of the queue's that frees them when dropped.
    ///
    /// # Safety
    ///
    /// `at` holds `len` values, allocated on the queue's device and owned by none else.
    pub(super) unsafe fn upgrade<T>(&self, at: u64, len: usize) -> Slice<T> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => Slice::of_cuda(unsafe { stream.upgrade_device_ptr(at, len) }),
        }
    }

    /// Queues a copy of `from` into `to`.
    pub(super) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.memcpy_htod(from, to.cuda_mut())?),
        }
    }

    /// Queues a copy of `bytes` to the GPU memory at `to`.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes, and `bytes` stay as they are until the queue copied them.
    pub(super) unsafe fn upload_raw(&self, to: u64, bytes: &[u8]) -> Result<(), GpuError> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => {
                Ok(unsafe { result::memcpy_htod_async(to, bytes, stream.cu_stream()) }?)
            }
        }
    }

    /// Queues a copy of the GPU memory at `from` into `to`.
    ///
    /// # Safety
    ///
    /// `from` holds as many bytes as `to`, which stays until the queue copied them.
    pub(super) unsafe fn download_raw(&self, to: &mut [u8], from: u64) -> Result<(), GpuError> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => {
                Ok(unsafe { result::memcpy_dtoh_async(to, from, stream.cu_stream()) }?)
            }
        }
    }

    /// Queues a copy of `from` into `to`, of as many values.
    pub(super) fn copy<T>(
        &self,
        from: &View<'_, T>,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.memcpy_dtod(from.cuda(), to.cuda_mut())?),
        }
    }

    /// The values of `from`, once the queue's work before is done.
    pub(super) fn download<T: DeviceRepr>(&self, from: &View<'_, T>) -> Result<Vec<T>, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.clone_dtoh(from.cuda())?),
        }
    }

    /// Queues the zeroing of `to`.
    pub(super) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.memset_zeros(to.cuda_mut())?),
        }
    }

    /// Queues the setting of the `bytes` bytes at `at` to `byte`.
    ///
    /// # Safety
    ///
    /// `at` holds as many bytes.
    #[cfg(test)]
    pub(super) unsafe fn fill_raw(&self, at: u64, byte: u8, bytes: usize) -> Result<(), GpuError> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => {
                Ok(unsafe { result::memset_d8_async(at, byte, bytes, stream.cu_stream()) }?)
            }
        }
    }

    /// Waits until the queue's work is done.
    pub(super) fn synchronize(&self) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.synchronize()?),
        }
    }

    /// A new event at the end of the queue's work.
    pub(super) fn record(&self, waits: Waits) -> Result<Event, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Event(EventOf::Cuda(
                stream.record_event(Some(waits.cuda()))?,
            ))),
        }
    }

    /// A new event, recorded later.
    pub(super) fn event(&self, waits: Waits) -> Result<Event, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Event(EventOf::Cuda(
                stream.context().new_event(Some(waits.cuda()))?,
            ))),
        }
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(super) fn join(&self, other: &Self) -> Result<(), GpuError> {
        match (&self.0, &other.0) {
            (QueueOf::Cuda(stream), QueueOf::Cuda(other)) => Ok(stream.join(other)?),
        }
    }

    /// `len` values of page-locked host memory, which every GPU copies directly.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(super) unsafe fn pinned<T: DeviceRepr>(&self, len: usize) -> Result<Host<T>, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => {
                let context = stream.context();
                // SAFETY: as the caller ensures.
                let memory =
                    unsafe { context.alloc_pinned_with_flags(len, CU_MEMHOSTALLOC_PORTABLE) }?;
                Ok(Host(HostOf::Cuda(memory)))
            }
        }
    }

    /// `len` bytes of page-locked host memory that the host writes and this GPU reads.
    ///
    /// # Safety
    ///
    /// The bytes are written before they are read.
    pub(super) unsafe fn staged(&self, len: usize) -> Result<Host<u8>, GpuError> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            QueueOf::Cuda(stream) => Ok(Host(HostOf::Cuda(unsafe {
                stream.context().alloc_pinned(len)
            }?))),
        }
    }
}

/// How the host waits for an event, and whether the event times the work.
#[derive(Clone, Copy, Debug)]
pub(super) enum Waits {
    /// Spinning; the event records when the GPU reaches it.
    Timed,
    /// Asleep.
    Asleep,
    /// Spinning, as soon as the GPU reaches it.
    Awake,
}

impl Waits {
    fn cuda(self) -> CUevent_flags {
        match self {
            Self::Timed => CUevent_flags::CU_EVENT_DEFAULT,
            Self::Asleep => CUevent_flags::CU_EVENT_BLOCKING_SYNC,
            Self::Awake => CUevent_flags::CU_EVENT_DISABLE_TIMING,
        }
    }
}

/// A point in a queue, which the GPU reaches once the work queued before it is done.
#[derive(Debug)]
pub(crate) struct Event(EventOf);

#[derive(Debug)]
enum EventOf {
    Cuda(CudaEvent),
}

impl Event {
    pub(super) fn cuda(&self) -> &CudaEvent {
        match &self.0 {
            EventOf::Cuda(event) => event,
        }
    }

    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), GpuError> {
        match &self.0 {
            EventOf::Cuda(event) => Ok(event.synchronize()?),
        }
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, GpuError> {
        match &self.0 {
            EventOf::Cuda(event) => Ok(event.try_is_complete()?),
        }
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, GpuError> {
        match (&self.0, &end.0) {
            (EventOf::Cuda(start), EventOf::Cuda(end)) => Ok(start.elapsed_ms(end)?),
        }
    }

    /// Moves it to the end of `queue`'s work.
    pub(super) fn record(&self, queue: &Queue) -> Result<(), GpuError> {
        match (&self.0, &queue.0) {
            (EventOf::Cuda(event), QueueOf::Cuda(stream)) => Ok(event.record(stream)?),
        }
    }
}

/// Page-locked host memory, which the GPUs copy directly.
#[derive(Debug)]
pub(crate) struct Host<T>(HostOf<T>);

#[derive(Debug)]
enum HostOf<T> {
    Cuda(PinnedHostSlice<T>),
}

impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    /// How many values it holds.
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            HostOf::Cuda(memory) => memory.len(),
        }
    }

    /// The values, once the copies queued on them are done.
    pub(crate) fn as_slice(&self) -> Result<&[T], GpuError> {
        match &self.0 {
            HostOf::Cuda(memory) => Ok(memory.as_slice()?),
        }
    }

    /// The values, to write, once the copies queued on them are done.
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], GpuError> {
        match &mut self.0 {
            HostOf::Cuda(memory) => Ok(memory.as_mut_slice()?),
        }
    }

    /// Where the values start, for the GPU to write them, once the copies queued on them are done.
    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, GpuError> {
        match &mut self.0 {
            HostOf::Cuda(memory) => Ok(memory.as_mut_ptr()?),
        }
    }
}

/// Orders a queue's later work after a use of memory by its address, once dropped.
#[derive(Debug)]
#[must_use]
pub struct Access<'a> {
    _held: AccessOf<'a>,
}

#[derive(Debug)]
enum AccessOf<'a> {
    Cuda { _sync: SyncOnDrop<'a> },
}

impl<T> Slice<T> {
    pub(crate) fn of_cuda(slice: CudaSlice<T>) -> Self {
        Self(SliceOf::Cuda(slice))
    }

    /// How many values it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            SliceOf::Cuda(slice) => slice.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range`, to read.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        match &self.0 {
            SliceOf::Cuda(slice) => View(ViewOf::Cuda(slice.slice(range))),
        }
    }

    /// The values in `range`, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => ViewMut(ViewMutOf::Cuda(slice.slice_mut(range))),
        }
    }

    /// The values before `mid` and those from it on, to write.
    pub fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        match &mut self.0 {
            SliceOf::Cuda(slice) => {
                let (low, high) = slice.split_at_mut(mid);
                (
                    ViewMut(ViewMutOf::Cuda(low)),
                    ViewMut(ViewMutOf::Cuda(high)),
                )
            }
        }
    }

    /// The queue the memory belongs to.
    #[must_use]
    pub fn queue(&self) -> Queue {
        match &self.0 {
            SliceOf::Cuda(slice) => Queue(QueueOf::Cuda(Arc::clone(slice.stream()))),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        match (&self.0, &queue.0) {
            (SliceOf::Cuda(slice), QueueOf::Cuda(stream)) => {
                let (at, sync) = slice.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        match (&mut self.0, &queue.0) {
            (SliceOf::Cuda(slice), QueueOf::Cuda(stream)) => {
                let (at, sync) = slice.device_ptr_mut(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values, copied to the host once the work queued on them is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or the work before it fails.
    pub fn to_vec(&self) -> Result<Vec<T>, GpuError>
    where
        T: DeviceRepr,
    {
        match &self.0 {
            SliceOf::Cuda(slice) => Ok(slice.stream().clone_dtoh(slice)?),
        }
    }

    /// The CUDA memory, of a slice of a CUDA GPU.
    pub(super) fn cuda(&self) -> &CudaSlice<T> {
        match &self.0 {
            SliceOf::Cuda(slice) => slice,
        }
    }

    pub(super) fn cuda_mut(&mut self) -> &mut CudaSlice<T> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => slice,
        }
    }

    /// The memory's address, which stays allocated until a queue's `upgrade` takes it back.
    pub(super) fn leak(self) -> u64 {
        match self.0 {
            SliceOf::Cuda(slice) => slice.leak(),
        }
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    /// A copy in memory of its own, queued behind the work on the slice.
    fn clone(&self) -> Self {
        match &self.0 {
            SliceOf::Cuda(slice) => Self(SliceOf::Cuda(slice.clone())),
        }
    }
}

impl<'a, T> View<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewOf::Cuda(view) => view.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range` of the view.
    #[must_use]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        match &self.0 {
            ViewOf::Cuda(view) => Self(ViewOf::Cuda(view.slice(range))),
        }
    }

    /// The first `len` values of type `S` its bytes hold, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// The bytes are valid values of `S`.
    #[must_use]
    pub unsafe fn transmute<S>(&self, len: usize) -> Option<View<'a, S>> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            ViewOf::Cuda(view) => unsafe { view.transmute(len) }.map(|v| View(ViewOf::Cuda(v))),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&self.0, &queue.0) {
            (ViewOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    pub(super) fn cuda(&self) -> &CudaView<'a, T> {
        match &self.0 {
            ViewOf::Cuda(view) => view,
        }
    }
}

impl<'a, T> ViewMut<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewMutOf::Cuda(view) => view.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range` of the view, to read.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        match &self.0 {
            ViewMutOf::Cuda(view) => View(ViewOf::Cuda(view.slice(range))),
        }
    }

    /// The first `len` values of type `S` its bytes hold, to write, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// Any bytes written are valid values of `T`.
    pub unsafe fn transmute_mut<S>(&mut self, len: usize) -> Option<ViewMut<'_, S>> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            ViewMutOf::Cuda(view) => {
                unsafe { view.transmute_mut(len) }.map(|v| ViewMut(ViewMutOf::Cuda(v)))
            }
        }
    }

    /// All its values, to read.
    #[must_use]
    pub fn as_view(&self) -> View<'_, T> {
        match &self.0 {
            ViewMutOf::Cuda(view) => View(ViewOf::Cuda(view.as_view())),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&self.0, &queue.0) {
            (ViewMutOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values in `range` of the view, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => ViewMut(ViewMutOf::Cuda(view.slice_mut(range))),
        }
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&mut self.0, &queue.0) {
            (ViewMutOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr_mut(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    pub(super) fn cuda_mut(&mut self) -> &mut CudaViewMut<'a, T> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => view,
        }
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function(FunctionOf);

#[derive(Clone, Debug)]
enum FunctionOf {
    Cuda(CudaFunction),
}

impl Function {
    pub(crate) fn of_cuda(function: CudaFunction) -> Self {
        Self(FunctionOf::Cuda(function))
    }
}

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) struct Launch<'a>(LaunchOf<'a>);

enum LaunchOf<'a> {
    Cuda(LaunchArgs<'a>),
}

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(super) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        match (&queue.0, &function.0) {
            (QueueOf::Cuda(stream), FunctionOf::Cuda(function)) => {
                Self(LaunchOf::Cuda(stream.launch_builder(function)))
            }
        }
    }

    /// Adds `arg` as the kernel's next argument.
    pub(crate) fn arg(&mut self, arg: impl Arg<'a>) -> &mut Self {
        arg.push(self);
        self
    }

    /// Queues the kernel on `config`'s grid, all its blocks running at once, as grid-wide barriers
    /// need.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch or run all blocks at once.
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), GpuError> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            LaunchOf::Cuda(args) => unsafe { args.launch_cooperative(config) }?,
        };
        Ok(())
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), GpuError> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            LaunchOf::Cuda(args) => unsafe { args.launch(config) }?,
        };
        Ok(())
    }
}

/// What a [`Launch`] takes as an argument: memory or a plain value.
pub(crate) trait Arg<'a> {
    fn push(self, launch: &mut Launch<'a>);
}

impl<'a, 'b: 'a, T: DeviceRepr> Arg<'a> for &'b T {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self),
        };
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda()),
        };
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b mut Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda_mut()),
        };
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b View<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda()),
        };
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b mut ViewMut<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda_mut()),
        };
    }
}
