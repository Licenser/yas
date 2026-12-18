//! What the general code holds of a GPU's memory, queues and kernels: the same handles whatever API
//! runs the GPU, each a variant for that API.

use super::opencl as cl;
use super::{DeviceRepr, GpuError, ValidAsZeroBits};
use cudarc::driver::sys::{CU_MEMHOSTALLOC_PORTABLE, CUevent_flags};
use cudarc::driver::{
    self, CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr,
    DevicePtrMut, LaunchArgs, PinnedHostSlice, PushKernelArg, SyncOnDrop, result,
};
use std::alloc::{self, Layout};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Bound, RangeBounds};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::{Arc, Mutex, PoisonError};

/// A value as CUDA holds it: in the same bytes, with the traits its calls ask for.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
struct OnCuda<T>(T);

// SAFETY: laid out as `T`, which is laid out as the kernels declare it.
unsafe impl<T: DeviceRepr> driver::DeviceRepr for OnCuda<T> {}
// SAFETY: laid out as `T`, which zeroed memory holds.
unsafe impl<T: ValidAsZeroBits> driver::ValidAsZeroBits for OnCuda<T> {}

impl<T> OnCuda<T> {
    fn of(value: &T) -> &Self {
        // SAFETY: `OnCuda<T>` is laid out as `T`.
        unsafe { &*ptr::from_ref(value).cast() }
    }

    fn of_all(values: &[T]) -> &[Self] {
        // SAFETY: as above.
        unsafe { slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    fn values(held: &[Self]) -> &[T] {
        // SAFETY: as above.
        unsafe { slice::from_raw_parts(held.as_ptr().cast(), held.len()) }
    }

    fn values_mut(held: &mut [Self]) -> &mut [T] {
        // SAFETY: as above.
        unsafe { slice::from_raw_parts_mut(held.as_mut_ptr().cast(), held.len()) }
    }

    fn into_values(held: Vec<Self>) -> Vec<T> {
        let mut held = ManuallyDrop::new(held);
        // SAFETY: as above, and the vector it came from does not drop.
        unsafe { Vec::from_raw_parts(held.as_mut_ptr().cast(), held.len(), held.capacity()) }
    }
}

/// Values in a GPU's memory, freed when dropped.
#[derive(Debug)]
pub struct Slice<T>(SliceOf<T>);

#[derive(Debug)]
enum SliceOf<T> {
    Cuda(CudaSlice<OnCuda<T>>),
    OpenCl(ClSlice<T>),
}

/// Memory of an OpenCL device, freed once its queue is past the work queued before the drop.
#[derive(Debug)]
struct ClSlice<T> {
    at: u64,
    len: usize,
    queue: Arc<cl::Queue>,
    values: PhantomData<T>,
}

impl<T> Drop for ClSlice<T> {
    fn drop(&mut self) {
        let done = if let Ok(done) = self.queue.record() {
            vec![done]
        } else {
            self.queue.synchronize().ok();
            Vec::new()
        };
        (self.queue.context()).free(self.at, self.len * size_of::<T>(), done);
    }
}

/// The start and end of `range` within `len` values.
///
/// # Panics
///
/// When the range reaches past them.
fn bounds(range: &impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match range.start_bound() {
        Bound::Included(&at) => at,
        Bound::Excluded(&at) => at + 1,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&at) => at + 1,
        Bound::Excluded(&at) => at,
        Bound::Unbounded => len,
    };
    assert!(start <= end && end <= len, "{start}..{end} of {len} values");
    (start, end)
}

/// The address `offset` values of `T` past `at`.
fn past<T>(at: u64, offset: usize) -> u64 {
    at + (offset * size_of::<T>()) as u64
}

/// The address `at` as a pointer, for OpenCL's copies.
fn pointer(at: u64) -> *mut c_void {
    ptr::with_exposed_provenance_mut(usize::try_from(at).unwrap_or(0))
}

/// Makes `user`'s work from now on wait for `owner`'s so far, where the context tracks the use of
/// memory and they differ; gives `owner` back where it waited.
fn wait_for_owner<'a>(owner: &'a cl::Queue, user: &cl::Queue) -> Option<&'a cl::Queue> {
    if ptr::eq(owner, user) || !owner.tracks() {
        return None;
    }
    let reached = owner
        .record()
        .expect("a marker in the queue that owns the memory");
    user.wait(&[&reached])
        .expect("a wait in the queue that uses the memory");
    Some(owner)
}

/// Makes `owner`'s work from now on wait for `user`'s so far.
fn hand_back(owner: &cl::Queue, user: &cl::Queue) {
    let reached = user
        .record()
        .expect("a marker in the queue that used the memory");
    owner
        .wait(&[&reached])
        .expect("a wait in the queue that owns the memory");
}

/// What `work` queues on `user` with memory of `owners`, ordered after their work before and
/// before their work after.
fn tracked<R>(owners: &[&cl::Queue], user: &cl::Queue, work: impl FnOnce() -> R) -> R {
    let waited: Vec<&cl::Queue> = (owners.iter())
        .filter_map(|owner| wait_for_owner(owner, user))
        .collect();
    let done = work();
    for owner in waited {
        hand_back(owner, user);
    }
    done
}

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub struct View<'a, T>(ViewOf<'a, T>);

#[derive(Debug)]
enum ViewOf<'a, T> {
    Cuda(CudaView<'a, OnCuda<T>>),
    OpenCl(ClView<'a, T>),
}

/// A part of an OpenCL device's memory, to read.
#[derive(Debug)]
struct ClView<'a, T> {
    at: u64,
    len: usize,
    queue: &'a Arc<cl::Queue>,
    values: PhantomData<&'a [T]>,
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub struct ViewMut<'a, T>(ViewMutOf<'a, T>);

#[derive(Debug)]
enum ViewMutOf<'a, T> {
    Cuda(CudaViewMut<'a, OnCuda<T>>),
    OpenCl(ClViewMut<'a, T>),
}

/// A part of an OpenCL device's memory, to write.
#[derive(Debug)]
struct ClViewMut<'a, T> {
    at: u64,
    len: usize,
    queue: &'a Arc<cl::Queue>,
    values: PhantomData<&'a mut [T]>,
}

/// A queue of a GPU, which runs its work in order.
#[derive(Clone, Debug)]
pub struct Queue(QueueOf);

#[derive(Clone, Debug)]
enum QueueOf {
    Cuda(Arc<CudaStream>),
    OpenCl(Arc<cl::Queue>),
}

impl Queue {
    pub(super) fn of_cuda(stream: Arc<CudaStream>) -> Self {
        Self(QueueOf::Cuda(stream))
    }

    pub(super) fn of_opencl(queue: Arc<cl::Queue>) -> Self {
        Self(QueueOf::OpenCl(queue))
    }

    /// The CUDA stream, of a queue of a CUDA GPU.
    pub(super) fn cuda(&self) -> Option<&Arc<CudaStream>> {
        match &self.0 {
            QueueOf::Cuda(stream) => Some(stream),
            QueueOf::OpenCl(_) => None,
        }
    }

    /// Whether kernels on the queue reach its page-locked host memory at its address.
    pub(super) fn shares_host(&self) -> bool {
        match &self.0 {
            QueueOf::Cuda(_) => true,
            QueueOf::OpenCl(queue) => queue.context().shares_host(),
        }
    }

    /// The work-groups of `threads` threads of `function` that the queue's device runs at once,
    /// where its API counts them for the kernel.
    pub(super) fn resident_groups(&self, function: &Function, threads: u32) -> Option<u32> {
        match (&self.0, &function.0) {
            (QueueOf::Cuda(_), _) => None,
            (QueueOf::OpenCl(queue), FunctionOf::OpenCl(kernel)) => {
                let groups = queue.resident_groups(kernel, threads as usize)?;
                Some(u32::try_from(groups).unwrap_or(u32::MAX))
            }
            (QueueOf::OpenCl(_), FunctionOf::Cuda(_)) => {
                unreachable!("kernels and queues of one GPU run on one API")
            }
        }
    }

    /// Whether `other` is this queue.
    pub(super) fn is(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (QueueOf::Cuda(stream), QueueOf::Cuda(other)) => Arc::ptr_eq(stream, other),
            (QueueOf::OpenCl(queue), QueueOf::OpenCl(other)) => Arc::ptr_eq(queue, other),
            _ => false,
        }
    }

    /// Makes the queue's device current on this thread.
    pub(super) fn bind(&self) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.context().bind_to_thread()?),
            QueueOf::OpenCl(_) => Ok(()),
        }
    }

    /// `len` values of OpenCL device memory of the queue.
    fn opencl_alloc<T>(queue: &Arc<cl::Queue>, len: usize) -> Result<Slice<T>, GpuError> {
        let at = queue.context().alloc(len * size_of::<T>())?;
        Ok(Slice(SliceOf::OpenCl(ClSlice {
            at,
            len,
            queue: Arc::clone(queue),
            values: PhantomData,
        })))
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
            QueueOf::OpenCl(queue) => Self::opencl_alloc(queue, len),
        }
    }

    /// `len` zeros, in memory for the queue's work.
    pub(super) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Slice::of_cuda(stream.alloc_zeros(len)?)),
            QueueOf::OpenCl(queue) => {
                let mut slice = Self::opencl_alloc(queue, len)?;
                self.zero(&mut slice.slice_mut(..))?;
                Ok(slice)
            }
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
            QueueOf::OpenCl(queue) => Slice(SliceOf::OpenCl(ClSlice {
                at,
                len,
                queue: Arc::clone(queue),
                values: PhantomData,
            })),
        }
    }

    /// Queues a copy of `from` into `to`.
    pub(super) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.memcpy_htod(OnCuda::of_all(from), to.cuda_mut())?),
            QueueOf::OpenCl(queue) => {
                let to = to.opencl();
                assert!(
                    from.len() <= to.len,
                    "{} values into {}",
                    from.len(),
                    to.len
                );
                // SAFETY: plain values, read as bytes.
                let bytes =
                    unsafe { slice::from_raw_parts(from.as_ptr().cast(), size_of_val(from)) };
                // SAFETY: `to` holds as many bytes.
                let copy = || unsafe { queue.upload_owned(to.at, bytes.to_vec()) };
                Ok(tracked(&[to.queue], queue, copy)?)
            }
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
            // SAFETY: as above.
            QueueOf::OpenCl(queue) => Ok(unsafe {
                queue.copy_raw(pointer(to), bytes.as_ptr().cast(), bytes.len(), false)
            }?),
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
            // SAFETY: as above.
            QueueOf::OpenCl(queue) => Ok(unsafe {
                queue.copy_raw(to.as_mut_ptr().cast(), pointer(from), to.len(), false)
            }?),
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
            QueueOf::OpenCl(queue) => {
                let (from, to) = (from.opencl(), to.opencl());
                assert_eq!(from.len, to.len, "a copy between views of as many values");
                let bytes = from.len * size_of::<T>();
                // SAFETY: both hold `bytes` bytes of device memory.
                let copy =
                    || unsafe { queue.copy_raw(pointer(to.at), pointer(from.at), bytes, false) };
                Ok(tracked(&[from.queue, to.queue], queue, copy)?)
            }
        }
    }

    /// The values of `from`, once the queue's work before is done.
    pub(super) fn download<T: DeviceRepr>(&self, from: &View<'_, T>) -> Result<Vec<T>, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(OnCuda::into_values(stream.clone_dtoh(from.cuda())?)),
            QueueOf::OpenCl(queue) => {
                let from = from.opencl();
                let mut values: Vec<T> = Vec::with_capacity(from.len);
                let bytes = from.len * size_of::<T>();
                // SAFETY: the copy writes the `len` values whole before it returns.
                let copy = || unsafe {
                    queue.copy_raw(values.as_mut_ptr().cast(), pointer(from.at), bytes, true)
                };
                tracked(&[from.queue], queue, copy)?;
                // SAFETY: as above.
                unsafe { values.set_len(from.len) };
                Ok(values)
            }
        }
    }

    /// Queues the zeroing of `to`.
    pub(super) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.memset_zeros(to.cuda_mut())?),
            QueueOf::OpenCl(queue) => {
                let to = to.opencl();
                let bytes = to.len * size_of::<T>();
                let pattern: &[u8] = if bytes.is_multiple_of(4) {
                    &[0; 4]
                } else {
                    &[0]
                };
                // SAFETY: `to` holds `bytes` bytes, a whole number of patterns.
                let fill = || unsafe { queue.fill_raw(to.at, pattern, bytes) };
                Ok(tracked(&[to.queue], queue, fill)?)
            }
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
            // SAFETY: as above.
            QueueOf::OpenCl(queue) => Ok(unsafe { queue.fill_raw(at, &[byte], bytes) }?),
        }
    }

    /// Waits until the queue's work is done.
    pub(super) fn synchronize(&self) -> Result<(), GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(stream.synchronize()?),
            QueueOf::OpenCl(queue) => Ok(queue.synchronize()?),
        }
    }

    /// A new event at the end of the queue's work.
    pub(super) fn record(&self, waits: Waits) -> Result<Event, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Event(EventOf::Cuda(
                stream.record_event(Some(waits.cuda()))?,
            ))),
            QueueOf::OpenCl(queue) => Ok(Event(EventOf::OpenCl(Mutex::new(Some(Arc::new(
                queue.record()?,
            )))))),
        }
    }

    /// A new event, recorded later.
    pub(super) fn event(&self, waits: Waits) -> Result<Event, GpuError> {
        match &self.0 {
            QueueOf::Cuda(stream) => Ok(Event(EventOf::Cuda(
                stream.context().new_event(Some(waits.cuda()))?,
            ))),
            QueueOf::OpenCl(_) => Ok(Event(EventOf::OpenCl(Mutex::new(None)))),
        }
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(super) fn join(&self, other: &Self) -> Result<(), GpuError> {
        match (&self.0, &other.0) {
            (QueueOf::Cuda(stream), QueueOf::Cuda(other)) => Ok(stream.join(other)?),
            (QueueOf::OpenCl(queue), QueueOf::OpenCl(other)) => {
                Ok(queue.wait(&[&other.record()?])?)
            }
            _ => unreachable!("queues of one GPU run on one API"),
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
            QueueOf::OpenCl(queue) => Ok(Host(HostOf::OpenCl(ClHost::new(queue.context(), len)?))),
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
            QueueOf::OpenCl(queue) => Ok(Host(HostOf::OpenCl(ClHost::new(queue.context(), len)?))),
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
    /// The marker it was recorded as last, none before it is recorded.
    OpenCl(Mutex<Option<Arc<cl::Event>>>),
}

impl Event {
    /// The CUDA event, of an event of a CUDA GPU.
    pub(super) fn cuda(&self) -> Option<&CudaEvent> {
        match &self.0 {
            EventOf::Cuda(event) => Some(event),
            EventOf::OpenCl(_) => None,
        }
    }

    /// The marker it was recorded as last.
    fn marker(marker: &Mutex<Option<Arc<cl::Event>>>) -> Option<Arc<cl::Event>> {
        marker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), GpuError> {
        match &self.0 {
            EventOf::Cuda(event) => Ok(event.synchronize()?),
            EventOf::OpenCl(marker) => match Self::marker(marker) {
                Some(marker) => Ok(marker.synchronize()?),
                None => Ok(()),
            },
        }
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, GpuError> {
        match &self.0 {
            EventOf::Cuda(event) => Ok(event.try_is_complete()?),
            EventOf::OpenCl(marker) => match Self::marker(marker) {
                Some(marker) => Ok(marker.is_complete()?),
                None => Ok(true),
            },
        }
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, GpuError> {
        match (&self.0, &end.0) {
            (EventOf::Cuda(start), EventOf::Cuda(end)) => Ok(start.elapsed_ms(end)?),
            (EventOf::OpenCl(start), EventOf::OpenCl(end)) => {
                let reached = |marker| Self::marker(marker).map(|marker| marker.reached_ns());
                let (Some(start), Some(end)) = (reached(start), reached(end)) else {
                    return Ok(0.0);
                };
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "milliseconds as CUDA gives them"
                )]
                Ok(end?.saturating_sub(start?) as f32 / 1e6)
            }
            _ => unreachable!("events of one GPU run on one API"),
        }
    }

    /// Moves it to the end of `queue`'s work.
    pub(super) fn record(&self, queue: &Queue) -> Result<(), GpuError> {
        match (&self.0, &queue.0) {
            (EventOf::Cuda(event), QueueOf::Cuda(stream)) => Ok(event.record(stream)?),
            (EventOf::OpenCl(marker), QueueOf::OpenCl(queue)) => {
                let recorded = Arc::new(queue.record()?);
                *marker.lock().unwrap_or_else(PoisonError::into_inner) = Some(recorded);
                Ok(())
            }
            _ => unreachable!("events of one GPU run on one API"),
        }
    }
}

/// Page-locked host memory, which the GPUs copy directly.
#[derive(Debug)]
pub(crate) struct Host<T>(HostOf<T>);

#[derive(Debug)]
enum HostOf<T> {
    Cuda(PinnedHostSlice<OnCuda<T>>),
    OpenCl(ClHost<T>),
}

/// Host memory an OpenCL device copies: Intel's host allocation where the device has unified
/// shared memory, else memory of the process aligned to pages.
#[derive(Debug)]
struct ClHost<T> {
    at: NonNull<T>,
    len: usize,
    /// The context that allocated it, for Intel's host allocations.
    context: Option<Arc<cl::Context>>,
}

// SAFETY: the memory is owned, as a `Vec` would own it.
unsafe impl<T: Send> Send for ClHost<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for ClHost<T> {}

/// Bytes the host memory of OpenCL devices aligns to: a page.
const PAGE: usize = 4096;

impl<T> ClHost<T> {
    /// `len` values, unwritten.
    fn new(context: &Arc<cl::Context>, len: usize) -> Result<Self, GpuError> {
        let bytes = (len * size_of::<T>()).max(1);
        if let Some(at) = context.host_alloc(bytes) {
            let at = NonNull::new(at.cast()).ok_or(GpuError::NoDevice)?;
            return Ok(Self {
                at,
                len,
                context: Some(Arc::clone(context)),
            });
        }
        let layout = Layout::from_size_align(bytes, PAGE).map_err(|_| GpuError::Unlocked)?;
        // SAFETY: the layout is of at least one byte.
        let at = NonNull::new(unsafe { alloc::alloc(layout) }.cast()).ok_or(GpuError::Unlocked)?;
        Ok(Self {
            at,
            len,
            context: None,
        })
    }
}

impl<T> Drop for ClHost<T> {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            // SAFETY: the owners of host memory wait for the copies queued on it before it drops.
            unsafe { context.host_free(self.at.as_ptr().cast()) };
        } else {
            let bytes = (self.len * size_of::<T>()).max(1);
            let layout = Layout::from_size_align(bytes, PAGE).expect("the layout it was made with");
            // SAFETY: allocated with this layout in `ClHost::new`.
            unsafe { alloc::dealloc(self.at.as_ptr().cast(), layout) };
        }
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    /// How many values it holds.
    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            HostOf::Cuda(memory) => memory.len(),
            HostOf::OpenCl(memory) => memory.len,
        }
    }

    /// The values, once the copies queued on them are done.
    pub(crate) fn as_slice(&self) -> Result<&[T], GpuError> {
        match &self.0 {
            HostOf::Cuda(memory) => Ok(OnCuda::values(memory.as_slice()?)),
            // SAFETY: the memory holds `len` values, which its users write before they read.
            HostOf::OpenCl(memory) => {
                Ok(unsafe { slice::from_raw_parts(memory.at.as_ptr(), memory.len) })
            }
        }
    }

    /// The values, to write, once the copies queued on them are done.
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], GpuError> {
        match &mut self.0 {
            HostOf::Cuda(memory) => Ok(OnCuda::values_mut(memory.as_mut_slice()?)),
            // SAFETY: as above.
            HostOf::OpenCl(memory) => {
                Ok(unsafe { slice::from_raw_parts_mut(memory.at.as_ptr(), memory.len) })
            }
        }
    }

    /// Where the values start, for the GPU to write them, once the copies queued on them are done.
    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, GpuError> {
        match &mut self.0 {
            HostOf::Cuda(memory) => Ok(memory.as_mut_ptr()?.cast()),
            HostOf::OpenCl(memory) => Ok(memory.at.as_ptr()),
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
    OpenCl { _handover: Handover<'a> },
}

/// Makes the queue that owns memory wait, once dropped, for the work another queue queued on it.
#[derive(Debug)]
struct Handover<'a> {
    owner: Option<&'a cl::Queue>,
    user: &'a cl::Queue,
}

impl Drop for Handover<'_> {
    fn drop(&mut self) {
        if let Some(owner) = self.owner {
            hand_back(owner, self.user);
        }
    }
}

/// The access of `user` to memory of `owner`, at `at`.
fn opencl_access<'a>(at: u64, owner: &'a cl::Queue, user: &'a cl::Queue) -> (u64, Access<'a>) {
    let owner = wait_for_owner(owner, user);
    (
        at,
        Access {
            _held: AccessOf::OpenCl {
                _handover: Handover { owner, user },
            },
        },
    )
}

impl<T> Slice<T> {
    fn of_cuda(slice: CudaSlice<OnCuda<T>>) -> Self {
        Self(SliceOf::Cuda(slice))
    }

    /// How many values it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            SliceOf::Cuda(slice) => slice.len(),
            SliceOf::OpenCl(slice) => slice.len,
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
            SliceOf::OpenCl(slice) => {
                let (start, end) = bounds(&range, slice.len);
                View(ViewOf::OpenCl(ClView {
                    at: past::<T>(slice.at, start),
                    len: end - start,
                    queue: &slice.queue,
                    values: PhantomData,
                }))
            }
        }
    }

    /// The values in `range`, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => ViewMut(ViewMutOf::Cuda(slice.slice_mut(range))),
            SliceOf::OpenCl(slice) => {
                let (start, end) = bounds(&range, slice.len);
                ViewMut(ViewMutOf::OpenCl(ClViewMut {
                    at: past::<T>(slice.at, start),
                    len: end - start,
                    queue: &slice.queue,
                    values: PhantomData,
                }))
            }
        }
    }

    /// The values before `mid` and those from it on, to write.
    ///
    /// # Panics
    ///
    /// When `mid` is past the values.
    pub fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        match &mut self.0 {
            SliceOf::Cuda(slice) => {
                let (low, high) = slice.split_at_mut(mid);
                (
                    ViewMut(ViewMutOf::Cuda(low)),
                    ViewMut(ViewMutOf::Cuda(high)),
                )
            }
            SliceOf::OpenCl(slice) => {
                assert!(mid <= slice.len, "a split at {mid} of {} values", slice.len);
                let part = |at, len| {
                    ViewMut(ViewMutOf::OpenCl(ClViewMut {
                        at,
                        len,
                        queue: &slice.queue,
                        values: PhantomData,
                    }))
                };
                (
                    part(slice.at, mid),
                    part(past::<T>(slice.at, mid), slice.len - mid),
                )
            }
        }
    }

    /// The queue the memory belongs to.
    #[must_use]
    pub fn queue(&self) -> Queue {
        match &self.0 {
            SliceOf::Cuda(slice) => Queue(QueueOf::Cuda(Arc::clone(slice.stream()))),
            SliceOf::OpenCl(slice) => Queue(QueueOf::OpenCl(Arc::clone(&slice.queue))),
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
            (SliceOf::OpenCl(slice), QueueOf::OpenCl(user)) => {
                opencl_access(slice.at, &slice.queue, user)
            }
            _ => unreachable!("memory and queues of one GPU run on one API"),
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
            (SliceOf::OpenCl(slice), QueueOf::OpenCl(user)) => {
                opencl_access(slice.at, &slice.queue, user)
            }
            _ => unreachable!("memory and queues of one GPU run on one API"),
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
            SliceOf::Cuda(slice) => Ok(OnCuda::into_values(slice.stream().clone_dtoh(slice)?)),
            SliceOf::OpenCl(slice) => {
                let queue = Queue(QueueOf::OpenCl(Arc::clone(&slice.queue)));
                queue.download(&self.slice(..))
            }
        }
    }

    /// The CUDA memory, of a slice of a CUDA GPU.
    fn cuda(&self) -> &CudaSlice<OnCuda<T>> {
        match &self.0 {
            SliceOf::Cuda(slice) => slice,
            SliceOf::OpenCl(_) => unreachable!("CUDA memory of a CUDA GPU"),
        }
    }

    fn cuda_mut(&mut self) -> &mut CudaSlice<OnCuda<T>> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => slice,
            SliceOf::OpenCl(_) => unreachable!("CUDA memory of a CUDA GPU"),
        }
    }

    /// The memory's address, which stays allocated until a queue's `upgrade` takes it back.
    pub(super) fn leak(self) -> u64 {
        match self.0 {
            SliceOf::Cuda(slice) => slice.leak(),
            SliceOf::OpenCl(slice) => {
                let slice = ManuallyDrop::new(slice);
                // SAFETY: the queue is read once, out of a slice that does not drop.
                drop(unsafe { ptr::read(&raw const slice.queue) });
                slice.at
            }
        }
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    /// A copy in memory of its own, queued behind the work on the slice.
    fn clone(&self) -> Self {
        match &self.0 {
            SliceOf::Cuda(slice) => Self(SliceOf::Cuda(slice.clone())),
            SliceOf::OpenCl(slice) => {
                let queue = Queue(QueueOf::OpenCl(Arc::clone(&slice.queue)));
                // SAFETY: the copy writes every value before any work reads them.
                let mut copy = unsafe { queue.alloc::<T>(slice.len) }.expect("memory for a copy");
                queue
                    .copy(&self.slice(..), &mut copy.slice_mut(..))
                    .expect("a copy on the GPU");
                copy
            }
        }
    }
}

impl<'a, T> View<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewOf::Cuda(view) => view.len(),
            ViewOf::OpenCl(view) => view.len,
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
            ViewOf::OpenCl(view) => {
                let (start, end) = bounds(&range, view.len);
                Self(ViewOf::OpenCl(ClView {
                    at: past::<T>(view.at, start),
                    len: end - start,
                    queue: view.queue,
                    values: PhantomData,
                }))
            }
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
            ViewOf::OpenCl(view) => (len * size_of::<S>() <= view.len * size_of::<T>()).then_some(
                View(ViewOf::OpenCl(ClView {
                    at: view.at,
                    len,
                    queue: view.queue,
                    values: PhantomData,
                })),
            ),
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
            (ViewOf::OpenCl(view), QueueOf::OpenCl(user)) => {
                opencl_access(view.at, view.queue, user)
            }
            _ => unreachable!("memory and queues of one GPU run on one API"),
        }
    }

    fn cuda(&self) -> &CudaView<'a, OnCuda<T>> {
        match &self.0 {
            ViewOf::Cuda(view) => view,
            ViewOf::OpenCl(_) => unreachable!("CUDA memory of a CUDA GPU"),
        }
    }

    /// The OpenCL memory, of a view of an OpenCL device.
    fn opencl(&self) -> &ClView<'a, T> {
        match &self.0 {
            ViewOf::Cuda(_) => unreachable!("OpenCL memory of an OpenCL device"),
            ViewOf::OpenCl(view) => view,
        }
    }
}

impl<'a, T> ViewMut<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewMutOf::Cuda(view) => view.len(),
            ViewMutOf::OpenCl(view) => view.len,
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
            ViewMutOf::OpenCl(view) => {
                let (start, end) = bounds(&range, view.len);
                View(ViewOf::OpenCl(ClView {
                    at: past::<T>(view.at, start),
                    len: end - start,
                    queue: view.queue,
                    values: PhantomData,
                }))
            }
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
            ViewMutOf::OpenCl(view) => (len * size_of::<S>() <= view.len * size_of::<T>())
                .then_some(ViewMut(ViewMutOf::OpenCl(ClViewMut {
                    at: view.at,
                    len,
                    queue: view.queue,
                    values: PhantomData,
                }))),
        }
    }

    /// All its values, to read.
    #[must_use]
    pub fn as_view(&self) -> View<'_, T> {
        match &self.0 {
            ViewMutOf::Cuda(view) => View(ViewOf::Cuda(view.as_view())),
            ViewMutOf::OpenCl(view) => View(ViewOf::OpenCl(ClView {
                at: view.at,
                len: view.len,
                queue: view.queue,
                values: PhantomData,
            })),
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
            (ViewMutOf::OpenCl(view), QueueOf::OpenCl(user)) => {
                opencl_access(view.at, view.queue, user)
            }
            _ => unreachable!("memory and queues of one GPU run on one API"),
        }
    }

    /// The values in `range` of the view, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => ViewMut(ViewMutOf::Cuda(view.slice_mut(range))),
            ViewMutOf::OpenCl(view) => {
                let (start, end) = bounds(&range, view.len);
                ViewMut(ViewMutOf::OpenCl(ClViewMut {
                    at: past::<T>(view.at, start),
                    len: end - start,
                    queue: view.queue,
                    values: PhantomData,
                }))
            }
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
            (ViewMutOf::OpenCl(view), QueueOf::OpenCl(user)) => {
                opencl_access(view.at, view.queue, user)
            }
            _ => unreachable!("memory and queues of one GPU run on one API"),
        }
    }

    fn cuda_mut(&mut self) -> &mut CudaViewMut<'a, OnCuda<T>> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => view,
            ViewMutOf::OpenCl(_) => unreachable!("CUDA memory of a CUDA GPU"),
        }
    }

    /// The OpenCL memory, of a view of an OpenCL device.
    fn opencl(&self) -> &ClViewMut<'a, T> {
        match &self.0 {
            ViewMutOf::Cuda(_) => unreachable!("OpenCL memory of an OpenCL device"),
            ViewMutOf::OpenCl(view) => view,
        }
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function(FunctionOf);

#[derive(Clone, Debug)]
enum FunctionOf {
    Cuda(CudaFunction),
    OpenCl(Arc<cl::Kernel>),
}

impl Function {
    pub(crate) fn of_cuda(function: CudaFunction) -> Self {
        Self(FunctionOf::Cuda(function))
    }

    pub(crate) fn of_opencl(kernel: Arc<cl::Kernel>) -> Self {
        Self(FunctionOf::OpenCl(kernel))
    }
}

/// The blocks a launch runs a kernel in.
#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    /// Blocks along x, y and z.
    pub grid_dim: (u32, u32, u32),
    /// Threads of a block along x, y and z.
    pub block_dim: (u32, u32, u32),
    /// Bytes of shared memory a block takes beside what its kernel declares.
    pub shared_mem_bytes: u32,
}

impl From<LaunchConfig> for driver::LaunchConfig {
    fn from(config: LaunchConfig) -> Self {
        Self {
            grid_dim: config.grid_dim,
            block_dim: config.block_dim,
            shared_mem_bytes: config.shared_mem_bytes,
        }
    }
}

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) struct Launch<'a>(LaunchOf<'a>);

enum LaunchOf<'a> {
    Cuda(LaunchArgs<'a>),
    OpenCl(ClLaunch<'a>),
}

/// A launch of an OpenCL kernel, with the queues that own the memory it uses.
struct ClLaunch<'a> {
    queue: &'a cl::Queue,
    kernel: &'a cl::Kernel,
    args: Vec<cl::Arg>,
    owners: Vec<&'a cl::Queue>,
}

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(super) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        match (&queue.0, &function.0) {
            (QueueOf::Cuda(stream), FunctionOf::Cuda(function)) => {
                Self(LaunchOf::Cuda(stream.launch_builder(function)))
            }
            (QueueOf::OpenCl(queue), FunctionOf::OpenCl(kernel)) => {
                Self(LaunchOf::OpenCl(ClLaunch {
                    queue,
                    kernel,
                    args: Vec::new(),
                    owners: Vec::new(),
                }))
            }
            _ => unreachable!("kernels and queues of one GPU run on one API"),
        }
    }

    /// Adds `arg` as the kernel's next argument.
    pub(crate) fn arg(&mut self, arg: impl Arg<'a>) -> &mut Self {
        arg.push(self);
        self
    }

    /// Adds OpenCL memory at `at`, owned by `owner`, as the kernel's next argument.
    fn memory(&mut self, at: u64, owner: &'a cl::Queue) {
        if let LaunchOf::OpenCl(launch) = &mut self.0 {
            launch.args.push(cl::Arg::Memory(at));
            if !launch.owners.iter().any(|known| ptr::eq(*known, owner)) {
                launch.owners.push(owner);
            }
        }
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
            LaunchOf::Cuda(args) => drop(unsafe { args.launch_cooperative(config.into()) }?),
            // SAFETY: as the caller ensures; the callers keep the grid within the blocks the
            // device runs at once, and no other such launch runs beside it.
            LaunchOf::OpenCl(launch) => unsafe { launch.launch(config, true) }?,
        }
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
            LaunchOf::Cuda(args) => drop(unsafe { args.launch(config.into()) }?),
            // SAFETY: as the caller ensures.
            LaunchOf::OpenCl(launch) => unsafe { launch.launch(config, false) }?,
        }
        Ok(())
    }
}

impl ClLaunch<'_> {
    /// Queues the kernel on `config`'s grid, after the work of the queues that own its memory,
    /// and where `alone` after the device's last launch alone.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    unsafe fn launch(&self, config: LaunchConfig, alone: bool) -> Result<(), cl::ClError> {
        let (x, y, z) = config.grid_dim;
        let (gx, gy, gz) = config.block_dim;
        let (groups, group) = ([x, y, z], [gx, gy, gz]);
        let local = config.shared_mem_bytes;
        let run = || {
            // SAFETY: as the caller ensures.
            unsafe {
                if alone {
                    (self.queue).launch_alone(self.kernel, &self.args, groups, group, local)
                } else {
                    (self.queue).launch(self.kernel, &self.args, groups, group, local)
                }
            }
        };
        tracked(&self.owners, self.queue, run)
    }
}

/// What a [`Launch`] takes as an argument: memory or a plain value.
pub(crate) trait Arg<'a> {
    fn push(self, launch: &mut Launch<'a>);
}

impl<'a, 'b: 'a, T: DeviceRepr> Arg<'a> for &'b T {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => {
                args.arg(OnCuda::of(self));
            }
            LaunchOf::OpenCl(launch) => {
                // SAFETY: a plain value, read as its bytes.
                let bytes = unsafe {
                    slice::from_raw_parts(ptr::from_ref(self).cast::<u8>(), size_of::<T>())
                };
                launch.args.push(cl::Arg::Value(bytes.to_vec()));
            }
        }
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        match (&mut launch.0, &self.0) {
            (LaunchOf::Cuda(args), _) => {
                args.arg(self.cuda());
            }
            (LaunchOf::OpenCl(_), SliceOf::OpenCl(slice)) => launch.memory(slice.at, &slice.queue),
            (LaunchOf::OpenCl(_), SliceOf::Cuda(_)) => unreachable!("memory of an OpenCL device"),
        }
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b mut Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        if let LaunchOf::Cuda(args) = &mut launch.0 {
            args.arg(self.cuda_mut());
            return;
        }
        match &self.0 {
            SliceOf::OpenCl(slice) => launch.memory(slice.at, &slice.queue),
            SliceOf::Cuda(_) => unreachable!("memory of an OpenCL device"),
        }
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b View<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        match (&mut launch.0, &self.0) {
            (LaunchOf::Cuda(args), _) => {
                args.arg(self.cuda());
            }
            (LaunchOf::OpenCl(_), ViewOf::OpenCl(view)) => launch.memory(view.at, view.queue),
            (LaunchOf::OpenCl(_), ViewOf::Cuda(_)) => unreachable!("memory of an OpenCL device"),
        }
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b mut ViewMut<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        if let LaunchOf::Cuda(args) = &mut launch.0 {
            args.arg(self.cuda_mut());
            return;
        }
        match &self.0 {
            ViewMutOf::OpenCl(view) => launch.memory(view.at, view.queue),
            ViewMutOf::Cuda(_) => unreachable!("memory of an OpenCL device"),
        }
    }
}
