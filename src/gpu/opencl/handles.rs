//! An OpenCL device's memory, queues, events and kernels, as `gpu::handles` hands them out.

use crate::gpu::handles::Waits;
use crate::gpu::opencl as cl;
use crate::gpu::{DeviceRepr, GpuError, LaunchConfig, ValidAsZeroBits};
use crate::host;
use std::alloc::{self, Layout};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Bound, RangeBounds};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::{Arc, Mutex, PoisonError};

/// Memory of an OpenCL device, freed once its queue is past the work queued before the drop.
#[derive(Debug)]
pub(crate) struct Slice<T> {
    at: u64,
    len: usize,
    queue: Arc<cl::Queue>,
    values: PhantomData<T>,
}

impl<T> Drop for Slice<T> {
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

/// Makes the queue that owns memory wait, once dropped, for the work another queue queued on it.
#[derive(Debug)]
pub(crate) struct Access<'a> {
    owner: Option<&'a cl::Queue>,
    user: &'a cl::Queue,
}

impl<'a> Access<'a> {
    /// The access of `user` to memory of `owner`.
    fn of(owner: &'a cl::Queue, user: &'a cl::Queue) -> Self {
        let owner = wait_for_owner(owner, user);
        Self { owner, user }
    }
}

impl Drop for Access<'_> {
    fn drop(&mut self) {
        if let Some(owner) = self.owner {
            hand_back(owner, self.user);
        }
    }
}

impl<T> Slice<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        let (start, end) = bounds(&range, self.len);
        View {
            at: past::<T>(self.at, start),
            len: end - start,
            queue: &self.queue,
            values: PhantomData,
        }
    }

    pub(crate) fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        let (start, end) = bounds(&range, self.len);
        ViewMut {
            at: past::<T>(self.at, start),
            len: end - start,
            queue: &self.queue,
            values: PhantomData,
        }
    }

    pub(crate) fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        assert!(mid <= self.len, "a split at {mid} of {} values", self.len);
        let part = |at, len| ViewMut {
            at,
            len,
            queue: &self.queue,
            values: PhantomData,
        };
        (
            part(self.at, mid),
            part(past::<T>(self.at, mid), self.len - mid),
        )
    }

    pub(crate) fn queue(&self) -> Queue {
        Queue(Arc::clone(&self.queue))
    }

    pub(crate) fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        (self.at, Access::of(&self.queue, &queue.0))
    }

    pub(crate) fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        (self.at, Access::of(&self.queue, &queue.0))
    }

    /// The memory's address, which stays allocated until [`Queue::upgrade`] takes it back.
    pub(crate) fn leak(self) -> u64 {
        let slice = ManuallyDrop::new(self);
        // SAFETY: the queue is read once, out of a slice that does not drop.
        drop(unsafe { ptr::read(&raw const slice.queue) });
        slice.at
    }
}

impl<T: DeviceRepr> Slice<T> {
    pub(crate) fn to_vec(&self) -> Result<Vec<T>, cl::ClError> {
        let mut values = host::room_for(self.len);
        self.queue().download_onto(&self.slice(..), &mut values)?;
        Ok(values)
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    fn clone(&self) -> Self {
        let queue = self.queue();
        // SAFETY: the copy writes every value before any work reads them.
        let mut copy = unsafe { queue.alloc::<T>(self.len) }.expect("memory for a copy");
        queue
            .copy(&self.slice(..), &mut copy.slice_mut(..))
            .expect("a copy on the GPU");
        copy
    }
}

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub(crate) struct View<'a, T> {
    at: u64,
    len: usize,
    queue: &'a Arc<cl::Queue>,
    values: PhantomData<&'a [T]>,
}

impl<'a, T> View<'a, T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        let (start, end) = bounds(&range, self.len);
        Self {
            at: past::<T>(self.at, start),
            len: end - start,
            queue: self.queue,
            values: PhantomData,
        }
    }

    /// The first `len` values of type `S` its bytes hold, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// The bytes are valid values of `S`.
    pub(crate) unsafe fn transmute<S>(&self, len: usize) -> Option<View<'a, S>> {
        (len * size_of::<S>() <= self.len * size_of::<T>()).then_some(View {
            at: self.at,
            len,
            queue: self.queue,
            values: PhantomData,
        })
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.queue, &queue.0))
    }
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub(crate) struct ViewMut<'a, T> {
    at: u64,
    len: usize,
    queue: &'a Arc<cl::Queue>,
    values: PhantomData<&'a mut [T]>,
}

impl<T> ViewMut<'_, T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        self.as_view().slice(range)
    }

    pub(crate) fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        let (start, end) = bounds(&range, self.len);
        ViewMut {
            at: past::<T>(self.at, start),
            len: end - start,
            queue: self.queue,
            values: PhantomData,
        }
    }

    /// The first `len` values of type `S` its bytes hold, to write, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// Any bytes written are valid values of `T`.
    pub(crate) unsafe fn transmute_mut<S>(&mut self, len: usize) -> Option<ViewMut<'_, S>> {
        (len * size_of::<S>() <= self.len * size_of::<T>()).then_some(ViewMut {
            at: self.at,
            len,
            queue: self.queue,
            values: PhantomData,
        })
    }

    pub(crate) fn as_view(&self) -> View<'_, T> {
        View {
            at: self.at,
            len: self.len,
            queue: self.queue,
            values: PhantomData,
        }
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.queue, &queue.0))
    }

    pub(crate) fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.queue, &queue.0))
    }
}

/// An in-order queue.
#[derive(Clone, Debug)]
pub(crate) struct Queue(Arc<cl::Queue>);

impl Queue {
    pub(crate) fn of(queue: Arc<cl::Queue>) -> Self {
        Self(queue)
    }

    /// Whether kernels on the queue reach its page-locked host memory at its address.
    pub(crate) fn shares_host(&self) -> bool {
        self.0.context().shares_host()
    }

    /// The work-groups of `threads` work-items of `function` that the device runs at once, where
    /// its OpenCL counts them for the kernel.
    pub(crate) fn resident_groups(&self, function: &Function, threads: u32) -> Option<u32> {
        let groups = (self.0).resident_groups(&function.0, threads as usize)?;
        Some(u32::try_from(groups).unwrap_or(u32::MAX))
    }

    /// Whether `other` is this queue.
    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// `len` values of memory for the queue's work.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn alloc<T>(&self, len: usize) -> Result<Slice<T>, cl::ClError> {
        let at = self.0.context().alloc(len * size_of::<T>())?;
        Ok(Slice {
            at,
            len,
            queue: Arc::clone(&self.0),
            values: PhantomData,
        })
    }

    /// `len` zeros, in memory for the queue's work.
    pub(crate) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, cl::ClError> {
        // SAFETY: the zeroing writes every value before any work reads them.
        let mut slice = unsafe { self.alloc(len) }?;
        self.zero(&mut slice.slice_mut(..))?;
        Ok(slice)
    }

    /// The `len` values at `at`, as a slice of the queue's that frees them when dropped.
    ///
    /// # Safety
    ///
    /// `at` holds `len` values, allocated on the queue's device and owned by none else.
    pub(crate) unsafe fn upgrade<T>(&self, at: u64, len: usize) -> Slice<T> {
        Slice {
            at,
            len,
            queue: Arc::clone(&self.0),
            values: PhantomData,
        }
    }

    /// Queues a copy of `from` into `to`.
    pub(crate) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), cl::ClError> {
        let (values, room) = (from.len(), to.len);
        assert!(values <= room, "{values} values into {room}");
        // SAFETY: plain values, read as bytes.
        let bytes = unsafe { slice::from_raw_parts(from.as_ptr().cast(), size_of_val(from)) };
        // TODO: copy large values from where they lie, waiting for the copy, where an Arc card shows that to be faster.
        // SAFETY: `to` holds as many bytes.
        let copy = || unsafe { self.0.upload_owned(to.at, bytes.to_vec()) };
        tracked(&[to.queue], &self.0, copy)
    }

    /// Queues a copy of `bytes` to the GPU memory at `to`.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes, and `bytes` stay as they are until the queue copied them.
    pub(crate) unsafe fn upload_raw(&self, to: u64, bytes: &[u8]) -> Result<(), cl::ClError> {
        let from = bytes.as_ptr().cast();
        // SAFETY: as the caller ensures.
        unsafe { self.0.copy_raw(pointer(to), from, bytes.len(), false) }
    }

    /// Queues a copy of the GPU memory at `from` into `to`.
    ///
    /// # Safety
    ///
    /// `from` holds as many bytes as `to`, which stays until the queue copied them.
    pub(crate) unsafe fn download_raw(&self, to: *mut [u8], from: u64) -> Result<(), cl::ClError> {
        // SAFETY: as the caller ensures.
        unsafe { (self.0).copy_raw(to.cast(), pointer(from), to.len(), false) }
    }

    /// Queues a copy of `from` into `to`, of as many values.
    pub(crate) fn copy<T>(
        &self,
        from: &View<'_, T>,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), cl::ClError> {
        assert_eq!(from.len, to.len, "a copy between views of as many values");
        let bytes = from.len * size_of::<T>();
        // SAFETY: both hold `bytes` bytes of device memory.
        let copy = || unsafe { (self.0).copy_raw(pointer(to.at), pointer(from.at), bytes, false) };
        tracked(&[from.queue, to.queue], &self.0, copy)
    }

    /// Adds the values of `from` to the end of `to`, which has room for them, once the queue's work before is
    /// done.
    pub(crate) fn download_onto<T: DeviceRepr>(
        &self,
        from: &View<'_, T>,
        to: &mut Vec<T>,
    ) -> Result<(), cl::ClError> {
        let len = to.len() + from.len;
        let room = &mut to.spare_capacity_mut()[..from.len];
        let (room, bytes) = (room.as_mut_ptr().cast(), size_of_val(room));
        // SAFETY: the copy writes the room whole before it returns.
        let copy = || unsafe { self.0.copy_raw(room, pointer(from.at), bytes, true) };
        tracked(&[from.queue], &self.0, copy)?;
        // SAFETY: as above.
        unsafe { to.set_len(len) };
        Ok(())
    }

    /// Queues the zeroing of `to`.
    pub(crate) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), cl::ClError> {
        let bytes = to.len * size_of::<T>();
        let pattern: &[u8] = if bytes.is_multiple_of(4) {
            &[0; 4]
        } else {
            &[0]
        };
        // SAFETY: `to` holds `bytes` bytes, a whole number of patterns.
        let fill = || unsafe { self.0.fill_raw(to.at, pattern, bytes) };
        tracked(&[to.queue], &self.0, fill)
    }

    /// Queues the setting of the `bytes` bytes at `at` to `byte`.
    ///
    /// # Safety
    ///
    /// `at` holds as many bytes.
    #[cfg(test)]
    pub(crate) unsafe fn fill_raw(
        &self,
        at: u64,
        byte: u8,
        bytes: usize,
    ) -> Result<(), cl::ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.0.fill_raw(at, &[byte], bytes) }
    }

    /// Waits until the queue's work is done.
    pub(crate) fn synchronize(&self) -> Result<(), cl::ClError> {
        self.0.synchronize()
    }

    /// A new event at the end of the queue's work.
    pub(in crate::gpu) fn record(&self, waits: Waits) -> Result<Event, cl::ClError> {
        let event = Event::of(waits);
        event.record(self)?;
        Ok(event)
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(crate) fn join(&self, other: &Self) -> Result<(), cl::ClError> {
        self.0.wait(&[&other.0.record()?])
    }

    /// Makes the work queued from now on wait until the GPU reaches `event`, if it was recorded.
    pub(crate) fn wait(&self, event: &Event) -> Result<(), cl::ClError> {
        event
            .marker()
            .map_or(Ok(()), |marker| self.0.wait(&[&marker]))
    }

    /// `len` values of host memory the device copies.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn pinned<T>(&self, len: usize) -> Result<Host<T>, GpuError> {
        Host::new(self.0.context(), len)
    }
}

/// A point in a queue, which the GPU reaches once the work queued before it is done: the marker it
/// was recorded as last, none before it is recorded.
#[derive(Debug)]
pub(crate) struct Event(Mutex<Option<Arc<cl::Event>>>);

impl Event {
    /// An event to record later; a marker times the work and wakes the host however it waits.
    pub(in crate::gpu) fn of(_waits: Waits) -> Self {
        Self(Mutex::default())
    }

    /// The marker it was recorded as last.
    fn marker(&self) -> Option<Arc<cl::Event>> {
        (self.0.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), cl::ClError> {
        self.marker().map_or(Ok(()), |marker| marker.synchronize())
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, cl::ClError> {
        (self.marker()).map_or(Ok(true), |marker| marker.is_complete())
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, cl::ClError> {
        let (Some(start), Some(end)) = (self.marker(), end.marker()) else {
            return Ok(0.0);
        };
        let (start, end) = (start.reached_ns(), end.reached_ns());
        #[allow(
            clippy::cast_precision_loss,
            reason = "milliseconds as CUDA gives them"
        )]
        Ok(end?.saturating_sub(start?) as f32 / 1e6)
    }

    /// Moves it to the end of `queue`'s work.
    pub(crate) fn record(&self, queue: &Queue) -> Result<(), cl::ClError> {
        let recorded = Arc::new(queue.0.record()?);
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(recorded);
        Ok(())
    }
}

/// Host memory an OpenCL device copies: Intel's host allocation where the device has unified
/// shared memory, else memory of the process aligned to pages.
#[derive(Debug)]
pub(crate) struct Host<T> {
    at: NonNull<T>,
    len: usize,
    /// The context that allocated it, for Intel's host allocations.
    context: Option<Arc<cl::Context>>,
}

// SAFETY: the memory is owned, as a `Vec` would own it.
unsafe impl<T: Send> Send for Host<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Host<T> {}

/// Bytes the host memory of OpenCL devices aligns to: a page.
const PAGE: usize = 4096;

impl<T> Host<T> {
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

impl<T> Drop for Host<T> {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            // SAFETY: the owners of host memory wait for the copies queued on it before it drops.
            unsafe { context.host_free(self.at.as_ptr().cast()) };
        } else {
            let bytes = (self.len * size_of::<T>()).max(1);
            let layout = Layout::from_size_align(bytes, PAGE).expect("the layout it was made with");
            // SAFETY: allocated with this layout in `Host::new`.
            unsafe { alloc::dealloc(self.at.as_ptr().cast(), layout) };
        }
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: the memory holds `len` values, which its users write before they read.
        unsafe { slice::from_raw_parts(self.at.as_ptr(), self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above.
        unsafe { slice::from_raw_parts_mut(self.at.as_ptr(), self.len) }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.at.as_ptr()
    }
}

/// A stretch of a queue's work that runs aside: uninhabited, as CUDA and HIP alone run any.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stretch {}

/// Work a capture took from a queue: uninhabited, as CUDA and HIP alone capture.
pub(crate) enum Captured {}

/// Captured work to launch: uninhabited, as CUDA and HIP alone capture.
pub(crate) enum Exec {}

/// Memory that grows in place: uninhabited, as CUDA and HIP alone have it.
pub(crate) enum Pages {}

/// Refuses a capture of `_what`.
pub(crate) fn no_capture<W, R>(_what: W) -> Result<R, GpuError> {
    Err(GpuError::NotOnOpenCl("capturing work into a graph"))
}

/// A kernel built for a device.
#[derive(Clone, Debug)]
pub(crate) struct Function(Arc<cl::Kernel>);

impl Function {
    pub(crate) fn of(kernel: Arc<cl::Kernel>) -> Self {
        Self(kernel)
    }
}

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them, with
/// the queues that own the memory it uses.
pub(crate) struct Launch<'a> {
    queue: &'a cl::Queue,
    kernel: &'a cl::Kernel,
    args: Vec<cl::Arg>,
    owners: Vec<&'a cl::Queue>,
}

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(crate) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        Self {
            queue: &queue.0,
            kernel: &function.0,
            args: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// Adds memory at `at`, owned by `owner`.
    fn memory(&mut self, at: u64, owner: &'a cl::Queue) {
        self.args.push(cl::Arg::Memory(at));
        if !self.owners.iter().any(|known| ptr::eq(*known, owner)) {
            self.owners.push(owner);
        }
    }

    pub(crate) fn value<T: DeviceRepr>(&mut self, value: &'a T) {
        // SAFETY: a plain value, read as its bytes.
        let bytes =
            unsafe { slice::from_raw_parts(ptr::from_ref(value).cast::<u8>(), size_of::<T>()) };
        self.args.push(cl::Arg::Value(bytes.to_vec()));
    }

    pub(crate) fn slice<T>(&mut self, slice: &'a Slice<T>) {
        self.memory(slice.at, &slice.queue);
    }

    pub(crate) fn slice_mut<T>(&mut self, slice: &'a mut Slice<T>) {
        self.memory(slice.at, &slice.queue);
    }

    pub(crate) fn view<T>(&mut self, view: &'a View<'_, T>) {
        self.memory(view.at, view.queue);
    }

    pub(crate) fn view_mut<T>(&mut self, view: &'a mut ViewMut<'_, T>) {
        self.memory(view.at, view.queue);
    }

    /// Queues the kernel on `config`'s grid, after the device's last such launch.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`]; the grid is within the blocks the device runs at once.
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), cl::ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.launch_with(config, true) }
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), cl::ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.launch_with(config, false) }
    }

    /// Queues the kernel on `config`'s grid, after the work of the queues that own its memory,
    /// and where `alone` after the device's last launch alone.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    unsafe fn launch_with(&self, config: LaunchConfig, alone: bool) -> Result<(), cl::ClError> {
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
