//! A CUDA GPU's memory, queues, events and kernels, as `gpu::handles` hands them out.

use crate::gpu::handles::Waits;
pub(crate) use crate::gpu::handles::aside::Stretch;
use crate::gpu::handles::aside::{Lane, Lanes};
use crate::gpu::{DeviceRepr, GpuError, LaunchConfig, ValidAsZeroBits};
use cudarc::driver::sys::{self, CU_MEMHOSTALLOC_PORTABLE, CUevent_flags};
use cudarc::driver::{
    self, CudaEvent, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr,
    DevicePtrMut, DriverError, LaunchArgs, PinnedHostSlice, PushKernelArg, result,
};
use std::ffi::c_void;
use std::mem::{self, ManuallyDrop};
use std::ops::RangeBounds;
use std::sync::Arc;
use std::{ptr, slice};

/// Orders a queue's later work after a use of memory by its address, once dropped.
pub(crate) use cudarc::driver::SyncOnDrop as Access;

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
pub(crate) struct Slice<T>(CudaSlice<OnCuda<T>>);

impl<T> Slice<T> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        View(self.0.slice(range))
    }

    pub(crate) fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        ViewMut(self.0.slice_mut(range))
    }

    pub(crate) fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        let (low, high) = self.0.split_at_mut(mid);
        (ViewMut(low), ViewMut(high))
    }

    pub(crate) fn queue(&self) -> Queue {
        Queue::of(Arc::clone(self.0.stream()))
    }

    pub(crate) fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        self.0.device_ptr(&queue.0)
    }

    pub(crate) fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        self.0.device_ptr_mut(&queue.0)
    }

    /// The memory's address, which stays allocated until [`Queue::upgrade`] takes it back.
    pub(crate) fn leak(self) -> u64 {
        self.0.leak()
    }
}

impl<T: DeviceRepr> Slice<T> {
    pub(crate) fn to_vec(&self) -> Result<Vec<T>, DriverError> {
        Ok(OnCuda::into_values(self.0.stream().clone_dtoh(&self.0)?))
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub(crate) struct View<'a, T>(CudaView<'a, OnCuda<T>>);

impl<'a, T> View<'a, T> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        Self(self.0.slice(range))
    }

    /// The first `len` values of type `S` its bytes hold, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// The bytes are valid values of `S`.
    pub(crate) unsafe fn transmute<S>(&self, len: usize) -> Option<View<'a, S>> {
        // SAFETY: as the caller ensures.
        unsafe { self.0.transmute(len) }.map(View)
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        self.0.device_ptr(&queue.0)
    }
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub(crate) struct ViewMut<'a, T>(CudaViewMut<'a, OnCuda<T>>);

impl<T> ViewMut<'_, T> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        View(self.0.slice(range))
    }

    pub(crate) fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        ViewMut(self.0.slice_mut(range))
    }

    /// The first `len` values of type `S` its bytes hold, to write, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// Any bytes written are valid values of `T`.
    pub(crate) unsafe fn transmute_mut<S>(&mut self, len: usize) -> Option<ViewMut<'_, S>> {
        // SAFETY: as the caller ensures.
        unsafe { self.0.transmute_mut(len) }.map(ViewMut)
    }

    pub(crate) fn as_view(&self) -> View<'_, T> {
        View(self.0.as_view())
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        self.0.device_ptr(&queue.0)
    }

    pub(crate) fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        self.0.device_ptr_mut(&queue.0)
    }
}

/// A stream, which runs its work in order but for the stretches that others take aside.
#[derive(Clone, Debug)]
pub(crate) struct Queue(pub(super) Arc<CudaStream>, Option<Arc<Streams>>);

/// How many streams run a queue's work at once: its own, and one for each stretch the models fork at once.
pub(super) const STREAMS: usize = 5;

/// A queue's streams, its own first, each with what is recorded on it when another is to wait for it.
#[derive(Debug)]
struct Streams {
    all: [(Arc<CudaStream>, CudaEvent); STREAMS],
    lanes: Lanes<STREAMS>,
}

impl Streams {
    /// Has the later work of `lane` wait for the work so far of `earlier`.
    fn wait(&self, lane: Lane, earlier: Lane) -> Result<(), DriverError> {
        let (stream, passed) = &self.all[earlier.index()];
        passed.record(stream)?;
        self.all[lane.index()].0.wait(passed)
    }
}

impl Queue {
    pub(crate) fn of(stream: Arc<CudaStream>) -> Self {
        Self(stream, None)
    }

    /// The queue of the first of `streams` that can run work beside other work on the others: one stretch forked at a
    /// time until [`Queue::fork_all`].
    pub(crate) fn with_asides(streams: [Arc<CudaStream>; STREAMS]) -> Result<Self, DriverError> {
        let own = Arc::clone(&streams[0]);
        let mut with_events = Vec::with_capacity(STREAMS);
        for stream in streams {
            let passed = stream.context().new_event(None)?;
            with_events.push((stream, passed));
        }
        let streams = Streams {
            all: with_events.try_into().expect("an event for each stream"),
            lanes: Lanes::new(false),
        };
        Ok(Self(own, Some(Arc::new(streams))))
    }

    /// The stream that takes the work queued now.
    fn now(&self) -> &Arc<CudaStream> {
        let streams = self.1.as_deref();
        streams.map_or(&self.0, |streams| {
            &streams.all[streams.lanes.now().index()].0
        })
    }

    /// The streams aside whose work the queue has yet to wait for.
    fn apart(&self) -> impl Iterator<Item = &Arc<CudaStream>> {
        let streams = self.1.iter();
        streams.flat_map(|streams| {
            (streams.lanes.apart()).map(move |lane| &streams.all[lane.index()].0)
        })
    }

    /// Has the work queued from now on run aside, after the work queued so far, unless each stream aside
    /// runs work the queue has yet to wait for; the stretch that does.
    pub(crate) fn step_aside(&self) -> Result<Option<Stretch>, DriverError> {
        let streams = self.1.as_deref();
        streams.map_or(Ok(None), |streams| {
            (streams.lanes).step_aside(|lane, earlier| streams.wait(lane, earlier))
        })
    }

    /// Has each stretch of work forked from now on run aside where `all`, or one at a time; gives whether each did.
    pub(crate) fn fork_all(&self, all: bool) -> bool {
        (self.1.as_ref()).is_some_and(|streams| streams.lanes.take_all(all))
    }

    /// As [`Queue::step_aside`], waiting for none of the work queued so far.
    pub(crate) fn step_beside(&self) -> Option<Stretch> {
        self.1.as_deref()?.lanes.step_beside()
    }

    /// Has the work queued from now on go where it went before `stretch`, beside it.
    pub(crate) fn end(&self, stretch: Stretch) {
        if let Some(streams) = &self.1 {
            streams.lanes.end(stretch);
        }
    }

    /// Has the queue's own stream take the work queued from now on, beside all work aside.
    pub(crate) fn step_back(&self) {
        if let Some(streams) = &self.1 {
            streams.lanes.step_back();
        }
    }

    /// Whether the work queued now runs aside.
    pub(crate) fn is_aside(&self) -> bool {
        (self.1.as_ref()).is_some_and(|streams| streams.lanes.now() != Lane::OWN)
    }

    /// Makes the work queued from now on wait for `stretch`, once that is all queued.
    pub(crate) fn rejoin_stretch(&self, stretch: Stretch) -> Result<(), DriverError> {
        self.1.as_deref().map_or(Ok(()), |streams| {
            (streams.lanes).rejoin_stretch(stretch, |lane, earlier| streams.wait(lane, earlier))
        })
    }

    /// Makes the work queued from now on wait for all work aside.
    pub(crate) fn rejoin(&self) -> Result<(), DriverError> {
        self.1.as_deref().map_or(Ok(()), |streams| {
            (streams.lanes).rejoin(|lane, earlier| streams.wait(lane, earlier))
        })
    }

    #[cfg(test)]
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.0
    }

    /// Whether `other` is this queue.
    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The work-groups of a kernel the device runs at once, which CUDA leaves untold.
    pub(crate) fn resident_groups(_function: &Function, _threads: u32) -> Option<u32> {
        None
    }

    /// Makes the queue's device current on this thread.
    pub(crate) fn bind(&self) -> Result<(), DriverError> {
        self.0.context().bind_to_thread()
    }

    /// `len` values of memory for the queue's work.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<Slice<T>, DriverError> {
        // SAFETY: as the caller ensures.
        Ok(Slice(unsafe { self.0.alloc(len) }?))
    }

    /// `len` zeros, in memory for the queue's work.
    pub(crate) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, DriverError> {
        Ok(Slice(self.0.alloc_zeros(len)?))
    }

    /// The `len` values at `at`, as a slice of the queue's that frees them when dropped.
    ///
    /// # Safety
    ///
    /// `at` holds `len` values, allocated on the queue's device and owned by none else.
    pub(crate) unsafe fn upgrade<T>(&self, at: u64, len: usize) -> Slice<T> {
        // SAFETY: as the caller ensures.
        Slice(unsafe { self.0.upgrade_device_ptr(at, len) })
    }

    /// Queues a copy of `from` into `to`.
    pub(crate) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), DriverError> {
        (self.now()).memcpy_htod(OnCuda::of_all(from), &mut to.0)
    }

    /// Queues a copy of `bytes` to the GPU memory at `to`.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes, and `bytes` stay as they are until the queue copied them.
    pub(crate) unsafe fn upload_raw(&self, to: u64, bytes: &[u8]) -> Result<(), DriverError> {
        // SAFETY: as the caller ensures.
        unsafe { result::memcpy_htod_async(to, bytes, self.now().cu_stream()) }
    }

    /// Queues a copy of the GPU memory at `from` into `to`.
    ///
    /// # Safety
    ///
    /// `from` holds as many bytes as `to`, which stays until the queue copied them.
    pub(crate) unsafe fn download_raw(&self, to: *mut [u8], from: u64) -> Result<(), DriverError> {
        // SAFETY: as the caller ensures.
        unsafe { sys::cuMemcpyDtoHAsync_v2(to.cast(), from, to.len(), self.now().cu_stream()) }
            .result()
    }

    /// Queues a copy of `from` into `to`, of as many values.
    pub(crate) fn copy<T>(
        &self,
        from: &View<'_, T>,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), DriverError> {
        self.now().memcpy_dtod(&from.0, &mut to.0)
    }

    /// Adds the values of `from` to the end of `to`, which has room for them, once the queue's work before is
    /// done.
    pub(crate) fn download_onto<T: DeviceRepr>(
        &self,
        from: &View<'_, T>,
        to: &mut Vec<T>,
    ) -> Result<(), DriverError> {
        let len = to.len() + from.0.len();
        let room = &mut to.spare_capacity_mut()[..from.0.len()];
        // SAFETY: the room is laid out as so many values, which the copy writes and nothing reads before.
        let room = unsafe { slice::from_raw_parts_mut(room.as_mut_ptr().cast(), room.len()) };
        self.now()
            .memcpy_dtoh::<OnCuda<T>, _, [OnCuda<T>]>(&from.0, room)?;
        // SAFETY: a copy into memory that is not page-locked is done when it returns.
        unsafe { to.set_len(len) };
        Ok(())
    }

    /// Queues the zeroing of `to`.
    pub(crate) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), DriverError> {
        self.now().memset_zeros(&mut to.0)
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
    ) -> Result<(), DriverError> {
        // SAFETY: as the caller ensures.
        unsafe { result::memset_d8_async(at, byte, bytes, self.now().cu_stream()) }
    }

    /// Waits until the queue's work is done.
    pub(crate) fn synchronize(&self) -> Result<(), DriverError> {
        self.apart().try_for_each(|stream| stream.synchronize())?;
        self.0.synchronize()
    }

    /// A new event at the end of the queue's work.
    pub(in crate::gpu) fn record(&self, waits: Waits) -> Result<Event, DriverError> {
        Ok(Event(self.now().record_event(Some(flags(waits)))?))
    }

    /// A new event, recorded later.
    pub(in crate::gpu) fn event(&self, waits: Waits) -> Result<Event, DriverError> {
        Ok(Event(self.0.context().new_event(Some(flags(waits)))?))
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(crate) fn join(&self, other: &Self) -> Result<(), DriverError> {
        (other.apart()).try_for_each(|stream| self.now().join(stream))?;
        self.now().join(&other.0)
    }

    /// Makes the work queued from now on wait until the GPU reaches `event`.
    pub(crate) fn wait(&self, event: &Event) -> Result<(), DriverError> {
        self.now().wait(&event.0)
    }

    /// `len` values of page-locked host memory, which every GPU copies directly.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn pinned<T: DeviceRepr>(&self, len: usize) -> Result<Host<T>, DriverError> {
        let context = self.0.context();
        // SAFETY: as the caller ensures.
        let memory = unsafe { context.alloc_pinned_with_flags(len, CU_MEMHOSTALLOC_PORTABLE) }?;
        Ok(Host(memory))
    }

    /// `len` bytes of page-locked host memory that the host writes and this GPU reads.
    ///
    /// # Safety
    ///
    /// The bytes are written before they are read.
    pub(crate) unsafe fn staged(&self, len: usize) -> Result<Host<u8>, DriverError> {
        // SAFETY: as the caller ensures.
        Ok(Host(unsafe { self.0.context().alloc_pinned(len) }?))
    }
}

/// CUDA's flags for an event that `waits` so.
fn flags(waits: Waits) -> CUevent_flags {
    match waits {
        Waits::Timed => CUevent_flags::CU_EVENT_DEFAULT,
        Waits::Asleep => CUevent_flags::CU_EVENT_BLOCKING_SYNC,
        Waits::Awake => CUevent_flags::CU_EVENT_DISABLE_TIMING,
    }
}

/// A point in a queue, which the GPU reaches once the work queued before it is done.
#[derive(Debug)]
pub(crate) struct Event(pub(super) CudaEvent);

impl Event {
    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), DriverError> {
        self.0.synchronize()
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, DriverError> {
        self.0.try_is_complete()
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, DriverError> {
        self.0.elapsed_ms(&end.0)
    }

    /// Moves it to the end of `queue`'s work.
    pub(crate) fn record(&self, queue: &Queue) -> Result<(), DriverError> {
        self.0.record(queue.now())
    }
}

/// Page-locked host memory, which the GPUs copy directly.
#[derive(Debug)]
pub(crate) struct Host<T>(PinnedHostSlice<OnCuda<T>>);

impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn as_slice(&self) -> Result<&[T], DriverError> {
        Ok(OnCuda::values(self.0.as_slice()?))
    }

    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], DriverError> {
        Ok(OnCuda::values_mut(self.0.as_mut_slice()?))
    }

    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, DriverError> {
        Ok(self.0.as_mut_ptr()?.cast())
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function(pub(super) CudaFunction);

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) enum Launch<'a> {
    /// Behind all the work queued before it.
    Plain(LaunchArgs<'a>),
    /// As its attributes say.
    Attributed(Attributed<'a>),
}

/// A launch as a dependent of the kernels queued before it, which its kernel waits for itself, in clusters of blocks,
/// or both.
///
/// The attributes derive from Aether's `pdl.hpp` and `sampler.cu`, which are Basalt's files, under the MIT licences in
/// `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.
pub(crate) struct Attributed<'a> {
    queue: &'a Queue,
    function: &'a Function,
    arguments: Vec<Argument>,
    /// Its attributes, the first `given` of these.
    attributes: [sys::CUlaunchAttribute; ATTRIBUTES],
    given: usize,
    /// Where it orders its memory's uses, the events that record behind the launch that they ended.
    uses: Option<Vec<(&'a CudaEvent, &'a CudaStream)>>,
}

/// An argument of a kernel: where the caller holds its value, or the address of memory on the GPU.
enum Argument {
    Value(*mut c_void),
    Memory(u64),
}

/// The arguments a launch has room for before its list grows.
const ARGUMENTS: usize = 16;

/// The most attributes that a launch has.
const ATTRIBUTES: usize = 2;

/// The attribute of a launch that may start while the kernels queued before it run.
fn beside() -> sys::CUlaunchAttribute {
    // SAFETY: zeros are an attribute.
    let mut attribute: sys::CUlaunchAttribute = unsafe { mem::zeroed() };
    attribute.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attribute.value.programmaticStreamSerializationAllowed = 1;
    attribute
}

/// The attribute of a launch in clusters of `blocks` blocks along x.
fn in_clusters(blocks: u32) -> sys::CUlaunchAttribute {
    // SAFETY: zeros are an attribute.
    let mut attribute: sys::CUlaunchAttribute = unsafe { mem::zeroed() };
    attribute.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attribute.value.clusterDim = sys::CUlaunchAttributeValue_union__bindgen_ty_1 {
        x: blocks,
        y: 1,
        z: 1,
    };
    attribute
}

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(crate) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        Self::Plain(queue.now().launch_builder(&function.0))
    }

    /// A launch of `function` on `queue` as a dependent of the kernels queued before it, while the
    /// queue's uses of memory are in the caller's order alone.
    pub(crate) fn dependent_on(queue: &'a Queue, function: &'a Function) -> Self {
        Self::attributed(queue, function, &[beside()], None)
    }

    /// A launch of `function` on `queue` behind all the work queued before it, in clusters of `blocks` blocks along x.
    pub(crate) fn clustered_on(queue: &'a Queue, function: &'a Function, blocks: u32) -> Self {
        let uses = Vec::with_capacity(ARGUMENTS);
        Self::attributed(queue, function, &[in_clusters(blocks)], Some(uses))
    }

    /// A launch of `function` on `queue` in clusters of `blocks` blocks along x, as a dependent of the kernels queued
    /// before it, while the queue's uses of memory are in the caller's order alone.
    pub(crate) fn clustered_beside(
        queue: &'a Queue,
        function: &'a Function,
        blocks: u32,
    ) -> Self {
        Self::attributed(queue, function, &[beside(), in_clusters(blocks)], None)
    }

    fn attributed(
        queue: &'a Queue,
        function: &'a Function,
        given: &[sys::CUlaunchAttribute],
        uses: Option<Vec<(&'a CudaEvent, &'a CudaStream)>>,
    ) -> Self {
        // SAFETY: zeros are attributes.
        let mut attributes: [sys::CUlaunchAttribute; ATTRIBUTES] = unsafe { mem::zeroed() };
        attributes[..given.len()].copy_from_slice(given);
        Self::Attributed(Attributed {
            queue,
            function,
            arguments: Vec::with_capacity(ARGUMENTS),
            attributes,
            given: given.len(),
            uses,
        })
    }

    pub(crate) fn value<T: DeviceRepr>(&mut self, value: &'a T) {
        match self {
            Self::Plain(launch) => {
                launch.arg(OnCuda::of(value));
            }
            Self::Attributed(launch) => {
                let at = ptr::from_ref(value).cast_mut().cast();
                launch.arguments.push(Argument::Value(at));
            }
        }
    }

    pub(crate) fn slice<T>(&mut self, slice: &'a Slice<T>) {
        match self {
            Self::Plain(launch) => {
                launch.arg(&slice.0);
            }
            Self::Attributed(launch) => launch.memory(slice.device_ptr(launch.queue)),
        }
    }

    pub(crate) fn slice_mut<T>(&mut self, slice: &'a mut Slice<T>) {
        match self {
            Self::Plain(launch) => {
                launch.arg(&mut slice.0);
            }
            Self::Attributed(launch) => launch.memory(slice.device_ptr_mut(launch.queue)),
        }
    }

    pub(crate) fn view<T>(&mut self, view: &'a View<'_, T>) {
        match self {
            Self::Plain(launch) => {
                launch.arg(&view.0);
            }
            Self::Attributed(launch) => launch.memory(view.device_ptr(launch.queue)),
        }
    }

    pub(crate) fn view_mut<T>(&mut self, view: &'a mut ViewMut<'_, T>) {
        match self {
            Self::Plain(launch) => {
                launch.arg(&mut view.0);
            }
            Self::Attributed(launch) => launch.memory(view.device_ptr_mut(launch.queue)),
        }
    }

    /// Queues the kernel on `config`'s grid, all its blocks running at once.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), GpuError> {
        let Self::Plain(launch) = self else {
            unreachable!("a cooperative launch is a plain one");
        };
        // SAFETY: as the caller ensures.
        unsafe { launch.launch_cooperative(config.into()) }?;
        Ok(())
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it. A
    /// dependent's kernel waits for those queued before it, then writes, and reads what they wrote.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), GpuError> {
        match self {
            Self::Plain(launch) => {
                // SAFETY: as the caller ensures.
                unsafe { launch.launch(config.into()) }?;
            }
            Self::Attributed(launch) => {
                // SAFETY: as the caller ensures.
                unsafe { launch.launch(config) }?;
            }
        }
        Ok(())
    }
}

impl<'a> Attributed<'a> {
    /// Adds the memory at `address` on the GPU, whose use `used` ends.
    fn memory(&mut self, (address, mut used): (u64, Access<'a>)) {
        self.arguments.push(Argument::Memory(address));
        if let (Some(uses), Access::Record(end)) = (&mut self.uses, &mut used) {
            uses.extend(end.take());
        }
    }

    /// Where each argument's value is, as the driver takes them.
    fn values(&mut self) -> Vec<*mut c_void> {
        let values = self.arguments.iter_mut().map(|argument| match argument {
            Argument::Value(at) => *at,
            Argument::Memory(address) => ptr::from_mut(address).cast(),
        });
        values.collect()
    }

    /// Queues the kernel on `config`'s grid as its attributes say: a dependent starts once every block of the kernel
    /// queued before it has let its dependents start or ended.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), DriverError> {
        self.queue.bind()?;
        let mut attributes = self.attributes;
        let mut values = self.values();
        let (grid, block) = (config.grid_dim, config.block_dim);
        let launch = sys::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: grid.2,
            blockDimX: block.0,
            blockDimY: block.1,
            blockDimZ: block.2,
            sharedMemBytes: config.shared_mem_bytes,
            hStream: self.queue.now().cu_stream(),
            attrs: attributes.as_mut_ptr(),
            numAttrs: u32::try_from(self.given).expect("a few attributes"),
        };
        // SAFETY: the driver reads the launch, its attributes and the values, all live through the
        // call; the rest as the caller ensures.
        let queued = unsafe {
            sys::cuLaunchKernelEx(
                &raw const launch,
                self.function.0.cu_function(),
                values.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        queued.result()?;
        for end in self.uses.iter_mut().flat_map(|uses| uses.drain(..)) {
            drop(Access::Record(Some(end)));
        }
        Ok(())
    }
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
