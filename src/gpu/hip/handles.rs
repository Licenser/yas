//! The memory, queues, events and kernels of a GPU that HIP runs, as `gpu::handles` hands them out.

use super::api::{Code, Handle, HipError, hip};
use super::{Context, Locked};
use crate::gpu::handles::Waits;
use crate::gpu::handles::aside::{self, Lane, Lanes};
use crate::gpu::{DeviceRepr, LaunchConfig, ValidAsZeroBits};
use crate::host;
use std::ffi::{CStr, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Bound, RangeBounds};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::{Arc, Mutex, PoisonError};

/// A stream of a GPU, which runs its work in order; destroyed when dropped.
#[derive(Debug)]
pub(super) struct Stream {
    at: Handle,
    context: Arc<Context>,
}

// SAFETY: HIP takes a stream from any thread.
unsafe impl Send for Stream {}
// SAFETY: as above.
unsafe impl Sync for Stream {}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the stream is this one's; HIP lets its work end first.
        unsafe { hip!(hipStreamDestroy(self.at)) }.ok();
    }
}

impl Stream {
    pub(super) fn new(context: &Arc<Context>) -> Result<Arc<Self>, HipError> {
        /// `hipStreamNonBlocking`: while such a stream captures, others may allocate and free memory.
        const NON_BLOCKING: c_uint = 1;
        context.bind()?;
        let mut at = ptr::null_mut();
        // SAFETY: HIP writes the new stream to `at`.
        unsafe { hip!(hipStreamCreateWithFlags(&raw mut at, NON_BLOCKING)) }?;
        let context = Arc::clone(context);
        Ok(Arc::new(Self { at, context }))
    }

    /// Its handle.
    pub(super) fn at(&self) -> Handle {
        self.at
    }

    /// Waits until its work is done.
    pub(super) fn synchronize(&self) -> Result<(), HipError> {
        self.context.bind()?;
        // SAFETY: the stream is live.
        unsafe { hip!(hipStreamSynchronize(self.at)) }
    }

    /// Makes its work from now on wait until the GPU reaches `event`.
    fn wait(&self, event: &Event) -> Result<(), HipError> {
        self.context.bind()?;
        // SAFETY: both are live.
        unsafe { hip!(hipStreamWaitEvent(self.at, event.at, 0)) }
    }
}

/// The streams whose work used memory, for the work of others to wait for while the GPU's context tracks it.
#[derive(Debug, Default)]
struct Uses(Mutex<Vec<Use>>);

/// What a stream's work did with memory.
#[derive(Debug)]
struct Use {
    stream: Arc<Stream>,
    /// Whether any of it wrote.
    wrote: bool,
    /// Reached once the last of it is done.
    end: Event,
}

impl Uses {
    /// Has the later work of `stream` wait for what it `writes` or reads to be done with.
    fn begin(&self, stream: &Arc<Stream>, writes: bool) -> Result<(), HipError> {
        let uses = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let others = uses
            .iter()
            .filter(|other| !Arc::ptr_eq(&other.stream, stream));
        let mut in_the_way = others.filter(|other| writes || other.wrote);
        in_the_way.try_for_each(|other| stream.wait(&other.end))
    }

    /// Notes that the work queued on `stream` since [`Uses::begin`] used the memory.
    fn end(&self, stream: &Arc<Stream>, writes: bool) -> Result<(), HipError> {
        let mut uses = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if writes {
            // The writing waited for them, so what waits for it waits for them too.
            uses.retain(|other| Arc::ptr_eq(&other.stream, stream));
        }
        let of_stream = uses.iter().position(|one| Arc::ptr_eq(&one.stream, stream));
        let at = if let Some(at) = of_stream {
            at
        } else {
            uses.push(Use {
                stream: Arc::clone(stream),
                wrote: false,
                end: Event::new(&stream.context, Waits::Awake)?,
            });
            uses.len() - 1
        };
        uses[at].wrote |= writes;
        uses[at].end.at_end_of(stream)
    }
}

/// What `work` queues on `stream` with the memory of `uses`, each written where it says so, in order with the work of
/// other streams on it.
fn ordered<R>(
    stream: &Arc<Stream>,
    uses: &[(&Uses, bool)],
    work: impl FnOnce() -> Result<R, HipError>,
) -> Result<R, HipError> {
    stream.context.bind()?;
    if !stream.context.tracks() {
        return work();
    }
    (uses.iter()).try_for_each(|(uses, writes)| uses.begin(stream, *writes))?;
    let done = work()?;
    (uses.iter()).try_for_each(|(uses, writes)| uses.end(stream, *writes))?;
    Ok(done)
}

/// Orders later work after a use of memory by its address, once dropped.
#[derive(Debug)]
pub(crate) struct Access<'a>(Option<(&'a Uses, &'a Arc<Stream>, bool)>);

impl<'a> Access<'a> {
    /// The use of the memory of `uses` by the work that `queue` runs until it drops.
    fn of(uses: &'a Uses, queue: &'a Queue, writes: bool) -> Self {
        let stream = queue.now();
        if !stream.context.tracks() {
            return Self(None);
        }
        (uses.begin(stream, writes)).expect("a wait for the memory's earlier uses");
        Self(Some((uses, stream, writes)))
    }
}

impl Drop for Access<'_> {
    fn drop(&mut self) {
        if let Some((uses, stream, writes)) = self.0 {
            (uses.end(stream, writes)).expect("an event for the memory's later uses");
        }
    }
}

/// Values in a GPU's memory, freed when dropped, once the work on them is done.
#[derive(Debug)]
pub(crate) struct Slice<T> {
    at: u64,
    len: usize,
    stream: Arc<Stream>,
    uses: Uses,
    values: PhantomData<T>,
}

impl<T> Drop for Slice<T> {
    fn drop(&mut self) {
        let waited = self.wait_for_uses();
        // SAFETY: the memory is this slice's, and the stream's work after it does not use it.
        let freed = waited.and_then(|()| unsafe { hip!(hipFreeAsync(self.at, self.stream.at)) });
        if let Err(error) = freed {
            tracing::warn!(%error, "a GPU's memory could not be freed");
        }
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

impl<T> Slice<T> {
    /// Has the slice's stream wait for the uses of its memory by others.
    fn wait_for_uses(&self) -> Result<(), HipError> {
        self.stream.context.bind()?;
        if self.stream.context.tracks() {
            self.uses.begin(&self.stream, true)?;
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        let (start, end) = bounds(&range, self.len);
        View {
            at: past::<T>(self.at, start),
            len: end - start,
            uses: &self.uses,
            values: PhantomData,
        }
    }

    pub(crate) fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        let (start, end) = bounds(&range, self.len);
        ViewMut {
            at: past::<T>(self.at, start),
            len: end - start,
            uses: &self.uses,
            values: PhantomData,
        }
    }

    pub(crate) fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        assert!(mid <= self.len, "a split at {mid} of {} values", self.len);
        let part = |at, len| ViewMut {
            at,
            len,
            uses: &self.uses,
            values: PhantomData,
        };
        (
            part(self.at, mid),
            part(past::<T>(self.at, mid), self.len - mid),
        )
    }

    pub(crate) fn queue(&self) -> Queue {
        Queue::of(Arc::clone(&self.stream))
    }

    pub(crate) fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        (self.at, Access::of(&self.uses, queue, false))
    }

    pub(crate) fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        (self.at, Access::of(&self.uses, queue, true))
    }

    /// The memory's address, which stays allocated until [`Queue::upgrade`] takes it back; its stream waits for the
    /// uses of it by others.
    pub(crate) fn leak(self) -> u64 {
        (self.wait_for_uses()).expect("a wait for the memory's uses");
        let mut slice = ManuallyDrop::new(self);
        drop(std::mem::take(&mut slice.uses));
        // SAFETY: the stream is read once, out of a slice that does not drop.
        drop(unsafe { ptr::read(&raw const slice.stream) });
        slice.at
    }
}

impl<T: DeviceRepr> Slice<T> {
    pub(crate) fn to_vec(&self) -> Result<Vec<T>, HipError> {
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
    uses: &'a Uses,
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
            uses: self.uses,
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
            uses: self.uses,
            values: PhantomData,
        })
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.uses, queue, false))
    }
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub(crate) struct ViewMut<'a, T> {
    at: u64,
    len: usize,
    uses: &'a Uses,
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
            uses: self.uses,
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
            uses: self.uses,
            values: PhantomData,
        })
    }

    pub(crate) fn as_view(&self) -> View<'_, T> {
        View {
            at: self.at,
            len: self.len,
            uses: self.uses,
            values: PhantomData,
        }
    }

    pub(crate) fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.uses, queue, false))
    }

    pub(crate) fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        (self.at, Access::of(self.uses, queue, true))
    }
}

/// A stretch of a queue's work that runs aside.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stretch(aside::Stretch);

/// How many streams run a queue's work at once: its own, and one for each stretch the models fork at once.
pub(super) const STREAMS: usize = 5;

/// A queue's streams, its own first, each with what is recorded on it when another is to wait for it.
#[derive(Debug)]
struct Streams {
    all: [(Arc<Stream>, Event); STREAMS],
    lanes: Lanes<STREAMS>,
}

impl Streams {
    /// Has the later work of `lane` wait for the work so far of `earlier`.
    fn wait(&self, lane: Lane, earlier: Lane) -> Result<(), HipError> {
        let (stream, passed) = &self.all[earlier.index()];
        passed.at_end_of(stream)?;
        self.all[lane.index()].0.wait(passed)
    }
}

/// A stream, which runs its work in order but for the stretches that others take aside.
#[derive(Clone, Debug)]
pub(crate) struct Queue(Arc<Stream>, Option<Arc<Streams>>);

// TODO: the steps aside are those of CUDA's queue: share them once one of the two changes.
impl Queue {
    pub(super) fn of(stream: Arc<Stream>) -> Self {
        Self(stream, None)
    }

    /// The queue of the first of `streams` that can run work beside other work on the others: one stretch forked at a
    /// time until [`Queue::fork_all`].
    pub(super) fn with_asides(streams: [Arc<Stream>; STREAMS]) -> Result<Self, HipError> {
        let own = Arc::clone(&streams[0]);
        let mut with_events = Vec::with_capacity(STREAMS);
        for stream in streams {
            let passed = Event::new(&stream.context, Waits::Timed)?;
            with_events.push((stream, passed));
        }
        let streams = Streams {
            all: with_events.try_into().expect("an event for each stream"),
            lanes: Lanes::new(false),
        };
        Ok(Self(own, Some(Arc::new(streams))))
    }

    /// The stream that takes the work queued now.
    pub(super) fn now(&self) -> &Arc<Stream> {
        let streams = self.1.as_deref();
        streams.map_or(&self.0, |streams| {
            &streams.all[streams.lanes.now().index()].0
        })
    }

    /// The queue's own stream.
    pub(super) fn own(&self) -> &Arc<Stream> {
        &self.0
    }

    /// The streams aside whose work the queue has yet to wait for.
    fn apart(&self) -> impl Iterator<Item = &Arc<Stream>> {
        let streams = self.1.iter();
        streams.flat_map(|streams| {
            (streams.lanes.apart()).map(move |lane| &streams.all[lane.index()].0)
        })
    }

    /// Has the work queued from now on run aside, after the work queued so far, unless each stream aside
    /// runs work the queue has yet to wait for; the stretch that does.
    pub(crate) fn step_aside(&self) -> Result<Option<Stretch>, HipError> {
        let streams = self.1.as_deref();
        let stretch = streams.map_or(Ok(None), |streams| {
            (streams.lanes).step_aside(|lane, earlier| streams.wait(lane, earlier))
        })?;
        Ok(stretch.map(Stretch))
    }

    /// Has each stretch of work forked from now on run aside where `all`, or one at a time; gives whether each did.
    pub(crate) fn fork_all(&self, all: bool) -> bool {
        (self.1.as_ref()).is_some_and(|streams| streams.lanes.take_all(all))
    }

    /// As [`Queue::step_aside`], waiting for none of the work queued so far.
    pub(crate) fn step_beside(&self) -> Option<Stretch> {
        self.1.as_deref()?.lanes.step_beside().map(Stretch)
    }

    /// Has the work queued from now on go where it went before `stretch`, beside it.
    pub(crate) fn end(&self, stretch: Stretch) {
        if let Some(streams) = &self.1 {
            streams.lanes.end(stretch.0);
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
    pub(crate) fn rejoin_stretch(&self, stretch: Stretch) -> Result<(), HipError> {
        self.1.as_deref().map_or(Ok(()), |streams| {
            (streams.lanes).rejoin_stretch(stretch.0, |lane, earlier| streams.wait(lane, earlier))
        })
    }

    /// Makes the work queued from now on wait for all work aside.
    pub(crate) fn rejoin(&self) -> Result<(), HipError> {
        self.1.as_deref().map_or(Ok(()), |streams| {
            (streams.lanes).rejoin(|lane, earlier| streams.wait(lane, earlier))
        })
    }

    /// Whether `other` is this queue.
    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Makes the queue's device current on this thread.
    pub(crate) fn bind(&self) -> Result<(), HipError> {
        self.0.context.bind()
    }

    /// `len` values of memory for the queue's work.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<Slice<T>, HipError> {
        self.bind()?;
        let (mut at, bytes) = (0, (len * size_of::<T>()).max(1));
        // SAFETY: HIP writes the memory's address to `at`, for work queued on the live stream.
        unsafe { hip!(hipMallocAsync(&raw mut at, bytes, self.0.at)) }?;
        // SAFETY: the memory was allocated on the stream's device, and nothing else has it.
        Ok(unsafe { self.upgrade(at, len) })
    }

    /// `len` zeros, in memory for the queue's work.
    pub(crate) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, HipError> {
        // SAFETY: the zeroing writes every value before any work reads them.
        let mut slice = unsafe { self.alloc(len) }?;
        let own = Self::of(Arc::clone(&self.0));
        own.zero(&mut slice.slice_mut(..))?;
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
            stream: Arc::clone(&self.0),
            uses: Uses::default(),
            values: PhantomData,
        }
    }

    /// Queues a copy of `from` into `to`.
    pub(crate) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), HipError> {
        let (values, room) = (from.len(), to.len);
        assert!(values <= room, "{values} values into {room}");
        // SAFETY: plain values, read as bytes.
        let bytes = unsafe { slice::from_raw_parts(from.as_ptr().cast(), size_of_val(from)) };
        ordered(self.now(), &[(to.uses, true)], || {
            // SAFETY: `to` holds as many bytes; HIP is done with memory that is not page-locked when it returns.
            unsafe { self.upload_raw(to.at, bytes) }
        })
    }

    /// Queues a copy of `bytes` to the GPU memory at `to`.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes, and `bytes` stay as they are until the queue copied them.
    pub(crate) unsafe fn upload_raw(&self, to: u64, bytes: &[u8]) -> Result<(), HipError> {
        self.bind()?;
        let (from, stream) = (bytes.as_ptr().cast(), self.now().at);
        // SAFETY: as the caller ensures.
        unsafe { hip!(hipMemcpyHtoDAsync(to, from, bytes.len(), stream)) }
    }

    /// Queues a copy of the GPU memory at `from` into `to`.
    ///
    /// # Safety
    ///
    /// `from` holds as many bytes as `to`, which stays until the queue copied them.
    pub(crate) unsafe fn download_raw(&self, to: *mut [u8], from: u64) -> Result<(), HipError> {
        self.bind()?;
        // SAFETY: as the caller ensures.
        unsafe { hip!(hipMemcpyDtoHAsync(to.cast(), from, to.len(), self.now().at)) }
    }

    /// Queues a copy of `from` into `to`, of as many values.
    pub(crate) fn copy<T>(
        &self,
        from: &View<'_, T>,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), HipError> {
        assert_eq!(from.len, to.len, "a copy between views of as many values");
        let (bytes, stream) = (from.len * size_of::<T>(), self.now());
        ordered(stream, &[(from.uses, false), (to.uses, true)], || {
            // SAFETY: both hold `bytes` bytes of device memory.
            unsafe { hip!(hipMemcpyDtoDAsync(to.at, from.at, bytes, stream.at)) }
        })
    }

    /// Adds the values of `from` to the end of `to`, which has room for them, once the queue's work before is
    /// done.
    pub(crate) fn download_onto<T: DeviceRepr>(
        &self,
        from: &View<'_, T>,
        to: &mut Vec<T>,
    ) -> Result<(), HipError> {
        let len = to.len() + from.len;
        let room = &mut to.spare_capacity_mut()[..from.len];
        let room = ptr::slice_from_raw_parts_mut(room.as_mut_ptr().cast(), size_of_val(room));
        ordered(self.now(), &[(from.uses, false)], || {
            // SAFETY: the copy writes the room whole before the wait for it ends.
            unsafe { self.download_raw(room, from.at) }?;
            self.now().synchronize()
        })?;
        // SAFETY: as above.
        unsafe { to.set_len(len) };
        Ok(())
    }

    /// Queues the zeroing of `to`.
    pub(crate) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), HipError> {
        let (bytes, stream) = (to.len * size_of::<T>(), self.now());
        ordered(stream, &[(to.uses, true)], || {
            // SAFETY: `to` holds `bytes` bytes.
            unsafe { hip!(hipMemsetD8Async(to.at, 0, bytes, stream.at)) }
        })
    }

    /// Queues the setting of the `bytes` bytes at `at` to `byte`.
    ///
    /// # Safety
    ///
    /// `at` holds as many bytes.
    #[cfg(test)]
    pub(crate) unsafe fn fill_raw(&self, at: u64, byte: u8, bytes: usize) -> Result<(), HipError> {
        self.bind()?;
        // SAFETY: as the caller ensures.
        unsafe { hip!(hipMemsetD8Async(at, byte, bytes, self.now().at)) }
    }

    /// Waits until the queue's work is done.
    pub(crate) fn synchronize(&self) -> Result<(), HipError> {
        self.apart().try_for_each(|stream| stream.synchronize())?;
        self.0.synchronize()
    }

    /// A new event at the end of the queue's work.
    pub(in crate::gpu) fn record(&self, waits: Waits) -> Result<Event, HipError> {
        let event = self.event(waits)?;
        event.record(self)?;
        Ok(event)
    }

    /// A new event, recorded later.
    pub(in crate::gpu) fn event(&self, waits: Waits) -> Result<Event, HipError> {
        Event::new(&self.0.context, waits)
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(crate) fn join(&self, other: &Self) -> Result<(), HipError> {
        other.apart().chain([&other.0]).try_for_each(|stream| {
            let passed = Event::new(&stream.context, Waits::Awake)?;
            passed.at_end_of(stream)?;
            self.now().wait(&passed)
        })
    }

    /// Makes the work queued from now on wait until the GPU reaches `event`.
    pub(crate) fn wait(&self, event: &Event) -> Result<(), HipError> {
        self.now().wait(event)
    }

    /// `len` values of page-locked host memory, which every GPU copies directly.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn pinned<T: DeviceRepr>(&self, len: usize) -> Result<Host<T>, HipError> {
        /// `hipHostMallocPortable`.
        const PORTABLE: c_uint = 1;
        Host::new(&self.0.context, len, PORTABLE)
    }

    /// `len` bytes of page-locked host memory that the host writes and this GPU reads.
    ///
    /// # Safety
    ///
    /// The bytes are written before they are read.
    pub(crate) unsafe fn staged(&self, len: usize) -> Result<Host<u8>, HipError> {
        /// `hipHostMallocWriteCombined`.
        const WRITE_COMBINED: c_uint = 4;
        Host::new(&self.0.context, len, WRITE_COMBINED)
    }
}

/// A point in a queue, which the GPU reaches once the work queued before it is done.
#[derive(Debug)]
pub(crate) struct Event {
    at: Handle,
    context: Arc<Context>,
}

// SAFETY: HIP takes an event from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the event is this one's; HIP keeps what queued waits need of it.
        unsafe { hip!(hipEventDestroy(self.at)) }.ok();
    }
}

impl Event {
    /// An event on the device of `context`, not yet recorded.
    fn new(context: &Arc<Context>, waits: Waits) -> Result<Self, HipError> {
        // `hipEventDefault`, `hipEventBlockingSync` and `hipEventDisableTiming`.
        let flags = match waits {
            Waits::Timed => 0,
            Waits::Asleep => 1,
            Waits::Awake => 2,
        };
        context.bind()?;
        let mut at = ptr::null_mut();
        // SAFETY: HIP writes the new event to `at`.
        unsafe { hip!(hipEventCreateWithFlags(&raw mut at, flags)) }?;
        let context = Arc::clone(context);
        Ok(Self { at, context })
    }

    /// Its handle.
    pub(super) fn at(&self) -> Handle {
        self.at
    }

    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), HipError> {
        self.context.bind()?;
        // SAFETY: the event is live.
        unsafe { hip!(hipEventSynchronize(self.at)) }
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, HipError> {
        self.context.bind()?;
        // SAFETY: the event is live.
        match unsafe { hip!(hipEventQuery(self.at)) } {
            Ok(()) => Ok(true),
            Err(HipError { code, .. }) if code == Code::NOT_READY => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, HipError> {
        self.context.bind()?;
        self.synchronize()?;
        end.synchronize()?;
        let mut milliseconds = 0.0;
        // SAFETY: both events are live; HIP writes the time to `milliseconds`.
        unsafe { hip!(hipEventElapsedTime(&raw mut milliseconds, self.at, end.at)) }?;
        Ok(milliseconds)
    }

    /// Moves it to the end of `queue`'s work.
    pub(crate) fn record(&self, queue: &Queue) -> Result<(), HipError> {
        self.at_end_of(queue.now())
    }

    /// Moves it to the end of `stream`'s work.
    fn at_end_of(&self, stream: &Stream) -> Result<(), HipError> {
        self.context.bind()?;
        // SAFETY: both are live.
        unsafe { hip!(hipEventRecord(self.at, stream.at)) }
    }
}

/// Page-locked host memory, which the GPUs copy directly.
#[derive(Debug)]
pub(crate) struct Host<T> {
    at: NonNull<T>,
    len: usize,
    _locked: Locked,
    context: Arc<Context>,
}

// SAFETY: the memory is owned, as a `Vec` would own it.
unsafe impl<T: Send> Send for Host<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Host<T> {}

impl<T> Host<T> {
    /// `len` values, unwritten, as HIP's `flags` say.
    fn new(context: &Arc<Context>, len: usize, flags: c_uint) -> Result<Self, HipError> {
        context.bind()?;
        let (mut at, bytes) = (ptr::null_mut(), (len * size_of::<T>()).max(1));
        // SAFETY: HIP writes the memory's address to `at`.
        unsafe { hip!(hipHostMalloc(&raw mut at, bytes, flags)) }?;
        let none = HipError {
            call: "hipHostMalloc",
            code: Code::OUT_OF_MEMORY,
        };
        let at: NonNull<T> = NonNull::new(at.cast()).ok_or(none)?;
        Ok(Self {
            at,
            len,
            _locked: Locked::of(at.addr().get(), bytes),
            context: Arc::clone(context),
        })
    }
}

impl<T> Drop for Host<T> {
    fn drop(&mut self) {
        let bound = self.context.bind();
        // SAFETY: the owners of host memory wait for the copies queued on it before it drops.
        let freed = bound.and_then(|()| unsafe { hip!(hipHostFree(self.at.as_ptr().cast())) });
        if let Err(error) = freed {
            tracing::warn!(%error, "host memory locked for the GPUs could not be freed");
        }
    }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "CUDA's waits for copies here, which may fail"
)]
impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_slice(&self) -> Result<&[T], HipError> {
        // SAFETY: the memory holds `len` values, which its users write before they read.
        Ok(unsafe { slice::from_raw_parts(self.at.as_ptr(), self.len) })
    }

    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], HipError> {
        // SAFETY: as above.
        Ok(unsafe { slice::from_raw_parts_mut(self.at.as_ptr(), self.len) })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, HipError> {
        Ok(self.at.as_ptr())
    }
}

/// A code object loaded onto a GPU, unloaded when dropped.
#[derive(Debug)]
pub(super) struct Loaded {
    at: Handle,
    context: Arc<Context>,
}

// SAFETY: HIP takes a code object from any thread.
unsafe impl Send for Loaded {}
// SAFETY: as above.
unsafe impl Sync for Loaded {}

impl Drop for Loaded {
    fn drop(&mut self) {
        let bound = self.context.bind();
        // SAFETY: the code object is this one's, and no kernel of it is left.
        bound
            .and_then(|()| unsafe { hip!(hipModuleUnload(self.at)) })
            .ok();
    }
}

impl Loaded {
    /// `code`, a code object for the device of `context`, loaded there.
    pub(super) fn of(context: &Arc<Context>, code: &[u8]) -> Result<Arc<Self>, HipError> {
        context.bind()?;
        let mut at = ptr::null_mut();
        // SAFETY: the code object tells its own length; HIP writes what it loaded to `at`.
        unsafe { hip!(hipModuleLoadData(&raw mut at, code.as_ptr().cast())) }?;
        let context = Arc::clone(context);
        Ok(Arc::new(Self { at, context }))
    }

    /// Its kernel `name`.
    pub(super) fn function(self: &Arc<Self>, name: &CStr) -> Result<Function, HipError> {
        self.context.bind()?;
        let mut at = ptr::null_mut();
        // SAFETY: HIP writes the kernel's handle to `at`.
        unsafe { hip!(hipModuleGetFunction(&raw mut at, self.at, name.as_ptr())) }?;
        let of = Arc::clone(self);
        Ok(Function { at, of })
    }

    /// Where the card's memory holds its global `name`, and how many bytes, where it has one.
    pub(super) fn global(&self, name: &CStr) -> Result<Option<(u64, usize)>, HipError> {
        self.context.bind()?;
        let (mut at, mut bytes) = (0, 0);
        // SAFETY: HIP writes the global's address and size to both.
        let found = unsafe {
            hip!(hipModuleGetGlobal(
                &raw mut at,
                &raw mut bytes,
                self.at,
                name.as_ptr()
            ))
        };
        match found {
            Ok(()) => Ok(Some((at, bytes))),
            Err(HipError { code, .. }) if code == Code::NOT_FOUND => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function {
    at: Handle,
    /// The code object that holds it.
    of: Arc<Loaded>,
}

// SAFETY: HIP takes a kernel from any thread.
unsafe impl Send for Function {}
// SAFETY: as above.
unsafe impl Sync for Function {}

impl Function {
    /// The most threads of a block, those of its launch bounds.
    pub(super) fn threads(&self) -> Result<u32, HipError> {
        /// `HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`.
        const MAX_THREADS: c_int = 0;
        self.of.context.bind()?;
        let mut threads = 0;
        // SAFETY: the kernel is live; HIP writes the number to `threads`.
        unsafe { hip!(hipFuncGetAttribute(&raw mut threads, MAX_THREADS, self.at)) }?;
        Ok(threads.unsigned_abs())
    }
}

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) struct Launch<'a> {
    stream: &'a Arc<Stream>,
    function: &'a Function,
    arguments: Vec<Argument>,
    /// The memory it takes, and whether it writes each.
    uses: Vec<(&'a Uses, bool)>,
}

/// An argument of a kernel: where the caller holds its value, or the address of memory on the GPU.
enum Argument {
    Value(*mut c_void),
    Memory(u64),
}

/// The arguments a launch has room for before its list grows.
const ARGUMENTS: usize = 16;

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(crate) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        Self {
            stream: queue.now(),
            function,
            arguments: Vec::with_capacity(ARGUMENTS),
            uses: Vec::with_capacity(ARGUMENTS),
        }
    }

    /// Adds the memory at `at`.
    fn memory(&mut self, at: u64, uses: &'a Uses, writes: bool) {
        self.arguments.push(Argument::Memory(at));
        self.uses.push((uses, writes));
    }

    pub(crate) fn value<T: DeviceRepr>(&mut self, value: &'a T) {
        let at = ptr::from_ref(value).cast_mut().cast();
        self.arguments.push(Argument::Value(at));
    }

    pub(crate) fn slice<T>(&mut self, slice: &'a Slice<T>) {
        self.memory(slice.at, &slice.uses, false);
    }

    pub(crate) fn slice_mut<T>(&mut self, slice: &'a mut Slice<T>) {
        self.memory(slice.at, &slice.uses, true);
    }

    pub(crate) fn view<T>(&mut self, view: &'a View<'_, T>) {
        self.memory(view.at, view.uses, false);
    }

    pub(crate) fn view_mut<T>(&mut self, view: &'a mut ViewMut<'_, T>) {
        self.memory(view.at, view.uses, true);
    }

    /// Queues the kernel on `config`'s grid, all its blocks running at once where the card has queues for that, else as
    /// it finds room for them.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), HipError> {
        if !self.stream.context.cooperates() {
            // SAFETY: as the caller ensures.
            return unsafe { self.launch(config) };
        }
        let ((x, y, z), (bx, by, bz)) = (config.grid_dim, config.block_dim);
        let shared = config.shared_mem_bytes;
        let (stream, function) = (self.stream, self.function.at);
        let mut values = values(&mut self.arguments);
        ordered(stream, &self.uses, || {
            let values = values.as_mut_ptr();
            // SAFETY: HIP reads the values, live through the call; the rest as the caller ensures.
            unsafe {
                hip!(hipModuleLaunchCooperativeKernel(
                    function, x, y, z, bx, by, bz, shared, stream.at, values,
                ))
            }
        })
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), HipError> {
        let ((x, y, z), (bx, by, bz)) = (config.grid_dim, config.block_dim);
        let shared = config.shared_mem_bytes;
        let (stream, function) = (self.stream, self.function.at);
        let mut values = values(&mut self.arguments);
        ordered(stream, &self.uses, || {
            let (values, none) = (values.as_mut_ptr(), ptr::null_mut());
            // SAFETY: HIP reads the values, live through the call; the rest as the caller ensures.
            unsafe {
                hip!(hipModuleLaunchKernel(
                    function, x, y, z, bx, by, bz, shared, stream.at, values, none,
                ))
            }
        })
    }
}

/// Where the value of each of `arguments` is, as HIP takes them.
fn values(arguments: &mut [Argument]) -> Vec<*mut c_void> {
    let values = arguments.iter_mut().map(|argument| match argument {
        Argument::Value(at) => *at,
        Argument::Memory(address) => ptr::from_mut(address).cast(),
    });
    values.collect()
}
