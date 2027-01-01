//! What the general code holds of a GPU's memory, queues and kernels: the same handles whatever API
//! runs the GPU, each a variant for that API.

#![cfg_attr(
    not(feature = "warps"),
    expect(
        clippy::unnecessary_wraps,
        reason = "what always works on OpenCL may fail on CUDA and HIP"
    )
)]

#[cfg(feature = "warps")]
pub(super) mod aside;

#[cfg(feature = "cuda")]
use super::cuda;
use super::graph::{After, Node};
#[cfg(feature = "amd")]
use super::hip;
#[cfg(feature = "arc")]
use super::opencl::handles as opencl;
use super::{DeviceRepr, GpuError, ValidAsZeroBits};
use std::fmt;
use std::ops::RangeBounds;

/// Declares what the handle `$name` holds: a variant for each API, with the API's type of that
/// name, which converts into the handle.
macro_rules! held {
    ($(#[$meta:meta])* $of:ident: $name:ident $(<$($of_what:tt),+>)?) => {
        $(#[$meta])*
        enum $of $(<$($of_what),+>)? {
            #[cfg(feature = "cuda")]
            Cuda(cuda::$name $(<$($of_what),+>)?),
            #[cfg(feature = "amd")]
            Hip(hip::$name $(<$($of_what),+>)?),
            #[cfg(feature = "arc")]
            OpenCl(opencl::$name $(<$($of_what),+>)?),
        }

        #[cfg(feature = "cuda")]
        impl $(<$($of_what),+>)? From<cuda::$name $(<$($of_what),+>)?>
            for $name $(<$($of_what),+>)?
        {
            fn from(held: cuda::$name $(<$($of_what),+>)?) -> Self {
                Self($of::Cuda(held))
            }
        }

        #[cfg(feature = "amd")]
        impl $(<$($of_what),+>)? From<hip::$name $(<$($of_what),+>)?>
            for $name $(<$($of_what),+>)?
        {
            fn from(held: hip::$name $(<$($of_what),+>)?) -> Self {
                Self($of::Hip(held))
            }
        }

        #[cfg(feature = "arc")]
        impl $(<$($of_what),+>)? From<opencl::$name $(<$($of_what),+>)?>
            for $name $(<$($of_what),+>)?
        {
            fn from(held: opencl::$name $(<$($of_what),+>)?) -> Self {
                Self($of::OpenCl(held))
            }
        }
    };
}

/// Runs what the API of the handles does: the same expression for each API, with what it holds of
/// each handle, or a block for each, where HIP does as CUDA unless it has a block of its own.
macro_rules! on_api {
    ($of:ident($held:ident) = $handle:expr => $does:expr) => {
        match $handle {
            #[cfg(feature = "cuda")]
            $of::Cuda($held) => $does,
            #[cfg(feature = "amd")]
            $of::Hip($held) => $does,
            #[cfg(feature = "arc")]
            $of::OpenCl($held) => $does,
        }
    };
    ($($of:ident($held:ident) = $handle:expr),+ => $does:expr) => {
        match ($($handle),+) {
            #[cfg(feature = "cuda")]
            ($($of::Cuda($held)),+) => $does,
            #[cfg(feature = "amd")]
            ($($of::Hip($held)),+) => $does,
            #[cfg(feature = "arc")]
            ($($of::OpenCl($held)),+) => $does,
            #[cfg(any(
                all(feature = "cuda", feature = "amd"),
                all(feature = "warps", feature = "arc")
            ))]
            _ => unreachable!("the handles of one GPU are of one API"),
        }
    };
    ($($of:ident = $handle:expr),+ =>
        Cuda($($cuda:pat),+) $on_cuda:block
        OpenCl($($opencl:pat),+) $on_opencl:block
    ) => {
        on_api!($($of = $handle),+ =>
            Cuda($($cuda),+) $on_cuda
            Hip($($cuda),+) $on_cuda
            OpenCl($($opencl),+) $on_opencl
        )
    };
    ($of:ident = $handle:expr =>
        Cuda($cuda:pat) $on_cuda:block
        Hip($hip:pat) $on_hip:block
        OpenCl($opencl:pat) $on_opencl:block
    ) => {
        match $handle {
            #[cfg(feature = "cuda")]
            $of::Cuda($cuda) => $on_cuda,
            #[cfg(feature = "amd")]
            $of::Hip($hip) => $on_hip,
            #[cfg(feature = "arc")]
            $of::OpenCl($opencl) => $on_opencl,
        }
    };
    ($($of:ident = $handle:expr),+ =>
        Cuda($($cuda:pat),+) $on_cuda:block
        Hip($($hip:pat),+) $on_hip:block
        OpenCl($($opencl:pat),+) $on_opencl:block
    ) => {
        match ($($handle),+) {
            #[cfg(feature = "cuda")]
            ($($of::Cuda($cuda)),+) => $on_cuda,
            #[cfg(feature = "amd")]
            ($($of::Hip($hip)),+) => $on_hip,
            #[cfg(feature = "arc")]
            ($($of::OpenCl($opencl)),+) => $on_opencl,
            #[cfg(any(
                all(feature = "cuda", feature = "amd"),
                all(feature = "warps", feature = "arc")
            ))]
            _ => unreachable!("the handles of one GPU are of one API"),
        }
    };
}
pub(crate) use on_api;

/// Values in a GPU's memory, freed when dropped.
#[derive(Debug)]
pub struct Slice<T>(SliceOf<T>);

held!(#[derive(Debug)] SliceOf: Slice<T>);

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub struct View<'a, T>(ViewOf<'a, T>);

held!(#[derive(Debug)] ViewOf: View<'a, T>);

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub struct ViewMut<'a, T>(ViewMutOf<'a, T>);

held!(#[derive(Debug)] ViewMutOf: ViewMut<'a, T>);

/// A queue of a GPU, which runs its work in order.
#[derive(Clone, Debug)]
pub struct Queue(QueueOf);

held!(#[derive(Clone, Debug)] QueueOf: Queue);

/// A stretch of a queue's work that runs aside.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch(StretchOf);

held!(#[derive(Clone, Copy, Debug)] StretchOf: Stretch);

impl Queue {
    /// The CUDA queue, of a queue of a CUDA GPU.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(&self) -> &cuda::Queue {
        match &self.0 {
            QueueOf::Cuda(queue) => queue,
            #[cfg(any(feature = "amd", feature = "arc"))]
            _ => unreachable!("a queue of a CUDA GPU"),
        }
    }

    /// The HIP queue, of a queue of a GPU that HIP runs.
    #[cfg(feature = "amd")]
    pub(crate) fn hip(&self) -> &hip::Queue {
        match &self.0 {
            QueueOf::Hip(queue) => queue,
            #[cfg(any(feature = "cuda", feature = "arc"))]
            _ => unreachable!("a queue of a GPU that HIP runs"),
        }
    }

    /// Whether the driver copies to host memory with threads of the process, which write it as the
    /// process may.
    pub(super) fn writes_as_process(&self) -> bool {
        on_api!(QueueOf = &self.0 => Cuda(_) { false } OpenCl(_) { true })
    }

    /// Whether its work can be captured into a graph.
    pub(super) fn captures(&self) -> bool {
        on_api!(QueueOf = &self.0 => Cuda(_) { true } OpenCl(_) { false })
    }

    /// Runs `work` while the queue captures, giving its value and what it queued.
    pub(super) fn captured<R>(
        &self,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, Captured), GpuError> {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) {
                let (value, captured) = queue.captured(work)?;
                Ok((value, captured.into()))
            }
            OpenCl(_) { opencl::no_capture(work) }
        )
    }

    /// Sends the GPU what an update of `exec` changed, which its next launch would send otherwise.
    #[cfg_attr(
        all(feature = "amd", not(feature = "cuda")),
        expect(
            clippy::unnecessary_wraps,
            reason = "what always works on HIP may fail on CUDA"
        )
    )]
    pub(super) fn send_changes(&self, exec: &Exec) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0, ExecOf = &exec.0 =>
            Cuda(queue, exec) { Ok(queue.send_changes(exec)?) }
            // HIP writes each change where the GPU reads it, as it is made.
            Hip(_, _) { Ok(()) }
            OpenCl(_, exec) { match *exec {} }
        )
    }

    /// Queues the work of `exec`.
    ///
    /// # Safety
    ///
    /// The memory its work uses stays until the launch is done.
    pub(super) unsafe fn launch(&self, exec: &Exec) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0, ExecOf = &exec.0 =>
            // SAFETY: as the caller ensures.
            Cuda(queue, exec) { Ok(unsafe { queue.launch(exec) }?) }
            OpenCl(_, exec) { match *exec {} }
        )
    }

    /// Records `event` in the running capture, for the host to wait on at each launch.
    pub(super) fn record_captured(&self, event: &Event) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0, EventOf = &event.0 =>
            Cuda(queue, event) { Ok(queue.record_captured(event)?) }
            OpenCl(_, event) { opencl::no_capture(event) }
        )
    }

    /// The nodes the next captured work depends on, while the queue captures.
    pub(super) fn dependencies(&self) -> Result<Option<Vec<Node>>, GpuError> {
        on_api!(QueueOf = &self.0 => Cuda(queue) { Ok(queue.dependencies()?) } OpenCl(_) { Ok(None) })
    }

    /// Makes the next captured work depend on `nodes`, as `after` says.
    pub(super) fn depend_on(&self, nodes: &[Node], after: After) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { Ok(queue.depend_on(nodes, after)?) }
            OpenCl(_) { opencl::no_capture((nodes, after)) }
        )
    }

    /// Has the work queued from now on run aside, after the work queued so far, unless each stream the
    /// queue has for that runs work the queue has yet to wait for; the stretch that does.
    pub(super) fn step_aside(&self) -> Result<Option<Stretch>, GpuError> {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { Ok(queue.step_aside()?.map(Stretch::from)) }
            // TODO: a second queue of the card, once one of Intel's shows that it runs both at once.
            OpenCl(_) { Ok(None) }
        )
    }

    /// As [`Queue::step_aside`], waiting for none of the work queued so far.
    pub(super) fn step_beside(&self) -> Option<Stretch> {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { queue.step_beside().map(Stretch::from) }
            OpenCl(_) { None }
        )
    }

    /// Has each stretch of work forked from now on run aside where `all`, or one at a time; gives whether each did.
    pub(super) fn fork_all(&self, all: bool) -> bool {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { queue.fork_all(all) }
            OpenCl(_) { let _ = all; false }
        )
    }

    /// Has the work queued from now on go where it went before `stretch`, beside it.
    pub(super) fn end(&self, stretch: Stretch) {
        on_api!(QueueOf = &self.0, StretchOf = stretch.0 =>
            Cuda(queue, stretch) { queue.end(stretch) }
            OpenCl(_, stretch) { match stretch {} }
        );
    }

    /// Has the work queued from now on run beside all work aside.
    pub(super) fn step_back(&self) {
        on_api!(QueueOf = &self.0 => Cuda(queue) { queue.step_back() } OpenCl(_) {});
    }

    /// Whether the work queued now runs aside.
    pub(super) fn is_aside(&self) -> bool {
        on_api!(QueueOf = &self.0 => Cuda(queue) { queue.is_aside() } OpenCl(_) { false })
    }

    /// Makes the work queued from now on wait for `stretch`.
    pub(super) fn rejoin_stretch(&self, stretch: Stretch) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0, StretchOf = stretch.0 =>
            Cuda(queue, stretch) { Ok(queue.rejoin_stretch(stretch)?) }
            OpenCl(_, stretch) { match stretch {} }
        )
    }

    /// Makes the work queued from now on wait for all work aside.
    pub(super) fn rejoin(&self) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0 => Cuda(queue) { Ok(queue.rejoin()?) } OpenCl(_) { Ok(()) })
    }

    /// Whether kernels on the queue reach its page-locked host memory at its address.
    pub(super) fn shares_host(&self) -> bool {
        on_api!(QueueOf = &self.0 => Cuda(_) { true } OpenCl(queue) { queue.shares_host() })
    }

    /// The work-groups of `threads` threads of `function` that the queue's device runs at once,
    /// where its API counts them for the kernel.
    pub(super) fn resident_groups(&self, function: &Function, threads: u32) -> Option<u32> {
        on_api!(QueueOf = &self.0, FunctionOf = &function.0 =>
            Cuda(_, function) { cuda::Queue::resident_groups(function, threads) }
            Hip(_, _) { let _ = threads; None }
            OpenCl(queue, function) { queue.resident_groups(function, threads) }
        )
    }

    /// Whether `other` is this queue.
    pub(super) fn is(&self, other: &Self) -> bool {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { matches!(&other.0, QueueOf::Cuda(other) if queue.is(other)) }
            Hip(queue) { matches!(&other.0, QueueOf::Hip(other) if queue.is(other)) }
            OpenCl(queue) { matches!(&other.0, QueueOf::OpenCl(other) if queue.is(other)) }
        )
    }

    /// Makes the queue's device current on this thread.
    pub(super) fn bind(&self) -> Result<(), GpuError> {
        on_api!(QueueOf = &self.0 => Cuda(queue) { Ok(queue.bind()?) } OpenCl(_) { Ok(()) })
    }

    /// `len` values of memory for the queue's work.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(super) unsafe fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<Slice<T>, GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => Ok(unsafe { queue.alloc(len) }?.into()))
    }

    /// `len` zeros, in memory for the queue's work.
    pub(super) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Slice<T>, GpuError> {
        on_api!(QueueOf(queue) = &self.0 => Ok(queue.alloc_zeros(len)?.into()))
    }

    /// The `len` values at `at`, as a slice of the queue's that frees them when dropped.
    ///
    /// # Safety
    ///
    /// `at` holds `len` values, allocated on the queue's device and owned by none else.
    pub(super) unsafe fn upgrade<T>(&self, at: u64, len: usize) -> Slice<T> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => unsafe { queue.upgrade(at, len) }.into())
    }

    /// Queues a copy of `from` into `to`.
    pub(super) fn upload<T: DeviceRepr>(
        &self,
        from: &[T],
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        on_api!(QueueOf(queue) = &self.0, ViewMutOf(to) = &mut to.0 => Ok(queue.upload(from, to)?))
    }

    /// Queues a copy of `bytes` to the GPU memory at `to`.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes, and `bytes` stay as they are until the queue copied them.
    pub(super) unsafe fn upload_raw(&self, to: u64, bytes: &[u8]) -> Result<(), GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => Ok(unsafe { queue.upload_raw(to, bytes) }?))
    }

    /// Queues a copy of the GPU memory at `from` into `to`.
    ///
    /// # Safety
    ///
    /// `from` holds as many bytes as `to`, which stays until the queue copied them.
    pub(super) unsafe fn download_raw(&self, to: *mut [u8], from: u64) -> Result<(), GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => Ok(unsafe { queue.download_raw(to, from) }?))
    }

    /// Queues a copy of `from` into `to`, of as many values.
    pub(super) fn copy<T>(
        &self,
        from: &View<'_, T>,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        on_api!(
            QueueOf(queue) = &self.0, ViewOf(from) = &from.0, ViewMutOf(to) = &mut to.0
                => Ok(queue.copy(from, to)?)
        )
    }

    /// Adds the values of `from` to the end of `to`, which has room for them, once the queue's work before is
    /// done.
    pub(super) fn download_onto<T: DeviceRepr>(
        &self,
        from: &View<'_, T>,
        to: &mut Vec<T>,
    ) -> Result<(), GpuError> {
        on_api!(
            QueueOf(queue) = &self.0, ViewOf(from) = &from.0 => Ok(queue.download_onto(from, to)?)
        )
    }

    /// Queues the zeroing of `to`.
    pub(super) fn zero<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        to: &mut ViewMut<'_, T>,
    ) -> Result<(), GpuError> {
        on_api!(QueueOf(queue) = &self.0, ViewMutOf(to) = &mut to.0 => Ok(queue.zero(to)?))
    }

    /// Queues the setting of the `bytes` bytes at `at` to `byte`.
    ///
    /// # Safety
    ///
    /// `at` holds as many bytes.
    #[cfg(test)]
    pub(super) unsafe fn fill_raw(&self, at: u64, byte: u8, bytes: usize) -> Result<(), GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => Ok(unsafe { queue.fill_raw(at, byte, bytes) }?))
    }

    /// Waits until the queue's work is done.
    pub(super) fn synchronize(&self) -> Result<(), GpuError> {
        on_api!(QueueOf(queue) = &self.0 => Ok(queue.synchronize()?))
    }

    /// A new event at the end of the queue's work.
    pub(super) fn record(&self, waits: Waits) -> Result<Event, GpuError> {
        on_api!(QueueOf(queue) = &self.0 => Ok(queue.record(waits)?.into()))
    }

    /// A new event, recorded later.
    pub(super) fn event(&self, waits: Waits) -> Result<Event, GpuError> {
        on_api!(QueueOf = &self.0 =>
            Cuda(queue) { Ok(queue.event(waits)?.into()) }
            OpenCl(_) { Ok(opencl::Event::of(waits).into()) }
        )
    }

    /// Makes the work queued from now on wait for the work queued on `other` so far.
    pub(super) fn join(&self, other: &Self) -> Result<(), GpuError> {
        on_api!(QueueOf(queue) = &self.0, QueueOf(other) = &other.0 => Ok(queue.join(other)?))
    }

    /// Makes the work queued from now on wait until the GPU reaches `event`.
    pub(super) fn wait(&self, event: &Event) -> Result<(), GpuError> {
        on_api!(QueueOf(queue) = &self.0, EventOf(event) = &event.0 => Ok(queue.wait(event)?))
    }

    /// `len` values of page-locked host memory, which every GPU copies directly.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(super) unsafe fn pinned<T: DeviceRepr>(&self, len: usize) -> Result<Host<T>, GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(QueueOf(queue) = &self.0 => Ok(unsafe { queue.pinned(len) }?.into()))
    }

    /// `len` bytes of page-locked host memory that the host writes and this GPU reads.
    ///
    /// # Safety
    ///
    /// The bytes are written before they are read.
    pub(super) unsafe fn staged(&self, len: usize) -> Result<Host<u8>, GpuError> {
        on_api!(QueueOf = &self.0 =>
            // SAFETY: as the caller ensures.
            Cuda(queue) { Ok(unsafe { queue.staged(len) }?.into()) }
            // SAFETY: as above.
            OpenCl(queue) { Ok(unsafe { queue.pinned(len) }?.into()) }
        )
    }
}

/// Work a capture took from a queue.
pub(super) struct Captured(CapturedOf);

held!(CapturedOf: Captured);

/// Captured work, which a GPU runs as one launch.
pub(super) struct Exec(ExecOf);

held!(ExecOf: Exec);

impl Captured {
    /// How many pieces of work it holds.
    pub(super) fn nodes(&self) -> Result<usize, GpuError> {
        on_api!(CapturedOf = &self.0 =>
            Cuda(captured) { Ok(captured.nodes()?) }
            OpenCl(captured) { match *captured {} }
        )
    }
}

impl Exec {
    /// The launch of the work of `captured`.
    pub(super) fn of(captured: &Captured) -> Result<Self, GpuError> {
        on_api!(CapturedOf = &captured.0 =>
            Cuda(captured) { Ok(cuda::Exec::of(captured)?.into()) }
            Hip(captured) { Ok(hip::Exec::of(captured)?.into()) }
            OpenCl(captured) { match *captured {} }
        )
    }

    /// Makes it run the work of `captured`, where the API can; whether it could.
    pub(super) fn update(&self, captured: &Captured) -> Result<bool, GpuError> {
        on_api!(ExecOf = &self.0, CapturedOf = &captured.0 =>
            Cuda(exec, captured) { Ok(exec.update(captured)?) }
            OpenCl(exec, _) { match *exec {} }
        )
    }
}

/// GPU memory at addresses set aside for all it may hold, whose pages come from the start on as it grows.
pub(super) struct Pages(PagesOf);

held!(PagesOf: Pages);

impl Pages {
    /// The address of its first byte.
    pub(super) fn at(&self) -> u64 {
        on_api!(PagesOf = &self.0 => Cuda(pages) { pages.at() } OpenCl(pages) { match *pages {} })
    }

    /// The bytes it may hold.
    pub(super) fn aside(&self) -> usize {
        on_api!(PagesOf = &self.0 => Cuda(pages) { pages.aside() } OpenCl(pages) { match *pages {} })
    }

    /// The bytes it holds of the GPU's memory.
    pub(super) fn held(&self) -> usize {
        on_api!(PagesOf = &self.0 => Cuda(pages) { pages.held() } OpenCl(pages) { match *pages {} })
    }

    /// Has its first `bytes` lie in pages; those it has stay, with what they hold.
    pub(super) fn grow(&mut self, bytes: usize) -> Result<(), GpuError> {
        on_api!(PagesOf = &mut self.0 =>
            Cuda(pages) { Ok(pages.grow(bytes)?) }
            OpenCl(pages) { let _ = bytes; match *pages {} }
        )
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

/// A point in a queue, which the GPU reaches once the work queued before it is done.
#[derive(Debug)]
pub(crate) struct Event(EventOf);

held!(#[derive(Debug)] EventOf: Event);

impl Event {
    /// Waits until the GPU reaches it.
    pub(crate) fn synchronize(&self) -> Result<(), GpuError> {
        on_api!(EventOf(event) = &self.0 => Ok(event.synchronize()?))
    }

    /// Whether the GPU is past it.
    pub(crate) fn is_complete(&self) -> Result<bool, GpuError> {
        on_api!(EventOf(event) = &self.0 => Ok(event.is_complete()?))
    }

    /// Milliseconds from it to `end`, both timed and reached.
    pub(crate) fn elapsed_ms(&self, end: &Self) -> Result<f32, GpuError> {
        on_api!(EventOf(start) = &self.0, EventOf(end) = &end.0 => Ok(start.elapsed_ms(end)?))
    }

    /// Moves it to the end of `queue`'s work.
    pub(super) fn record(&self, queue: &Queue) -> Result<(), GpuError> {
        on_api!(EventOf(event) = &self.0, QueueOf(queue) = &queue.0 => Ok(event.record(queue)?))
    }
}

/// Page-locked host memory, which the GPUs copy directly.
#[derive(Debug)]
pub(crate) struct Host<T>(HostOf<T>);

held!(#[derive(Debug)] HostOf: Host<T>);

impl<T: DeviceRepr + ValidAsZeroBits> Host<T> {
    /// How many values it holds.
    pub(crate) fn len(&self) -> usize {
        on_api!(HostOf(memory) = &self.0 => memory.len())
    }

    /// The values, once the copies queued on them are done.
    pub(crate) fn as_slice(&self) -> Result<&[T], GpuError> {
        on_api!(HostOf = &self.0 =>
            Cuda(memory) { Ok(memory.as_slice()?) }
            OpenCl(memory) { Ok(memory.as_slice()) }
        )
    }

    /// The values, to write, once the copies queued on them are done.
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T], GpuError> {
        on_api!(HostOf = &mut self.0 =>
            Cuda(memory) { Ok(memory.as_mut_slice()?) }
            OpenCl(memory) { Ok(memory.as_mut_slice()) }
        )
    }

    /// Where the values start, for the GPU to write them, once the copies queued on them are done.
    pub(crate) fn as_mut_ptr(&mut self) -> Result<*mut T, GpuError> {
        on_api!(HostOf = &mut self.0 =>
            Cuda(memory) { Ok(memory.as_mut_ptr()?) }
            OpenCl(memory) { Ok(memory.as_mut_ptr()) }
        )
    }
}

/// Orders a queue's later work after a use of memory by its address, once dropped.
#[must_use]
pub struct Access<'a>(AccessOf<'a>);

held!(AccessOf: Access<'a>);

impl fmt::Debug for Access<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        on_api!(AccessOf(access) = &self.0 => access.fmt(f))
    }
}

impl<T> Slice<T> {
    /// How many values it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        on_api!(SliceOf(slice) = &self.0 => slice.len())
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
        on_api!(SliceOf(slice) = &self.0 => slice.slice(range).into())
    }

    /// The values in `range`, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        on_api!(SliceOf(slice) = &mut self.0 => slice.slice_mut(range).into())
    }

    /// The values before `mid` and those from it on, to write.
    ///
    /// # Panics
    ///
    /// When `mid` is past the values.
    pub fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        on_api!(SliceOf(slice) = &mut self.0 => {
            let (low, high) = slice.split_at_mut(mid);
            (low.into(), high.into())
        })
    }

    /// The queue the memory belongs to.
    #[must_use]
    pub fn queue(&self) -> Queue {
        on_api!(SliceOf(slice) = &self.0 => slice.queue().into())
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        on_api!(SliceOf(slice) = &self.0, QueueOf(queue) = &queue.0 => {
            let (at, access) = slice.device_ptr(queue);
            (at, access.into())
        })
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        on_api!(SliceOf(slice) = &mut self.0, QueueOf(queue) = &queue.0 => {
            let (at, access) = slice.device_ptr_mut(queue);
            (at, access.into())
        })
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
        on_api!(SliceOf(slice) = &self.0 => Ok(slice.to_vec()?))
    }

    /// The memory's address, which stays allocated until a queue's `upgrade` takes it back.
    pub(super) fn leak(self) -> u64 {
        on_api!(SliceOf(slice) = self.0 => slice.leak())
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    /// A copy in memory of its own, queued behind the work on the slice.
    fn clone(&self) -> Self {
        on_api!(SliceOf(slice) = &self.0 => slice.clone().into())
    }
}

impl<'a, T> View<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        on_api!(ViewOf(view) = &self.0 => view.len())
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
        on_api!(ViewOf(view) = &self.0 => view.slice(range).into())
    }

    /// The first `len` values of type `S` its bytes hold, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// The bytes are valid values of `S`.
    #[must_use]
    pub unsafe fn transmute<S>(&self, len: usize) -> Option<View<'a, S>> {
        // SAFETY: as the caller ensures.
        on_api!(ViewOf(view) = &self.0 => unsafe { view.transmute(len) }.map(View::from))
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        on_api!(ViewOf(view) = &self.0, QueueOf(queue) = &queue.0 => {
            let (at, access) = view.device_ptr(queue);
            (at, access.into())
        })
    }
}

impl<T> ViewMut<'_, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        on_api!(ViewMutOf(view) = &self.0 => view.len())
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
        on_api!(ViewMutOf(view) = &self.0 => view.slice(range).into())
    }

    /// The first `len` values of type `S` its bytes hold, to write, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// Any bytes written are valid values of `T`.
    pub unsafe fn transmute_mut<S>(&mut self, len: usize) -> Option<ViewMut<'_, S>> {
        // SAFETY: as the caller ensures.
        on_api!(ViewMutOf(view) = &mut self.0 => unsafe { view.transmute_mut(len) }.map(ViewMut::from))
    }

    /// All its values, to read.
    #[must_use]
    pub fn as_view(&self) -> View<'_, T> {
        on_api!(ViewMutOf(view) = &self.0 => view.as_view().into())
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        on_api!(ViewMutOf(view) = &self.0, QueueOf(queue) = &queue.0 => {
            let (at, access) = view.device_ptr(queue);
            (at, access.into())
        })
    }

    /// The values in `range` of the view, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        on_api!(ViewMutOf(view) = &mut self.0 => view.slice_mut(range).into())
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        on_api!(ViewMutOf(view) = &mut self.0, QueueOf(queue) = &queue.0 => {
            let (at, access) = view.device_ptr_mut(queue);
            (at, access.into())
        })
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function(FunctionOf);

held!(#[derive(Clone, Debug)] FunctionOf: Function);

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

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) struct Launch<'a>(LaunchOf<'a>);

held!(LaunchOf: Launch<'a>);

impl<'a> Launch<'a> {
    /// A launch of `function` on `queue`.
    pub(super) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        on_api!(QueueOf = &queue.0, FunctionOf = &function.0 =>
            Cuda(queue, function) { cuda::Launch::on(queue, function).into() }
            Hip(queue, function) { hip::Launch::on(queue, function).into() }
            OpenCl(queue, function) { opencl::Launch::on(queue, function).into() }
        )
    }

    /// A launch of `function` on `queue` in clusters of `blocks` blocks along x, which see each other's shared memory.
    pub(super) fn clustered_on(queue: &'a Queue, function: &'a Function, blocks: u32) -> Self {
        on_api!(QueueOf = &queue.0, FunctionOf = &function.0 =>
            Cuda(queue, function) { cuda::Launch::clustered_on(queue, function, blocks).into() }
            Hip(_queue, _function) { unreachable!("a cluster of {blocks} blocks on an AMD GPU") }
            OpenCl(_queue, _function) { unreachable!("a cluster of {blocks} blocks on OpenCL") }
        )
    }

    /// [`Launch::clustered_on`] of a kernel that waits itself for the kernels queued before it and may start while they
    /// run; the queue's uses of memory are in the caller's order.
    pub(super) fn clustered_beside(queue: &'a Queue, function: &'a Function, blocks: u32) -> Self {
        on_api!(QueueOf = &queue.0, FunctionOf = &function.0 =>
            Cuda(queue, function) { cuda::Launch::clustered_beside(queue, function, blocks).into() }
            Hip(_queue, _function) { unreachable!("a cluster of {blocks} blocks on an AMD GPU") }
            OpenCl(_queue, _function) { unreachable!("a cluster of {blocks} blocks on OpenCL") }
        )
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
    /// As [`Launch::launch`]; the grid is within [`super::Gpu::blocks_at_once`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch or run all blocks at once.
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), GpuError> {
        // SAFETY: as the caller ensures.
        on_api!(LaunchOf(launch) = &mut self.0 => unsafe { launch.launch_cooperative(config) }?);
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
        // SAFETY: as the caller ensures.
        on_api!(LaunchOf(launch) = &mut self.0 => unsafe { launch.launch(config) }?);
        Ok(())
    }
}

/// A launch of a kernel that waits itself for the kernels queued before it.
pub(crate) struct Dependent<'a>(Launch<'a>);

impl<'a> Dependent<'a> {
    /// A launch of `function` on `queue` that may start while the kernels queued before it run,
    /// where the API has such launches; the queue's uses of memory are in the caller's order.
    pub(super) fn on(queue: &'a Queue, function: &'a Function) -> Self {
        Self(on_api!(QueueOf = &queue.0, FunctionOf = &function.0 =>
            Cuda(queue, function) { cuda::Launch::dependent_on(queue, function).into() }
            Hip(queue, function) { hip::Launch::on(queue, function).into() }
            OpenCl(queue, function) { opencl::Launch::on(queue, function).into() }
        ))
    }

    /// Adds `arg` as the kernel's next argument.
    pub(crate) fn arg(&mut self, arg: impl Arg<'a>) -> &mut Self {
        arg.push(&mut self.0);
        self
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`]; the kernel waits for those queued before it, then writes, and reads
    /// what they wrote.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), GpuError> {
        // SAFETY: as the caller ensures.
        unsafe { self.0.launch(config) }
    }
}

/// `launch` of such a kernel, which starts behind all the work queued before it.
impl<'a> From<Launch<'a>> for Dependent<'a> {
    fn from(launch: Launch<'a>) -> Self {
        Self(launch)
    }
}

/// What a [`Launch`] takes as an argument: memory or a plain value.
pub(crate) trait Arg<'a> {
    fn push(self, launch: &mut Launch<'a>);
}

impl<'a, 'b: 'a, T: DeviceRepr> Arg<'a> for &'b T {
    fn push(self, launch: &mut Launch<'a>) {
        on_api!(LaunchOf(launch) = &mut launch.0 => launch.value(self));
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        on_api!(LaunchOf(launch) = &mut launch.0, SliceOf(slice) = &self.0 => launch.slice(slice));
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b mut Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        on_api!(
            LaunchOf(launch) = &mut launch.0, SliceOf(slice) = &mut self.0
                => launch.slice_mut(slice)
        );
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b View<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        on_api!(LaunchOf(launch) = &mut launch.0, ViewOf(view) = &self.0 => launch.view(view));
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b mut ViewMut<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        on_api!(
            LaunchOf(launch) = &mut launch.0, ViewMutOf(view) = &mut self.0
                => launch.view_mut(view)
        );
    }
}
