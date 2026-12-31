//! The GPUs CUDA runs, by cudarc: their architectures, memory pools and locked host memory.

mod graph;
mod handles;
mod loader;
pub(super) mod nvml;
#[cfg(test)]
mod tests;

pub(crate) use cudarc::driver::DriverError;
pub(super) use graph::{Captured, Exec};
use handles::STREAMS;
pub(super) use handles::{
    Access, Event, Function, Host, Launch, Queue, Slice, Stretch, View, ViewMut,
};
pub(crate) use loader::Loader;

use super::{Api, Architecture, Bytes, Described, Finder, GpuError, Opened, Ordinal};
use crate::kernels;
use cudarc::driver::sys::{self, CUdevice_attribute};
use cudarc::driver::{CudaContext, CudaStream, result};
use std::ffi::CStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fmt, fs, mem, ptr};

/// A GPU's compute capability: the version of its instruction set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    pub(super) major: i32,
    pub(super) minor: i32,
}

impl Capability {
    /// The compute capability of `device`.
    fn of(device: sys::CUdevice) -> Result<Self, DriverError> {
        // SAFETY: CUDA gave out the handle `device`.
        let version = |part| unsafe { result::device::get_attribute(device, part) };
        Ok(Self {
            major: version(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            minor: version(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        })
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

impl Architecture {
    /// The architecture whose kernels a GPU of `capability` runs.
    ///
    /// # Errors
    ///
    /// [`GpuError::Capability`] when neither machine code nor PTX of the kernels runs there.
    pub(super) fn of(capability: Capability) -> Result<Self, GpuError> {
        match (capability.major, capability.minor) {
            (7, 5) => Ok(Self::Turing),
            (8, 9) => Ok(Self::Ada),
            (12, _) => Ok(Self::Blackwell),
            // TODO: time Blackwell's kernels on capability 9 to 11, which has their instructions.
            (8, 6..=8) | (9.., _) => Ok(Self::Ampere),
            _ => Err(GpuError::Capability(capability)),
        }
    }
}

/// How yas finds CUDA's GPUs.
pub(super) const FINDER: Finder = Finder {
    count: || Ok(count()?),
    listed: || Ok(listed(|capability| Architecture::of(capability).ok())?),
    open: |at| open(Ordinal(at), Architecture::of),
    #[cfg(test)]
    stands_in: |_| Ok(false),
};

/// The variable that has the tests, and builds with `resized-kernels`, run cards of compute capability 8.6 to 8.9 as
/// Blackwell's too.
#[cfg(any(test, feature = "resized-kernels"))]
const BLACKWELL_ON_AMPERE: &str = "YAS_TEST_BLACKWELL_ON_AMPERE";

/// How they find the cards that stand in for Blackwell's: each of CUDA's GPUs once more with
/// [`BLACKWELL_ON_AMPERE`] set.
#[cfg(any(test, feature = "resized-kernels"))]
pub(super) const BLACKWELL_STAND_INS: Finder = Finder {
    count: || match std::env::var_os(BLACKWELL_ON_AMPERE) {
        Some(_) => Ok(count()?),
        None => Ok(0),
    },
    listed: || match std::env::var_os(BLACKWELL_ON_AMPERE) {
        Some(_) => Ok(listed(blackwell_stand_in)?),
        None => Ok(Vec::new()),
    },
    open: |at| open(Ordinal(at), |_| Ok(Architecture::Blackwell)),
    #[cfg(test)]
    stands_in: |_| Ok(true),
};

/// Blackwell for a card that stands in for one: of compute capability 8.6 to 8.9, which runs
/// Blackwell's kernels in their machine code for 8.6.
#[cfg(any(test, feature = "resized-kernels"))]
fn blackwell_stand_in(capability: Capability) -> Option<Architecture> {
    (capability.major == 8 && capability.minor >= 6).then_some(Architecture::Blackwell)
}

/// A card opened as one of `architecture`, Ada or Blackwell: one of these where the machine has it, else the newest of
/// compute capability 8.6 to 8.9, which runs their kernels in machine code for 8.6; and its number, which is CUDA's.
#[cfg(test)]
pub(super) fn opened_as(architecture: Architecture) -> Result<Option<(Ordinal, Opened)>, GpuError> {
    let mut nearest = None;
    for ordinal in 0..count()? {
        let device = result::device::get(i32::try_from(ordinal).unwrap_or(i32::MAX))?;
        let capability = Capability::of(device)?;
        let itself = Architecture::of(capability).is_ok_and(|own| own == architecture);
        let Capability { major, minor } = capability;
        if itself || (major == 8 && minor >= 6) {
            nearest = nearest.max(Some((itself, major, minor, ordinal)));
        }
    }
    let Some((_, major, minor, ordinal)) = nearest else {
        return Ok(None);
    };
    println!("the kernels of {architecture:?} run on compute capability {major}.{minor}");
    let ordinal = Ordinal(ordinal);
    Ok(Some((ordinal, open(ordinal, |_| Ok(architecture))?)))
}

/// Whether `error` says that the GPU had no memory left for an allocation.
pub(super) fn is_full(DriverError(code): DriverError) -> bool {
    code == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
}

/// That a GPU has no memory left for an allocation.
#[cfg(test)]
pub(super) fn full() -> DriverError {
    DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)
}

/// How many GPUs CUDA runs: none where its driver is missing.
pub(super) fn count() -> Result<usize, DriverError> {
    // SAFETY: the check only looks for the driver's library.
    if !unsafe { sys::is_culib_present() } {
        return Ok(0);
    }
    match result::init() {
        Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) => return Ok(0),
        done => done?,
    }
    Ok((0..result::device::get_count()?).count())
}

/// Each GPU CUDA runs, as it numbers them: its memory, and the architecture `of` gives its compute
/// capability, where yas has kernels for it.
fn listed(of: fn(Capability) -> Option<Architecture>) -> Result<Vec<Described>, DriverError> {
    let described = |ordinal| {
        let device = result::device::get(i32::try_from(ordinal).unwrap_or(i32::MAX))?;
        // SAFETY: `device` is a device handle CUDA just gave out.
        let memory = unsafe { result::device::total_mem(device) }?;
        Ok((memory, of(Capability::of(device)?)))
    };
    (0..count()?).map(described).collect()
}

/// The version of NVIDIA's driver, or where Linux tells none, of the CUDA that it runs.
pub(super) fn driver() -> Result<String, DriverError> {
    if let Ok(version) = fs::read_to_string("/sys/module/nvidia/version") {
        return Ok(version.trim().to_owned());
    }
    let mut version = 0;
    // SAFETY: CUDA writes one number to where it is told.
    unsafe { sys::cuDriverGetVersion(&raw mut version) }.result()?;
    Ok(format!("CUDA {version}"))
}

/// Opens the GPU CUDA numbers `ordinal`, with the kernels of the architecture `of` gives its
/// compute capability.
fn open(
    ordinal: Ordinal,
    of: impl Fn(Capability) -> Result<Architecture, GpuError>,
) -> Result<Opened, GpuError> {
    let context = CudaContext::new(ordinal.0)?;
    keep_freed_memory(&context)?;
    let capability = Capability::of(context.cu_device())?;
    let architecture = of(capability)?;
    let stream = first_stream(&context)?;
    let more = || context.new_stream();
    let [copies, allocating] = [more()?, more()?];
    let mut work = vec![stream];
    while work.len() < STREAMS {
        work.push(more()?);
    }
    let streams = work.iter().chain([&copies, &allocating]);
    let streams = streams.map(Arc::clone).collect();
    let work = work.try_into().expect("as many streams");
    let work = Queue::with_asides(work)?;
    let [copies, allocating] = [copies, allocating].map(|stream| Queue::of(stream).into());
    let shared = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
    let multiprocessors =
        context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    Ok(Opened {
        architecture,
        stream: work.into(),
        copies,
        allocating,
        kernels: kernels::Loader::Cuda(Loader::new(Arc::clone(&context))),
        shared: shared.unsigned_abs(),
        multiprocessors: multiprocessors.unsigned_abs(),
        clusters: capability.major >= 9,
        api: Api::Cuda(Device {
            lasting: Pool::new(ordinal)?,
            streams,
            ordinal,
            page: page_on(ordinal)?,
            paged: Arc::default(),
            context,
        }),
    })
}

/// A GPU that CUDA runs, with the pools of its memory beside the passes' own.
pub(super) struct Device {
    context: Arc<CudaContext>,
    ordinal: Ordinal,
    /// The bytes of the pages that memory which grows in place comes in.
    page: usize,
    /// The bytes that memory which grows in place holds.
    paged: Arc<AtomicUsize>,
    /// The memory of buffers that outlast passes.
    pub(super) lasting: Pool,
    /// The streams of the GPU's queues, on which its buffers are freed.
    streams: Vec<Arc<CudaStream>>,
}

/// Hands back the memory the passes' pool kept, as the pool is the device's and outlasts the context.
impl Drop for Device {
    fn drop(&mut self) {
        // The pool lets go only of memory whose queued free has run.
        let freed = (self.streams.iter()).try_for_each(|stream| stream.synchronize());
        if let Err(error) = freed.and_then(|()| self.trim_passes()) {
            tracing::warn!(%error, "a GPU's freed memory could not be handed back");
        }
    }
}

impl Device {
    /// The GPU's name.
    pub(super) fn name(&self) -> Result<String, DriverError> {
        self.context.name()
    }

    /// The GPU as NVIDIA's management library knows it, where the library is there and does.
    pub(super) fn managed(&self) -> Option<nvml::Device> {
        let mut address = [0; 32];
        let length = i32::try_from(address.len()).expect("a short address");
        // SAFETY: CUDA writes a string of at most `length` bytes, its end among them.
        let told = unsafe {
            sys::cuDeviceGetPCIBusId(address.as_mut_ptr(), length, self.context.cu_device())
        };
        told.result().ok()?;
        // SAFETY: CUDA ended the string that it wrote.
        let address = unsafe { CStr::from_ptr(address.as_ptr()) };
        nvml::Device::at(address.to_str().ok()?.to_owned())
    }

    /// The bytes still free of the GPU's memory, and all there are. A thread in a CUDA context
    /// stays in it.
    pub(super) fn memory(&self) -> Result<(usize, usize), DriverError> {
        let before = result::ctx::get_current()?;
        let told = self.context.mem_get_info();
        if let Some(before) = before {
            // SAFETY: the context was current when the call began, and nothing has ended it since.
            unsafe { result::ctx::set_current(before) }?;
        }
        told
    }

    /// The bytes of the GPU's memory that buffers hold, with what their pools keep unused.
    pub(super) fn held(&self) -> Result<usize, DriverError> {
        let pools = pooled(passes_pool(&self.context)?)?[0] + pooled(self.lasting.0)?[0];
        Ok(pools + self.paged.load(Ordering::Relaxed))
    }

    /// The bytes that the pools of the passes and of lasting buffers hold unused.
    pub(super) fn unused(&self) -> Result<usize, DriverError> {
        Ok(pooled(passes_pool(&self.context)?)?[1] + pooled(self.lasting.0)?[1])
    }

    /// `bytes` of the memory of lasting buffers, for work queued on `queue`.
    pub(super) fn lasting_memory(&self, queue: &Queue, bytes: usize) -> Result<u64, DriverError> {
        self.lasting.alloc(queue, bytes)
    }

    /// Addresses set aside for `bytes`, without pages.
    pub(super) fn pages(&self, bytes: usize) -> Result<Pages, DriverError> {
        self.context.bind_to_thread()?;
        let aside = bytes.max(1).next_multiple_of(self.page);
        let mut at = 0;
        // SAFETY: the driver writes the first address to `at`.
        unsafe { sys::cuMemAddressReserve(&raw mut at, aside, 0, 0, 0) }.result()?;
        Ok(Pages {
            context: Arc::clone(&self.context),
            streams: self.streams.clone(),
            ordinal: self.ordinal,
            at,
            aside,
            held: 0,
            page: self.page,
            paged: Arc::clone(&self.paged),
        })
    }

    /// The bytes of the pages that memory which grows in place comes in.
    pub(super) fn page(&self) -> Bytes {
        Bytes(self.page)
    }

    /// Hands the memory the passes' pool holds unused back to the GPU.
    pub(super) fn trim_passes(&self) -> Result<(), DriverError> {
        let pool = passes_pool(&self.context)?;
        // SAFETY: trimming releases only memory no buffer holds.
        unsafe { sys::cuMemPoolTrimTo(pool, 0) }.result()
    }

    /// Whether work waits for the copies it reads by itself.
    pub(super) fn syncs(&self) -> bool {
        self.context.is_managing_stream_synchronization()
    }

    /// Whether cudarc syncs the queues.
    pub(super) fn tracks(&self) -> bool {
        self.context.is_event_tracking()
    }

    /// Makes cudarc sync the queues' uses of each other's memory, or not.
    ///
    /// # Safety
    ///
    /// Untracked, the caller syncs the queues; tracked, the memory made meanwhile is on one queue.
    pub(super) unsafe fn set_tracking(&self, tracking: bool) {
        if tracking {
            // SAFETY: as the caller ensures.
            unsafe { self.context.enable_event_tracking() };
        } else {
            // SAFETY: as above.
            unsafe { self.context.disable_event_tracking() };
        }
    }

    /// Page-locks `bytes` for every GPU, until the registration drops.
    pub(super) fn lock(&self, bytes: &mut [u8]) -> Result<Registered, DriverError> {
        let context = Arc::clone(&self.context);
        context.bind_to_thread()?;
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE;
        // SAFETY: `bytes` is writable memory of the process, of the length the slice gives.
        unsafe { sys::cuMemHostRegister_v2(bytes.as_mut_ptr().cast(), bytes.len(), flags) }
            .result()?;
        Ok(Registered {
            context,
            at: bytes.as_ptr().addr(),
        })
    }

    /// Whether `bytes`, from their first to their last, lie in memory page-locked for the GPUs.
    pub(super) fn is_locked(&self, bytes: &[u8]) -> bool {
        if self.context.bind_to_thread().is_err() {
            return false;
        }
        let locked = |byte: &u8| {
            let mut flags = 0;
            let at = ptr::from_ref(byte).cast_mut().cast();
            // SAFETY: the driver only looks the address up.
            unsafe { sys::cuMemHostGetFlags(&raw mut flags, at) }
                .result()
                .is_ok()
        };
        [bytes.first(), bytes.last()]
            .into_iter()
            .all(|end| end.is_some_and(locked))
    }
}

/// Host memory CUDA registered, page-locked until this drops.
pub(super) struct Registered {
    context: Arc<CudaContext>,
    at: usize,
}

impl Drop for Registered {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: `at` starts memory this lock registered.
            let unlocked =
                unsafe { sys::cuMemHostUnregister(ptr::without_provenance_mut(self.at)) };
            if let Err(error) = unlocked.result() {
                tracing::warn!(%error, "memory locked for the GPUs could not be let go");
            }
        }
    }
}

/// A pool of GPU memory of its own, so buffers that outlast passes leave the large stretches of the
/// passes' pool whole.
pub(super) struct Pool(pub(super) sys::CUmemoryPool);

// SAFETY: the driver takes a pool's handle from any thread.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool on the device `ordinal` that hands freed memory back at each wait.
    fn new(ordinal: Ordinal) -> Result<Self, DriverError> {
        // SAFETY: zeroed properties are a pool without export handles, given its kind and place.
        let mut properties: sys::CUmemPoolProps = unsafe { mem::zeroed() };
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location = located(ordinal);
        let mut pool = ptr::null_mut();
        // SAFETY: the driver writes the new pool's handle to `pool`.
        unsafe { sys::cuMemPoolCreate(&raw mut pool, &raw const properties) }.result()?;
        Ok(Self(pool))
    }

    /// `bytes` of the pool's memory, for work queued on `queue`.
    fn alloc(&self, queue: &Queue, bytes: usize) -> Result<u64, DriverError> {
        let (mut at, stream) = (0, queue.0.cu_stream());
        // SAFETY: the driver writes the memory's address to `at`, for work queued on the stream.
        unsafe { sys::cuMemAllocFromPoolAsync(&raw mut at, bytes, self.0, stream) }.result()?;
        Ok(at)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: the driver releases the pool once the buffers still taken from it are freed.
        let _ = unsafe { sys::cuMemPoolDestroy(self.0) }.result();
    }
}

/// GPU memory at addresses set aside for all it may hold, whose pages come from the start on as it grows.
pub(super) struct Pages {
    context: Arc<CudaContext>,
    /// The streams whose work may use it.
    streams: Vec<Arc<CudaStream>>,
    ordinal: Ordinal,
    at: sys::CUdeviceptr,
    /// The bytes set aside, whole pages.
    aside: usize,
    /// The bytes that have pages.
    held: usize,
    /// The bytes of a page.
    page: usize,
    /// The bytes that have pages in all such memory of the GPU.
    paged: Arc<AtomicUsize>,
}

impl Pages {
    /// The address of its first byte.
    pub(super) fn at(&self) -> u64 {
        self.at
    }

    /// The bytes it may hold.
    pub(super) fn aside(&self) -> usize {
        self.aside
    }

    /// The bytes it holds of the GPU's memory.
    pub(super) fn held(&self) -> usize {
        self.held
    }

    /// Has its first `bytes` lie in pages; those it has stay, with what they hold.
    pub(super) fn grow(&mut self, bytes: usize) -> Result<(), DriverError> {
        let to = bytes.next_multiple_of(self.page);
        assert!(to <= self.aside, "as many bytes as were set aside");
        if to <= self.held {
            return Ok(());
        }
        self.context.bind_to_thread()?;
        let (len, at) = (to - self.held, self.at + self.held as u64);
        let (mut memory, properties) = (0, pinned(self.ordinal));
        // SAFETY: the driver writes the memory's handle to `memory`.
        unsafe { sys::cuMemCreate(&raw mut memory, len, &raw const properties, 0) }.result()?;
        // SAFETY: the addresses are set aside and have no pages yet.
        let mapped = unsafe { sys::cuMemMap(at, len, 0, memory, 0) }.result();
        // SAFETY: mapped memory lives on until it is unmapped, and other memory is of no more use.
        let released = unsafe { sys::cuMemRelease(memory) }.result();
        mapped?;
        let access = sys::CUmemAccessDesc {
            location: located(self.ordinal),
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: the addresses have just been given their pages.
        let open = unsafe { sys::cuMemSetAccess(at, len, &raw const access, 1) }.result();
        if let Err(error) = released.and(open) {
            // SAFETY: no work uses the new pages yet.
            unsafe { sys::cuMemUnmap(at, len) }.result()?;
            return Err(error);
        }
        self.held = to;
        self.paged.fetch_add(len, Ordering::Relaxed);
        Ok(())
    }
}

/// Hands the pages back to the GPU, once the work queued on its streams is done.
impl Drop for Pages {
    fn drop(&mut self) {
        let bound = self.context.bind_to_thread();
        let done = bound.and_then(|()| self.streams.iter().try_for_each(|s| s.synchronize()));
        // SAFETY: no work uses the memory any more, and all its pages leave at once.
        let unmapped = done.and_then(|()| match self.held {
            0 => Ok(()),
            held => unsafe { sys::cuMemUnmap(self.at, held) }.result(),
        });
        if unmapped.is_ok() {
            self.paged.fetch_sub(self.held, Ordering::Relaxed);
        }
        // SAFETY: the addresses were set aside at once, and none has a page.
        let freed =
            unmapped.and_then(|()| unsafe { sys::cuMemAddressFree(self.at, self.aside) }.result());
        if let Err(error) = freed {
            tracing::warn!(%error, "a conversation's memory could not be handed back");
        }
    }
}

/// The memory of the device `ordinal`.
fn located(ordinal: Ordinal) -> sys::CUmemLocation {
    // SAFETY: a zeroed location is valid, given its kind and place.
    let mut location: sys::CUmemLocation = unsafe { mem::zeroed() };
    location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    location.__bindgen_anon_1.id = i32::try_from(ordinal.0).expect("ordinals fit in int");
    location
}

/// The bytes of the pages of the device `ordinal`.
fn page_on(ordinal: Ordinal) -> Result<usize, DriverError> {
    let least = sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM;
    let (mut page, properties) = (0, pinned(ordinal));
    // SAFETY: the driver writes the size of a page to `page`.
    unsafe { sys::cuMemGetAllocationGranularity(&raw mut page, &raw const properties, least) }
        .result()?;
    Ok(page)
}

/// What memory that is given to addresses page by page is, on the device `ordinal`.
fn pinned(ordinal: Ordinal) -> sys::CUmemAllocationProp {
    // SAFETY: zeroed properties are memory without export handles, given its kind and place.
    let mut properties: sys::CUmemAllocationProp = unsafe { mem::zeroed() };
    properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = located(ordinal);
    properties
}

/// The first stream of `context`, a context that holds no buffers yet.
fn first_stream(context: &Arc<CudaContext>) -> Result<Arc<CudaStream>, DriverError> {
    // cudarc waits on the whole device at a context's first stream, breaking other GPUs' captures.
    // SAFETY: the context holds no buffers yet, so every buffer it makes is tracked.
    unsafe { context.disable_event_tracking() };
    let stream = context.new_stream();
    // SAFETY: as above.
    unsafe { context.enable_event_tracking() };
    stream
}

/// The pool the passes' buffers come from, that of `context`'s device.
fn passes_pool(context: &CudaContext) -> Result<sys::CUmemoryPool, DriverError> {
    let mut pool = ptr::null_mut();
    // SAFETY: the driver writes the device's pool to `pool`.
    unsafe { sys::cuDeviceGetDefaultMemPool(&raw mut pool, context.cu_device()) }.result()?;
    Ok(pool)
}

/// The bytes `pool` holds of its GPU's memory, and how many of them no buffer takes.
pub(super) fn pooled(pool: sys::CUmemoryPool) -> Result<[usize; 2], DriverError> {
    use sys::CUmemPool_attribute::{
        CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
    };
    let count = |attribute| {
        let mut bytes = 0_u64;
        // SAFETY: the attribute is a 64-bit value.
        unsafe { sys::cuMemPoolGetAttribute(pool, attribute, (&raw mut bytes).cast()) }.result()?;
        Ok(usize::try_from(bytes).expect("a 64-bit host"))
    };
    let reserved = count(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
    let used = count(CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
    Ok([reserved, reserved.saturating_sub(used)])
}

/// Makes the pool of `context`'s device keep freed memory for later buffers instead of handing it
/// back at each wait.
fn keep_freed_memory(context: &CudaContext) -> Result<(), DriverError> {
    let pool = passes_pool(context)?;
    let mut keep = u64::MAX;
    // SAFETY: the threshold is a 64-bit value.
    unsafe {
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut keep).cast(),
        )
    }
    .result()
}
