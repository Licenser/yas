//! AMD's GPUs, by HIP: their architectures, memory pools and locked host memory.

mod api;
mod graph;
mod handles;
mod loader;
pub(super) mod sysfs;
#[cfg(test)]
mod tests;

pub(crate) use api::HipError;
pub(super) use graph::{Captured, Exec};
pub(super) use handles::{
    Access, Event, Function, Host, Launch, Queue, Slice, Stretch, View, ViewMut,
};
pub(crate) use loader::Loader;

use super::{Api, Architecture, Bytes, Described, Finder, GpuError, Opened};
use crate::kernels::{self, rdna3, rdna4};
use api::{
    AccessRights, AllocationProperties, Attribute, Code, Handle, Location, PoolProperties,
    Properties, api, hip,
};
use handles::{STREAMS, Stream};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_int};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::{fs, ptr};

/// The targets of AMD's compiler whose code runs on a card, with the architecture of each.
// TODO: build for RDNA 3.5 too (gfx1150 to gfx1153), which has RDNA 3's instructions and the host's memory.
const TARGETS: [(&str, Architecture); 5] = [
    ("gfx1100", Architecture::Rdna3),
    ("gfx1101", Architecture::Rdna3),
    ("gfx1102", Architecture::Rdna3),
    ("gfx1200", Architecture::Rdna4),
    ("gfx1201", Architecture::Rdna4),
];

impl Architecture {
    /// The architecture whose kernels a GPU runs that takes code for `target`, and the target as the kernels name it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Target`] when the build has no code for it.
    pub(super) fn of_target(target: &str) -> Result<(Self, &'static str), GpuError> {
        let known = TARGETS.into_iter().find(|(name, _)| *name == target);
        let built = known.filter(|(name, architecture)| {
            let own = *architecture != Self::Rdna4 || rdna4::TARGETS.contains(name);
            own && rdna3::TARGETS.contains(name)
        });
        let (name, architecture) = built.ok_or_else(|| GpuError::Target(target.to_owned()))?;
        Ok((architecture, name))
    }
}

/// How yas finds the GPUs that HIP runs.
pub(super) const FINDER: Finder = Finder {
    count: || Ok(cards()?.len()),
    listed: || Ok(listed()?),
    open: |at| {
        let card = cards()?.into_iter().nth(at);
        open(&card.ok_or(GpuError::NoDevice)?)
    },
    #[cfg(test)]
    stands_in: |_| Ok(cfg!(feature = "rdna-on-cuda")),
};

/// A GPU as HIP lists it.
struct Card {
    /// HIP's number of it.
    device: c_int,
    /// The target of AMD's compiler whose code it runs.
    target: String,
}

/// How many GPUs HIP runs: none where its library is missing.
fn devices() -> Result<c_int, HipError> {
    let Some(api) = api() else {
        return Ok(0);
    };
    let mut count = 0;
    // SAFETY: HIP writes the number to `count`.
    let counted = unsafe {
        (api.hipInit)(0)
            .of("hipInit")
            .and_then(|()| (api.hipGetDeviceCount)(&raw mut count).of("hipGetDeviceCount"))
    };
    match counted {
        Err(HipError { code, .. }) if code == Code::NO_DEVICE => Ok(0),
        Err(error) => Err(error),
        Ok(()) => Ok(count),
    }
}

/// The GPUs HIP runs, as it numbers them.
#[cfg(not(feature = "rdna-on-cuda"))]
fn cards() -> Result<Vec<Card>, HipError> {
    let card = |device| {
        let target = properties(device)?.target();
        Ok(Card { device, target })
    };
    (0..devices()?).map(card).collect()
}

/// Each of CUDA's GPUs that runs the kernels' stand-ins, as a card of each generation.
#[cfg(feature = "rdna-on-cuda")]
fn cards() -> Result<Vec<Card>, HipError> {
    let able = (0..devices()?).filter(|&device| api::stands_in(device));
    let cards = able.flat_map(|device| {
        ["gfx1100", "gfx1201"].map(|target| Card {
            device,
            target: target.to_owned(),
        })
    });
    Ok(cards.collect())
}

/// What HIP tells of `device`.
fn properties(device: c_int) -> Result<Box<Properties>, HipError> {
    let mut properties = Box::new(Properties::empty());
    // SAFETY: HIP fills the properties, which are as large as it has them.
    unsafe { hip!(hipGetDevicePropertiesR0600(&raw mut *properties, device)) }?;
    Ok(properties)
}

/// The number HIP gives for `attribute` of `device`.
fn attribute(device: c_int, attribute: Attribute) -> Result<u32, HipError> {
    let mut value = 0;
    // SAFETY: HIP writes the number to `value`.
    unsafe {
        hip!(hipDeviceGetAttribute(
            &raw mut value,
            attribute as c_int,
            device
        ))
    }?;
    Ok(value.unsigned_abs())
}

/// Each GPU HIP runs: its memory, and its architecture where yas has kernels for it.
fn listed() -> Result<Vec<Described>, HipError> {
    let described = |card: Card| {
        let mut memory = 0;
        // SAFETY: HIP writes the bytes of the device's memory to `memory`.
        unsafe { hip!(hipDeviceTotalMem(&raw mut memory, card.device)) }?;
        let architecture = Architecture::of_target(&card.target);
        Ok((
            memory,
            architecture.ok().map(|(architecture, _)| architecture),
        ))
    };
    cards()?.into_iter().map(described).collect()
}

/// Whether `error` says that the GPU had no memory left for an allocation.
pub(super) fn is_full(error: HipError) -> bool {
    error.code == Code::OUT_OF_MEMORY
}

/// That a GPU has no memory left for an allocation.
#[cfg(all(test, not(feature = "cuda")))]
pub(super) fn full() -> HipError {
    HipError {
        call: "hipMallocAsync",
        code: Code::OUT_OF_MEMORY,
    }
}

/// The versions of HIP and, where Linux tells it, of AMD's driver.
pub(super) fn driver() -> Result<String, HipError> {
    let mut version = 0;
    // SAFETY: HIP writes one number to `version`.
    unsafe { hip!(hipDriverGetVersion(&raw mut version)) }?;
    let hip = format!("HIP {version}");
    Ok(match fs::read_to_string("/sys/module/amdgpu/version") {
        Ok(driver) => format!("{hip}, amdgpu {}", driver.trim()),
        Err(_) => hip,
    })
}

/// A GPU's place in HIP, which its streams, memory and kernels belong to.
#[derive(Debug)]
pub(super) struct Context {
    device: c_int,
    /// Whether the queues' uses of each other's memory are put in order.
    tracks: AtomicBool,
    /// Whether the card has queues that run all blocks of a launch at once.
    cooperates: bool,
}

impl Context {
    /// Has HIP take this thread's calls for the GPU.
    fn bind(&self) -> Result<(), HipError> {
        // SAFETY: HIP gave out the number.
        unsafe { hip!(hipSetDevice(self.device)) }
    }

    fn tracks(&self) -> bool {
        self.tracks.load(Ordering::Relaxed)
    }

    fn cooperates(&self) -> bool {
        self.cooperates
    }
}

/// Opens `card`.
fn open(card: &Card) -> Result<Opened, GpuError> {
    let (architecture, target) = Architecture::of_target(&card.target)?;
    let device = card.device;
    let context = Arc::new(Context {
        device,
        tracks: AtomicBool::new(true),
        cooperates: attribute(device, Attribute::CooperativeLaunch)? != 0,
    });
    context.bind()?;
    keep_freed_memory(device)?;
    // TODO: HIP maps the streams to 4 hardware queues unless `GPU_MAX_HW_QUEUES` names more: time more on a card.
    let more = || Stream::new(&context);
    let mut work = Vec::with_capacity(STREAMS);
    while work.len() < STREAMS {
        work.push(more()?);
    }
    let [copies, allocating] = [more()?, more()?];
    let streams = work.iter().chain([&copies, &allocating]);
    let streams = streams.map(Arc::clone).collect();
    let work = Queue::with_asides(work.try_into().expect("as many streams"))?;
    let [copies, allocating] = [copies, allocating].map(|stream| Queue::of(stream).into());
    Ok(Opened {
        architecture,
        stream: work.into(),
        copies,
        allocating,
        kernels: kernels::Loader::Hip(Loader::new(Arc::clone(&context), target)),
        // TODO: count the 128 KB that two blocks of a WGP share in `Gpu::blocks_sharing`: this is what one may take.
        shared: attribute(device, Attribute::MaxSharedMemoryPerBlock)?,
        multiprocessors: attribute(device, Attribute::MultiprocessorCount)?,
        clusters: false,
        api: Api::Hip(Device {
            lasting: Pool::new(device)?,
            page: page_on(device)?,
            paged: Arc::default(),
            streams,
            context,
        }),
    })
}

/// A GPU that HIP runs, with the pools of its memory beside the passes' own.
pub(super) struct Device {
    context: Arc<Context>,
    /// The bytes of the pages that memory which grows in place comes in, where the card's driver has such memory.
    page: Option<usize>,
    /// The bytes that memory which grows in place holds.
    paged: Arc<AtomicUsize>,
    /// The memory of buffers that outlast passes.
    lasting: Pool,
    /// The streams of the GPU's queues, on which its buffers are freed.
    streams: Vec<Arc<Stream>>,
}

/// Hands back the memory the passes' pool kept, as the pool is the device's and outlasts this.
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
    pub(super) fn name(&self) -> Result<String, HipError> {
        Ok(properties(self.context.device)?.name())
    }

    /// The GPU as Linux's driver for AMD's cards tells of it, where it does.
    pub(super) fn managed(&self) -> Option<sysfs::Device> {
        let mut address = [0; 32];
        let length = c_int::try_from(address.len()).expect("a short address");
        // SAFETY: HIP writes a string of at most `length` bytes, its end among them.
        unsafe {
            hip!(hipDeviceGetPCIBusId(
                address.as_mut_ptr(),
                length,
                self.context.device
            ))
        }
        .ok()?;
        // SAFETY: HIP ended the string that it wrote.
        let address = unsafe { CStr::from_ptr(address.as_ptr()) };
        sysfs::Device::at(address.to_str().ok()?)
    }

    /// The bytes still free of the GPU's memory, and all there are. A thread's calls go on to the GPU they went to.
    pub(super) fn memory(&self) -> Result<(usize, usize), HipError> {
        let mut before = 0;
        // SAFETY: HIP writes the device's number to `before`.
        let before = unsafe { hip!(hipGetDevice(&raw mut before)) }.map(|()| before);
        self.context.bind()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: HIP writes the bytes to both.
        let told = unsafe { hip!(hipMemGetInfo(&raw mut free, &raw mut total)) };
        if let Ok(before) = before {
            // SAFETY: HIP gave out the number.
            unsafe { hip!(hipSetDevice(before)) }?;
        }
        told.map(|()| (free, total))
    }

    /// The bytes of the GPU's memory that buffers hold, with what their pools keep unused.
    pub(super) fn held(&self) -> Result<usize, HipError> {
        let pools = pooled(passes_pool(self.context.device)?)?[0] + pooled(self.lasting.0)?[0];
        Ok(pools + self.paged.load(Ordering::Relaxed))
    }

    /// The bytes that the pools of the passes and of lasting buffers hold unused.
    pub(super) fn unused(&self) -> Result<usize, HipError> {
        Ok(pooled(passes_pool(self.context.device)?)?[1] + pooled(self.lasting.0)?[1])
    }

    /// `bytes` of the memory of lasting buffers, for work queued on `queue`.
    pub(super) fn lasting_memory(&self, queue: &Queue, bytes: usize) -> Result<u64, HipError> {
        self.context.bind()?;
        self.lasting.alloc(queue, bytes)
    }

    /// Addresses set aside for `bytes`, without pages, where the driver has such memory.
    pub(super) fn pages(&self, bytes: usize) -> Result<Option<Pages>, HipError> {
        let Some(page) = self.page else {
            return Ok(None);
        };
        self.context.bind()?;
        let aside = bytes.max(1).next_multiple_of(page);
        let mut at = 0;
        // SAFETY: HIP writes the first address to `at`.
        unsafe { hip!(hipMemAddressReserve(&raw mut at, aside, 0, 0, 0)) }?;
        Ok(Some(Pages {
            context: Arc::clone(&self.context),
            streams: self.streams.clone(),
            at,
            aside,
            held: 0,
            page,
            paged: Arc::clone(&self.paged),
        }))
    }

    /// The bytes of the pages that memory which grows in place comes in.
    pub(super) fn page(&self) -> Option<Bytes> {
        self.page.map(Bytes)
    }

    /// Hands the memory the passes' pool holds unused back to the GPU.
    pub(super) fn trim_passes(&self) -> Result<(), HipError> {
        let pool = passes_pool(self.context.device)?;
        // SAFETY: trimming releases only memory no buffer holds.
        unsafe { hip!(hipMemPoolTrimTo(pool, 0)) }
    }

    /// Whether the card has queues that run all blocks of a launch at once.
    pub(super) fn cooperates(&self) -> bool {
        self.context.cooperates()
    }

    /// Whether the queues' uses of each other's memory are put in order.
    pub(super) fn tracks(&self) -> bool {
        self.context.tracks()
    }

    /// Puts the queues' uses of each other's memory in order, or not.
    ///
    /// # Safety
    ///
    /// Untracked, the caller syncs the queues; tracked, the memory made meanwhile is on one queue.
    pub(super) unsafe fn set_tracking(&self, tracking: bool) {
        self.context.tracks.store(tracking, Ordering::Relaxed);
    }

    /// Page-locks `bytes` for every GPU, until the registration drops.
    pub(super) fn lock(&self, bytes: &mut [u8]) -> Result<Registered, HipError> {
        /// `hipHostRegisterPortable`.
        const PORTABLE: u32 = 1;
        self.context.bind()?;
        let (at, len) = (bytes.as_mut_ptr(), bytes.len());
        // SAFETY: `bytes` is writable memory of the process, of the length the slice gives.
        unsafe { hip!(hipHostRegister(at.cast(), len, PORTABLE)) }?;
        Ok(Registered {
            locked: Locked::of(at.addr(), len),
            context: Arc::clone(&self.context),
        })
    }

    /// Whether `bytes`, from their first to their last, lie in memory page-locked for the GPUs.
    pub(super) fn is_locked(bytes: &[u8]) -> bool {
        let ends = [bytes.first(), bytes.last()];
        (ends.into_iter())
            .all(|end| end.is_some_and(|byte| Locked::holds(ptr::from_ref(byte).addr())))
    }
}

/// The stretches of host memory page-locked for the GPUs: where each starts, and its bytes.
static LOCKED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// A stretch of host memory page-locked for the GPUs, counted as such until this drops: HIP tells it of the memory it
/// allocated, but not of what it only locked.
#[derive(Debug)]
struct Locked {
    at: usize,
}

impl Locked {
    /// The `bytes` from `at` on, which HIP just locked.
    fn of(at: usize, bytes: usize) -> Self {
        let mut locked = LOCKED.lock().unwrap_or_else(PoisonError::into_inner);
        locked.insert(at, bytes);
        Self { at }
    }

    /// Whether the byte at `at` lies in such a stretch.
    fn holds(at: usize) -> bool {
        let locked = LOCKED.lock().unwrap_or_else(PoisonError::into_inner);
        let before = locked.range(..=at).next_back();
        before.is_some_and(|(start, bytes)| at - start < *bytes)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        let mut locked = LOCKED.lock().unwrap_or_else(PoisonError::into_inner);
        locked.remove(&self.at);
    }
}

/// Host memory HIP registered, page-locked until this drops.
pub(super) struct Registered {
    context: Arc<Context>,
    locked: Locked,
}

impl Drop for Registered {
    fn drop(&mut self) {
        let at = ptr::without_provenance_mut(self.locked.at);
        let bound = self.context.bind();
        // SAFETY: `at` starts memory this lock registered.
        let unlocked = bound.and_then(|()| unsafe { hip!(hipHostUnregister(at)) });
        if let Err(error) = unlocked {
            tracing::warn!(%error, "memory locked for the GPUs could not be let go");
        }
    }
}

/// A pool of GPU memory of its own, so buffers that outlast passes leave the large stretches of the
/// passes' pool whole.
struct Pool(Handle);

// SAFETY: HIP takes a pool's handle from any thread.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool on `device` that hands freed memory back at each wait.
    fn new(device: c_int) -> Result<Self, HipError> {
        let properties = PoolProperties::of(Location::of(device));
        let mut pool = ptr::null_mut();
        // SAFETY: HIP writes the new pool's handle to `pool`.
        unsafe { hip!(hipMemPoolCreate(&raw mut pool, &raw const properties)) }?;
        Ok(Self(pool))
    }

    /// `bytes` of the pool's memory, for work queued on `queue`.
    fn alloc(&self, queue: &Queue, bytes: usize) -> Result<u64, HipError> {
        let (mut at, stream) = (0, queue.own().at());
        // SAFETY: HIP writes the memory's address to `at`, for work queued on the stream.
        unsafe {
            hip!(hipMallocFromPoolAsync(
                &raw mut at,
                bytes.max(1),
                self.0,
                stream
            ))
        }?;
        Ok(at)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: HIP releases the pool once the buffers still taken from it are freed.
        unsafe { hip!(hipMemPoolDestroy(self.0)) }.ok();
    }
}

/// GPU memory at addresses set aside for all it may hold, whose pages come from the start on as it grows.
pub(super) struct Pages {
    context: Arc<Context>,
    /// The streams whose work may use it.
    streams: Vec<Arc<Stream>>,
    at: u64,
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
    pub(super) fn grow(&mut self, bytes: usize) -> Result<(), HipError> {
        let to = bytes.next_multiple_of(self.page);
        assert!(to <= self.aside, "as many bytes as were set aside");
        if to <= self.held {
            return Ok(());
        }
        self.context.bind()?;
        let (len, at) = (to - self.held, self.at + self.held as u64);
        let location = Location::of(self.context.device);
        let (mut memory, properties) = (ptr::null_mut(), AllocationProperties::of(location));
        // SAFETY: HIP writes the memory's handle to `memory`.
        unsafe { hip!(hipMemCreate(&raw mut memory, len, &raw const properties, 0)) }?;
        // SAFETY: the addresses are set aside and have no pages yet.
        let mapped = unsafe { hip!(hipMemMap(at, len, 0, memory, 0)) };
        // SAFETY: mapped memory lives on until it is unmapped, and other memory is of no more use.
        let released = unsafe { hip!(hipMemRelease(memory)) };
        mapped?;
        let rights = AccessRights::all(location);
        // SAFETY: the addresses have just been given their pages.
        let open = unsafe { hip!(hipMemSetAccess(at, len, &raw const rights, 1)) };
        if let Err(error) = released.and(open) {
            // SAFETY: no work uses the new pages yet.
            unsafe { hip!(hipMemUnmap(at, len)) }?;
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
        let bound = self.context.bind();
        let done = bound.and_then(|()| self.streams.iter().try_for_each(|s| s.synchronize()));
        let unmapped = done.and_then(|()| match self.held {
            0 => Ok(()),
            // SAFETY: no work uses the memory any more, and all its pages leave at once.
            held => unsafe { hip!(hipMemUnmap(self.at, held)) },
        });
        if unmapped.is_ok() {
            self.paged.fetch_sub(self.held, Ordering::Relaxed);
        }
        // SAFETY: the addresses were set aside at once, and none has a page.
        let freed = unmapped.and_then(|()| unsafe { hip!(hipMemAddressFree(self.at, self.aside)) });
        if let Err(error) = freed {
            tracing::warn!(%error, "a conversation's memory could not be handed back");
        }
    }
}

/// The bytes of the pages of `device`, where its driver gives memory to addresses page by page.
fn page_on(device: c_int) -> Result<Option<usize>, HipError> {
    /// `hipMemAllocationGranularityMinimum`.
    const LEAST: c_int = 0;
    /// The least bytes to ask for at a time, as the card looks up few large pages sooner than many small ones.
    const LARGE: usize = 2 << 20;
    if attribute(device, Attribute::VirtualMemoryManagementSupported)? == 0 {
        return Ok(None);
    }
    let (mut page, properties) = (0, AllocationProperties::of(Location::of(device)));
    // SAFETY: HIP writes the size of a page to `page`.
    unsafe {
        hip!(hipMemGetAllocationGranularity(
            &raw mut page,
            &raw const properties,
            LEAST
        ))
    }?;
    Ok(Some(LARGE.next_multiple_of(page.max(1))))
}

/// The pool the passes' buffers come from, that of `device`.
fn passes_pool(device: c_int) -> Result<Handle, HipError> {
    let mut pool = ptr::null_mut();
    // SAFETY: HIP writes the device's pool to `pool`.
    unsafe { hip!(hipDeviceGetDefaultMemPool(&raw mut pool, device)) }?;
    Ok(pool)
}

/// The bytes `pool` holds of its GPU's memory, and how many of them no buffer takes.
fn pooled(pool: Handle) -> Result<[usize; 2], HipError> {
    /// `hipMemPoolAttrReservedMemCurrent`.
    const RESERVED: c_int = 5;
    /// `hipMemPoolAttrUsedMemCurrent`.
    const USED: c_int = 7;
    let count = |attribute| {
        let mut bytes = 0_u64;
        // SAFETY: the attribute is a 64-bit value.
        unsafe {
            hip!(hipMemPoolGetAttribute(
                pool,
                attribute,
                (&raw mut bytes).cast()
            ))
        }?;
        Ok(usize::try_from(bytes).expect("a 64-bit host"))
    };
    let (reserved, used) = (count(RESERVED)?, count(USED)?);
    Ok([reserved, reserved.saturating_sub(used)])
}

/// Makes the pool of `device` keep freed memory for later buffers instead of handing it back at each wait.
fn keep_freed_memory(device: c_int) -> Result<(), HipError> {
    /// `hipMemPoolAttrReleaseThreshold`.
    const RELEASE_THRESHOLD: c_int = 4;
    let (pool, mut keep) = (passes_pool(device)?, u64::MAX);
    // SAFETY: the threshold is a 64-bit value.
    unsafe {
        hip!(hipMemPoolSetAttribute(
            pool,
            RELEASE_THRESHOLD,
            (&raw mut keep).cast()
        ))
    }
}
