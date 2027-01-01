//! OpenCL, loaded when first asked for, so yas runs where it is missing: devices, contexts,
//! in-order queues, events, programs and kernels, and device memory by its address, in Intel's
//! unified shared memory where the device has it, else in shared virtual memory.

pub(super) mod cards;
pub(super) mod handles;
mod heap;
mod loader;
#[cfg(test)]
mod tests;

use heap::Heap;
pub(crate) use loader::Loader;

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::mem;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Why OpenCL could not do its work.
#[derive(Debug, thiserror::Error)]
pub enum ClError {
    #[error("OpenCL is not there: {0}")]
    Missing(String),
    #[error("OpenCL failed in {call}: {code}")]
    Call { call: &'static str, code: Code },
    #[error("OpenCL refused the kernel {kernel:?}: {code}")]
    Launch { kernel: &'static CStr, code: Code },
    #[error("the kernels do not build for the OpenCL device: {0}")]
    Build(String),
}

impl ClError {
    /// Whether the device had no memory left for an allocation.
    #[must_use]
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Call { code, .. } | Self::Launch { code, .. } if code.is_full())
    }
}

/// An OpenCL error code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Code(pub i32);

impl Code {
    fn is_full(self) -> bool {
        // Allocation failures, out of resources and of host memory, a size the device refuses.
        matches!(self.0, -4 | -5 | -6 | -61)
    }
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            -1 => "device not found",
            -4 => "memory allocation failure",
            -5 => "out of resources",
            -6 => "out of host memory",
            -11 => "program build failure",
            -30 => "invalid value",
            -33 => "invalid device",
            -36 => "invalid command queue",
            -38 => "invalid memory object",
            -45 => "invalid program executable",
            -46 => "invalid kernel name",
            -48 => "invalid kernel",
            -49 => "invalid argument index",
            -50 => "invalid argument value",
            -51 => "invalid argument size",
            -52 => "invalid kernel arguments",
            -54 => "invalid work group size",
            -55 => "invalid work item size",
            -61 => "invalid buffer size",
            _ => "",
        };
        write!(f, "{} {name}", self.0)
    }
}

type Handle = *mut c_void;

/// Declares the table of OpenCL's entry points, each looked up by its name.
macro_rules! entry_points {
    ($($name:ident: fn($($arg:ty),*) -> $ret:ty;)+) => {
        #[allow(non_snake_case, reason = "named as OpenCL names them")]
        struct Api {
            $($name: unsafe extern "C" fn($($arg),*) -> $ret,)+
        }

        impl Api {
            /// The entry points of the library `library` opened.
            fn of(library: *mut c_void) -> Result<Self, ClError> {
                Ok(Self {
                    $($name: {
                        let name = concat!(stringify!($name), "\0");
                        // SAFETY: the library is open and the name ends in a nul.
                        let at = unsafe { libc::dlsym(library, name.as_ptr().cast()) };
                        if at.is_null() {
                            return Err(ClError::Missing(stringify!($name).to_owned()));
                        }
                        // SAFETY: OpenCL declares the entry point with these arguments.
                        unsafe {
                            mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(at)
                        }
                    },)+
                })
            }
        }
    };
}

entry_points! {
    clGetPlatformIDs: fn(u32, *mut Handle, *mut u32) -> i32;
    clGetPlatformInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clGetDeviceIDs: fn(Handle, u64, u32, *mut Handle, *mut u32) -> i32;
    clGetDeviceInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clCreateContext: fn(*const isize, u32, *const Handle, *const c_void, *mut c_void, *mut i32)
        -> Handle;
    clReleaseContext: fn(Handle) -> i32;
    clCreateCommandQueueWithProperties: fn(Handle, Handle, *const u64, *mut i32) -> Handle;
    clReleaseCommandQueue: fn(Handle) -> i32;
    clFinish: fn(Handle) -> i32;
    clFlush: fn(Handle) -> i32;
    clCreateProgramWithSource: fn(Handle, u32, *const *const c_char, *const usize, *mut i32)
        -> Handle;
    clBuildProgram: fn(Handle, u32, *const Handle, *const c_char, *const c_void, *mut c_void)
        -> i32;
    clGetProgramBuildInfo: fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clReleaseProgram: fn(Handle) -> i32;
    clCreateKernel: fn(Handle, *const c_char, *mut i32) -> Handle;
    clReleaseKernel: fn(Handle) -> i32;
    clGetKernelInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clGetKernelArgInfo: fn(Handle, u32, u32, usize, *mut c_void, *mut usize) -> i32;
    clGetKernelWorkGroupInfo: fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clSetKernelArg: fn(Handle, u32, usize, *const c_void) -> i32;
    clSetKernelArgSVMPointer: fn(Handle, u32, *const c_void) -> i32;
    clSetKernelExecInfo: fn(Handle, u32, usize, *const c_void) -> i32;
    clEnqueueNDRangeKernel: fn(Handle, Handle, u32, *const usize, *const usize, *const usize, u32,
        *const Handle, *mut Handle) -> i32;
    clEnqueueMarkerWithWaitList: fn(Handle, u32, *const Handle, *mut Handle) -> i32;
    clEnqueueBarrierWithWaitList: fn(Handle, u32, *const Handle, *mut Handle) -> i32;
    clWaitForEvents: fn(u32, *const Handle) -> i32;
    clGetEventInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clGetEventProfilingInfo: fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clReleaseEvent: fn(Handle) -> i32;
    clSVMAlloc: fn(Handle, u64, usize, u32) -> *mut c_void;
    clSVMFree: fn(Handle, *mut c_void) -> ();
    clEnqueueSVMMemcpy: fn(Handle, u32, *mut c_void, *const c_void, usize, u32, *const Handle,
        *mut Handle) -> i32;
    clEnqueueSVMMemFill: fn(Handle, *mut c_void, *const c_void, usize, usize, u32, *const Handle,
        *mut Handle) -> i32;
    clGetExtensionFunctionAddressForPlatform: fn(Handle, *const c_char) -> *mut c_void;
}

/// Declares the table of Intel's unified shared memory, an extension each platform gives its own
/// entry points for.
macro_rules! usm_points {
    ($($name:ident: fn($($arg:ty),*) -> $ret:ty;)+) => {
        #[allow(non_snake_case, reason = "named as OpenCL names them")]
        struct Usm {
            $($name: unsafe extern "C" fn($($arg),*) -> $ret,)+
        }

        impl Usm {
            /// The entry points of `platform`'s unified shared memory, where it has them all.
            fn of(api: &Api, platform: Handle) -> Option<Self> {
                Some(Self {
                    $($name: {
                        let name = concat!(stringify!($name), "\0");
                        // SAFETY: the platform is OpenCL's and the name ends in a nul.
                        let at = unsafe {
                            (api.clGetExtensionFunctionAddressForPlatform)(platform, name.as_ptr().cast())
                        };
                        if at.is_null() {
                            return None;
                        }
                        // SAFETY: Intel's extension declares the entry point with these arguments.
                        unsafe {
                            mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(at)
                        }
                    },)+
                })
            }
        }
    };
}

usm_points! {
    clDeviceMemAllocINTEL: fn(Handle, Handle, *const u64, usize, u32, *mut i32) -> *mut c_void;
    clHostMemAllocINTEL: fn(Handle, *const u64, usize, u32, *mut i32) -> *mut c_void;
    clMemFreeINTEL: fn(Handle, *mut c_void) -> i32;
    clSetKernelArgMemPointerINTEL: fn(Handle, u32, *const c_void) -> i32;
    clEnqueueMemcpyINTEL: fn(Handle, u32, *mut c_void, *const c_void, usize, u32, *const Handle,
        *mut Handle) -> i32;
    clEnqueueMemFillINTEL: fn(Handle, *mut c_void, *const c_void, usize, usize, u32,
        *const Handle, *mut Handle) -> i32;
}

/// Intel's count of the work-groups of a kernel that its device runs at once: queue, kernel,
/// dimensions, offset, work-group size, and where the count goes.
type ResidentCount =
    unsafe extern "C" fn(Handle, Handle, u32, *const usize, *const usize, *mut usize) -> i32;

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_PLATFORM_VENDOR: u32 = 0x0903;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: u32 = 0x1004;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: u32 = 0x1010;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_DEVICE_LOCAL_MEM_SIZE: u32 = 0x1023;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DRIVER_VERSION: u32 = 0x102D;
const CL_DEVICE_EXTENSIONS: u32 = 0x1030;
const CL_DEVICE_OPENCL_C_VERSION: u32 = 0x103D;
const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;
const CL_DEVICE_NUM_SLICES_INTEL: u32 = 0x4252;
const CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL: u32 = 0x4253;
const CL_DEVICE_SUB_GROUP_SIZES_INTEL: u32 = 0x4108;
const CL_CONTEXT_PLATFORM: isize = 0x1084;
const CL_QUEUE_PROPERTIES: u64 = 0x1093;
const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const CL_KERNEL_NUM_ARGS: u32 = 0x1191;
const CL_KERNEL_ARG_ADDRESS_QUALIFIER: u32 = 0x1196;
const CL_KERNEL_ARG_ADDRESS_GLOBAL: u64 = 0x119B;
const CL_KERNEL_ARG_ADDRESS_CONSTANT: u64 = 0x119D;
const CL_KERNEL_WORK_GROUP_SIZE: u32 = 0x11B0;
const CL_KERNEL_COMPILE_WORK_GROUP_SIZE: u32 = 0x11B1;
const CL_EVENT_COMMAND_EXECUTION_STATUS: u32 = 0x11D3;
const CL_PROFILING_COMMAND_END: u32 = 0x1283;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL: u32 = 0x4200;
const CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL: u32 = 0x4201;
const CL_TRUE: u32 = 1;
const CL_FALSE: u32 = 0;

/// Bytes device memory aligns to: the widest load a kernel makes, and the CUDA kernels' own.
const ALIGN: u32 = 256;

/// OpenCL's entry points, once loaded.
fn api() -> Result<&'static Api, ClError> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    let loaded = API.get_or_init(|| {
        // SAFETY: the name ends in a nul; the library stays open for the process.
        let library = unsafe { libc::dlopen(c"libOpenCL.so.1".as_ptr(), libc::RTLD_NOW) };
        if library.is_null() {
            return Err("no libOpenCL.so.1".to_owned());
        }
        Api::of(library).map_err(|error| error.to_string())
    });
    loaded
        .as_ref()
        .map_err(|missing| ClError::Missing(missing.clone()))
}

/// `code` as a result of `call`.
fn checked(call: &'static str, code: i32) -> Result<(), ClError> {
    if code == 0 {
        Ok(())
    } else {
        Err(ClError::Call {
            call,
            code: Code(code),
        })
    }
}

/// The bytes `info` gives for `param` of an object, asked for twice: for their size, then them.
fn info_bytes(
    call: &'static str,
    info: impl Fn(usize, *mut c_void, *mut usize) -> i32,
) -> Result<Vec<u8>, ClError> {
    let mut size = 0;
    checked(call, info(0, ptr::null_mut(), &raw mut size))?;
    let mut bytes = vec![0_u8; size];
    checked(call, info(size, bytes.as_mut_ptr().cast(), ptr::null_mut()))?;
    Ok(bytes)
}

/// The text of `bytes`, up to its nul.
fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// The first eight bytes of `bytes` as a number, as OpenCL gives sizes and counts.
fn number(bytes: &[u8]) -> u64 {
    let mut word = [0_u8; 8];
    let n = bytes.len().min(8);
    word[..n].copy_from_slice(&bytes[..n]);
    u64::from_le_bytes(word)
}

/// A GPU OpenCL lists, with what yas needs to know of it.
#[derive(Clone, Debug)]
pub struct Device {
    id: Handle,
    platform: Handle,
    /// The vendor of the platform that lists it.
    pub platform_vendor: String,
    pub name: String,
    pub driver: String,
    pub extensions: String,
    /// The version of OpenCL C its compiler takes, as `OpenCL C <major>.<minor> ...`.
    pub opencl_c: String,
    /// Its compute units: on Intel's GPUs, which report execution units there, the Xe-cores.
    pub compute_units: u32,
    pub memory: u64,
    /// The most bytes one allocation may hold.
    pub largest_allocation: u64,
    /// Bytes of local memory a work-group may take.
    pub local_memory: u64,
    pub max_group: usize,
    /// The sizes of subgroups its kernels may ask for, where it tells.
    pub subgroup_sizes: Vec<usize>,
    /// Whether it shares the host's memory, as a GPU inside the processor does.
    pub integrated: bool,
}

// SAFETY: OpenCL's device and platform handles are the same on every thread.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl Device {
    /// Whether it reports `extension`.
    #[must_use]
    pub fn has(&self, extension: &str) -> bool {
        self.extensions.split_whitespace().any(|e| e == extension)
    }

    /// Whether NVIDIA's platform lists it, as CUDA runs the same GPU.
    #[must_use]
    pub fn is_nvidia(&self) -> bool {
        self.platform_vendor.contains("NVIDIA")
    }

    /// Whether AMD's platform lists it, as HIP runs the same GPU.
    #[must_use]
    pub fn is_amd(&self) -> bool {
        self.platform_vendor.contains("Advanced Micro Devices")
    }

    /// Whether its compiler takes OpenCL C 2.0 or later.
    #[must_use]
    pub fn takes_opencl_c_2(&self) -> bool {
        let version = self.opencl_c.strip_prefix("OpenCL C ").unwrap_or("");
        version
            .split('.')
            .next()
            .and_then(|major| major.parse::<u32>().ok())
            >= Some(2)
    }
}

/// Every GPU of every OpenCL platform, in the order the platforms list them.
///
/// # Errors
///
/// [`ClError::Missing`] without OpenCL, [`ClError::Call`] when a platform cannot list its devices.
pub fn devices() -> Result<Vec<Device>, ClError> {
    let api = api()?;
    let mut count = 0;
    // SAFETY: OpenCL writes the number of platforms to `count`.
    let listed = unsafe { (api.clGetPlatformIDs)(0, ptr::null_mut(), &raw mut count) };
    if listed == -1001 || count == 0 {
        return Ok(Vec::new());
    }
    checked("clGetPlatformIDs", listed)?;
    let mut platforms = vec![ptr::null_mut(); count as usize];
    // SAFETY: `platforms` holds `count` handles.
    checked("clGetPlatformIDs", unsafe {
        (api.clGetPlatformIDs)(count, platforms.as_mut_ptr(), ptr::null_mut())
    })?;
    let mut devices = Vec::new();
    for platform in platforms {
        let vendor = info_bytes("clGetPlatformInfo", |size, value, written| {
            // SAFETY: OpenCL writes up to `size` bytes to `value`.
            unsafe { (api.clGetPlatformInfo)(platform, CL_PLATFORM_VENDOR, size, value, written) }
        })?;
        let mut count = 0;
        // SAFETY: OpenCL writes the number of the platform's GPUs to `count`.
        let found = unsafe {
            (api.clGetDeviceIDs)(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                ptr::null_mut(),
                &raw mut count,
            )
        };
        if found == -1 || count == 0 {
            continue;
        }
        checked("clGetDeviceIDs", found)?;
        let mut ids = vec![ptr::null_mut(); count as usize];
        // SAFETY: `ids` holds `count` handles.
        checked("clGetDeviceIDs", unsafe {
            (api.clGetDeviceIDs)(
                platform,
                CL_DEVICE_TYPE_GPU,
                count,
                ids.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        for id in ids {
            devices.push(described(api, platform, id, text(&vendor))?);
        }
    }
    Ok(devices)
}

/// The device `id` of `platform`, with what OpenCL tells of it.
fn described(
    api: &Api,
    platform: Handle,
    id: Handle,
    platform_vendor: String,
) -> Result<Device, ClError> {
    let info = |param| {
        info_bytes("clGetDeviceInfo", |size, value, written| {
            // SAFETY: OpenCL writes up to `size` bytes to `value`.
            unsafe { (api.clGetDeviceInfo)(id, param, size, value, written) }
        })
    };
    let subgroup_sizes = info(CL_DEVICE_SUB_GROUP_SIZES_INTEL).map_or_else(
        |_| Vec::new(),
        |bytes| {
            (bytes.as_chunks::<{ size_of::<usize>() }>().0.iter())
                .map(|size| usize::try_from(number(size)).unwrap_or(0))
                .collect()
        },
    );
    let count = |param| info(param).map(|bytes| u32::try_from(number(&bytes)).unwrap_or(0));
    // Intel's GPUs count execution units as compute units; their sub-slices are the Xe-cores.
    let xe_cores = count(CL_DEVICE_NUM_SLICES_INTEL)
        .and_then(|slices| Ok(slices * count(CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL)?));
    Ok(Device {
        id,
        platform,
        platform_vendor,
        name: text(&info(CL_DEVICE_NAME)?),
        driver: text(&info(CL_DRIVER_VERSION)?),
        extensions: text(&info(CL_DEVICE_EXTENSIONS)?),
        opencl_c: text(&info(CL_DEVICE_OPENCL_C_VERSION)?),
        compute_units: match xe_cores {
            Ok(cores) if cores > 0 => cores,
            _ => count(CL_DEVICE_MAX_COMPUTE_UNITS)?,
        },
        memory: number(&info(CL_DEVICE_GLOBAL_MEM_SIZE)?),
        largest_allocation: number(&info(CL_DEVICE_MAX_MEM_ALLOC_SIZE)?),
        local_memory: number(&info(CL_DEVICE_LOCAL_MEM_SIZE)?),
        max_group: usize::try_from(number(&info(CL_DEVICE_MAX_WORK_GROUP_SIZE)?)).unwrap_or(0),
        subgroup_sizes,
        integrated: info(CL_DEVICE_HOST_UNIFIED_MEMORY).is_ok_and(|bytes| number(&bytes) != 0),
    })
}

/// Held around each call to NVIDIA's shared virtual memory, which fails a third of the calls that
/// threads make at once.
static SVM: Mutex<()> = Mutex::new(());

/// Whether the queues of one user of a device wait for each other's work on the memory they share.
#[derive(Debug)]
pub struct Tracking(AtomicBool);

impl Tracking {
    /// Tracking that is on, for the queues of a new user.
    #[must_use]
    pub fn on() -> Arc<Self> {
        Arc::new(Self(AtomicBool::new(true)))
    }

    #[must_use]
    pub fn is_on(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub fn set(&self, on: bool) {
        self.0.store(on, Ordering::Relaxed);
    }
}

/// A context on one device, with the memory it hands out and frees once the queues are past it.
pub struct Context {
    handle: Handle,
    device: Device,
    /// Intel's unified shared memory, where the device has it; else shared virtual memory.
    usm: Option<Usm>,
    /// Intel's count of the work-groups that run at once, where the platform has it.
    resident: Option<ResidentCount>,
    /// Bytes of device memory taken from OpenCL and not yet given back.
    allocated: AtomicUsize,
    /// The blocks small allocations are spans of, and the large allocations.
    heap: Mutex<Heap>,
    /// Memory freed that work may still use.
    freed: Mutex<Vec<Free>>,
    /// The queue and the end of the last launch whose work-groups wait for each other: the next
    /// waits for it, as two at once could each hold the compute units the other waits for.
    alone: Mutex<Option<(Handle, Event)>>,
    /// The programs built, by the address of their source and their options.
    programs: Mutex<Vec<(usize, String, Arc<Program>)>>,
}

/// Memory freed, with the events the queues reach once no work uses it.
#[derive(Debug)]
struct Free {
    at: u64,
    bytes: usize,
    done: Vec<Arc<Event>>,
}

// SAFETY: OpenCL's contexts are safe to use from any thread; `freed` is behind a lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("device", &self.device.name)
            .finish_non_exhaustive()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let freed = mem::take(self.freed.get_mut().unwrap_or_else(PoisonError::into_inner));
        for free in freed {
            for event in &free.done {
                event.synchronize().ok();
            }
        }
        let heap = self.heap.get_mut().unwrap_or_else(PoisonError::into_inner);
        for (at, _) in heap.held().collect::<Vec<_>>() {
            self.release(at);
        }
        if let Ok(api) = api() {
            // SAFETY: the context is this one's, used no more.
            unsafe { (api.clReleaseContext)(self.handle) };
        }
    }
}

impl Context {
    /// A context on `device`.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot make one.
    pub fn new(device: &Device) -> Result<Arc<Self>, ClError> {
        let api = api()?;
        let properties = [CL_CONTEXT_PLATFORM, device.platform as isize, 0];
        let mut code = 0;
        // SAFETY: the properties end in 0 and the device is the platform's.
        let handle = unsafe {
            (api.clCreateContext)(
                properties.as_ptr(),
                1,
                &raw const device.id,
                ptr::null(),
                ptr::null_mut(),
                &raw mut code,
            )
        };
        checked("clCreateContext", code)?;
        let usm = (device.has("cl_intel_unified_shared_memory"))
            .then(|| Usm::of(api, device.platform))
            .flatten();
        let name = c"clGetKernelMaxConcurrentWorkGroupCountINTEL";
        // SAFETY: the platform is OpenCL's and the name ends in a nul.
        let at = unsafe {
            (api.clGetExtensionFunctionAddressForPlatform)(device.platform, name.as_ptr())
        };
        // SAFETY: Intel's runtime declares the entry point with these arguments.
        let resident =
            (!at.is_null()).then(|| unsafe { mem::transmute::<*mut c_void, ResidentCount>(at) });
        Ok(Arc::new(Self {
            handle,
            device: device.clone(),
            usm,
            resident,
            allocated: AtomicUsize::new(0),
            heap: Mutex::default(),
            freed: Mutex::default(),
            alone: Mutex::default(),
            programs: Mutex::default(),
        }))
    }

    /// The process's context on `device`, made at the first call, as every user of a device
    /// shares its memory and programs.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot make one.
    pub fn of(device: &Device) -> Result<Arc<Self>, ClError> {
        static CONTEXTS: Mutex<Vec<Arc<Context>>> = Mutex::new(Vec::new());
        let mut contexts = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(context) = contexts
            .iter()
            .find(|context| context.device.id == device.id)
        {
            return Ok(Arc::clone(context));
        }
        let context = Self::new(device)?;
        contexts.push(Arc::clone(&context));
        Ok(context)
    }

    /// `source` built with `options`, once for the context.
    ///
    /// # Errors
    ///
    /// [`ClError::Build`] with the compiler's log when the source does not build.
    pub fn program(&self, source: &'static str, options: &str) -> Result<Arc<Program>, ClError> {
        let key = source.as_ptr().addr();
        let mut programs = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
        let built = programs
            .iter()
            .find(|(at, with, _)| *at == key && with == options);
        if let Some((.., program)) = built {
            return Ok(Arc::clone(program));
        }
        let program = Arc::new(Program::build(self, source, options)?);
        programs.push((key, options.to_owned(), Arc::clone(&program)));
        Ok(program)
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether kernels reach host memory by its address, as Intel's unified shared memory lets.
    pub fn shares_host(&self) -> bool {
        self.usm.is_some()
    }

    /// Bytes of device memory taken from OpenCL and not yet given back.
    pub fn allocated(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    /// Bytes of device memory taken from OpenCL that no allocation holds.
    pub fn unused(&self) -> usize {
        (self.heap.lock().unwrap_or_else(PoisonError::into_inner)).unused()
    }

    /// `bytes` of device memory, at its address.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the device cannot hold them.
    pub fn alloc(&self, bytes: usize) -> Result<u64, ClError> {
        self.collect();
        let full = |got: &Result<u64, ClError>| matches!(got, Err(error) if error.is_full());
        let mut got = self.alloc_held(bytes);
        if full(&got) && self.wait_for_frees() {
            got = self.alloc_held(bytes);
        }
        if full(&got) && self.shed(usize::MAX) {
            got = self.alloc_held(bytes);
        }
        got
    }

    /// `bytes` of the memory the heap holds, or of memory taken from OpenCL for it, which kept
    /// allocations make way for where the device has no more.
    fn alloc_held(&self, bytes: usize) -> Result<u64, ClError> {
        let mut heap = self.heap.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = heap.take(bytes) {
            return Ok(at);
        }
        let size = Heap::grows_by(bytes);
        let memory = usize::try_from(self.device.memory).unwrap_or(usize::MAX);
        self.release_all(heap.shed((self.allocated() + size).saturating_sub(memory)));
        Ok(heap.grow(self.alloc_now(size)?, bytes))
    }

    /// Gives OpenCL the allocations kept longest back, until they hold `bytes`; whether there were
    /// any.
    fn shed(&self, bytes: usize) -> bool {
        let shed = (self.heap.lock().unwrap_or_else(PoisonError::into_inner)).shed(bytes);
        let any = !shed.is_empty();
        self.release_all(shed);
        any
    }

    /// Gives `allocations`, at their addresses and with their sizes, back to OpenCL.
    fn release_all(&self, allocations: impl IntoIterator<Item = (u64, usize)>) {
        for (at, bytes) in allocations {
            self.release(at);
            self.allocated.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Waits for the work that holds memory freed, and frees it; whether there was any.
    fn wait_for_frees(&self) -> bool {
        // Held here, the events outlive the wait while another thread collects their frees.
        let events: Vec<Arc<Event>> = (self.freed.lock().unwrap_or_else(PoisonError::into_inner))
            .iter()
            .flat_map(|free| free.done.iter().map(Arc::clone))
            .collect();
        if events.is_empty() {
            return false;
        }
        if let Ok(api) = api() {
            let handles: Vec<Handle> = events.iter().map(|event| event.0).collect();
            let count = u32::try_from(handles.len()).unwrap_or(u32::MAX);
            // SAFETY: `events` keeps the events live.
            unsafe { (api.clWaitForEvents)(count, handles.as_ptr()) };
        }
        self.collect();
        true
    }

    /// `bytes` of device memory, at its address, or the error of a full device.
    fn alloc_now(&self, bytes: usize) -> Result<u64, ClError> {
        let api = api()?;
        let size = bytes.max(1);
        let at = if let Some(usm) = &self.usm {
            let mut code = 0;
            // SAFETY: the context and device are live; OpenCL writes its code to `code`.
            let at = unsafe {
                (usm.clDeviceMemAllocINTEL)(
                    self.handle,
                    self.device.id,
                    ptr::null(),
                    size,
                    ALIGN,
                    &raw mut code,
                )
            };
            checked("clDeviceMemAllocINTEL", code)?;
            at
        } else {
            let _alone = SVM.lock().unwrap_or_else(PoisonError::into_inner);
            // NVIDIA's allocator fails now and then, also one call at a time.
            (0..3)
                // SAFETY: the context is live.
                .map(|_| unsafe { (api.clSVMAlloc)(self.handle, CL_MEM_READ_WRITE, size, ALIGN) })
                .find(|at| !at.is_null())
                .unwrap_or(ptr::null_mut())
        };
        if at.is_null() {
            return Err(ClError::Call {
                call: "clSVMAlloc",
                code: Code(-4),
            });
        }
        self.allocated.fetch_add(size, Ordering::Relaxed);
        Ok(at.expose_provenance() as u64)
    }

    /// Frees the `bytes` at `at` once the queues reach each of `done`.
    pub fn free(&self, at: u64, bytes: usize, done: Vec<Event>) {
        let free = Free {
            at,
            bytes: bytes.max(1),
            done: done.into_iter().map(Arc::new).collect(),
        };
        (self.freed.lock().unwrap_or_else(PoisonError::into_inner)).push(free);
        self.collect();
    }

    /// Frees the memory no queued work uses any more.
    fn collect(&self) {
        let mut freed = self.freed.lock().unwrap_or_else(PoisonError::into_inner);
        let mut kept = Vec::with_capacity(freed.len());
        for free in freed.drain(..) {
            if (free.done.iter()).all(|event| event.is_complete().unwrap_or(true)) {
                self.give_back(free.at, free.bytes);
            } else {
                kept.push(free);
            }
        }
        *freed = kept;
    }

    /// Gives the `bytes` at `at` back to the heap, which may give a block back to OpenCL.
    fn give_back(&self, at: u64, bytes: usize) {
        self.release_all(
            (self.heap.lock().unwrap_or_else(PoisonError::into_inner)).give(at, bytes),
        );
    }

    /// Gives the memory at `at` back to OpenCL.
    fn release(&self, at: u64) {
        let Ok(api) = api() else { return };
        let at = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(at).unwrap_or(0));
        if let Some(usm) = &self.usm {
            // SAFETY: no work uses the memory any more.
            unsafe { (usm.clMemFreeINTEL)(self.handle, at) };
        } else {
            let _alone = SVM.lock().unwrap_or_else(PoisonError::into_inner);
            // SAFETY: as above.
            unsafe { (api.clSVMFree)(self.handle, at) };
        }
    }

    /// `bytes` of host memory the device copies from and writes directly, where it has Intel's
    /// unified shared memory.
    pub fn host_alloc(&self, bytes: usize) -> Option<*mut u8> {
        let usm = self.usm.as_ref()?;
        let mut code = 0;
        // SAFETY: the context is live; OpenCL writes its code to `code`.
        let at = unsafe {
            (usm.clHostMemAllocINTEL)(self.handle, ptr::null(), bytes.max(1), ALIGN, &raw mut code)
        };
        (code == 0 && !at.is_null()).then_some(at.cast())
    }

    /// Frees host memory of [`Context::host_alloc`].
    ///
    /// # Safety
    ///
    /// No queued work uses the memory.
    pub unsafe fn host_free(&self, at: *mut u8) {
        if let Some(usm) = &self.usm {
            // SAFETY: as the caller ensures.
            unsafe { (usm.clMemFreeINTEL)(self.handle, at.cast()) };
        }
    }
}

/// A point in a queue, which the device reaches once the work queued before it is done.
#[derive(Debug)]
pub struct Event(Handle);

// SAFETY: OpenCL's events are safe to use from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the event is this one's, used no more.
            unsafe { (api.clReleaseEvent)(self.0) };
        }
    }
}

impl Event {
    /// Waits until the device reaches it.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the work before it failed.
    pub fn synchronize(&self) -> Result<(), ClError> {
        let api = api()?;
        // SAFETY: the event is live.
        checked("clWaitForEvents", unsafe {
            (api.clWaitForEvents)(1, &raw const self.0)
        })
    }

    /// Whether the device is past it.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the work before it failed.
    pub fn is_complete(&self) -> Result<bool, ClError> {
        let api = api()?;
        let mut status = 1_i32;
        // SAFETY: OpenCL writes the event's status to `status`.
        checked("clGetEventInfo", unsafe {
            (api.clGetEventInfo)(
                self.0,
                CL_EVENT_COMMAND_EXECUTION_STATUS,
                size_of::<i32>(),
                (&raw mut status).cast(),
                ptr::null_mut(),
            )
        })?;
        if status < 0 {
            return Err(ClError::Call {
                call: "a command before an event",
                code: Code(status),
            });
        }
        Ok(status == 0)
    }

    /// When the device reached it, in nanoseconds of its own clock, on a queue that times; waits until it does.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the work before it failed or the queue does not time its work.
    pub fn reached_ns(&self) -> Result<u64, ClError> {
        // A queue may be done a little before its events are said to be.
        self.synchronize()?;
        let api = api()?;
        let mut at = 0_u64;
        // SAFETY: OpenCL writes the time to `at`.
        checked("clGetEventProfilingInfo", unsafe {
            (api.clGetEventProfilingInfo)(
                self.0,
                CL_PROFILING_COMMAND_END,
                size_of::<u64>(),
                (&raw mut at).cast(),
                ptr::null_mut(),
            )
        })?;
        Ok(at)
    }
}

/// An in-order queue of a context, which runs its work one after another.
pub struct Queue {
    handle: Handle,
    context: Arc<Context>,
    tracking: Arc<Tracking>,
    /// Bytes queued to copy to the device, kept until the queue reaches each event.
    kept: Mutex<Vec<(Vec<u8>, Event)>>,
}

// SAFETY: OpenCL's queues are safe to use from any thread.
unsafe impl Send for Queue {}
// SAFETY: as above.
unsafe impl Sync for Queue {}

impl fmt::Debug for Queue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Queue")
            .field("context", &self.context)
            .finish_non_exhaustive()
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the queue is this one's; finishing it lets the memory it used go.
            unsafe {
                (api.clFinish)(self.handle);
                (api.clReleaseCommandQueue)(self.handle);
            }
        }
    }
}

/// What a kernel takes as an argument.
#[derive(Clone, Debug)]
pub enum Arg {
    /// Device memory at an address, for a pointer to global memory.
    Memory(u64),
    /// A plain value's bytes.
    Value(Vec<u8>),
}

impl Queue {
    /// An in-order queue on `context`, which records when its work ran where `timed`.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot make one.
    pub fn new(
        context: &Arc<Context>,
        tracking: &Arc<Tracking>,
        timed: bool,
    ) -> Result<Arc<Self>, ClError> {
        let api = api()?;
        let profiling = if timed { CL_QUEUE_PROFILING_ENABLE } else { 0 };
        let properties = [CL_QUEUE_PROPERTIES, profiling, 0];
        let mut code = 0;
        // SAFETY: the properties end in 0; the device is the context's.
        let handle = unsafe {
            (api.clCreateCommandQueueWithProperties)(
                context.handle,
                context.device.id,
                properties.as_ptr(),
                &raw mut code,
            )
        };
        checked("clCreateCommandQueueWithProperties", code)?;
        Ok(Arc::new(Self {
            handle,
            context: Arc::clone(context),
            tracking: Arc::clone(tracking),
            kept: Mutex::default(),
        }))
    }

    #[must_use]
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// Whether a queue that uses this one's memory waits for its work on it.
    #[must_use]
    pub fn tracks(&self) -> bool {
        self.tracking.is_on()
    }

    /// The event out of an enqueue, which OpenCL writes to the handle `enqueue` is given.
    fn enqueued(
        call: &'static str,
        enqueue: impl FnOnce(*mut Handle) -> i32,
    ) -> Result<Event, ClError> {
        let mut event = ptr::null_mut();
        checked(call, enqueue(&raw mut event))?;
        Ok(Event(event))
    }

    /// Queues a copy of `bytes` bytes from `from` to `to`, waiting for it where `blocking`.
    ///
    /// # Safety
    ///
    /// Both hold as many bytes; host memory stays until the queue copied it.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot queue the copy.
    pub unsafe fn copy_raw(
        &self,
        to: *mut c_void,
        from: *const c_void,
        bytes: usize,
        blocking: bool,
    ) -> Result<(), ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.copy_with(to, from, bytes, blocking, ptr::null_mut()) }
    }

    /// Queues a copy of `bytes` to the device memory at `to`, keeping them until it is done.
    ///
    /// # Safety
    ///
    /// `to` holds as many bytes.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot queue the copy.
    pub unsafe fn upload_owned(&self, to: u64, bytes: Vec<u8>) -> Result<(), ClError> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.collect();
        let to = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(to).unwrap_or(0));
        let mut event = ptr::null_mut();
        // SAFETY: as the caller ensures; the bytes stay in `kept` until the copy is done.
        unsafe {
            self.copy_with(
                to,
                bytes.as_ptr().cast(),
                bytes.len(),
                false,
                &raw mut event,
            )
        }?;
        let event = Event(event);
        (self.kept.lock().unwrap_or_else(PoisonError::into_inner)).push((bytes, event));
        Ok(())
    }

    /// Lets go of the bytes of the uploads that are done.
    fn collect(&self) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.retain(|(_, done)| !done.is_complete().unwrap_or(true));
    }

    /// [`Queue::copy_raw`], its event written to `event` unless that is null.
    ///
    /// # Safety
    ///
    /// As [`Queue::copy_raw`].
    unsafe fn copy_with(
        &self,
        to: *mut c_void,
        from: *const c_void,
        bytes: usize,
        blocking: bool,
        event: *mut Handle,
    ) -> Result<(), ClError> {
        if bytes == 0 {
            return Ok(());
        }
        let api = api()?;
        let blocking = if blocking { CL_TRUE } else { CL_FALSE };
        let (call, code) = match &self.context.usm {
            // SAFETY: as the caller ensures.
            Some(usm) => ("clEnqueueMemcpyINTEL", unsafe {
                (usm.clEnqueueMemcpyINTEL)(
                    self.handle,
                    blocking,
                    to,
                    from,
                    bytes,
                    0,
                    ptr::null(),
                    event,
                )
            }),
            // SAFETY: as the caller ensures.
            None => ("clEnqueueSVMMemcpy", unsafe {
                (api.clEnqueueSVMMemcpy)(
                    self.handle,
                    blocking,
                    to,
                    from,
                    bytes,
                    0,
                    ptr::null(),
                    event,
                )
            }),
        };
        checked(call, code)
    }

    /// Queues the setting of the `bytes` bytes at `at` to `pattern` over and over.
    ///
    /// # Safety
    ///
    /// `at` holds as many bytes, a whole number of patterns.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot queue the filling.
    pub unsafe fn fill_raw(&self, at: u64, pattern: &[u8], bytes: usize) -> Result<(), ClError> {
        if bytes == 0 {
            return Ok(());
        }
        let api = api()?;
        let to = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(at).unwrap_or(0));
        let pattern_at = pattern.as_ptr().cast();
        let (call, code) = match &self.context.usm {
            // SAFETY: as the caller ensures; OpenCL copies the pattern before returning.
            Some(usm) => ("clEnqueueMemFillINTEL", unsafe {
                (usm.clEnqueueMemFillINTEL)(
                    self.handle,
                    to,
                    pattern_at,
                    pattern.len(),
                    bytes,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            }),
            // SAFETY: as above.
            None => ("clEnqueueSVMMemFill", unsafe {
                (api.clEnqueueSVMMemFill)(
                    self.handle,
                    to,
                    pattern_at,
                    pattern.len(),
                    bytes,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            }),
        };
        checked(call, code)
    }

    /// Waits until the queue's work is done.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the work failed.
    pub fn synchronize(&self) -> Result<(), ClError> {
        let api = api()?;
        // SAFETY: the queue is live.
        checked("clFinish", unsafe { (api.clFinish)(self.handle) })?;
        self.context.collect();
        self.collect();
        Ok(())
    }

    /// Hands the work queued so far to the device.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the queue cannot take more work.
    pub fn flush(&self) -> Result<(), ClError> {
        let api = api()?;
        // SAFETY: the queue is live.
        checked("clFlush", unsafe { (api.clFlush)(self.handle) })
    }

    /// An event at the end of the queue's work.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot queue it.
    pub fn record(&self) -> Result<Event, ClError> {
        let api = api()?;
        let marker = Self::enqueued("clEnqueueMarkerWithWaitList", |event| {
            // SAFETY: the queue is live; OpenCL writes the marker's event.
            unsafe { (api.clEnqueueMarkerWithWaitList)(self.handle, 0, ptr::null(), event) }
        })?;
        // The marker is there to be waited for, from other queues too: the work before it goes.
        self.flush()?;
        Ok(marker)
    }

    /// Makes the work queued from now on wait for `events`.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL cannot queue the wait.
    pub fn wait(&self, events: &[&Event]) -> Result<(), ClError> {
        let api = api()?;
        let handles: Vec<Handle> = events.iter().map(|event| event.0).collect();
        let count = u32::try_from(handles.len()).unwrap_or(u32::MAX);
        // SAFETY: the queue and events are live.
        checked("clEnqueueBarrierWithWaitList", unsafe {
            (api.clEnqueueBarrierWithWaitList)(
                self.handle,
                count,
                handles.as_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Queues `kernel` over `groups` work-groups of `group` work-items, with `args` and, where
    /// the kernel takes one more, `local` bytes of local memory as its last.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when OpenCL refuses an argument or the launch.
    pub unsafe fn launch(
        &self,
        kernel: &Kernel,
        args: &[Arg],
        groups: [u32; 3],
        group: [u32; 3],
        local: u32,
    ) -> Result<(), ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.launch_with(kernel, args, groups, group, local, false) }
    }

    /// [`Queue::launch`] of a kernel whose work-groups wait for each other, after the last such
    /// launch on the device.
    ///
    /// # Safety
    ///
    /// As [`Queue::launch`].
    ///
    /// # Errors
    ///
    /// As [`Queue::launch`].
    pub unsafe fn launch_alone(
        &self,
        kernel: &Kernel,
        args: &[Arg],
        groups: [u32; 3],
        group: [u32; 3],
        local: u32,
    ) -> Result<(), ClError> {
        // SAFETY: as the caller ensures.
        unsafe { self.launch_with(kernel, args, groups, group, local, true) }
    }

    /// [`Queue::launch`], [`Queue::launch_alone`] where `alone`.
    unsafe fn launch_with(
        &self,
        kernel: &Kernel,
        args: &[Arg],
        groups: [u32; 3],
        group: [u32; 3],
        local: u32,
        alone: bool,
    ) -> Result<(), ClError> {
        let api = api()?;
        // An address given as a number goes to a pointer as memory, and a zero as null.
        let at = |index: u32, arg: &Arg| match arg {
            Arg::Memory(at) => Some(*at),
            Arg::Value(bytes) if kernel.pointers & 1 << index != 0 => {
                Some(u64::from_le_bytes(bytes.as_slice().try_into().ok()?))
            }
            Arg::Value(_) => None,
        };
        let nulls = (0..).zip(args).fold(0_u64, |nulls, (index, arg)| {
            nulls | u64::from(at(index, arg) == Some(0)) << index
        });
        let mut handles = kernel
            .handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let held = if let Some(held) = handles.iter().position(|(held, _)| *held == nulls) {
            held
        } else {
            handles.push((nulls, kernel.program.handle_of(kernel.name)?));
            handles.len() - 1
        };
        let handle = &handles[held].1;
        for (index, arg) in (0..).zip(args) {
            let arg = match at(index, arg) {
                Some(0) => &Arg::Value(vec![0; size_of::<u64>()]),
                Some(at) => &Arg::Memory(at),
                None => arg,
            };
            // SAFETY: the kernel is live and locked; each argument is of the kernel's.
            unsafe { self.set(api, handle.0, index, arg) }?;
        }
        if kernel.args > args.len() {
            let index = u32::try_from(args.len()).unwrap_or(u32::MAX);
            // SAFETY: the kernel's last argument is a pointer to local memory, of `local` bytes.
            checked("clSetKernelArg", unsafe {
                (api.clSetKernelArg)(handle.0, index, local.max(4) as usize, ptr::null())
            })?;
        }
        // SAFETY: the kernel's arguments are set, as the caller ensures they are its own.
        let code = unsafe { self.enqueue(handle.0, groups, group, alone) }?;
        if code == 0 {
            Ok(())
        } else {
            Err(ClError::Launch {
                kernel: kernel.name,
                code: Code(code),
            })
        }
    }

    /// Queues the kernel `handle` over `groups` work-groups of `group` work-items, where `alone`
    /// after the device's last launch alone on another queue; OpenCL's code.
    ///
    /// # Safety
    ///
    /// The kernel's arguments are set and its own.
    unsafe fn enqueue(
        &self,
        handle: Handle,
        groups: [u32; 3],
        group: [u32; 3],
        alone: bool,
    ) -> Result<i32, ClError> {
        let api = api()?;
        let global: [usize; 3] = std::array::from_fn(|d| groups[d] as usize * group[d] as usize);
        let local: [usize; 3] = group.map(|size| size as usize);
        let mut last =
            alone.then(|| (self.context.alone.lock()).unwrap_or_else(PoisonError::into_inner));
        // An in-order queue runs its own launches one after another.
        let before = (last.as_deref())
            .and_then(Option::as_ref)
            .filter(|(queue, _)| *queue != self.handle)
            .map_or(ptr::null(), |(_, event)| &raw const event.0);
        let mut ended = ptr::null_mut();
        // SAFETY: the queue, the kernel and the event waited for are live.
        let code = unsafe {
            (api.clEnqueueNDRangeKernel)(
                self.handle,
                handle,
                3,
                ptr::null(),
                global.as_ptr(),
                local.as_ptr(),
                u32::from(!before.is_null()),
                before,
                if alone {
                    &raw mut ended
                } else {
                    ptr::null_mut()
                },
            )
        };
        if let Some(last) = last.as_deref_mut().filter(|_| code == 0) {
            *last = Some((self.handle, Event(ended)));
        }
        Ok(code)
    }

    /// The work-groups of `threads` work-items of `kernel` that the device runs at once, where its
    /// OpenCL counts them; none where it cannot count them for the kernel.
    pub fn resident_groups(&self, kernel: &Kernel, threads: usize) -> Option<usize> {
        let count = self.context.resident?;
        let mut handles = (kernel.handles.lock()).unwrap_or_else(PoisonError::into_inner);
        if handles.is_empty() {
            match kernel.program.handle_of(kernel.name) {
                Ok(handle) => handles.push((0, handle)),
                Err(error) => {
                    tracing::warn!(%error, "no kernel to count the work-groups of");
                    return Some(0);
                }
            }
        }
        let mut groups = 0;
        // SAFETY: the queue and the kernel are live; the count goes to `groups`.
        let code = unsafe {
            count(
                self.handle,
                handles[0].1.0,
                1,
                ptr::null(),
                &raw const threads,
                &raw mut groups,
            )
        };
        if let Err(error) = checked("clGetKernelMaxConcurrentWorkGroupCountINTEL", code) {
            tracing::warn!(%error, kernel = ?kernel.name, "counted no work-groups at once");
            return Some(0);
        }
        Some(groups)
    }

    /// Sets the argument `index` of the locked kernel `kernel` to `arg`.
    ///
    /// # Safety
    ///
    /// The kernel takes such an argument there.
    unsafe fn set(&self, api: &Api, kernel: Handle, index: u32, arg: &Arg) -> Result<(), ClError> {
        match arg {
            Arg::Memory(at) => {
                let at = ptr::with_exposed_provenance::<c_void>(usize::try_from(*at).unwrap_or(0));
                match &self.context.usm {
                    // SAFETY: as the caller ensures.
                    Some(usm) => checked("clSetKernelArgMemPointerINTEL", unsafe {
                        (usm.clSetKernelArgMemPointerINTEL)(kernel, index, at)
                    }),
                    // SAFETY: as above.
                    None => checked("clSetKernelArgSVMPointer", unsafe {
                        (api.clSetKernelArgSVMPointer)(kernel, index, at)
                    }),
                }
            }
            // SAFETY: as above.
            Arg::Value(bytes) => checked("clSetKernelArg", unsafe {
                (api.clSetKernelArg)(kernel, index, bytes.len(), bytes.as_ptr().cast())
            }),
        }
    }
}

/// A program built for a context's device.
#[derive(Debug)]
pub struct Program {
    handle: Handle,
    device: Handle,
    /// Whether its kernels reach memory through Intel's unified shared memory.
    usm: bool,
}

// SAFETY: OpenCL's programs are safe to use from any thread.
unsafe impl Send for Program {}
// SAFETY: as above.
unsafe impl Sync for Program {}

impl Drop for Program {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the program is this one's; its kernels hold their own references.
            unsafe { (api.clReleaseProgram)(self.handle) };
        }
    }
}

impl Program {
    /// `source` built for `context`'s device with the compiler's `options`.
    ///
    /// # Errors
    ///
    /// [`ClError::Build`] with the compiler's log when the source does not build.
    pub fn build(context: &Context, source: &str, options: &str) -> Result<Self, ClError> {
        let api = api()?;
        let lines = [source.as_ptr().cast::<c_char>()];
        let lengths = [source.len()];
        let mut code = 0;
        // SAFETY: the source is `source.len()` bytes at its pointer.
        let handle = unsafe {
            (api.clCreateProgramWithSource)(
                context.handle,
                1,
                lines.as_ptr(),
                lengths.as_ptr(),
                &raw mut code,
            )
        };
        checked("clCreateProgramWithSource", code)?;
        let program = Self {
            handle,
            device: context.device.id,
            usm: context.usm.is_some(),
        };
        // The kernels' arguments name their address spaces, which tell addresses from numbers.
        let options = CString::new(format!("{options} -cl-kernel-arg-info"))
            .map_err(|_| ClError::Build("a nul in the options".into()))?;
        let device = context.device.id;
        // SAFETY: the program and device are live; the options end in a nul.
        let built = unsafe {
            (api.clBuildProgram)(
                handle,
                1,
                &raw const device,
                options.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if built != 0 {
            let log = info_bytes("clGetProgramBuildInfo", |size, value, written| {
                // SAFETY: OpenCL writes up to `size` bytes to `value`.
                unsafe {
                    (api.clGetProgramBuildInfo)(
                        handle,
                        device,
                        CL_PROGRAM_BUILD_LOG,
                        size,
                        value,
                        written,
                    )
                }
            })?;
            return Err(ClError::Build(text(&log)));
        }
        Ok(program)
    }

    /// The program's kernel `name`.
    ///
    /// # Errors
    ///
    /// [`ClError::Call`] when the program has no such kernel.
    ///
    /// # Panics
    ///
    /// When the kernel takes more than 64 arguments.
    pub fn kernel(self: &Arc<Self>, name: &'static CStr) -> Result<Kernel, ClError> {
        let api = api()?;
        let owned = self.handle_of(name)?;
        let handle = owned.0;
        let args = info_bytes("clGetKernelInfo", |size, value, written| {
            // SAFETY: OpenCL writes up to `size` bytes to `value`.
            unsafe { (api.clGetKernelInfo)(handle, CL_KERNEL_NUM_ARGS, size, value, written) }
        })?;
        let group = |param| {
            info_bytes("clGetKernelWorkGroupInfo", |size, value, written| {
                // SAFETY: OpenCL writes up to `size` bytes to `value`.
                unsafe {
                    (api.clGetKernelWorkGroupInfo)(handle, self.device, param, size, value, written)
                }
            })
            .map(|bytes| usize::try_from(number(&bytes)).unwrap_or(0))
        };
        let required = group(CL_KERNEL_COMPILE_WORK_GROUP_SIZE)?;
        let args = u32::try_from(number(&args)).unwrap_or(0);
        assert!(
            args <= 64,
            "kernel {name:?} takes {args} arguments, more than a mask holds"
        );
        let mut pointers = 0_u64;
        for index in 0..args {
            let space = info_bytes("clGetKernelArgInfo", |size, value, written| {
                // SAFETY: OpenCL writes up to `size` bytes to `value`.
                unsafe {
                    (api.clGetKernelArgInfo)(
                        handle,
                        index,
                        CL_KERNEL_ARG_ADDRESS_QUALIFIER,
                        size,
                        value,
                        written,
                    )
                }
            })?;
            if matches!(
                number(&space),
                CL_KERNEL_ARG_ADDRESS_GLOBAL | CL_KERNEL_ARG_ADDRESS_CONSTANT
            ) {
                pointers |= 1 << index;
            }
        }
        Ok(Kernel {
            handles: Mutex::new(vec![(0, owned)]),
            program: Arc::clone(self),
            name,
            pointers,
            args: args as usize,
            group: if required > 0 {
                required
            } else {
                group(CL_KERNEL_WORK_GROUP_SIZE)?
            },
        })
    }

    /// A new handle of the program's kernel `name`, set to read memory as the program does.
    fn handle_of(&self, name: &CStr) -> Result<KernelHandle, ClError> {
        let api = api()?;
        let mut code = 0;
        // SAFETY: the program is built; the name ends in a nul.
        let handle = unsafe { (api.clCreateKernel)(self.handle, name.as_ptr(), &raw mut code) };
        checked("clCreateKernel", code)?;
        let owned = KernelHandle(handle);
        if self.usm {
            // Kernels read memory by addresses held in other memory, and write host memory.
            for flag in [
                CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL,
                CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL,
            ] {
                let on = u32::from(true);
                // SAFETY: the kernel is live; the flag takes a boolean.
                checked("clSetKernelExecInfo", unsafe {
                    (api.clSetKernelExecInfo)(
                        handle,
                        flag,
                        size_of::<u32>(),
                        (&raw const on).cast(),
                    )
                })?;
            }
        }
        Ok(owned)
    }
}

/// A kernel's handle, which one launch at a time sets arguments of.
#[derive(Debug)]
struct KernelHandle(Handle);

// SAFETY: the handle is used behind a lock.
unsafe impl Send for KernelHandle {}

impl Drop for KernelHandle {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            // SAFETY: the kernel is this one's, used no more.
            unsafe { (api.clReleaseKernel)(self.0) };
        }
    }
}

/// A kernel of a built program.
#[derive(Debug)]
pub struct Kernel {
    /// Its handles by the mask of the pointers given null, as a pointer that held memory takes
    /// no null after.
    handles: Mutex<Vec<(u64, KernelHandle)>>,
    program: Arc<Program>,
    name: &'static CStr,
    /// The mask of its arguments that point to global or constant memory.
    pointers: u64,
    /// The arguments it takes.
    args: usize,
    /// The work-items of its work-groups where its source requires a size, else the most the
    /// device takes.
    group: usize,
}

impl Kernel {
    /// The work-items of its work-groups where its source requires a size, else the most the
    /// device takes.
    #[must_use]
    pub fn group_limit(&self) -> usize {
        self.group
    }
}
