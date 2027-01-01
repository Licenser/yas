//! HIP's functions as its library has them, loaded when first asked for, so that yas runs where it is missing.

#[cfg(feature = "rdna-on-cuda")]
mod on_cuda;

#[cfg(feature = "rdna-on-cuda")]
pub(super) use on_cuda::stands_in;

use crate::gpu::pci;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;
use std::{fmt, mem, ptr};

/// Why HIP could not do its work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{call} failed: {code}")]
pub struct HipError {
    pub(super) call: &'static str,
    pub(super) code: Code,
}

/// What a function of HIP's gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct Code(pub(super) c_int);

impl Code {
    const SUCCESS: Self = Self(0);
    pub(super) const OUT_OF_MEMORY: Self = Self(2);
    pub(super) const NO_DEVICE: Self = Self(100);
    pub(super) const NOT_FOUND: Self = Self(500);
    pub(super) const NOT_READY: Self = Self(600);
    pub(super) const GRAPH_EXEC_UPDATE_FAILURE: Self = Self(910);

    /// The code as a result of `call`.
    pub(super) fn of(self, call: &'static str) -> Result<(), HipError> {
        if self == Self::SUCCESS {
            Ok(())
        } else {
            Err(HipError { call, code: self })
        }
    }
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = api().map(|api| {
            // SAFETY: HIP gives a string of its own for any number.
            let name = unsafe { (api.hipGetErrorName)(self.0) };
            // SAFETY: as above, ended by a nul.
            (!name.is_null()).then(|| unsafe { CStr::from_ptr(name) }.to_string_lossy())
        });
        match name.flatten() {
            Some(name) => write!(f, "{name} ({})", self.0),
            None => self.0.fmt(f),
        }
    }
}

/// An object of HIP's, by its handle.
pub(super) type Handle = *mut c_void;

/// The memory of a device, as HIP takes its place.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct Location {
    kind: c_int,
    device: c_int,
}

impl Location {
    pub(super) fn of(device: c_int) -> Self {
        /// `hipMemLocationTypeDevice`.
        const DEVICE: c_int = 1;
        Self {
            kind: DEVICE,
            device,
        }
    }
}

/// `hipMemAllocationTypePinned`: memory that stays where it is.
const PINNED: c_int = 1;

/// `hipMemPoolProps`.
#[repr(C)]
pub(super) struct PoolProperties {
    kind: c_int,
    exports: c_int,
    location: Location,
    security: *mut c_void,
    /// The most bytes it holds, 0 for as many as there are.
    most: usize,
    reserved: [u8; 56],
}

impl PoolProperties {
    /// Those of a pool of memory of `location`.
    pub(super) fn of(location: Location) -> Self {
        Self {
            kind: PINNED,
            exports: 0,
            location,
            security: ptr::null_mut(),
            most: 0,
            reserved: [0; 56],
        }
    }
}

/// `hipMemAllocationProp`.
#[repr(C)]
pub(super) struct AllocationProperties {
    kind: c_int,
    exports: c_int,
    location: Location,
    security: *mut c_void,
    flags: [u8; 8],
}

impl AllocationProperties {
    /// Those of memory of `location` to map to addresses set aside.
    pub(super) fn of(location: Location) -> Self {
        Self {
            kind: PINNED,
            exports: 0,
            location,
            security: ptr::null_mut(),
            flags: [0; 8],
        }
    }
}

/// `hipMemAccessDesc`.
#[repr(C)]
pub(super) struct AccessRights {
    location: Location,
    rights: c_int,
}

impl AccessRights {
    /// Reads and writes by the device of `location`.
    pub(super) fn all(location: Location) -> Self {
        /// `hipMemAccessFlagsProtReadWrite`.
        const READ_WRITE: c_int = 3;
        Self {
            location,
            rights: READ_WRITE,
        }
    }
}

/// `hipDeviceProp_tR0600`, of which yas reads the two names.
#[repr(C)]
pub(super) struct Properties {
    name: [c_char; 256],
    between: [u64; 113],
    target: [c_char; 256],
    after: [u64; 7],
}

const _: () = {
    assert!(size_of::<PoolProperties>() == 88);
    assert!(size_of::<AllocationProperties>() == 32);
    assert!(size_of::<AccessRights>() == 12);
    assert!(size_of::<Properties>() == 1472);
    assert!(mem::offset_of!(Properties, target) == 1160);
};

impl Properties {
    /// Empty ones, for HIP to fill.
    pub(super) fn empty() -> Self {
        Self {
            name: [0; 256],
            between: [0; 113],
            target: [0; 256],
            after: [0; 7],
        }
    }

    /// The card's name.
    pub(super) fn name(&self) -> String {
        text(&self.name)
    }

    /// The target of AMD's compiler whose code it runs, such as `gfx1100`.
    #[cfg(not(feature = "rdna-on-cuda"))]
    pub(super) fn target(&self) -> String {
        let target = text(&self.target);
        target.split(':').next().unwrap_or_default().to_owned()
    }
}

/// The text of `chars` up to its nul.
fn text(chars: &[c_char]) -> String {
    let bytes = chars.iter().map(|c| c.cast_unsigned());
    let bytes: Vec<u8> = bytes.take_while(|&byte| byte != 0).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Declares the table of HIP's functions yas calls, each looked up by its name; or CUDA's in their place, by the name
/// after `=`, which takes the same arguments, or without one a function of [`on_cuda`]'s.
macro_rules! functions {
    ($($name:ident $(= $cuda:ident)?: fn($($arg:ty),*) -> $ret:ty;)+) => {
        #[allow(non_snake_case, reason = "named as HIP names them")]
        pub(super) struct Api {
            $(pub(super) $name: unsafe extern "C" fn($($arg),*) -> $ret,)+
        }

        impl Api {
            /// The functions of `library`, or the name of the first that it lacks.
            fn of(library: *mut c_void) -> Result<Self, &'static str> {
                Ok(Self { $($name: functions!(@of library, $name $(= $cuda)?: fn($($arg),*) -> $ret),)+ })
            }
        }
    };
    (@of $library:ident, $name:ident = $cuda:ident: fn($($arg:ty),*) -> $ret:ty) => {{
        let name = if cfg!(feature = "rdna-on-cuda") {
            concat!(stringify!($cuda), "\0")
        } else {
            concat!(stringify!($name), "\0")
        };
        functions!(@found $library, name, $name: fn($($arg),*) -> $ret)
    }};
    (@of $library:ident, $name:ident: fn($($arg:ty),*) -> $ret:ty) => {{
        #[cfg(feature = "rdna-on-cuda")]
        let function: unsafe extern "C" fn($($arg),*) -> $ret = on_cuda::$name;
        #[cfg(not(feature = "rdna-on-cuda"))]
        let function = {
            let name = concat!(stringify!($name), "\0");
            functions!(@found $library, name, $name: fn($($arg),*) -> $ret)
        };
        function
    }};
    (@found $library:ident, $at:ident, $name:ident: fn($($arg:ty),*) -> $ret:ty) => {{
        // SAFETY: the library is open and the name ends in a nul.
        let at = unsafe { libc::dlsym($library, $at.as_ptr().cast()) };
        if at.is_null() {
            return Err(stringify!($name));
        }
        // SAFETY: HIP declares the function with these arguments.
        unsafe { mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(at) }
    }};
}

functions! {
    hipInit = cuInit: fn(c_uint) -> Code;
    hipGetErrorName: fn(c_int) -> *const c_char;
    hipDriverGetVersion = cuDriverGetVersion: fn(*mut c_int) -> Code;
    hipGetDeviceCount = cuDeviceGetCount: fn(*mut c_int) -> Code;
    hipGetDevicePropertiesR0600: fn(*mut Properties, c_int) -> Code;
    hipDeviceTotalMem = cuDeviceTotalMem_v2: fn(*mut usize, c_int) -> Code;
    hipDeviceGetAttribute: fn(*mut c_int, c_int, c_int) -> Code;
    hipDeviceGetPCIBusId = cuDeviceGetPCIBusId: fn(*mut c_char, c_int, c_int) -> Code;
    hipGetDevice = cuCtxGetDevice: fn(*mut c_int) -> Code;
    hipSetDevice: fn(c_int) -> Code;
    hipMemGetInfo = cuMemGetInfo_v2: fn(*mut usize, *mut usize) -> Code;
    hipStreamCreateWithFlags = cuStreamCreate: fn(*mut Handle, c_uint) -> Code;
    hipStreamDestroy = cuStreamDestroy_v2: fn(Handle) -> Code;
    hipStreamSynchronize = cuStreamSynchronize: fn(Handle) -> Code;
    hipStreamWaitEvent = cuStreamWaitEvent: fn(Handle, Handle, c_uint) -> Code;
    hipEventCreateWithFlags = cuEventCreate: fn(*mut Handle, c_uint) -> Code;
    hipEventDestroy = cuEventDestroy_v2: fn(Handle) -> Code;
    hipEventRecord = cuEventRecord: fn(Handle, Handle) -> Code;
    hipEventRecordWithFlags = cuEventRecordWithFlags: fn(Handle, Handle, c_uint) -> Code;
    hipEventSynchronize = cuEventSynchronize: fn(Handle) -> Code;
    hipEventQuery = cuEventQuery: fn(Handle) -> Code;
    hipEventElapsedTime = cuEventElapsedTime: fn(*mut f32, Handle, Handle) -> Code;
    hipDeviceGetDefaultMemPool = cuDeviceGetDefaultMemPool: fn(*mut Handle, c_int) -> Code;
    hipMemPoolCreate = cuMemPoolCreate: fn(*mut Handle, *const PoolProperties) -> Code;
    hipMemPoolDestroy = cuMemPoolDestroy: fn(Handle) -> Code;
    hipMemPoolGetAttribute = cuMemPoolGetAttribute: fn(Handle, c_int, *mut c_void) -> Code;
    hipMemPoolSetAttribute = cuMemPoolSetAttribute: fn(Handle, c_int, *mut c_void) -> Code;
    hipMemPoolTrimTo = cuMemPoolTrimTo: fn(Handle, usize) -> Code;
    hipMallocFromPoolAsync = cuMemAllocFromPoolAsync: fn(*mut u64, usize, Handle, Handle) -> Code;
    hipMallocAsync = cuMemAllocAsync: fn(*mut u64, usize, Handle) -> Code;
    hipFreeAsync = cuMemFreeAsync: fn(u64, Handle) -> Code;
    hipMemAddressReserve = cuMemAddressReserve: fn(*mut u64, usize, usize, u64, u64) -> Code;
    hipMemAddressFree = cuMemAddressFree: fn(u64, usize) -> Code;
    hipMemCreate = cuMemCreate: fn(*mut Handle, usize, *const AllocationProperties, u64) -> Code;
    hipMemRelease = cuMemRelease: fn(Handle) -> Code;
    hipMemMap = cuMemMap: fn(u64, usize, usize, Handle, u64) -> Code;
    hipMemUnmap = cuMemUnmap: fn(u64, usize) -> Code;
    hipMemSetAccess = cuMemSetAccess: fn(u64, usize, *const AccessRights, usize) -> Code;
    hipMemGetAllocationGranularity = cuMemGetAllocationGranularity:
        fn(*mut usize, *const AllocationProperties, c_int) -> Code;
    hipHostMalloc = cuMemHostAlloc: fn(*mut Handle, usize, c_uint) -> Code;
    hipHostFree = cuMemFreeHost: fn(Handle) -> Code;
    hipHostRegister = cuMemHostRegister_v2: fn(Handle, usize, c_uint) -> Code;
    hipHostUnregister = cuMemHostUnregister: fn(Handle) -> Code;
    hipMemcpyHtoDAsync = cuMemcpyHtoDAsync_v2: fn(u64, *const c_void, usize, Handle) -> Code;
    hipMemcpyDtoHAsync = cuMemcpyDtoHAsync_v2: fn(Handle, u64, usize, Handle) -> Code;
    hipMemcpyDtoDAsync = cuMemcpyDtoDAsync_v2: fn(u64, u64, usize, Handle) -> Code;
    hipMemsetD8Async = cuMemsetD8Async: fn(u64, u8, usize, Handle) -> Code;
    hipModuleLoadData = cuModuleLoadData: fn(*mut Handle, *const c_void) -> Code;
    hipModuleUnload = cuModuleUnload: fn(Handle) -> Code;
    hipModuleGetFunction: fn(*mut Handle, Handle, *const c_char) -> Code;
    hipModuleGetGlobal = cuModuleGetGlobal_v2:
        fn(*mut u64, *mut usize, Handle, *const c_char) -> Code;
    hipFuncGetAttribute = cuFuncGetAttribute: fn(*mut c_int, c_int, Handle) -> Code;
    hipModuleLaunchKernel = cuLaunchKernel: fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> Code;
    hipModuleLaunchCooperativeKernel = cuLaunchCooperativeKernel: fn(Handle, c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void) -> Code;
    hipStreamBeginCapture = cuStreamBeginCapture_v2: fn(Handle, c_int) -> Code;
    hipStreamEndCapture = cuStreamEndCapture: fn(Handle, *mut Handle) -> Code;
    hipStreamGetCaptureInfo_v2 = cuStreamGetCaptureInfo_v2: fn(Handle, *mut c_int, *mut u64,
        *mut Handle, *mut *const Handle, *mut usize) -> Code;
    hipStreamUpdateCaptureDependencies = cuStreamUpdateCaptureDependencies:
        fn(Handle, *const Handle, usize, c_uint) -> Code;
    hipGraphGetNodes = cuGraphGetNodes: fn(Handle, *mut Handle, *mut usize) -> Code;
    hipGraphDestroy = cuGraphDestroy: fn(Handle) -> Code;
    hipGraphInstantiateWithFlags = cuGraphInstantiateWithFlags:
        fn(*mut Handle, Handle, u64) -> Code;
    hipGraphExecUpdate = cuGraphExecUpdate: fn(Handle, Handle, *mut Handle, *mut c_int) -> Code;
    hipGraphExecDestroy = cuGraphExecDestroy: fn(Handle) -> Code;
    hipGraphLaunch = cuGraphLaunch: fn(Handle, Handle) -> Code;
}

/// The libraries that hold HIP's functions, the first that is there taken: by the loader's paths, then where AMD's
/// packages put it.
#[cfg(not(feature = "rdna-on-cuda"))]
const LIBRARIES: [&CStr; 6] = [
    c"libamdhip64.so.7",
    c"libamdhip64.so.6",
    c"libamdhip64.so",
    c"/opt/rocm/lib/libamdhip64.so.7",
    c"/opt/rocm/lib/libamdhip64.so.6",
    c"/opt/rocm/lib/libamdhip64.so",
];

/// The library whose functions stand in for HIP's.
#[cfg(feature = "rdna-on-cuda")]
const LIBRARIES: [&CStr; 1] = [c"libcuda.so.1"];

/// HIP's functions, where its library is there and has them all.
pub(super) fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    let loaded = API.get_or_init(|| {
        let opened = LIBRARIES.into_iter().find_map(|name| {
            // SAFETY: the name ends in a nul; the library stays open for the process.
            let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
            (!library.is_null()).then_some((name, library))
        });
        let Some((name, library)) = opened else {
            let amd = |card: &pci::Card| card.vendor == pci::AMD;
            if pci::cards().is_some_and(|cards| cards.iter().any(amd)) {
                tracing::warn!("no GPU of AMD's runs without ROCm's HIP library, libamdhip64.so, which is not found");
            }
            return None;
        };
        match Api::of(library) {
            Ok(api) => Some(api),
            Err(lacks) => {
                tracing::warn!("{} is too old for yas: it has no {lacks}", name.to_string_lossy());
                None
            }
        }
    });
    loaded.as_ref()
}

/// `$function` of HIP's on these arguments, its code as a result.
///
/// It is called for objects that HIP gave, so its library is there.
macro_rules! hip {
    ($function:ident($($arg:expr),* $(,)?)) => {
        ($crate::gpu::hip::api::api().expect("HIP's library gave what is asked of it").$function)($($arg),*)
            .of(stringify!($function))
    };
}
pub(super) use hip;

/// What HIP tells of a device by number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(super) enum Attribute {
    CooperativeLaunch = 10,
    MultiprocessorCount = 63,
    MaxSharedMemoryPerBlock = 74,
    VirtualMemoryManagementSupported = 89,
}
