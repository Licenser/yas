//! Those of HIP's functions that CUDA's driver has in another form, for the build that runs the kernels of AMD's cards on
//! NVIDIA's.

#![expect(non_snake_case, reason = "named as HIP names them")]

use super::{Attribute, Code, Handle, Properties};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int};
use std::mem;
use std::ptr;
use std::sync::{Mutex, OnceLock, PoisonError};

/// The function `$name` of CUDA's driver, which takes these arguments.
macro_rules! cuda {
    ($name:ident: fn($($arg:ty),*)) => {{
        // SAFETY: the driver's library is open, as these functions are in the table made of it.
        let at = unsafe {
            let library = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW);
            libc::dlsym(library, concat!(stringify!($name), "\0").as_ptr().cast())
        };
        assert!(!at.is_null(), "CUDA's driver has no {}", stringify!($name));
        // SAFETY: CUDA declares the function with these arguments.
        unsafe { mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) -> Code>(at) }
    }};
}

/// Whether CUDA's `device` runs the stand-ins of the kernels, which are machine code for compute capability 8.6 to 8.9.
pub(in crate::gpu::hip) fn stands_in(device: c_int) -> bool {
    let asked = cuda!(cuDeviceGetAttribute: fn(*mut c_int, c_int, c_int));
    let version = |attribute| {
        let mut value = 0;
        // SAFETY: CUDA writes the number to `value`.
        let told = unsafe { asked(&raw mut value, attribute, device) };
        (told == Code::SUCCESS).then_some(value)
    };
    // `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` and `_MINOR`.
    version(75) == Some(8) && version(76) >= Some(6)
}

/// As CUDA names its errors, whose numbers are HIP's.
pub(super) unsafe extern "C" fn hipGetErrorName(code: c_int) -> *const c_char {
    let mut name = ptr::null();
    let named = cuda!(cuGetErrorName: fn(c_int, *mut *const c_char));
    // SAFETY: CUDA writes where its own name for the error lies.
    unsafe { named(code, &raw mut name) };
    name
}

/// The card's name alone.
pub(super) unsafe extern "C" fn hipGetDevicePropertiesR0600(
    properties: *mut Properties,
    device: c_int,
) -> Code {
    let named = cuda!(cuDeviceGetName: fn(*mut c_char, c_int, c_int));
    // SAFETY: the name is the first 256 bytes of the properties.
    unsafe { named(properties.cast(), 256, device) }
}

/// The attributes yas asks for, by CUDA's numbers.
pub(super) unsafe extern "C" fn hipDeviceGetAttribute(
    value: *mut c_int,
    attribute: c_int,
    device: c_int,
) -> Code {
    let number = match attribute {
        at if at == Attribute::CooperativeLaunch as c_int => 95,
        at if at == Attribute::MultiprocessorCount as c_int => 16,
        at if at == Attribute::VirtualMemoryManagementSupported as c_int => 102,
        // What a launch may ask for on a card of AMD's, less than on those that stand in.
        at if at == Attribute::MaxSharedMemoryPerBlock as c_int => {
            // SAFETY: the caller's place for the value.
            unsafe { *value = 64 << 10 };
            return Code::SUCCESS;
        }
        _ => unreachable!("attribute {attribute} of HIP's"),
    };
    let asked = cuda!(cuDeviceGetAttribute: fn(*mut c_int, c_int, c_int));
    // SAFETY: as the caller ensures.
    unsafe { asked(value, number, device) }
}

/// Makes the device's primary context current, as HIP has one context a device.
pub(super) unsafe extern "C" fn hipSetDevice(device: c_int) -> Code {
    static CONTEXTS: Mutex<BTreeMap<c_int, usize>> = Mutex::new(BTreeMap::new());
    static SET: OnceLock<unsafe extern "C" fn(Handle) -> Code> = OnceLock::new();
    let mut contexts = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner);
    let context = if let Some(&context) = contexts.get(&device) {
        context
    } else {
        let mut context: Handle = ptr::null_mut();
        let retain = cuda!(cuDevicePrimaryCtxRetain: fn(*mut Handle, c_int));
        // SAFETY: CUDA writes the context's handle to `context`.
        let retained = unsafe { retain(&raw mut context, device) };
        if retained != Code::SUCCESS {
            return retained;
        }
        contexts.insert(device, context.expose_provenance());
        context.expose_provenance()
    };
    drop(contexts);
    let set = SET.get_or_init(|| cuda!(cuCtxSetCurrent: fn(Handle)));
    // SAFETY: the context stays for the process.
    unsafe { set(ptr::with_exposed_provenance_mut(context)) }
}

/// The kernel, which may be given as much shared memory as AMD's cards have for a block.
pub(super) unsafe extern "C" fn hipModuleGetFunction(
    function: *mut Handle,
    module: Handle,
    name: *const c_char,
) -> Code {
    /// `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`.
    const FIXED: c_int = 1;
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
    const GIVEN: c_int = 8;
    let found = cuda!(cuModuleGetFunction: fn(*mut Handle, Handle, *const c_char));
    let ask = cuda!(cuFuncGetAttribute: fn(*mut c_int, c_int, Handle));
    let set = cuda!(cuFuncSetAttribute: fn(Handle, c_int, c_int));
    let mut fixed = 0;
    // SAFETY: as the caller ensures; the kernel is live once found.
    unsafe {
        let found = found(function, module, name);
        if found != Code::SUCCESS {
            return found;
        }
        let asked = ask(&raw mut fixed, FIXED, *function);
        if asked != Code::SUCCESS {
            return asked;
        }
        assert!(
            fixed <= 64 << 10,
            "{:?} takes more than a block has",
            CStr::from_ptr(name)
        );
        set(*function, GIVEN, (64 << 10) - fixed)
    }
}
