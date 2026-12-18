//! The kernels in each architecture's compiled modules, as the build script finds them there.

use crate::gpu::Function;
use cudarc::driver::sys::{CUfunction_attribute, CUresult};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, DriverError};
use cudarc::nvrtc::Ptx;
use std::ffi::CStr;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

/// A kernel source made for an architecture: a fat binary of its CUDA targets, or OpenCL C that
/// the device builds.
pub enum Module {
    Cuda(&'static [u8]),
    OpenCl(&'static str),
}

/// A kernel of a compiled module, by its name there.
#[derive(Clone, Copy)]
pub struct Entry {
    module: &'static Module,
    name: &'static CStr,
}

/// A kernel loaded onto a GPU, with its name for traces.
#[derive(Clone, Debug)]
pub(crate) struct Kernel {
    pub(crate) name: &'static CStr,
    pub(crate) function: Function,
    /// The most threads of a block, those of its launch bounds where its source states them.
    pub(crate) threads: u32,
}

impl Kernel {
    fn new(name: &'static CStr, function: CudaFunction) -> Result<Self, DriverError> {
        let threads = function.max_threads_per_block()?.unsigned_abs();
        Ok(Self {
            name,
            function: Function::of_cuda(function),
            threads,
        })
    }
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Loads kernels onto a GPU, a module once, with the first of its kernels.
pub(crate) struct Loader {
    context: Arc<CudaContext>,
    loaded: Mutex<Vec<(&'static Module, Arc<CudaModule>)>>,
}

impl Loader {
    /// Onto the GPU of `context`.
    pub(crate) fn new(context: Arc<CudaContext>) -> Self {
        Self {
            context,
            loaded: Mutex::default(),
        }
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<CudaFunction, DriverError> {
        let mut loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let held = (loaded.iter()).find(|(module, _)| ptr::eq(*module, entry.module));
        let module = if let Some((_, module)) = held {
            Arc::clone(module)
        } else {
            let Module::Cuda(binary) = entry.module else {
                return Err(DriverError(CUresult::CUDA_ERROR_INVALID_SOURCE));
            };
            let binary = Ptx::from_binary(binary.to_vec());
            let module = self.context.load_module(binary)?;
            loaded.push((entry.module, Arc::clone(&module)));
            module
        };
        module.load_function(&entry.name.to_string_lossy())
    }

    /// [`Loader::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(
        &self,
        entry: Entry,
        bytes: u32,
    ) -> Result<CudaFunction, DriverError> {
        let function = self.function(entry)?;
        function.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes.cast_signed(),
        )?;
        Ok(function)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, DriverError> {
        Kernel::new(entry.name, self.function(entry)?)
    }

    /// [`Loader::function_sharing`] with its name.
    pub(crate) fn kernel_sharing(&self, entry: Entry, bytes: u32) -> Result<Kernel, DriverError> {
        Kernel::new(entry.name, self.function_sharing(entry, bytes)?)
    }

    /// The modules loaded so far.
    pub(crate) fn modules(&self) -> Vec<Arc<CudaModule>> {
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        loaded
            .iter()
            .map(|(_, module)| Arc::clone(module))
            .collect()
    }
}
