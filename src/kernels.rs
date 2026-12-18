//! The kernels in each architecture's compiled modules, as the build script finds them there.

use crate::gpu::opencl as cl;
use crate::gpu::{Function, GpuError};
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

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Loads kernels onto a GPU, a module once, with the first of its kernels.
pub(crate) enum Loader {
    Cuda {
        context: Arc<CudaContext>,
        loaded: Mutex<Vec<(&'static Module, Arc<CudaModule>)>>,
    },
    /// Builds each OpenCL source with the compiler's `options`, once for the context.
    OpenCl {
        context: Arc<cl::Context>,
        options: String,
    },
}

impl Loader {
    /// Onto the GPU of `context`.
    pub(crate) fn new(context: Arc<CudaContext>) -> Self {
        Self::Cuda {
            context,
            loaded: Mutex::default(),
        }
    }

    /// Onto the OpenCL device of `context`, building the sources with `options`.
    pub(crate) fn of_opencl(context: Arc<cl::Context>, options: String) -> Self {
        Self::OpenCl { context, options }
    }

    /// The CUDA kernel of `entry`, loaded onto the GPU of `context`.
    fn cuda_function(
        context: &Arc<CudaContext>,
        loaded: &Mutex<Vec<(&'static Module, Arc<CudaModule>)>>,
        entry: Entry,
    ) -> Result<CudaFunction, GpuError> {
        let mut loaded = loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let held = (loaded.iter()).find(|(module, _)| ptr::eq(*module, entry.module));
        let module = if let Some((_, module)) = held {
            Arc::clone(module)
        } else {
            let Module::Cuda(binary) = entry.module else {
                return Err(GpuError::Driver(DriverError(
                    CUresult::CUDA_ERROR_INVALID_SOURCE,
                )));
            };
            let binary = Ptx::from_binary(binary.to_vec());
            let module = context.load_module(binary)?;
            loaded.push((entry.module, Arc::clone(&module)));
            module
        };
        Ok(module.load_function(&entry.name.to_string_lossy())?)
    }

    /// The OpenCL kernel of `entry`, built for the device of `context`.
    fn opencl_kernel(
        context: &cl::Context,
        options: &str,
        entry: Entry,
    ) -> Result<Arc<cl::Kernel>, GpuError> {
        let Module::OpenCl(source) = entry.module else {
            return Err(GpuError::Driver(DriverError(
                CUresult::CUDA_ERROR_INVALID_SOURCE,
            )));
        };
        let program = context.program(source, options)?;
        Ok(Arc::new(program.kernel(entry.name)?))
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        match self {
            Self::Cuda { context, loaded } => {
                Self::cuda_function(context, loaded, entry).map(Function::of_cuda)
            }
            Self::OpenCl { context, options } => {
                Self::opencl_kernel(context, options, entry).map(Function::of_opencl)
            }
        }
    }

    /// [`Loader::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(&self, entry: Entry, bytes: u32) -> Result<Function, GpuError> {
        Ok(self.kernel_sharing(entry, bytes)?.function)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, GpuError> {
        match self {
            Self::Cuda { context, loaded } => {
                let function = Self::cuda_function(context, loaded, entry)?;
                Self::cuda_kernel(entry, function)
            }
            Self::OpenCl { context, options } => {
                let kernel = Self::opencl_kernel(context, options, entry)?;
                Ok(Kernel {
                    name: entry.name,
                    threads: u32::try_from(kernel.group_limit()).unwrap_or(u32::MAX),
                    function: Function::of_opencl(kernel),
                })
            }
        }
    }

    /// [`Loader::kernel`] of a kernel launched with up to `bytes` of shared memory a block; on
    /// OpenCL each launch gives its local memory.
    pub(crate) fn kernel_sharing(&self, entry: Entry, bytes: u32) -> Result<Kernel, GpuError> {
        match self {
            Self::Cuda { context, loaded } => {
                let function = Self::cuda_function(context, loaded, entry)?;
                function.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes.cast_signed(),
                )?;
                Self::cuda_kernel(entry, function)
            }
            Self::OpenCl { .. } => self.kernel(entry),
        }
    }

    /// The kernel of `entry` as CUDA loaded it.
    fn cuda_kernel(entry: Entry, function: CudaFunction) -> Result<Kernel, GpuError> {
        let threads = function.max_threads_per_block()?.unsigned_abs();
        Ok(Kernel {
            name: entry.name,
            function: Function::of_cuda(function),
            threads,
        })
    }

    /// The CUDA modules loaded so far.
    pub(crate) fn modules(&self) -> Vec<Arc<CudaModule>> {
        match self {
            Self::Cuda { loaded, .. } => {
                let loaded = loaded.lock().unwrap_or_else(PoisonError::into_inner);
                loaded
                    .iter()
                    .map(|(_, module)| Arc::clone(module))
                    .collect()
            }
            Self::OpenCl { .. } => Vec::new(),
        }
    }
}
