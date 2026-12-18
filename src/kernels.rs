//! The kernels in each architecture's compiled modules, as the build script finds them there.

use crate::gpu::{Function, GpuError, Queue, cuda, opencl as cl};
use std::ffi::CStr;
use std::sync::Arc;

/// A kernel source made for an architecture: a fat binary of its CUDA targets, or OpenCL C that
/// the device builds.
pub enum Module {
    Cuda(&'static [u8]),
    OpenCl(&'static str),
}

/// A kernel of a compiled module, by its name there.
#[derive(Clone, Copy)]
pub struct Entry {
    pub(crate) module: &'static Module,
    pub(crate) name: &'static CStr,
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
    Cuda(cuda::Loader),
    /// Builds each OpenCL source with the compiler's `options`, once for the context.
    OpenCl {
        context: Arc<cl::Context>,
        options: String,
    },
}

impl Loader {
    /// Onto the OpenCL device of `context`, building the sources with `options`.
    pub(crate) fn of_opencl(context: Arc<cl::Context>, options: String) -> Self {
        Self::OpenCl { context, options }
    }

    /// The OpenCL kernel of `entry`, built for the device of `context`.
    fn opencl_kernel(
        context: &cl::Context,
        options: &str,
        entry: Entry,
    ) -> Result<Arc<cl::Kernel>, GpuError> {
        let Module::OpenCl(source) = entry.module else {
            unreachable!("an OpenCL device's architecture names OpenCL's kernels");
        };
        let program = context.program(source, options)?;
        Ok(Arc::new(program.kernel(entry.name)?))
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        match self {
            Self::Cuda(loader) => loader.function(entry).map(Function::of_cuda),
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
            Self::Cuda(loader) => loader.kernel(entry),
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
            Self::Cuda(loader) => loader.kernel_sharing(entry, bytes),
            Self::OpenCl { .. } => self.kernel(entry),
        }
    }

    /// Copies the tables the IQ kernels decode with into the modules loaded so far, on `queue`;
    /// OpenCL's sources hold them.
    pub(crate) fn upload_grids(&self, queue: &Queue) -> Result<(), GpuError> {
        match self {
            Self::Cuda(loader) => Ok(loader.upload_grids(queue.cuda())?),
            Self::OpenCl { .. } => Ok(()),
        }
    }
}
