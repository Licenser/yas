//! The kernels in each architecture's compiled modules, as the build script finds them there.

#[cfg(feature = "warps")]
use crate::gpu::Queue;
#[cfg(feature = "cuda")]
use crate::gpu::cuda;
#[cfg(feature = "amd")]
use crate::gpu::hip;
#[cfg(feature = "arc")]
use crate::gpu::opencl as cl;
use crate::gpu::{Function, GpuError, on_api};
use std::ffi::CStr;
use std::fmt;

/// A kernel source made for an architecture: a fat binary of its CUDA targets, a code object for each
/// of AMD's targets with some of its kernels, or OpenCL C that the device builds.
pub enum Module {
    #[cfg(feature = "cuda")]
    Cuda(Made<[u8]>),
    #[cfg(feature = "amd")]
    Hip(Made<[(&'static str, &'static [u8])]>),
    #[cfg(feature = "arc")]
    OpenCl(Made<str>),
}

/// The code of a module, with a mark that another build of it has where it is made of the same.
pub struct Made<Code: ?Sized + 'static> {
    pub(crate) code: &'static Code,
    pub(crate) build: &'static str,
}

impl Module {
    /// The mark of what it is made of.
    pub(crate) fn build(&self) -> &'static str {
        on_api!(Module(made) = self => made.build)
    }
}

/// A module of `kernels/blackwell/` built with other sizes, in which its kernels have the same names.
#[cfg(feature = "resized-kernels")]
pub(crate) struct Resized {
    /// The number of the build, as [`Sizes`](crate::backend::Sizes) has it.
    pub(crate) sizes: u8,
    pub(crate) of: &'static Module,
    pub(crate) module: Module,
}

/// A kernel of a compiled module, by its name there.
#[derive(Clone, Copy)]
pub struct Entry {
    pub(crate) module: &'static Module,
    pub(crate) name: &'static CStr,
}

impl fmt::Debug for Entry {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_tuple("Entry").field(&self.name).finish()
    }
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
    #[cfg(feature = "cuda")]
    Cuda(cuda::Loader),
    #[cfg(feature = "amd")]
    Hip(hip::Loader),
    #[cfg(feature = "arc")]
    OpenCl(cl::Loader),
}

impl Loader {
    /// The loader, for the kernels of the build with `sizes` where the GPU runs those.
    #[cfg(feature = "resized-kernels")]
    pub(crate) fn with_sizes(self, sizes: crate::backend::Sizes) -> Self {
        match self {
            Self::Cuda(loader) => Self::Cuda(loader.with_sizes(sizes)),
            #[cfg(feature = "amd")]
            Self::Hip(loader) => Self::Hip(loader),
            #[cfg(feature = "arc")]
            Self::OpenCl(loader) => Self::OpenCl(loader),
        }
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        on_api!(Loader(loader) = self => loader.function(entry).map(Function::from))
    }

    /// [`Loader::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(&self, entry: Entry, bytes: u32) -> Result<Function, GpuError> {
        Ok(self.kernel_sharing(entry, bytes)?.function)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, GpuError> {
        on_api!(Loader(loader) = self => loader.kernel(entry))
    }

    /// [`Loader::kernel`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn kernel_sharing(&self, entry: Entry, bytes: u32) -> Result<Kernel, GpuError> {
        on_api!(Loader(loader) = self => loader.kernel_sharing(entry, bytes))
    }

    /// Copies the tables the IQ kernels decode with into the modules loaded so far, on `queue`;
    /// OpenCL's sources hold them.
    #[cfg(feature = "warps")]
    pub(crate) fn upload_grids(&self, queue: &Queue) -> Result<(), GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(loader) => Ok(loader.upload_grids(queue.cuda())?),
            #[cfg(feature = "amd")]
            Self::Hip(loader) => Ok(loader.upload_grids(queue.hip())?),
            #[cfg(feature = "arc")]
            Self::OpenCl(_) => Ok(()),
        }
    }
}
