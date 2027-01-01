//! Loads the fat binaries of `kernels/<architecture>/` onto a CUDA GPU.

use super::{Function, Queue};
#[cfg(feature = "resized-kernels")]
use crate::backend::Sizes;
use crate::gpu::{GpuError, on_api, tables};
#[cfg(feature = "resized-kernels")]
use crate::kernels::RESIZED;
use crate::kernels::{Entry, Kernel, Module};
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, DriverError};
use cudarc::nvrtc::Ptx;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

/// Loads kernels onto a GPU, a module once, with the first of its kernels.
pub(crate) struct Loader {
    context: Arc<CudaContext>,
    loaded: Mutex<Vec<(&'static Module, Arc<CudaModule>)>>,
    /// The build whose modules take the place of those with yas's own sizes.
    #[cfg(feature = "resized-kernels")]
    sizes: Option<Sizes>,
}

impl Loader {
    /// Onto the GPU of `context`.
    pub(super) fn new(context: Arc<CudaContext>) -> Self {
        Self {
            context,
            loaded: Mutex::default(),
            #[cfg(feature = "resized-kernels")]
            sizes: None,
        }
    }

    /// The loader, for the kernels of the build with `sizes`.
    #[cfg(feature = "resized-kernels")]
    pub(crate) fn with_sizes(mut self, sizes: Sizes) -> Self {
        self.sizes = Some(sizes);
        self
    }

    /// What loads in the place of `module`.
    #[cfg(feature = "resized-kernels")]
    fn sized(&self, module: &'static Module) -> &'static Module {
        let resized = RESIZED.iter().find(|resized| {
            self.sizes == Some(Sizes(resized.sizes)) && ptr::eq(resized.of, module)
        });
        resized.map_or(module, |resized| &resized.module)
    }

    /// The kernel of `entry`, its module loaded where it is not yet.
    fn loaded(&self, entry: Entry) -> Result<CudaFunction, GpuError> {
        let mut loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let held = (loaded.iter()).find(|(module, _)| ptr::eq(*module, entry.module));
        let module = if let Some((_, module)) = held {
            Arc::clone(module)
        } else {
            #[cfg(feature = "resized-kernels")]
            let code = self.sized(entry.module);
            #[cfg(not(feature = "resized-kernels"))]
            let code = entry.module;
            let binary = on_api!(Module = code =>
                Cuda(made) { Ptx::from_binary(made.code.to_vec()) }
                Hip(_) { unreachable!("a CUDA GPU's architecture names CUDA's kernels") }
                OpenCl(_) { unreachable!("a CUDA GPU's architecture names CUDA's kernels") }
            );
            let module = self.context.load_module(binary)?;
            loaded.push((entry.module, Arc::clone(&module)));
            module
        };
        Ok(module.load_function(&entry.name.to_string_lossy())?)
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        self.loaded(entry).map(Function)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, GpuError> {
        Self::named(entry, self.loaded(entry)?)
    }

    /// [`Loader::kernel`] of a kernel launched with up to `bytes` of shared memory a block.
    // TODO: time a preferred carveout too, `matrix_bf16_few` at 16 KB first: a one-token pass of Mistral 5 Nano 36 us less on an A40, as its half blocks give.
    // TODO: then one token's picks at 100 KB: 50 us less with it at one token, 293 more at 3 (Mistral 5 Nano, A40).
    pub(crate) fn kernel_sharing(&self, entry: Entry, bytes: u32) -> Result<Kernel, GpuError> {
        let function = self.loaded(entry)?;
        function.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes.cast_signed(),
        )?;
        Self::named(entry, function)
    }

    fn named(entry: Entry, function: CudaFunction) -> Result<Kernel, GpuError> {
        let threads = function.max_threads_per_block()?.unsigned_abs();
        Ok(Kernel {
            name: entry.name,
            function: Function(function).into(),
            threads,
        })
    }

    /// Copies the tables the IQ kernels decode with into the modules loaded so far, those of the
    /// matrix kernels, on `queue`.
    pub(crate) fn upload_grids(&self, queue: &Queue) -> Result<(), DriverError> {
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        (loaded.iter()).try_for_each(|(_, module)| upload_grids(module, &queue.0))
    }
}

/// Copies the tables the IQ kernels decode with into `matrix`'s globals.
fn upload_grids(matrix: &Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
    for (name, bytes) in tables::all() {
        let mut global = matrix.get_global(name, stream)?;
        stream.memcpy_htod(&bytes, &mut global)?;
    }
    Ok(())
}
