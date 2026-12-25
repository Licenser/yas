//! Builds the sources of `kernels/opencl/` for an OpenCL device.

use super::handles::Function;
use super::{Context, Kernel};
use crate::gpu::{GpuError, on_api};
use crate::kernels::{self, Entry, Module};
use std::sync::Arc;

/// Builds kernels for a device, a source once for its context, with the first of its kernels.
pub(crate) struct Loader {
    context: Arc<Context>,
    /// What the compiler is told.
    options: String,
}

impl Loader {
    /// For the device of `context`, its compiler told `options`.
    pub(super) fn new(context: Arc<Context>, options: String) -> Self {
        Self { context, options }
    }

    /// The kernel of `entry`, its source built where it is not yet.
    fn built(&self, entry: Entry) -> Result<Arc<Kernel>, GpuError> {
        on_api!(Module = entry.module =>
            Cuda(_) { unreachable!("an OpenCL device's architecture names OpenCL's kernels") }
            OpenCl(made) {
                let program = self.context.program(made.code, &self.options)?;
                Ok(Arc::new(program.kernel(entry.name)?))
            }
        )
    }

    /// The kernel of `entry`, built for the device.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        self.built(entry).map(Function::of)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<kernels::Kernel, GpuError> {
        let kernel = self.built(entry)?;
        Ok(kernels::Kernel {
            name: entry.name,
            threads: u32::try_from(kernel.group_limit()).unwrap_or(u32::MAX),
            function: Function::of(kernel).into(),
        })
    }

    /// [`Loader::kernel`], whose launches each give it their local memory.
    pub(crate) fn kernel_sharing(
        &self,
        entry: Entry,
        _bytes: u32,
    ) -> Result<kernels::Kernel, GpuError> {
        self.kernel(entry)
    }
}
