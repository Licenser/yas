//! The kernels in each architecture's compiled modules, as the build script finds them there.

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, DriverError};
use cudarc::nvrtc::Ptx;
use std::ffi::CStr;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

/// A kernel source compiled for the targets of an architecture: a fat binary.
pub struct Module(&'static [u8]);

/// A kernel of a compiled module, by its name there.
#[derive(Clone, Copy)]
pub struct Entry {
    module: &'static Module,
    pub(crate) name: &'static CStr,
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
            let binary = Ptx::from_binary(entry.module.0.to_vec());
            let module = self.context.load_module(binary)?;
            loaded.push((entry.module, Arc::clone(&module)));
            module
        };
        module.load_function(&entry.name.to_string_lossy())
    }
}
