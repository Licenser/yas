//! Loads the code objects of `kernels/<architecture>/` onto a GPU that HIP runs.

use super::api::HipError;
use super::handles::Loaded;
use super::{Context, Function, Queue};
use crate::gpu::{GpuError, on_api, tables};
use crate::kernels::{Entry, Kernel, Module};
use std::ffi::CString;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

/// Loads kernels onto a GPU, a code object once, with the first of its kernels.
pub(crate) struct Loader {
    context: Arc<Context>,
    /// The target of AMD's compiler whose code the GPU runs.
    target: &'static str,
    loaded: Mutex<Vec<(&'static Module, Arc<Loaded>)>>,
}

impl Loader {
    /// Onto the GPU of `context`, in the code for `target`.
    pub(super) fn new(context: Arc<Context>, target: &'static str) -> Self {
        Self {
            context,
            target,
            loaded: Mutex::default(),
        }
    }

    /// The kernel of `entry`, its code object loaded where it is not yet.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        let mut loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let held = (loaded.iter()).find(|(module, _)| ptr::eq(*module, entry.module));
        let object = if let Some((_, object)) = held {
            Arc::clone(object)
        } else {
            let targets = on_api!(Module = entry.module =>
                Cuda(_) { unreachable!("an AMD GPU's architecture names AMD's kernels") }
                Hip(made) { made.code }
                OpenCl(_) { unreachable!("an AMD GPU's architecture names AMD's kernels") }
            );
            let code = targets.iter().find(|(target, _)| *target == self.target);
            let (_, code) = code.ok_or(GpuError::Target(self.target.to_owned()))?;
            let object = Loaded::of(&self.context, code)?;
            loaded.push((entry.module, Arc::clone(&object)));
            object
        };
        Ok(object.function(entry.name)?)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, GpuError> {
        let function = self.function(entry)?;
        Ok(Kernel {
            name: entry.name,
            threads: function.threads()?,
            function: function.into(),
        })
    }

    /// [`Loader::kernel`], whose launches each give it their shared memory.
    pub(crate) fn kernel_sharing(&self, entry: Entry, _bytes: u32) -> Result<Kernel, GpuError> {
        self.kernel(entry)
    }

    /// Copies the tables the IQ kernels decode with into those of the code objects loaded so far that have them, on
    /// `queue`.
    pub(crate) fn upload_grids(&self, queue: &Queue) -> Result<(), HipError> {
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        for (name, bytes) in tables::all() {
            let name = CString::new(name).expect("a name without a nul");
            for (_, object) in loaded.iter() {
                if let Some((at, size)) = object.global(&name)? {
                    assert_eq!(size, bytes.len(), "the bytes of {}", name.to_string_lossy());
                    // SAFETY: the global holds as many bytes; HIP is done with memory that is not page-locked when it
                    // returns.
                    unsafe { queue.upload_raw(at, &bytes) }?;
                }
            }
        }
        Ok(())
    }
}
