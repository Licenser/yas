//! The cards yas runs through OpenCL: which they are, how one is opened, and what it has beside its
//! handles.

use super::handles;
use super::heap::SPAN_ALIGN;
use super::{ClError, Context, Device, Loader, Program, Queue, Tracking, devices};
use crate::gpu::{Api, Architecture, Finder, GpuError, Locked, Opened, pci};
use crate::kernels;
use std::sync::{Arc, OnceLock};

/// How yas finds the GPUs it runs through OpenCL.
pub(in crate::gpu) const FINDER: Finder = Finder {
    count: || Ok(listed()?.len()),
    listed: || {
        let described = |(device, architecture): (Device, _)| {
            let memory = usize::try_from(device.memory).unwrap_or(usize::MAX);
            (memory, architecture)
        };
        Ok(listed()?.into_iter().map(described).collect())
    },
    open: |at| {
        let (device, architecture) = numbered(at)?;
        let architecture = architecture.ok_or_else(|| GpuError::Device(device.name.clone()))?;
        open(&device, architecture)
    },
    #[cfg(test)]
    stands_in: |at| {
        let (device, architecture) = numbered(at)?;
        Ok(device.is_nvidia() || Architecture::of_opencl(&device).ok() != architecture)
    },
};

impl Architecture {
    /// The architecture whose kernels the OpenCL device `device` runs, by what it reports: Xe2's
    /// where it has Intel's matrix engine with subgroups of 16, else the portable ones.
    ///
    /// # Errors
    ///
    /// [`GpuError::Device`] when it has no subgroups of 32.
    pub(in crate::gpu) fn of_opencl(device: &Device) -> Result<Self, GpuError> {
        if !device.has("cl_intel_subgroups") || !device.subgroup_sizes.contains(&32) {
            return Err(GpuError::Device(device.name.clone()));
        }
        let xe2 = device.has("cl_intel_subgroup_matrix_multiply_accumulate")
            && device.subgroup_sizes.contains(&16);
        Ok(if xe2 { Self::Xe2 } else { Self::OpenCl })
    }

    /// The compiler's options for the kernels on the device of `context`: the newest OpenCL C
    /// the device takes, and on Intel's the large register file for the kernels that need it.
    fn opencl_options(context: &Context) -> String {
        let device = context.device();
        let version = if device.takes_opencl_c_2() {
            "CL3.0"
        } else {
            "CL1.2"
        };
        let options = format!("-cl-std={version} -cl-fp32-correctly-rounded-divide-sqrt");
        if !device.has("cl_intel_subgroups") {
            return options;
        }
        // Kernels that would spill take twice the registers, at half the threads; the rest keep
        // the threads.
        let large = format!("{options} -cl-intel-enable-auto-large-GRF-mode");
        match Program::build(context, "__kernel void probe(void) {}", &large) {
            Ok(_) => large,
            Err(error) => {
                tracing::warn!(%error, "the device's compiler keeps the small register file");
                options
            }
        }
    }
}

/// The devices yas runs through OpenCL, each with the architecture of its kernels where it has
/// one: those that neither CUDA nor HIP runs. In tests a device of Xe2 counts once for each OpenCL architecture,
/// so both kernel variants are tested; so does NVIDIA's with [`OPENCL_ON_NVIDIA`] set, Xe2's matrix
/// engine on half warps, as its driver crashes in one of about twelve runs of all the tests.
fn listed() -> Result<Vec<(Device, Option<Architecture>)>, GpuError> {
    let nvidia = cfg!(test) && std::env::var_os(OPENCL_ON_NVIDIA).is_some();
    if !nvidia && !has_other_cards() {
        return Ok(Vec::new());
    }
    let devices = match devices() {
        Err(ClError::Missing(_)) => return Ok(Vec::new()),
        devices => devices?,
    };
    let both = [Some(Architecture::OpenCl), Some(Architecture::Xe2)];
    Ok((devices.into_iter())
        .flat_map(|device| {
            let architectures = match (device.is_nvidia(), Architecture::of_opencl(&device)) {
                (true, _) if nvidia => both.to_vec(),
                // Its memory is the host's, where the CPU runs what lies there itself.
                _ if device.integrated => Vec::new(),
                (true, _) => Vec::new(),
                _ if cfg!(feature = "amd") && device.is_amd() => Vec::new(),
                (false, Ok(Architecture::Xe2)) if cfg!(test) => both.to_vec(),
                (false, architecture) => vec![architecture.ok()],
            };
            (architectures.into_iter()).map(move |architecture| (device.clone(), architecture))
        })
        .collect())
}

/// The one of [`listed`] at `at`.
fn numbered(at: usize) -> Result<(Device, Option<Architecture>), GpuError> {
    listed()?.into_iter().nth(at).ok_or(GpuError::NoDevice)
}

/// The variable that has the tests run NVIDIA's cards through OpenCL too.
const OPENCL_ON_NVIDIA: &str = "YAS_TEST_OPENCL_ON_NVIDIA";

/// Whether the machine has a graphics card of another maker than NVIDIA, or AMD where the build has HIP:
/// starting OpenCL takes NVIDIA's driver about a fifth of a second.
fn has_other_cards() -> bool {
    static OTHER: OnceLock<bool> = OnceLock::new();
    *OTHER.get_or_init(|| {
        pci::cards().is_none_or(|cards| {
            let elsewhere = |card: &pci::Card| {
                card.vendor == pci::NVIDIA || (cfg!(feature = "amd") && card.vendor == pci::AMD)
            };
            !cards.iter().all(elsewhere)
        })
    })
}

/// Opens the OpenCL device `device` for the kernels of `architecture`.
fn open(device: &Device, architecture: Architecture) -> Result<Opened, GpuError> {
    let (context, tracking) = (Context::of(device)?, Tracking::on());
    // Each queue times its work, as the events that time it are markers in it.
    let queue = || -> Result<_, GpuError> {
        let queue = handles::Queue::of(Queue::new(&context, &tracking, true)?);
        Ok(queue.into())
    };
    let (stream, copies, allocating) = (queue()?, queue()?, queue()?);
    let options = Architecture::opencl_options(&context);
    Ok(Opened {
        architecture,
        stream,
        copies,
        allocating,
        kernels: kernels::Loader::OpenCl(Loader::new(Arc::clone(&context), options)),
        shared: u32::try_from(device.local_memory).unwrap_or(u32::MAX),
        multiprocessors: device.compute_units,
        clusters: false,
        api: Api::OpenCl(Card { context, tracking }),
    })
}

/// A card that OpenCL runs.
pub(in crate::gpu) struct Card {
    context: Arc<Context>,
    /// Whether its queues wait for each other's work on the memory they share.
    tracking: Arc<Tracking>,
}

impl Card {
    pub(in crate::gpu) fn name(&self) -> String {
        self.context.device().name.clone()
    }

    /// The version of its driver.
    pub(in crate::gpu) fn driver(&self) -> String {
        self.context.device().driver.clone()
    }

    /// Its free bytes of memory, and all: OpenCL tells no free memory, so what the process has not
    /// taken of it is free.
    pub(in crate::gpu) fn memory(&self) -> (usize, usize) {
        let total = usize::try_from(self.context.device().memory).unwrap_or(usize::MAX);
        (total.saturating_sub(self.held()), total)
    }

    /// The bytes of its memory that yas takes, with what its heap holds unused.
    pub(in crate::gpu) fn held(&self) -> usize {
        self.context.allocated()
    }

    /// The most bytes one allocation of its memory may hold.
    pub(in crate::gpu) fn largest_allocation(&self) -> usize {
        let most = self.context.device().largest_allocation;
        usize::try_from(most).unwrap_or(usize::MAX) / SPAN_ALIGN * SPAN_ALIGN
    }

    /// Bytes its heap holds unused.
    pub(in crate::gpu) fn unused(&self) -> usize {
        self.context.unused()
    }

    /// `bytes` of its memory.
    pub(in crate::gpu) fn alloc(&self, bytes: usize) -> Result<u64, ClError> {
        self.context.alloc(bytes)
    }

    /// The lock of `_bytes`, ready as they lie: OpenCL's copies take any memory of the process.
    pub(in crate::gpu) fn lock(_bytes: &mut [u8]) -> Locked {
        Locked { registered: None }
    }

    /// Whether its copies take `_bytes` as they lie, as they do any memory of the process.
    pub(in crate::gpu) fn is_locked(_bytes: &[u8]) -> bool {
        true
    }

    /// Whether its queues wait for each other's work on the memory they share.
    pub(in crate::gpu) fn tracks(&self) -> bool {
        self.tracking.is_on()
    }

    /// Makes its queues wait so, or not.
    pub(in crate::gpu) fn set_tracking(&self, tracking: bool) {
        self.tracking.set(tracking);
    }
}
