//! Keeping a card busy while the host queues work for it.

use super::{Architecture, Function, Gpu, GpuError, LaunchConfig};
use crate::kernels::Entry;
use std::time::Duration;

/// More clocks than any card has in a second.
const CLOCKS_A_SECOND: f64 = 4e9;

/// Keeps a card busy while the host queues work, so that the card alone tells how long that takes.
pub(crate) struct Holds<'g> {
    gpu: &'g Gpu,
    hold: Function,
}

impl<'g> Holds<'g> {
    /// For `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load the kernel, and [`GpuError::NotOnOpenCl`] on one of OpenCL's.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let hold = gpu.function(kernel(gpu.architecture())?)?;
        Ok(Self { gpu, hold })
    }

    /// Holds what is queued next for `time`, or somewhat longer.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot start the kernel.
    pub(crate) fn hold(&self, time: Duration) -> Result<(), GpuError> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clocks = (time.as_secs_f64() * CLOCKS_A_SECOND) as u64;
        let mut launch = self.gpu.launcher(&self.hold);
        launch.arg(&clocks);
        let one = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the kernel reads and writes no memory.
        unsafe { launch.launch(one) }
    }
}

/// The kernel that runs for a number of clocks on cards of `architecture`.
#[cfg_attr(
    not(feature = "arc"),
    allow(
        clippy::unnecessary_wraps,
        reason = "builds with OpenCL's cards have some without"
    )
)]
fn kernel(architecture: Architecture) -> Result<Entry, GpuError> {
    match architecture {
        #[cfg(feature = "cuda")]
        Architecture::Turing => Ok(crate::kernels::turing::basics::HOLD),
        #[cfg(feature = "cuda")]
        Architecture::Ampere | Architecture::Ada => Ok(crate::kernels::ampere::basics::HOLD),
        #[cfg(feature = "cuda")]
        Architecture::Blackwell => Ok(crate::kernels::blackwell::basics::HOLD),
        #[cfg(feature = "amd")]
        Architecture::Rdna3 | Architecture::Rdna4 => Ok(crate::kernels::rdna3::basics::HOLD),
        // TODO: hold OpenCL's cards too, by a loop of a length timed on the card: until then their times of products have the host's launches in them where these take longer.
        #[cfg(feature = "arc")]
        Architecture::OpenCl | Architecture::Xe2 => {
            Err(GpuError::NotOnOpenCl("holding a card's work back"))
        }
    }
}
