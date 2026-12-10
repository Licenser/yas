//! DeepSeek-V4.1's own kernels, loaded onto the GPU that runs its layers.

use crate::gpu::{Gpu, GpuError};
use cudarc::driver::CudaFunction;

/// The kernels of `kernels/deepseek.cu`, compiled by the build script.
const DEEPSEEK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deepseek.fatbin"));

/// The copies of a token's residual stream the kernels are written for.
pub const COPIES: usize = 4;

/// The coefficients of a token's hyper-connection: pre, post, then comb by source and target.
pub const COEFFICIENTS: usize = (2 + COPIES) * COPIES;

/// Threads of a block of the kernels that walk a token's floats.
pub(crate) const THREADS: u32 = 256;

/// DeepSeek-V4.1's kernels on `gpu`.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) hyper_coefficients: CudaFunction,
    pub(crate) hyper_post_collapse: CudaFunction,
    pub(crate) engram_gate: CudaFunction,
}

impl<'g> Kernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let module = gpu.module(DEEPSEEK)?;
        let load = |name: &str| module.load_function(name);
        Ok(Self {
            gpu,
            hyper_coefficients: load("hyper_coefficients")?,
            hyper_post_collapse: load("hyper_post_collapse")?,
            engram_gate: load("engram_gate")?,
        })
    }
}
