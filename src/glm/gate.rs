//! The gates of the layers that run twice: how much of what a round of them does to a token stays.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, Slice};
use crate::ops::{dot, mean_square, sigmoid};
use crate::rows::RowKernels;

/// What keeps a square root of zeros finite.
const EPS: f32 = f32::EPSILON;

/// The gate of a round.
#[derive(Debug)]
pub(super) struct Gate {
    pub weight: Vec<f32>,
    pub bias: f32,
}

/// A [`Gate`] on a GPU.
pub(super) struct GateOnGpu {
    weight: Buffer<f32>,
    bias: f32,
}

impl GateOnGpu {
    /// [`Gate::keep_shares`] on the GPU of `kernels`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Gate::keep_shares`].
    pub fn keep_shares(
        &self,
        kernels: &RowKernels,
        before: &Slice<f32>,
        x: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        kernels.keep_shares(before, x, &self.weight, self.bias, EPS)
    }
}

impl Gate {
    /// The gate on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn on(&self, gpu: &Gpu) -> Result<GateOnGpu, GpuError> {
        Ok(GateOnGpu {
            weight: gpu.upload(&self.weight)?,
            bias: self.bias,
        })
    }

    /// Takes the tokens of `x`, which were `before` a round, back towards that: of what the round did to a token stays the
    /// share that the gate gives for it as it was before.
    ///
    /// # Panics
    ///
    /// When the two are not as many tokens.
    pub fn keep_shares(&self, before: &[f32], x: &mut [f32]) {
        assert_eq!(before.len(), x.len(), "the tokens before the round");
        let dim = self.weight.len();
        for (before, x) in before.chunks_exact(dim).zip(x.chunks_exact_mut(dim)) {
            let to_one = (mean_square(before) + EPS).sqrt().recip();
            let share = sigmoid(dot(&self.weight, before) * to_one + self.bias);
            for (x, before) in x.iter_mut().zip(before) {
                *x = before + share * (*x - before);
            }
        }
    }
}
