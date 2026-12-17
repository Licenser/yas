//! A matrix of a model's weights, kept where the model multiplies with it: in host memory or on a
//! GPU.

pub mod plan;
#[cfg(test)]
mod tests;

#[cfg(test)]
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, Tokens};
use crate::matrix::{Matrix, Resident};
use std::ptr;

/// A matrix of weights, multiplied where it is kept.
#[derive(Debug)]
pub enum Weights<'a> {
    /// Rows in memory the process owns, which the CPU multiplies.
    Host(Resident),
    /// Rows still in the model's file, until a [`plan::Plan`] reads them into memory or onto a
    /// GPU.
    Mapped(Matrix<'a>),
    /// A copy on a GPU, which multiplies tokens copied to it and copies the products back.
    Gpu(&'a Gpu, GpuMatrix),
}

/// Reads those of `weights` still in `gguf`'s files into one region of memory.
///
/// # Errors
///
/// As [`plan::Plan::read`].
#[cfg(test)]
pub fn read_in<'w, 'a: 'w>(
    gguf: &'a Gguf,
    weights: impl Iterator<Item = &'w mut Weights<'a>>,
) -> Result<(), plan::ReadError> {
    let mut mapped: Vec<(&mut Weights<'a>, Matrix<'a>)> = weights
        .filter_map(|weights| weights.mapped().map(|matrix| (weights, matrix)))
        .collect();
    let mut plan = plan::Plan::new(gguf);
    let planned: Vec<_> = (mapped.iter())
        .map(|(_, matrix)| plan.memory(*matrix))
        .collect();
    let mut placed = plan.read(plan::Readers::default())?;
    for ((weights, _), planned) in mapped.iter_mut().zip(planned) {
        **weights = placed.take(planned);
    }
    Ok(())
}

impl<'a> Weights<'a> {
    /// The matrix, while it is still in the model's file.
    #[must_use]
    pub fn mapped(&self) -> Option<Matrix<'a>> {
        match self {
            Self::Mapped(matrix) => Some(*matrix),
            Self::Host(_) | Self::Gpu(..) => None,
        }
    }

    /// How many outputs a token gets.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Host(resident) => resident.matrix().rows(),
            Self::Mapped(matrix) => matrix.rows(),
            Self::Gpu(_, matrix) => matrix.rows(),
        }
    }

    /// How many inputs a token gives.
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::Host(resident) => resident.matrix().cols(),
            Self::Mapped(matrix) => matrix.cols(),
            Self::Gpu(_, matrix) => matrix.cols(),
        }
    }

    /// Writes the products of each token of `x` with every row into `out`, a token's outputs
    /// after another's.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` does not hold one output per row and token, the
    /// weights are still in the model's file, or the GPU fails.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Host(resident) => resident.matrix().apply(x, out),
            Self::Mapped(_) => panic!("weights are placed before they multiply"),
            Self::Gpu(gpu, matrix) => {
                let input = gpu.upload(x).expect("the GPU takes the tokens");
                let mut products = gpu.zeros(out.len()).expect("the GPU holds the products");
                matrix
                    .apply(gpu, &input, &mut products)
                    .expect("the GPU multiplies");
                out.copy_from_slice(&gpu.download(&products).expect("the GPU gives the products"));
            }
        }
    }

    /// The matrix in memory, when it is there.
    #[must_use]
    pub fn resident(&self) -> Option<&Resident> {
        match self {
            Self::Host(resident) => Some(resident),
            Self::Mapped(_) | Self::Gpu(..) => None,
        }
    }

    /// The matrix, when it is in memory.
    #[must_use]
    pub fn in_memory(&self) -> Option<Matrix<'_>> {
        match self {
            Self::Host(resident) => Some(resident.matrix()),
            Self::Mapped(_) | Self::Gpu(..) => None,
        }
    }

    /// Whether the weights are on `gpu`.
    #[must_use]
    pub fn is_on(&self, gpu: &Gpu) -> bool {
        matches!(self, Self::Gpu(on, _) if ptr::eq(*on, gpu))
    }

    /// The matrix, when the weights are on `gpu`.
    #[must_use]
    pub fn matrix_on(&self, gpu: &Gpu) -> Option<&GpuMatrix> {
        match self {
            Self::Gpu(on, matrix) if ptr::eq(*on, gpu) => Some(matrix),
            _ => None,
        }
    }

    /// Whether the weights multiply `tokens` tokens on `gpu` in f16, reading tokens given in f16
    /// as they are.
    #[must_use]
    pub fn takes_halves(&self, gpu: &Gpu, tokens: usize) -> bool {
        (self.matrix_on(gpu)).is_some_and(|matrix| matrix.takes_halves(gpu, tokens))
    }

    /// Whether the weights multiply `tokens` tokens on `gpu` from their int8 rows.
    #[must_use]
    pub(crate) fn takes_int8(&self, gpu: &Gpu, tokens: usize) -> bool {
        (self.matrix_on(gpu)).is_some_and(|matrix| gpu.takes_int8(matrix, tokens))
    }

    /// The products of the tokens of `x`, which are on `gpu`, there: multiplied on `gpu` when the
    /// weights are on it, else where they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or the weights are still in the model's file, and as
    /// [`GpuMatrix::apply`] does; when `x` is in f16 alone and the weights are elsewhere.
    pub fn apply_on_gpu<'t>(
        &self,
        gpu: &Gpu,
        x: impl Into<Tokens<'t>>,
    ) -> Result<Buffer<f32>, GpuError> {
        let x = x.into();
        let tokens = x.len() / self.cols();
        assert_eq!(x.len(), tokens * self.cols(), "whole tokens");
        match self {
            Self::Gpu(on, matrix) if ptr::eq(*on, gpu) => {
                // SAFETY: `apply` writes every product.
                let mut out = unsafe { gpu.unwritten(tokens * self.rows()) }?;
                matrix.apply(gpu, x, &mut out)?;
                Ok(out)
            }
            weights => {
                let x = x.floats().expect("tokens in f32 for weights off the GPU");
                let mut out = vec![0.0; tokens * weights.rows()];
                weights.apply(&gpu.download(x)?, &mut out);
                gpu.upload(&out)
            }
        }
    }
}
