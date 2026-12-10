//! A matrix of a model's weights, kept where the model multiplies with it: in host memory or on a
//! GPU.

#[cfg(test)]
mod tests;

use crate::gpu::{Gpu, GpuMatrix};
use crate::matrix::Matrix;

/// A matrix of weights, multiplied where it is kept.
#[derive(Debug)]
pub enum Weights<'a> {
    /// Rows in host memory, which the CPU multiplies.
    Host(Matrix<'a>),
    /// A copy on a GPU, which multiplies tokens copied to it and copies the products back.
    Gpu(&'a Gpu, GpuMatrix),
}

impl<'a> Weights<'a> {
    /// The matrix, when it is in host memory.
    #[must_use]
    pub fn on_host(&self) -> Option<Matrix<'a>> {
        match self {
            Self::Host(matrix) => Some(*matrix),
            Self::Gpu(..) => None,
        }
    }

    /// How many outputs a token gets.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Host(matrix) => matrix.rows(),
            Self::Gpu(_, matrix) => matrix.rows(),
        }
    }

    /// How many inputs a token gives.
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::Host(matrix) => matrix.cols(),
            Self::Gpu(_, matrix) => matrix.cols(),
        }
    }

    /// Writes the products of each token of `x` with every row into `out`, a token's outputs
    /// after another's.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` does not hold one output per row and token, or the
    /// GPU fails.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Host(matrix) => matrix.apply(x, out),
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
}
