//! Matrices of one width multiplied as one, their rows decoded once for several launches.

use super::fp8::{Fp8Rows, LongRows};
use super::{Buffer, Gpu, GpuError, GpuMatrix, Slice, ViewMut};
use half::f16;

/// The rows of matrices as those of one, decoded to the format that a launch takes when the first one does.
pub(crate) struct Stacked<'m> {
    matrices: &'m [&'m GpuMatrix],
    halves: Option<Buffer<f16>>,
    fp8: Option<Fp8Rows>,
}

impl<'m> Stacked<'m> {
    pub(crate) const fn new(matrices: &'m [&'m GpuMatrix]) -> Self {
        Self {
            matrices,
            halves: None,
            fp8: None,
        }
    }

    /// The rows of all matrices.
    pub(crate) fn rows(&self) -> usize {
        self.matrices.iter().map(|matrix| matrix.rows()).sum()
    }

    /// Lets go of the rows decoded.
    pub(crate) fn let_go(&mut self) {
        (self.halves, self.fp8) = (None, None);
    }

    /// Queues the products of the f16 tokens `x` with every row into `out`, a token's after another's.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work, [`GpuError::TooLarge`] when the tokens
    /// exceed the kernels' integers.
    ///
    /// # Panics
    ///
    /// When there is no matrix, or one multiplies as many tokens in another type.
    pub(crate) fn multiply(
        &mut self,
        gpu: &Gpu,
        x: &Slice<f16>,
        out: ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let (kind, cols) = (self.matrices[0].row_type(), self.matrices[0].cols());
        let tokens = x.len() / cols;
        gpu.decoded_products(self.matrices, tokens, |fp8| {
            if let Some(kernels) = fp8 {
                let weights = if let Some(rows) = &self.fp8 {
                    rows
                } else {
                    let rows = Fp8Rows::of_matrices(gpu, kernels, self.matrices, 1)?;
                    self.fp8.insert(rows)
                };
                let x = &Fp8Rows::of_halves(gpu, kernels, x, cols)?;
                let by = (&kernels.multiply, kernels.shared);
                let rows = LongRows::Fp8 { weights, x };
                return gpu.rows_products(by, &rows, &mut [out], [cols, tokens]);
            }
            let weights = match &self.halves {
                Some(rows) => rows,
                None => self
                    .halves
                    .insert(GpuMatrix::decoded(gpu, self.matrices, 1)?),
            };
            let (_, multiply, shared) =
                (gpu.many_of(kind).decoding(kind, cols)).expect("a matrix that multiplies in f16");
            let rows = LongRows::Halves { weights, x };
            gpu.rows_products((multiply, shared), &rows, &mut [out], [cols, tokens])
        })
    }
}
