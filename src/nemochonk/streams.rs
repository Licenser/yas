//! How Mistral 5's layers read a token's residual streams and write to them: by weights that are the
//! same for every token.

use crate::gpu::{Buffer, GpuError, Slice, TokenFloats};
use crate::rows::{RowKernels, StreamRead};

/// A read of the streams: their weighted sum, normed.
pub(super) struct Read {
    /// A weight for each stream.
    pub weights: Buffer<f32>,
    pub norm: Buffer<f32>,
    pub eps: f32,
}

impl Read {
    /// Floats of a token's streams.
    pub fn width(&self) -> usize {
        self.weights.len() * self.norm.len()
    }

    /// The rows it reads from the tokens of `streams`, where `int8` with their int8 rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn of(
        &self,
        kernels: &RowKernels,
        streams: &Slice<f32>,
        int8: bool,
    ) -> Result<TokenFloats, GpuError> {
        let read = StreamRead {
            weights: &self.weights,
            norm: &self.norm,
            eps: self.eps,
        };
        kernels.read_streams(streams, &read, int8)
    }
}

/// A write to the streams: for each, the weights of them all and then that of the update.
pub(super) struct Write(pub Buffer<f32>);

impl Write {
    /// Writes the rows of `update`, `width` floats each, to the tokens of `streams`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn to(
        &self,
        kernels: &RowKernels,
        streams: &mut Slice<f32>,
        update: &Slice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        kernels.write_streams(streams, update, &self.0, width)
    }
}
