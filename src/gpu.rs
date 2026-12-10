//! A GPU: its device, the stream its work is queued on in order, and the kernels of `kernels/`.

#[cfg(test)]
mod tests;

use crate::gguf::GgmlType;
use crate::matrix::Matrix;
use cudarc::driver::result;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

/// The matrix kernels, compiled from `kernels/matrix.cu` by the build script.
const MATRIX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matrix.fatbin"));

/// Rows a block of a matrix kernel computes, a warp each.
const ROWS_PER_BLOCK: u32 = 8;

/// Why the GPU could not do its work.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("CUDA failed: {0}")]
    Driver(#[from] DriverError),
    #[error("there is no GPU")]
    NoDevice,
    #[error("the GPU has no kernel for {0:?} matrices")]
    Unsupported(GgmlType),
    #[error("a matrix of {rows} × {cols} is too large for the GPU's kernels")]
    TooLarge { rows: usize, cols: usize },
}

/// A GPU, with a stream and the kernels loaded onto it.
pub struct Gpu {
    stream: Arc<CudaStream>,
    matrix_f32: CudaFunction,
    matrix_bf16: CudaFunction,
}

impl Gpu {
    /// The GPU CUDA numbers `ordinal`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot open the GPU or load the kernels onto it.
    pub fn new(ordinal: usize) -> Result<Self, GpuError> {
        let context = CudaContext::new(ordinal)?;
        let matrix = context.load_module(Ptx::from_binary(MATRIX.to_vec()))?;
        Ok(Self {
            stream: context.new_stream()?,
            matrix_f32: matrix.load_function("matrix_f32")?,
            matrix_bf16: matrix.load_function("matrix_bf16")?,
        })
    }

    /// The ordinal of the GPU with the most memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] without a GPU, [`GpuError::Driver`] when CUDA cannot list them.
    pub fn roomiest() -> Result<usize, GpuError> {
        result::init()?;
        let mut roomiest = None;
        for (index, ordinal) in (0..result::device::get_count()?).enumerate() {
            let device = result::device::get(ordinal)?;
            // SAFETY: `device` is a device handle CUDA just gave out.
            let memory = unsafe { result::device::total_mem(device) }?;
            if roomiest.is_none_or(|(most, _)| memory > most) {
                roomiest = Some((memory, index));
            }
        }
        let (_, index) = roomiest.ok_or(GpuError::NoDevice)?;
        Ok(index)
    }

    /// Copies `values` into GPU memory, once the work queued before is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload(&self, values: &[f32]) -> Result<CudaSlice<f32>, GpuError> {
        Ok(self.stream.clone_htod(values)?)
    }

    /// `len` zeros in GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn zeros(&self, len: usize) -> Result<CudaSlice<f32>, GpuError> {
        Ok(self.stream.alloc_zeros(len)?)
    }

    /// Waits for the work queued so far, then copies `values` out of GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    pub fn download(&self, values: &CudaSlice<f32>) -> Result<Vec<f32>, GpuError> {
        Ok(self.stream.clone_dtoh(values)?)
    }

    /// Copies `matrix` into GPU memory, its rows in the blocks they are stored in.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unsupported`] when no kernel reads the matrix's type, [`GpuError::TooLarge`]
    /// when its sizes exceed the kernels' integers, [`GpuError::Driver`] when the GPU cannot hold
    /// it.
    pub fn matrix(&self, matrix: &Matrix) -> Result<GpuMatrix, GpuError> {
        let kind = matrix.kind();
        if ![GgmlType::F32, GgmlType::BF16].contains(&kind) {
            return Err(GpuError::Unsupported(kind));
        }
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        Ok(GpuMatrix {
            kind,
            rows: i32::try_from(rows).map_err(|_| too_large())?,
            cols: i32::try_from(cols).map_err(|_| too_large())?,
            bytes: self.stream.clone_htod(matrix.bytes())?,
        })
    }
}

/// A matrix in GPU memory.
pub struct GpuMatrix {
    kind: GgmlType,
    rows: i32,
    cols: i32,
    bytes: CudaSlice<u8>,
}

impl GpuMatrix {
    /// Queues on `gpu` the products of each token of `x` with every row, into `out` a token's
    /// outputs after another's.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when the tokens exceed the kernels' integers, [`GpuError::Driver`]
    /// when the GPU cannot start the kernel.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` does not hold one output per row and token.
    pub fn apply(
        &self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (
            self.rows.unsigned_abs() as usize,
            self.cols.unsigned_abs() as usize,
        );
        assert!(x.len().is_multiple_of(cols), "tokens of {cols}");
        let tokens = x.len() / cols;
        assert_eq!(out.len(), tokens * rows, "{tokens} outputs");
        let tokens = i32::try_from(tokens).map_err(|_| GpuError::TooLarge { rows, cols })?;
        let kernel = match self.kind {
            GgmlType::F32 => &gpu.matrix_f32,
            _ => &gpu.matrix_bf16,
        };
        let config = LaunchConfig {
            grid_dim: (self.rows.unsigned_abs().div_ceil(ROWS_PER_BLOCK), 1, 1),
            block_dim: (ROWS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = gpu.stream.launch_builder(kernel);
        launch
            .arg(&self.bytes)
            .arg(x)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols)
            .arg(&tokens);
        // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
        // `bytes`, `tokens` tokens of `cols` floats from `x`, and writes `tokens` × `rows` floats
        // to `out`, which are the sizes of the buffers given.
        unsafe { launch.launch(config) }?;
        Ok(())
    }
}
