//! Products of weights that read the same tokens on a GPU: whether all of them read those in one
//! form, for whoever writes the tokens, and their launches together.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, Tokens, int8_row_bytes};
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtrMut, DeviceRepr, SyncOnDrop};
use half::f16;
use std::sync::Arc;

/// [`Written`] as a kernel takes it: the values' address, and whether they are f16.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WrittenAt {
    at: u64,
    half: i32,
}

// SAFETY: an address and a flag, which the kernel takes by value.
unsafe impl DeviceRepr for WrittenAt {}

/// Tokens a kernel wrote for a product: in f32, or in f16 for one that reads them so.
pub enum Written {
    Floats(Buffer<f32>),
    Halves(Buffer<f16>),
}

impl Written {
    /// Room for `len` values, in f16 where `halves`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    ///
    /// # Safety
    ///
    /// The values are written before they are read.
    pub(crate) unsafe fn unwritten(gpu: &Gpu, len: usize, halves: bool) -> Result<Self, GpuError> {
        // SAFETY: the caller writes the values before reading them.
        Ok(unsafe {
            if halves {
                Self::Halves(gpu.unwritten(len)?)
            } else {
                Self::Floats(gpu.unwritten(len)?)
            }
        })
    }

    /// The tokens as a product takes them.
    pub(crate) fn tokens(&self) -> Tokens<'_> {
        match self {
            Self::Floats(floats) => Tokens::Floats(floats),
            Self::Halves(halves) => Tokens::Halves(halves),
        }
    }

    /// The values in f32.
    ///
    /// # Panics
    ///
    /// When they are in f16.
    pub(crate) fn into_floats(self) -> Buffer<f32> {
        match self {
            Self::Floats(floats) => floats,
            Self::Halves(_) => panic!("values in f32"),
        }
    }

    /// The stream that orders the work on the values.
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        match self {
            Self::Floats(floats) => floats.stream(),
            Self::Halves(halves) => halves.stream(),
        }
    }

    /// The values as a kernel that writes them takes them, with the guard that records its work on
    /// `stream` once dropped.
    pub(crate) fn argument<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> (WrittenAt, SyncOnDrop<'a>) {
        let half = i32::from(matches!(self, Self::Halves(_)));
        let (at, written) = self.written(stream);
        (WrittenAt { at, half }, written)
    }

    /// The values' address, with the guard that records the work on `stream` that writes them
    /// once dropped.
    pub(crate) fn written<'a>(&'a mut self, stream: &'a CudaStream) -> (u64, SyncOnDrop<'a>) {
        match self {
            Self::Floats(floats) => floats.device_ptr_mut(stream),
            Self::Halves(halves) => halves.device_ptr_mut(stream),
        }
    }
}

/// Whether each of `matrices`, which read the same tokens, multiplies `tokens` of them on `gpu`
/// from their int8 rows.
pub(crate) fn read_int8(gpu: &Gpu, matrices: &[&Weights], tokens: usize) -> bool {
    matrices.iter().all(|matrix| matrix.takes_int8(gpu, tokens))
}

/// Room on `gpu` for the int8 rows of `tokens` tokens of `cols` values, where `wanted`.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold them.
///
/// # Safety
///
/// The rows are written before they are read.
pub(crate) unsafe fn int8_room(
    gpu: &Gpu,
    tokens: usize,
    cols: usize,
    wanted: bool,
) -> Result<Option<Buffer<u8>>, GpuError> {
    // SAFETY: the caller writes the rows before reading them.
    let room = || unsafe { gpu.unwritten(tokens * int8_row_bytes(cols)) };
    wanted.then(room).transpose()
}

/// The products on `gpu` of the tokens of `x` with each of `matrices`, which all read them: the
/// bits each gives alone, from one rounding and, for a few tokens, in one launch where the GPU
/// multiplies them all in int8.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Weights::apply_on_gpu`].
pub(crate) fn of_each<const N: usize>(
    gpu: &Gpu,
    matrices: [&Weights; N],
    x: Tokens,
) -> Result<[Buffer<f32>; N], GpuError> {
    let cols = matrices.first().map_or(1, |matrix| matrix.cols());
    let tokens = x.len() / cols;
    let rounded = (N > 1 && read_int8(gpu, &matrices, tokens))
        .then(|| x.int8_rows(gpu, cols))
        .transpose()?;
    let x = match (&rounded, x.floats()) {
        (Some(rounded), Some(floats)) => Tokens::Rounded(floats, rounded),
        _ => x,
    };
    let mut outs = Vec::with_capacity(N);
    let on: Option<Vec<&GpuMatrix>> = matrices.iter().map(|w| w.matrix_on(gpu)).collect();
    let together = (rounded.as_ref().zip(on)).filter(|(_, on)| gpu.multiplies_one_row(on, tokens));
    if let Some((rounded, on)) = together {
        for matrix in &on {
            // SAFETY: the launch below writes every product.
            outs.push(unsafe { gpu.unwritten(tokens * matrix.rows()) }?);
        }
        let mut each: Vec<&mut CudaSlice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
        gpu.one_row_int8_products(&on, rounded, tokens, &mut each)?;
    } else {
        for matrix in matrices {
            outs.push(matrix.apply_on_gpu(gpu, x)?);
        }
    }
    let outs = outs.try_into();
    Ok(outs.unwrap_or_else(|_| unreachable!("an output for each matrix")))
}
