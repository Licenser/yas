//! Products of weights that read the same tokens on a GPU: whether all of them read those in one
//! form, for whoever writes the tokens, and their launches together.

#[cfg(test)]
mod tests;

use crate::gpu::{
    Access, Beside, Buffer, DeviceRepr, Gpu, GpuError, GpuMatrix, Queue, Slice, Tokens,
    int8_row_bytes,
};
use crate::quant::Rounding;
use crate::weights::{LowRank, Weights};
use half::f16;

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
    pub(crate) fn queue(&self) -> Queue {
        match self {
            Self::Floats(floats) => floats.queue(),
            Self::Halves(halves) => halves.queue(),
        }
    }

    /// The values as a kernel that writes them takes them, with the guard that records its work on
    /// `stream` once dropped.
    pub(crate) fn argument<'a>(&'a mut self, queue: &'a Queue) -> (WrittenAt, Access<'a>) {
        let half = i32::from(matches!(self, Self::Halves(_)));
        let (at, written) = self.written(queue);
        (WrittenAt { at, half }, written)
    }

    /// The values' address, with the guard that records the work on `stream` that writes them
    /// once dropped.
    pub(crate) fn written<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        match self {
            Self::Floats(floats) => floats.device_ptr_mut(queue),
            Self::Halves(halves) => halves.device_ptr_mut(queue),
        }
    }
}

/// Whether each of `matrices`, which read the same tokens, multiplies `tokens` of them on `gpu`
/// from their plain int8 rows.
pub(crate) fn read_int8(gpu: &Gpu, matrices: &[&Weights], tokens: usize) -> bool {
    matrices.iter().all(|matrix| matrix.takes_int8(gpu, tokens))
}

/// The rounding of the int8 rows that each of `matrices` multiplies `tokens` tokens from on `gpu`,
/// where it is one.
fn rounding_of(gpu: &Gpu, matrices: &[&Weights], tokens: usize) -> Option<Rounding> {
    let first = matrices.first()?.rounding_on(gpu, tokens)?;
    let same = |matrix: &&Weights| matrix.rounding_on(gpu, tokens) == Some(first);
    matrices.iter().all(same).then_some(first)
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
    let outs = of_all(gpu, &matrices, x)?.try_into();
    Ok(outs.unwrap_or_else(|_| unreachable!("an output for each matrix")))
}

/// [`of_each`] of as many matrices as `matrices` holds.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Weights::apply_on_gpu`].
pub(crate) fn of_all(
    gpu: &Gpu,
    matrices: &[&Weights],
    x: Tokens,
) -> Result<Vec<Buffer<f32>>, GpuError> {
    let cols = matrices.first().map_or(1, |matrix| matrix.cols());
    let tokens = x.len() / cols;
    let rounding = rounding_of(gpu, matrices, tokens).filter(|_| matrices.len() > 1);
    let rounded = rounding
        .map(|rounding| x.int8_rows(gpu, cols, rounding))
        .transpose()?;
    let x = match (rounding, &rounded, x.floats()) {
        (Some(rounding), Some(rows), Some(floats)) => Tokens::with_rows(floats, rows, rounding),
        _ => x,
    };
    let each: Vec<_> = matrices.iter().map(|w| w.change_on(gpu)).collect();
    // What the changes add needs only the tokens, so a capture runs it beside the larger products.
    let mut changes = Vec::with_capacity(each.len());
    for (_, change) in &each {
        let beside = |change: &LowRank| gpu.fork(|| change.products_on_gpu(gpu, x));
        changes.push(change.map(beside).transpose()?);
    }
    let mut outs = Vec::with_capacity(each.len());
    let on: Option<Vec<&GpuMatrix>> = each.iter().map(|(w, _)| w.matrix_on(gpu)).collect();
    let together = (rounded.as_ref().zip(on)).filter(|(_, on)| gpu.multiplies_one_row(on, tokens));
    if let Some((rounded, on)) = together {
        for matrix in &on {
            // SAFETY: the launch below writes every product.
            outs.push(unsafe { gpu.unwritten(tokens * matrix.rows()) }?);
        }
        let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
        gpu.one_row_int8_products(&on, rounded, tokens, &mut each)?;
    } else {
        for (matrix, _) in &each {
            outs.push(matrix.apply_on_gpu(gpu, x)?);
        }
    }
    let mut products = Vec::with_capacity(each.len());
    for change in changes {
        products.push(change.map(Beside::join).transpose()?);
    }
    let mut adds = Vec::with_capacity(each.len());
    for (((_, change), products), out) in each.iter().zip(&products).zip(&mut outs) {
        if let Some((change, products)) = change.zip(products.as_ref()) {
            adds.push(gpu.fork(|| change.add_on_gpu(gpu, products, out))?);
        }
    }
    for add in adds {
        add.join()?;
    }
    Ok(outs)
}
