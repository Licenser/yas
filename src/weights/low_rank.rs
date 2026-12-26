//! A low-rank change to a matrix of weights, which adds to the matrix's products.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Function, Gpu, GpuError, GpuMatrix, Slice, TILE_COLS, Tokens};
use crate::matrix::{Matrix, Region};
use crate::model_files::NumberFormat;
use crate::rows;
use crate::weights::Weights;
use std::io;

/// The product of two thin matrices, which changes a matrix as if added to it.
#[derive(Debug)]
pub struct LowRank<'a> {
    /// From a token's values to as many as the rank.
    down: Weights<'a>,
    /// From those to a value for each row of the matrix.
    up: Weights<'a>,
    /// Adds the values to the matrix's products on the GPU that holds both.
    add: Option<Function>,
}

impl<'a> LowRank<'a> {
    /// The change `up` · `down` to a matrix of `rows` rows of `cols` values, in memory; `down` has
    /// `cols` values a row and `up` a row for each of the matrix's.
    ///
    /// # Errors
    ///
    /// [`io::Error`] when the memory cannot be mapped.
    ///
    /// # Panics
    ///
    /// When the two are not whole rows of one rank, or the rank is zero.
    pub fn new(rows: usize, cols: usize, down: &[f32], up: &[f32]) -> io::Result<Self> {
        let rank = down.len() / cols;
        assert!(
            rank > 0 && down.len() == rank * cols && up.len() == rows * rank,
            "whole rows of one rank"
        );
        let bytes = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let (down, up) = (bytes(down), bytes(up));
        let mut region = Region::new(&[floats(cols, rank, &down), floats(rank, rows, &up)])?;
        let (first, second) = region.bytes_mut().split_at_mut(down.len());
        first.copy_from_slice(&down);
        second.copy_from_slice(&up);
        let mut held = region.seal(None)?.into_iter().map(Weights::Host);
        let mut next = || held.next().expect("two matrices");
        Ok(Self {
            down: next(),
            up: next(),
            add: None,
        })
    }

    /// The rows and columns of the matrix it changes.
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.up.rows(), self.down.cols())
    }

    /// Copies it from memory to `gpu`, its rank filled up with zeros to what the tiled kernels take.
    pub(super) fn place(&mut self, gpu: &'a Gpu) -> Result<(), GpuError> {
        if let Some((down, up)) = self.down.in_memory().zip(self.up.in_memory()) {
            let (rows, cols, rank) = (up.rows(), down.cols(), down.rows());
            let wide = rank.next_multiple_of(TILE_COLS);
            let mut filled_down = down.bytes().to_vec();
            filled_down.resize(wide * cols * size_of::<f32>(), 0);
            let mut filled_up = vec![0; rows * wide * size_of::<f32>()];
            let filled_rows = filled_up.chunks_exact_mut(wide * size_of::<f32>());
            for (filled, row) in filled_rows.zip(up.bytes().chunks_exact(rank * size_of::<f32>())) {
                filled[..row.len()].copy_from_slice(row);
            }
            let down = gpu.matrix(&floats(cols, wide, &filled_down))?;
            let up = gpu.matrix(&floats(wide, rows, &filled_up))?;
            (self.down, self.up) = (Weights::Gpu(gpu, down), Weights::Gpu(gpu, up));
        }
        self.add = Some(gpu.function(gpu.backend().rows().add)?);
        Ok(())
    }

    /// Whether it is on `gpu`.
    pub(super) fn is_on(&self, gpu: &Gpu) -> bool {
        self.down.is_on(gpu) && self.up.is_on(gpu)
    }

    /// Adds to `out`, the matrix's products of the tokens of `x`, what it changes them by.
    pub(super) fn add_to(&self, x: &[f32], out: &mut [f32]) {
        let tokens = x.len() / self.down.cols();
        let mut low = vec![0.0; tokens * self.down.rows()];
        self.down.apply(x, &mut low);
        let mut change = vec![0.0; out.len()];
        self.up.apply(&low, &mut change);
        for (out, change) in out.iter_mut().zip(change) {
            *out += change;
        }
    }

    /// What it changes the matrix's products of the tokens of `x` by, on `gpu`, which holds it.
    ///
    /// # Panics
    ///
    /// When it is not on `gpu`, or `x` is in f16 alone.
    pub(crate) fn products_on_gpu(&self, gpu: &Gpu, x: Tokens) -> Result<Buffer<f32>, GpuError> {
        self.up.apply_on_gpu(gpu, &self.lowered_on_gpu(gpu, x)?)
    }

    /// What its rows on `gpu`, one for each of the matrix's, multiply for the tokens of `x`.
    ///
    /// # Panics
    ///
    /// As [`LowRank::products_on_gpu`].
    pub(crate) fn lowered_on_gpu(&self, gpu: &Gpu, x: Tokens) -> Result<Buffer<f32>, GpuError> {
        let x = x.floats().expect("tokens in f32 for a change");
        self.down.apply_on_gpu(gpu, x)
    }

    /// Its rows, one for each of the matrix's, where they are on `gpu`.
    pub(crate) fn rows_on(&self, gpu: &Gpu) -> Option<&GpuMatrix> {
        self.up.matrix_on(gpu)
    }

    /// Adds `products`, of [`LowRank::products_on_gpu`], to the matrix's own in `out`.
    ///
    /// # Panics
    ///
    /// When it is not on a GPU.
    pub(crate) fn add_on_gpu(
        &self,
        gpu: &Gpu,
        products: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let add = self.add.as_ref().expect("a change on the GPU");
        rows::add(gpu, add, out, products)
    }
}

/// The f32 matrix of `rows` rows of `cols` values that `bytes` holds.
fn floats(cols: usize, rows: usize, bytes: &[u8]) -> Matrix<'_> {
    let dims = [cols, rows].map(|n| u64::try_from(n).expect("dimensions fit in u64"));
    Matrix::new(NumberFormat::F32, &dims, bytes).expect("rows of f32")
}
