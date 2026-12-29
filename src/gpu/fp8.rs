//! Products in FP8 (E4M3) on the tensor cores: the rows of matrices and tokens, or 32 columns of each, as a power of two
//! times the values that FP8 holds nearest theirs, the least power that keeps the largest within 448.

#[cfg(test)]
pub(super) mod tests;

use super::{
    Buffer, FEW_TOKENS, Gpu, GpuError, GpuMatrix, GroupedKernels, HALF_GEMM_TILE, HALF_THREADS,
    Kernel, LaunchConfig, Launched, ProductsTo, Slice, View, ViewMut, Way,
};
use crate::backend::{Fp8, Scaled};
use crate::quant::WeightType;
use half::f16;

/// Rows in FP8, one after another.
pub(crate) struct Fp8Rows {
    /// Each value's code.
    pub(super) codes: Buffer<u8>,
    /// What the values are times, each row's words as [`Scaled`] has them.
    pub(super) scales: Buffer<u32>,
}

/// The rows of matrices and of tokens that a launch on the tensor cores multiplies.
pub(super) enum LongRows<'r> {
    Halves {
        weights: &'r Slice<f16>,
        x: &'r Slice<f16>,
    },
    Fp8 {
        weights: &'r Fp8Rows,
        x: &'r Fp8Rows,
    },
}

/// All of each of `outs`.
pub(super) fn whole<'o>(outs: &'o mut [&mut Slice<f32>]) -> Vec<ViewMut<'o, f32>> {
    outs.iter_mut().map(|out| out.slice_mut(..)).collect()
}

impl LongRows<'_> {
    /// The values of the matrices, and those of the tokens.
    pub(super) fn values(&self) -> [usize; 2] {
        match self {
            Self::Halves { weights, x } => [weights.len(), x.len()],
            Self::Fp8 { weights, x } => [weights.codes.len(), x.codes.len()],
        }
    }
}

impl Fp8Rows {
    /// Room for `rows` rows of `cols` values, `scaled` so.
    ///
    /// # Safety
    ///
    /// Every row is written before it is read.
    unsafe fn unwritten(
        gpu: &Gpu,
        scaled: Scaled,
        [rows, cols]: [usize; 2],
    ) -> Result<Self, GpuError> {
        let words = rows * scaled.words(cols);
        // SAFETY: as the caller ensures.
        unsafe {
            Ok(Self {
                codes: gpu.unwritten(rows * cols)?,
                scales: gpu.unwritten(words)?,
            })
        }
    }

    /// The rows of `cols` values of `halves`, each value rounded.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn of_halves(
        gpu: &Gpu,
        kernels: &Fp8<Kernel>,
        halves: &Slice<f16>,
        cols: usize,
    ) -> Result<Self, GpuError> {
        Self::of_first(gpu, kernels, (&halves.slice(..), cols), halves.len() / cols)
    }

    /// As [`Fp8Rows::of_halves`], in buffers for `capacity` rows that those of `halves` start.
    fn of_first(
        gpu: &Gpu,
        kernels: &Fp8<Kernel>,
        (halves, cols): (&View<f16>, usize),
        capacity: usize,
    ) -> Result<Self, GpuError> {
        let (first, words) = (halves.len() / cols, kernels.scaled.words(cols));
        // SAFETY: the kernel writes the first rows; only those are read.
        let mut rows = unsafe { Self::unwritten(gpu, kernels.scaled, [capacity, cols]) }?;
        let codes = &mut rows.codes.slice_mut(..first * cols);
        let scales = &mut rows.scales.slice_mut(..first * words);
        round_halves(gpu, kernels, (halves, cols), codes, scales)?;
        Ok(rows)
    }

    /// The rows of `matrices`, each matrix's from a multiple of `tile` rows on, after those of the
    /// one before: the values of MXFP8 as they are, those of the other types rounded from f16.
    pub(super) fn of_matrices(
        gpu: &Gpu,
        kernels: &Fp8<Kernel>,
        matrices: &[&GpuMatrix],
        tile: usize,
    ) -> Result<Self, GpuError> {
        let end = |from: usize, matrix: &&GpuMatrix| from.next_multiple_of(tile) + matrix.rows();
        let rows = matrices.iter().fold(0, end);
        let cols = matrices[0].cols();
        // SAFETY: the kernels write every row that a product reads.
        let mut all = unsafe { Self::unwritten(gpu, kernels.scaled, [rows, cols]) }?;
        let words = kernels.scaled.words(cols);
        let mut done = 0;
        for matrix in matrices {
            let to = end(done, matrix);
            let from = to - matrix.rows();
            let codes = &mut all.codes.slice_mut(from * cols..to * cols);
            let scales = &mut all.scales.slice_mut(from * words..to * words);
            if matrix.row_type() == WeightType::MXFP8 {
                let kernel = &kernels.from_mxfp8;
                let bytes = matrix.bytes();
                let width = i32::try_from(cols).map_err(|_| GpuError::TooLarge { rows, cols })?;
                let config = a_block_a_row(matrix.rows(), cols)?;
                let mut launch = gpu.launcher(&kernel.function);
                launch.arg(codes).arg(scales).arg(&bytes).arg(&width);
                gpu.timed(kernel.name, matrix.at.len(), || {
                    // SAFETY: a block reads a row of the matrix, in MXFP8, and writes as many codes and their scales.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })?;
            } else {
                let halves = GpuMatrix::decoded(gpu, &[matrix], 1)?;
                round_halves(gpu, kernels, (&halves.slice(..), cols), codes, scales)?;
            }
            done = to;
        }
        Ok(all)
    }
}

/// A launch with a block to each of `rows` rows of `cols` values.
fn a_block_a_row(rows: usize, cols: usize) -> Result<LaunchConfig, GpuError> {
    let blocks = u32::try_from(rows).map_err(|_| GpuError::TooLarge { rows, cols })?;
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (HALF_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Queues the rounding of `halves`, rows of `cols` values, into `codes` and their `scales`.
fn round_halves(
    gpu: &Gpu,
    kernels: &Fp8<Kernel>,
    (halves, cols): (&View<f16>, usize),
    codes: &mut ViewMut<u8>,
    scales: &mut ViewMut<u32>,
) -> Result<(), GpuError> {
    let rows = halves.len() / cols;
    assert!(cols.is_multiple_of(8), "whole runs of a thread");
    let values = rows * cols;
    assert_eq!([halves.len(), codes.len()], [values; 2], "a code a value");
    assert_eq!(
        scales.len(),
        rows * kernels.scaled.words(cols),
        "its scales a row"
    );
    let config = a_block_a_row(rows, cols)?;
    let width = i32::try_from(cols).map_err(|_| GpuError::TooLarge { rows, cols })?;
    let mut launch = gpu.launcher(&kernels.from_half.function);
    launch.arg(codes).arg(scales).arg(halves).arg(&width);
    gpu.timed(kernels.from_half.name, halves.num_bytes(), || {
        // SAFETY: a block reads a row of `halves` and writes as many codes and their scales.
        unsafe { launch.launch(config) }?;
        Ok(())
    })
}

impl Gpu {
    /// The kernels of products in FP8 where the GPU has them and [may](Gpu::with_fp8_products) round so, loaded when
    /// first asked for.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load them.
    pub(super) fn fp8(&self) -> Result<Option<&Fp8<Kernel>>, GpuError> {
        if !self.fp8_products {
            return Ok(None);
        }
        if let Some(kernels) = self.fp8.get() {
            return Ok(kernels.as_ref());
        }
        let load = |kernels: Fp8| {
            kernels.load(
                |entry| self.kernels.kernel(entry),
                |entry, bytes| self.kernels.kernel_sharing(entry, bytes),
            )
        };
        let kernels = self.backend().fp8().map(load).transpose()?;
        Ok(self.fp8.get_or_init(|| kernels).as_ref())
    }

    /// Whether [`Gpu::grouped_fp8_products`] takes experts' matrices of `kind` with `cols` columns in passes of `tokens`
    /// tokens: more than the int8 kernels multiply in rows.
    // TODO: have yas time the int8 tiles of MXFP4 against these, and rows in int8 for the experts of few tokens.
    pub(super) fn groups_in_fp8(&self, kind: WeightType, cols: usize, tokens: usize) -> bool {
        let experts = || self.backend().fp8().and_then(|fp8| fp8.experts);
        self.fp8_products
            && tokens > FEW_TOKENS
            && cols.is_multiple_of(128)
            && experts().is_some_and(|experts| experts.of(kind).is_some())
    }

    /// The rows of `halves`, each `cols` values, in FP8, in buffers for `capacity` rows that they start.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the GPU has no kernels of FP8 or may not take them.
    pub(crate) fn rows_in_fp8(
        &self,
        halves: &View<f16>,
        cols: usize,
        capacity: usize,
    ) -> Result<Fp8Rows, GpuError> {
        let kernels = self.fp8()?.expect("kernels of FP8");
        Fp8Rows::of_first(self, kernels, (halves, cols), capacity)
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of the rows of `x`, or of the rows of it that
    /// `listed` names, into the same rows of `out`, as [`Gpu::grouped_products`] does with int8 rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the GPU has no such kernel for a matrix.
    pub(crate) fn grouped_fp8_products(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &Fp8Rows,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let experts = (self.fp8()?)
            .and_then(|kernels| kernels.experts.as_ref())
            .expect("kernels of experts in FP8");
        // TODO: time long and short tiles in one launch of the wide kernel, as int8's whole blocks go, on a Blackwell card.
        let kernels = |kind| {
            let tiles = experts.of(kind).expect("a kernel of FP8 for each expert");
            let narrow = tiles.narrow.as_ref();
            let (narrow, less) =
                narrow.map_or((&tiles.kernel, tiles.shared), |(k, shared)| (k, *shared));
            GroupedKernels {
                kernels: [&tiles.kernel, narrow],
                wide: tiles.tokens,
                rows: HALF_GEMM_TILE,
                threads: HALF_THREADS,
                shared: [tiles.shared, less],
            }
        };
        self.in_fp8_tiles(matrices, spans, |matrices, spans| {
            let to = ProductsTo::FloatsOfFp8(out, &x.scales);
            self.grouped_with(matrices, spans, &|_| &*x.codes, listed, to, kernels)
        })
    }

    /// Runs `launch`, the products of `tokens` tokens with the rows of `matrices`, all of one width and decoded once, by
    /// the kernels of FP8 it gives where those may round so and are the quicker ones, else in f16.
    pub(super) fn decoded_products<T>(
        &self,
        matrices: &[&GpuMatrix],
        tokens: usize,
        launch: impl FnOnce(Option<&Fp8<Kernel>>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let fp8 = self.fp8()?;
        let begun = if fp8.is_some() {
            Way::DecodedToFp8
        } else {
            Way::DecodedToF16
        };
        let runs = |way| way == Way::DecodedToF16 || (way == Way::DecodedToFp8 && fp8.is_some());
        let choice = GpuMatrix::long_products(Launched::Alone, matrices);
        self.choose(choice, tokens, begun, runs, |way| {
            launch(fp8.filter(|_| way == Way::DecodedToFp8))
        })
    }

    /// Queues the products of the f16 tokens `x` with `matrices`, all of `cols` columns and each one's rows from a multiple
    /// of `tile` on, into `outs` as [`Gpu::rows_products`] does, both rounded to FP8.
    // TODO: keep the tokens' FP8 rows for the next matrices that read the same tokens.
    pub(super) fn products_in_fp8(
        &self,
        kernels: &Fp8<Kernel>,
        (matrices, tile): (&[&GpuMatrix], usize),
        x: &Slice<f16>,
        outs: &mut [&mut Slice<f32>],
        [cols, tokens]: [usize; 2],
    ) -> Result<(), GpuError> {
        let rows = LongRows::Fp8 {
            weights: &Fp8Rows::of_matrices(self, kernels, matrices, tile)?,
            x: &Fp8Rows::of_halves(self, kernels, x, cols)?,
        };
        let multiply = (&kernels.multiply, kernels.shared);
        self.rows_products(multiply, &rows, &mut whole(outs), [cols, tokens])
    }
}

impl GpuMatrix {
    /// [`GpuMatrix::products_in_half`], in FP8 where the GPU [may](Gpu::with_fp8_products) round so.
    ///
    /// # Errors
    ///
    /// As [`GpuMatrix::products_in_half`].
    ///
    /// # Panics
    ///
    /// As [`GpuMatrix::products_in_half`].
    pub(crate) fn products_from_half(
        gpu: &Gpu,
        matrices: &[&Self],
        x: &Slice<f16>,
        outs: &mut [&mut Slice<f32>],
    ) -> Result<(), GpuError> {
        gpu.decoded_products(matrices, x.len() / matrices[0].cols(), |fp8| {
            Self::products_by(gpu, fp8, matrices, x, outs)
        })
    }

    /// [`GpuMatrix::products_in_half`], by the kernels of `fp8` where given.
    pub(super) fn products_by(
        gpu: &Gpu,
        fp8: Option<&Fp8<Kernel>>,
        matrices: &[&Self],
        x: &Slice<f16>,
        outs: &mut [&mut Slice<f32>],
    ) -> Result<(), GpuError> {
        let Some(kernels) = fp8 else {
            return Self::products_in_half(gpu, matrices, x, outs);
        };
        assert_eq!(matrices.len(), outs.len(), "an output for each matrix");
        let cols = matrices[0].cols();
        assert!(matrices.iter().all(|m| m.cols() == cols), "one width");
        let rows = (matrices, HALF_GEMM_TILE as usize);
        gpu.products_in_fp8(kernels, rows, x, outs, [cols, x.len() / cols])
    }
}
