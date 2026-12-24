//! Products of matrices in STQ, each with tokens of its own, in launches that take matrices of any rates
//! together: one scales and rotates the tokens for their matrices, one or two multiply, and one rotates and
//! scales the sums.

#[cfg(test)]
mod tests;

use super::handles::Function;
use super::{Buffer, DeviceRepr, Gpu, GpuError, LaunchConfig, Slice};
use crate::backend;
use crate::quant::stq::{Rate, Stq};
use half::f16;
use std::ops::Range;

/// Most tokens of a piece that `stq_few` takes, and that `stq_many` does.
const FEW: usize = 8;
const MANY: usize = 32;

/// Rows a block of these multiplies, and the columns it takes at once, the kernels' `STQ_ROWS` and `STQ_CHUNK`.
const ROWS: usize = 32;
const CHUNK: usize = 64;

/// Threads of a block of these.
const THREADS: u32 = 32;

/// Threads of a block of `stq_prepare` and `stq_finish`, and the values of a row it takes.
const ROW_THREADS: u32 = 256;
const ROW_VALUES: usize = 1024;

/// The blocks of `stq_few` that keep a multiprocessor busy, its `BLOCKS`.
const BUSY: usize = 16;

/// The most parts that columns are split into, as each is a row of sums more to add up.
const MOST_PARTS: usize = 8;

/// A matrix in STQ in GPU memory.
#[derive(Debug)]
pub struct GpuStq {
    rate: Rate,
    rows: usize,
    cols: usize,
    /// Its tiles, the f16 that scale its rows, and those of its columns.
    memory: Buffer<u8>,
}

/// Row `row` of the tokens or of the products, and the address of the f16 that scale its values: the kernels'
/// `StqRow`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Row {
    scales: u64,
    row: u32,
}

// SAFETY: an address and a number, which the kernels read.
unsafe impl DeviceRepr for Row {}

/// A matrix and up to [`MANY`] of the prepared tokens: the kernels' `StqPiece`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Piece {
    tiles: u64,
    first: u32,
    count: u32,
    words: u32,
    factor: u32,
    turn: u32,
    masks: [u32; 2],
}

// SAFETY: an address and numbers, which the kernels read.
unsafe impl DeviceRepr for Piece {}

/// The kernels that multiply matrices in STQ, loaded onto one GPU.
#[derive(Debug)]
pub struct StqKernels<'g> {
    gpu: &'g Gpu,
    functions: backend::Stq<Function>,
}

impl<'g> StqKernels<'g> {
    /// Loads the kernels onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let functions = gpu.backend().stq().load(|entry| gpu.function(entry))?;
        Ok(Self { gpu, functions })
    }

    /// Copies `matrix` into GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn matrix(&self, matrix: &Stq) -> Result<GpuStq, GpuError> {
        Ok(GpuStq {
            rate: matrix.rate(),
            rows: matrix.rows(),
            cols: matrix.cols(),
            memory: self.gpu.upload(&matrix.parts().concat())?,
        })
    }

    /// Multiplies each of `matrices`, all of one shape, with the tokens of `x` that its range names, into the
    /// same rows of `out`, which the ranges share out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the matrices differ in shape, or `x` or `out` does not hold a row for each token.
    pub fn products(
        &self,
        matrices: &[(&GpuStq, Range<usize>)],
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        self.products_in(None, matrices, x, out)
    }

    /// [`StqKernels::products`] with columns split into `parts`, or else into as many as keep the GPU busy.
    fn products_in(
        &self,
        parts: Option<usize>,
        matrices: &[(&GpuStq, Range<usize>)],
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let Some(&(&GpuStq { rows, cols, .. }, _)) = matrices.first() else {
            return Ok(());
        };
        let (mut read, mut inputs, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        let [mut few, mut many] = [Vec::new(), Vec::new()];
        for (matrix, tokens) in matrices {
            assert_eq!((matrix.rows, matrix.cols), (rows, cols), "one shape");
            let held = tokens.end * cols <= x.len() && tokens.end * rows <= out.len();
            assert!(held, "a row of tokens and of products a token");
            let (tiles, sync) = matrix.memory.device_ptr(&self.gpu.stream);
            read.push(sync);
            let col_scales = tiles + (matrix.memory.len() - cols * size_of::<f16>()) as u64;
            let row_scales = col_scales - (rows * size_of::<f16>()) as u64;
            for row in tokens.clone().map(fits) {
                inputs.push(Row {
                    scales: col_scales,
                    row,
                });
                outputs.push(Row {
                    scales: row_scales,
                    row,
                });
            }
            let mut first = inputs.len() - tokens.len();
            while first < inputs.len() {
                let left = inputs.len() - first;
                let (pieces, most) = if left > FEW {
                    (&mut many, MANY)
                } else {
                    (&mut few, FEW)
                };
                let count = left.min(most);
                pieces.push(matrix.piece(tiles, first, count));
                first += count;
            }
        }
        if inputs.is_empty() {
            return Ok(());
        }
        let pieces = few.len() + many.len();
        let parts = parts.unwrap_or_else(|| self.parts(pieces * rows / ROWS, cols));
        let count = inputs.len();
        // SAFETY: `stq_prepare` writes a row of `cols` values for each input before any work reads them.
        let mut tokens = unsafe { self.gpu.unwritten::<f16>(count * cols) }?;
        // SAFETY: the products write every row of each part before `stq_finish` reads them.
        let mut sums = unsafe { self.gpu.unwritten::<f32>(count * rows * parts) }?;
        self.prepare(&inputs, cols, x, &mut tokens)?;
        for (name, function, pieces) in [
            (c"stq_few", &self.functions.stq_few, few),
            (c"stq_many", &self.functions.stq_many, many),
        ] {
            if pieces.is_empty() {
                continue;
            }
            let config = LaunchConfig {
                grid_dim: (fits(rows / ROWS * parts), fits(pieces.len()), 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let bytes = pieces.iter().map(|piece| piece.bytes(rows, cols)).sum();
            let pieces = self.gpu.upload(&pieces)?;
            let [rows, cols, parts] = [rows, cols, parts].map(signed);
            let stride = sums.len() as u64 / u64::from(parts.unsigned_abs());
            let mut launch = self.gpu.launcher(function);
            launch.arg(&pieces).arg(&tokens).arg(&mut sums);
            launch.arg(&rows).arg(&cols).arg(&parts).arg(&stride);
            self.gpu.timed(name, bytes, || {
                // SAFETY: the blocks read their piece's matrix, held by the caller, and its tokens, and write
                // each of its tokens' sums of a part once, which `sums` holds.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        self.finish(&outputs, (rows, parts), &sums, out)
    }

    /// The parts that `cols` columns are split into where a part each would give `blocks` blocks.
    fn parts(&self, blocks: usize, cols: usize) -> usize {
        let busy = self.gpu.multiprocessors() as usize * BUSY;
        busy.div_ceil(blocks).min(MOST_PARTS).min(cols / CHUNK)
    }

    /// Scales and rotates the tokens of `x` that `rows` names into the rows of `tokens`, in order.
    fn prepare(
        &self,
        rows: &[Row],
        cols: usize,
        x: &Slice<f32>,
        tokens: &mut Slice<f16>,
    ) -> Result<(), GpuError> {
        let config = by_row(rows.len(), cols);
        let rows = self.gpu.upload(rows)?;
        let bytes = tokens.len() * size_of::<f32>();
        let cols = signed(cols);
        let mut launch = self.gpu.launcher(&self.functions.stq_prepare);
        launch.arg(tokens).arg(x).arg(&rows).arg(&cols);
        self.gpu.timed(c"stq_prepare", bytes, || {
            // SAFETY: the blocks read the tokens that `rows` names, which `x` holds, and the scales of matrices
            // held by the caller, and write a row of `tokens` each, which holds one a name.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds up the parts of each row of `sums`, rotates and scales it into the row of `out` that `rows` names.
    fn finish(
        &self,
        rows: &[Row],
        (width, parts): (usize, usize),
        sums: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let config = by_row(rows.len(), width);
        let stride = (rows.len() * width) as u64;
        let rows = self.gpu.upload(rows)?;
        let [width, parts] = [width, parts].map(signed);
        let mut launch = self.gpu.launcher(&self.functions.stq_finish);
        launch.arg(out).arg(sums).arg(&rows);
        launch.arg(&width).arg(&parts).arg(&stride);
        self.gpu.timed(c"stq_finish", sums.num_bytes(), || {
            // SAFETY: the blocks read every part of `sums` and the scales of matrices held by the caller, and
            // write the rows of `out` that `rows` names, which it holds.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

impl GpuStq {
    /// The matrix, whose tiles lie at `tiles`, with `count` prepared tokens from `first` on.
    fn piece(&self, tiles: u64, first: usize, count: usize) -> Piece {
        let codebook = self.rate.codebook();
        Piece {
            tiles,
            first: fits(first),
            count: fits(count),
            words: fits(self.rate.tile_bytes() / size_of::<u32>()),
            factor: codebook.factor,
            turn: codebook.turn,
            masks: codebook.masks,
        }
    }
}

impl Piece {
    /// The bytes of the tiles of its matrix of `rows` rows of `cols` columns.
    fn bytes(&self, rows: usize, cols: usize) -> usize {
        rows * cols / 256 * self.words as usize * size_of::<u32>()
    }
}

/// A launch of blocks that each take [`ROW_VALUES`] of one of `rows` rows of `width` values.
fn by_row(rows: usize, width: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (fits(rows), fits(width.div_ceil(ROW_VALUES)), 1),
        block_dim: (ROW_THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn fits(count: usize) -> u32 {
    u32::try_from(count).expect("rows and tokens fit in u32")
}

fn signed(count: usize) -> i32 {
    i32::try_from(count).expect("a matrix's sides fit in i32")
}
