//! Products of matrices in STQ, each with tokens of its own, in launches that take matrices of any rates
//! together: one scales and rotates the tokens for their matrices, one or two multiply, and one rotates and
//! scales the sums.

#[cfg(test)]
mod tests;

use super::handles::Function;
use super::{DeviceRepr, Gpu, GpuError, GpuMatrix, Kind, LaunchConfig, Slice};
use crate::backend::Stq;
use crate::quant::stq::Rate;
use half::f16;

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

/// A matrix in STQ, and the first of its rows of products and how many it has, one a token.
pub(super) type Spanned<'m> = (&'m GpuMatrix, (usize, usize));

/// The kernels that multiply matrices in STQ, and the GPU they are loaded onto.
struct StqKernels<'g> {
    gpu: &'g Gpu,
    functions: &'g Stq<Function>,
}

impl Gpu {
    /// The kernels that multiply matrices in STQ, loaded when first asked for.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load them.
    pub(super) fn stq_kernels(&self) -> Result<&Stq<Function>, GpuError> {
        if let Some(functions) = self.stq.get() {
            return Ok(functions);
        }
        let functions = self.backend().stq().load(|entry| self.function(entry))?;
        Ok(self.stq.get_or_init(|| functions))
    }

    /// Multiplies each of `matrices`, in STQ at any rates and of one shape, with a token for each row of its span
    /// of `out`: that row of `x`, or the one that `listed` names for it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a matrix is not in STQ or not of the shape, or `x` or `out` does not hold the rows.
    pub(super) fn stq_products(
        &self,
        matrices: &[Spanned],
        x: &Slice<f32>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let functions = self.stq_kernels()?;
        let gpu = self;
        StqKernels { gpu, functions }.products(None, matrices, (x, listed), out)
    }
}

impl StqKernels<'_> {
    /// [`Gpu::stq_products`] with columns split into `parts`, or else into as many as keep the GPU busy.
    fn products(
        &self,
        parts: Option<usize>,
        matrices: &[Spanned],
        (x, listed): (&Slice<f32>, Option<&[u32]>),
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let Some(&(like, _)) = matrices.first() else {
            return Ok(());
        };
        let (rows, cols) = (like.rows(), like.cols());
        let (mut read, mut inputs, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        let [mut few, mut many] = [Vec::new(), Vec::new()];
        for &(matrix, (start, tokens)) in matrices {
            assert_eq!((matrix.rows(), matrix.cols()), (rows, cols), "one shape");
            let Kind::Stq(rate) = matrix.kind else {
                panic!("a matrix in STQ");
            };
            assert!(
                (start + tokens) * rows <= out.len(),
                "a row of products a token"
            );
            let (base, sync) = matrix.memory.device_ptr(&self.gpu.stream);
            read.push(sync);
            let tiles = base + matrix.at.start as u64;
            let [tile_bytes, _] = rate.matrix_bytes([rows, cols]);
            let col_scales = tiles + tile_bytes as u64;
            let row_scales = col_scales + (cols * size_of::<f16>()) as u64;
            let mut first = inputs.len();
            for row in start..start + tokens {
                let token = listed.map_or(row, |listed| listed[row] as usize);
                assert!((token + 1) * cols <= x.len(), "a token that is there");
                inputs.push(Row {
                    scales: col_scales,
                    row: fits(token),
                });
                outputs.push(Row {
                    scales: row_scales,
                    row: fits(row),
                });
            }
            while first < inputs.len() {
                let left = inputs.len() - first;
                let (pieces, most) = if left > FEW {
                    (&mut many, MANY)
                } else {
                    (&mut few, FEW)
                };
                let count = left.min(most);
                pieces.push(Piece::new(rate, tiles, (first, count)));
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

impl Piece {
    /// The matrix at `rate` whose tiles lie at `tiles`, with `count` of the prepared tokens from `first` on.
    fn new(rate: Rate, tiles: u64, (first, count): (usize, usize)) -> Self {
        let codebook = rate.codebook();
        Self {
            tiles,
            first: fits(first),
            count: fits(count),
            words: fits(rate.tile_bytes() / size_of::<u32>()),
            factor: codebook.factor,
            turn: codebook.turn,
            masks: codebook.masks,
        }
    }

    /// The bytes of the tiles of its matrix of `rows` rows of `cols` columns.
    fn bytes(&self, rows: usize, cols: usize) -> usize {
        rows * cols / 256 * self.words as usize * size_of::<u32>()
    }
}

/// GPU memory beside its input and output that a token's product takes with a matrix in STQ of `rows` by `cols`:
/// its input in f16 and its sums. Launches of few tokens add a few MiB in all for their columns' parts.
pub(crate) fn stq_product_bytes(rows: usize, cols: usize) -> usize {
    cols * size_of::<f16>() + rows * size_of::<f32>()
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
