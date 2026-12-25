//! Products of matrices in STQ, each with tokens of its own, in launches that take matrices of any rates
//! together: one scales and rotates the tokens for their matrices, one or two multiply, and one rotates and
//! scales the sums. The GPU names the matrices itself where they are picked from a table.
//!
//! Which launches are dependents of the one before derives from Aether's `stq_dense.cu`, Basalt's file from its
//! #3637 by florian862-art, under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#[cfg(test)]
mod tests;

use super::handles::{Dependent, Function};
use super::{
    Buffer, DeviceRepr, Gpu, GpuError, GpuMatrix, Kind, LaunchConfig, MatrixTable, Slice,
    TokenPicks,
};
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

/// The blocks of `stq_few` that keep a multiprocessor busy, its `BLOCKS`, and those of `stq_many`.
const BUSY: usize = 16;
const BUSY_MANY: usize = 10;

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
#[derive(Clone, Copy, Debug, Default)]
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

/// The matrices of a [`MatrixTable`] in STQ: a piece of one token for each place, of none for a gap.
pub(super) struct Listed {
    pieces: Vec<Piece>,
    /// The same where the kernels read them.
    on_gpu: Buffer<Piece>,
}

impl Listed {
    /// Those of a table of `places` places, all gaps until [`Listed::put`] and [`Listed::send`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub(super) fn of(gpu: &Gpu, places: usize) -> Result<Self, GpuError> {
        Ok(Self {
            pieces: vec![Piece::default(); places],
            // SAFETY: the table sends every place before a kernel picks from it.
            on_gpu: unsafe { gpu.unwritten(places) }?,
        })
    }

    /// Has `place` hold `matrix`, or a gap.
    ///
    /// # Panics
    ///
    /// When the matrix is not in STQ.
    pub(super) fn put(&mut self, gpu: &Gpu, place: usize, matrix: Option<&GpuMatrix>) {
        self.pieces[place] = matrix.map_or_else(Piece::default, |matrix| {
            let (rate, tiles) = matrix.tiles(gpu);
            Piece::new(rate, tiles, (0, 1))
        });
    }

    /// Sends the places to the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub(super) fn send(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        gpu.upload_into(&self.pieces, &mut self.on_gpu.slice_mut(..))
    }

    /// The bytes of its matrices of `rows` rows of `cols` columns, a gap counted as one of mean size.
    pub(super) fn all_bytes(&self, rows: usize, cols: usize) -> usize {
        let there = self.pieces.iter().filter(|piece| piece.count > 0);
        let bytes: usize = there.clone().map(|piece| piece.bytes(rows, cols)).sum();
        bytes * self.pieces.len() / there.count().max(1)
    }
}

impl GpuMatrix {
    /// The rate of a matrix in STQ and the address of its tiles, which the scales of its columns and those of its
    /// rows follow.
    ///
    /// # Panics
    ///
    /// When it is not in STQ.
    fn tiles(&self, gpu: &Gpu) -> (Rate, u64) {
        let Kind::Stq(rate) = self.kind else {
            panic!("a matrix in STQ");
        };
        let (base, _) = self.memory.device_ptr(&gpu.stream);
        (rate, base + self.at.start as u64)
    }
}

/// A list that a kernel reads: on the GPU already, or held until the launch of its kernel.
enum List<'a, T> {
    Sent(Buffer<T>),
    Held(&'a [T]),
}

impl<T: DeviceRepr> List<'_, T> {
    fn len(&self) -> usize {
        match self {
            Self::Sent(sent) => sent.len(),
            Self::Held(held) => held.len(),
        }
    }

    /// The list on the GPU, sent now where it was held.
    fn sent(self, gpu: &Gpu) -> Result<Buffer<T>, GpuError> {
        match self {
            Self::Sent(sent) => Ok(sent),
            Self::Held(held) => gpu.upload(held),
        }
    }
}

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

    /// Multiplies the matrix in STQ of `table` that each of `picks` names with the pick's row of `x` into its row
    /// of `out`, zeros for one that names a gap; `runs` as [`Gpu::picked_int8_products`] takes them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Gpu::picked_int8_products`], or when the matrices of `table` are not in STQ.
    pub(crate) fn picked_stq_products(
        &self,
        table: &MatrixTable,
        picks: TokenPicks,
        x: &Slice<f32>,
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let functions = self.stq_kernels()?;
        let gpu = self;
        StqKernels { gpu, functions }.picked(None, table, picks, x, runs, out)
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
            assert!(
                (start + tokens) * rows <= out.len(),
                "a row of products a token"
            );
            // TODO: take the address from `Reads`, as this and `tiles` each ask for the memory of every matrix.
            read.push(matrix.memory.device_ptr(&self.gpu.stream).1);
            let (rate, tiles) = matrix.tiles(self.gpu);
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
        let (inputs, outputs) = (self.list(&inputs)?, self.list(&outputs)?);
        let kernels = [
            (c"stq_few", &self.functions.stq_few, &few, BUSY),
            (c"stq_many", &self.functions.stq_many, &many, BUSY_MANY),
        ];
        let mut multiplied = Vec::with_capacity(kernels.len());
        for (name, function, pieces, busy) in kernels {
            if !pieces.is_empty() {
                multiplied.push((name, function, pieces, self.list(pieces)?, busy));
            }
        }
        self.prepare(inputs, cols, x, &mut tokens)?;
        for (name, function, pieces, list, busy) in multiplied {
            // TODO: time a matrix's pieces side by side, so that the blocks running at once share its tiles.
            let config = by_piece(pieces.len(), rows, parts);
            let bytes = pieces.iter().map(|piece| piece.bytes(rows, cols)).sum();
            let pieces = list.sent(self.gpu)?;
            let [rows, cols, parts] = [rows, cols, parts].map(signed);
            let stride = sums.len() as u64 / u64::from(parts.unsigned_abs());
            let dependent = self.ahead(config, busy);
            let ahead = i32::from(dependent);
            let mut launch = self.sums(function, dependent);
            launch.arg(&pieces).arg(&tokens).arg(&mut sums);
            launch.arg(&rows).arg(&cols).arg(&parts).arg(&stride);
            launch.arg(&ahead);
            self.gpu.timed(name, bytes, || {
                // SAFETY: the blocks wait for the kernels before them, read their piece's matrix, held by the
                // caller, and its tokens, and write each of its tokens' sums of a part once, which `sums` holds.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        self.finish(outputs, (rows, parts), &sums, out)
    }

    /// [`Gpu::picked_stq_products`] with columns split into `parts`, or else into as many as keep the GPU busy.
    fn picked(
        &self,
        parts: Option<usize>,
        table: &MatrixTable,
        picks: TokenPicks,
        x: &Slice<f32>,
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let listed = table.stq.as_ref().expect("a table of matrices in STQ");
        let span = signed(table.run_for(&picks, runs));
        let (rows, cols) = (table.rows(), table.cols());
        let (ids, count) = (picks.ids, runs * picks.ids.len());
        assert_eq!(out.len(), count * rows, "the picks' rows");
        let tokens = picks.ids.len().div_ceil(picks.per_row);
        assert!(x.len() >= tokens * cols, "a row for each pick");
        let parts = parts.unwrap_or_else(|| self.parts(count * rows / ROWS, cols));
        let few = by_piece(count, rows, parts);
        let [by_input, by_output] = [cols, rows].map(|width| by_row(count, width));
        let bytes = count * listed.all_bytes(rows, cols) / table.len();
        let stride = (count * rows) as u64;
        // SAFETY: `stq_prepare_picked` writes the row of each pick of a matrix, and no work reads another.
        let mut tokens = unsafe { self.gpu.unwritten::<f16>(count * cols) }?;
        // SAFETY: `stq_few_picked` writes each part of the rows of each pick of a matrix, and no work reads another.
        let mut sums = unsafe { self.gpu.unwritten::<f32>(count * rows * parts) }?;
        let [rows, cols, parts, per_row, each] =
            [rows, cols, parts, picks.per_row, picks.ids.len()].map(signed);
        let (table, functions) = (&listed.on_gpu, self.functions);
        let input_bytes = tokens.len() * size_of::<f32>();
        let mut launch = self.gpu.launcher(&functions.stq_prepare_picked);
        launch.arg(&mut tokens).arg(x).arg(table).arg(ids);
        launch
            .arg(&rows)
            .arg(&cols)
            .arg(&per_row)
            .arg(&each)
            .arg(&span);
        (self.gpu).timed(c"stq_prepare_picked", input_bytes, || {
            // SAFETY: the blocks read the picks' tokens, which `x` holds, and the scales of the matrices they name,
            // held by the table, and write a row of `tokens` each, which holds one a pick.
            unsafe { launch.launch(by_input) }?;
            Ok(())
        })?;
        let dependent = self.ahead(few, BUSY);
        let ahead = i32::from(dependent);
        let mut launch = self.sums(&functions.stq_few_picked, dependent);
        launch.arg(table).arg(ids).arg(&tokens).arg(&mut sums);
        launch
            .arg(&rows)
            .arg(&cols)
            .arg(&parts)
            .arg(&stride)
            .arg(&each)
            .arg(&span)
            .arg(&ahead);
        self.gpu.timed(c"stq_few_picked", bytes, || {
            // SAFETY: the blocks read the matrix their pick names, held by the table, and its token, and write its
            // sums of a part once, which `sums` holds; they wait for the kernels before them ahead of both.
            unsafe { launch.launch(few) }?;
            Ok(())
        })?;
        let mut launch = self.gpu.dependent_launcher(&functions.stq_finish_picked);
        launch.arg(out).arg(&sums).arg(table).arg(ids);
        launch
            .arg(&rows)
            .arg(&cols)
            .arg(&parts)
            .arg(&stride)
            .arg(&each)
            .arg(&span);
        (self.gpu).timed(c"stq_finish_picked", sums.num_bytes(), || {
            // SAFETY: the blocks wait for the kernels before them, read every part of the picks' sums and the scales
            // of the matrices they name, held by the table, and write a row of `out` each, which holds one a pick.
            unsafe { launch.launch(by_output) }?;
            Ok(())
        })
    }

    /// Whether a kernel that sums on `config`'s grid, `busy` blocks to a multiprocessor, is launched as a dependent:
    /// where the GPU starts those early and the blocks fill it, as fewer start on what the kernel before has left.
    fn ahead(&self, config: LaunchConfig, busy: usize) -> bool {
        let (across, down, _) = config.grid_dim;
        let blocks = across as usize * down as usize;
        // TODO: time dependents on smaller grids on a Blackwell card.
        blocks >= self.gpu.multiprocessors() as usize * busy && self.gpu.starts_dependents()
    }

    /// A launch of `function`, which sums: a dependent of the kernel before it where `ahead`.
    fn sums<'a>(&'a self, function: &'a Function, ahead: bool) -> Dependent<'a> {
        if ahead {
            self.gpu.dependent_launcher(function)
        } else {
            self.gpu.launcher(function).into()
        }
    }

    /// `list` for a kernel: on the GPU now where kernels start as dependents, as one starts early only right behind
    /// a kernel, and else held until its own kernel.
    fn list<'a, T: DeviceRepr>(&self, list: &'a [T]) -> Result<List<'a, T>, GpuError> {
        // TODO: time every list ahead of the first kernel on the cards that send each before its own.
        if self.gpu.starts_dependents() {
            Ok(List::Sent(self.gpu.upload(list)?))
        } else {
            Ok(List::Held(list))
        }
    }

    /// The parts that `cols` columns are split into where a part each would give `blocks` blocks.
    fn parts(&self, blocks: usize, cols: usize) -> usize {
        let busy = self.gpu.multiprocessors() as usize * BUSY;
        busy.div_ceil(blocks).min(MOST_PARTS).min(cols / CHUNK)
    }

    /// Scales and rotates the tokens of `x` that `rows` names into the rows of `tokens`, in order.
    fn prepare(
        &self,
        rows: List<Row>,
        cols: usize,
        x: &Slice<f32>,
        tokens: &mut Slice<f16>,
    ) -> Result<(), GpuError> {
        let config = by_row(rows.len(), cols);
        let rows = rows.sent(self.gpu)?;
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
        rows: List<Row>,
        (width, parts): (usize, usize),
        sums: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let config = by_row(rows.len(), width);
        let stride = (rows.len() * width) as u64;
        let rows = rows.sent(self.gpu)?;
        let [width, parts] = [width, parts].map(signed);
        let mut launch = self.gpu.dependent_launcher(&self.functions.stq_finish);
        launch.arg(out).arg(sums).arg(&rows);
        launch.arg(&width).arg(&parts).arg(&stride);
        self.gpu.timed(c"stq_finish", sums.num_bytes(), || {
            // SAFETY: the blocks wait for the kernels before them, read every part of `sums` and the scales of
            // matrices held by the caller, and write the rows of `out` that `rows` names, which it holds.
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

/// A launch of blocks that each take [`ROWS`] of `rows` rows over a part of the columns for one of `pieces` pieces.
fn by_piece(pieces: usize, rows: usize, parts: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (fits(rows / ROWS * parts), fits(pieces), 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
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
