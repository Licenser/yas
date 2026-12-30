//! Products of matrices in STQ, each with tokens of its own, in launches that take matrices of any rates
//! together: one scales and rotates the tokens for their matrices, one or two multiply, and one rotates and
//! scales the sums. The GPU names the matrices itself where they are picked from a table.
//!
//! Which launches are dependents of the one before derives from Aether's `stq_dense.cu`, Basalt's file from its
//! #3637 by florian862-art, under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#[cfg(test)]
mod tests;

use super::fp8::Fp8Rows;
use super::handles::{Access, Dependent, Function};
use super::{
    Buffer, Bytes, Choice, DeviceRepr, Gpu, GpuError, GpuMatrix, HALF_GEMM_TILE, HALF_THREADS,
    Kernel, Kind, LaunchConfig, Launched, MatrixTable, Slice, TokenPicks, View, Way,
    picked::PickedReads,
};
use super::{TileCount, TileShape};
use crate::backend::{Fp8, Stq, TileForm};
use crate::model_files::NumberFormat;
use crate::quant::stq::Rate;
use half::f16;
use std::ffi::CStr;

/// Most tokens of a piece that `stq_few` takes, and that `stq_many` does.
const FEW: usize = 8;
pub(super) const MANY: usize = 32;

/// Rows a block of these multiplies, and the columns it takes at once, the kernels' `STQ_ROWS` and `STQ_CHUNK`.
pub(super) const ROWS: usize = 32;
const CHUNK: usize = 64;

/// Threads of a block of these.
const THREADS: u32 = 32;

/// Threads of a block of `stq_prepare` and `stq_finish`, and the values of a row it takes.
const ROW_THREADS: u32 = 256;
const ROW_VALUES: usize = 1024;

/// The blocks of `stq_few` that keep a multiprocessor busy, its `BLOCKS`, and those of `stq_many`.
const BUSY: usize = 16;
pub(super) const BUSY_MANY: usize = 10;

/// The bytes of the matrices decoded at once, but for one larger than that.
const DECODED_AT_ONCE: Bytes = Bytes::mib(64);

/// The chunks of a matrix, [`ROWS`] by [`CHUNK`], that a block of `stq_to_mxfp8` decodes.
const DECODED_CHUNKS: usize = 8;

/// The most parts that columns are split into, as each is a row of sums more to add up.
const MOST_PARTS: usize = 8;

/// A matrix and up to [`MANY`] of the prepared tokens, whose products are the same rows: the kernels' `StqPiece`.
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

/// Up to [`MANY`] of an expert's picks and the scales of its matrices: the kernels' `StqTurn`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Turn {
    gate: u64,
    up: u64,
    down: u64,
    first: u32,
    count: u32,
}

// SAFETY: addresses and numbers, which the kernels read.
unsafe impl DeviceRepr for Turn {}

/// The pieces of a launch.
struct Pieces {
    on_gpu: Buffer<Piece>,
    /// The most tokens of one.
    most: usize,
    /// The bytes of the tiles they multiply with.
    bytes: usize,
    /// The highest rate of their matrices.
    rate: Rate,
}

/// The pieces of some matrices, those of few tokens apart from those of many.
struct Split<'m> {
    /// The matrices, read until this drops.
    _reads: Vec<Access<'m>>,
    few: Option<Pieces>,
    many: Option<Pieces>,
    /// The rows that prepared tokens and products have: those before the end of the last piece.
    rows: usize,
}

impl Split<'_> {
    fn all(&self) -> impl Iterator<Item = &Pieces> {
        self.few.iter().chain(&self.many)
    }

    /// How many pieces there are.
    fn count(&self) -> usize {
        self.all().map(|pieces| pieces.on_gpu.len()).sum()
    }
}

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

    /// The bytes of the matrix of `rows` rows of `cols` columns at each place, 0 for a gap.
    fn at_places(&self, rows: usize, cols: usize) -> impl Iterator<Item = usize> {
        (self.pieces.iter()).map(move |piece| match piece.count {
            0 => 0,
            _ => piece.bytes([rows, cols]),
        })
    }

    /// The bytes of its matrices of `rows` rows of `cols` columns, a gap counted as one of mean size.
    pub(super) fn all_bytes(&self, rows: usize, cols: usize) -> usize {
        let there = self.pieces.iter().filter(|piece| piece.count > 0);
        let bytes: usize = there.clone().map(|piece| piece.bytes([rows, cols])).sum();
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

/// A matrix in STQ, and the first of its rows of products and how many it has, one a token.
pub(super) type Spanned<'m> = (&'m GpuMatrix, (usize, usize));

/// Some tokens' picks of experts in STQ, those of an expert after another's.
pub(crate) struct Picked<'p> {
    /// Each expert's gate, up and down, and the first of its picks and how many it has.
    pub(crate) experts: &'p [([&'p GpuMatrix; 3], (usize, usize))],
    /// The token of each pick.
    pub(crate) tokens: &'p [u32],
    /// The weight of each pick.
    pub(crate) weights: &'p View<'p, f32>,
    /// The picks of each token in the order they add up, as many entries for each, one past the picks ending its.
    pub(crate) order: &'p View<'p, u32>,
    pub(crate) per_token: usize,
    /// What the products of the gates and ups are clamped to where it is positive.
    pub(crate) limit: f32,
}

/// The kernels that multiply matrices in STQ, and the GPU they are loaded onto.
struct StqKernels<'g> {
    gpu: &'g Gpu,
    functions: &'g Stq<Function>,
    /// The form to launch `stq_many` in, or else the one that the GPU knows to be the soonest.
    form: Option<TileForm>,
}

/// Launches of the sums of some matrices with prepared tokens, one the same as another.
pub(super) struct Sums<'m> {
    kernels: StqKernels<'m>,
    split: Split<'m>,
    tokens: &'m Slice<f16>,
    shape: [usize; 2],
    parts: usize,
}

impl Sums<'_> {
    /// Queues one, whose sums nothing reads.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the sums or do the work.
    pub(super) fn launch(&self) -> Result<(), GpuError> {
        (self.kernels)
            .multiply(&self.split, self.tokens, self.shape, self.parts)
            .map(drop)
    }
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

    /// `stq_many` with its sums in f16, where the GPU has it, loaded when first asked for.
    fn stq_many_in_half(&self) -> Result<Option<&Function>, GpuError> {
        if let Some(function) = self.stq_many_in_half.get() {
            return Ok(function.as_ref());
        }
        let entry = self.backend().stq_many_in_half();
        let function = entry.map(|entry| self.function(entry)).transpose()?;
        Ok(self.stq_many_in_half.get_or_init(|| function).as_ref())
    }

    /// The launches of matrices in STQ, those of `stq_many` in `form` if one is given.
    fn stq_launches(&self, form: Option<TileForm>) -> Result<StqKernels<'_>, GpuError> {
        Ok(StqKernels {
            gpu: self,
            functions: self.stq_kernels()?,
            form,
        })
    }

    /// Launches of `stq_many` in `form` for `matrices`, of one shape, each with its span of the prepared `tokens`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold what they read.
    pub(super) fn stq_sums<'m>(
        &'m self,
        matrices: &[Spanned<'m>],
        tokens: &'m Slice<f16>,
        form: TileForm,
    ) -> Result<Sums<'m>, GpuError> {
        let (like, _) = matrices.first().expect("matrices to multiply");
        let shape @ [rows, cols] = [like.rows(), like.cols()];
        let kernels = self.stq_launches(Some(form))?;
        let split = kernels.split(matrices, shape)?;
        let parts = kernels.parts(split.count() * rows / ROWS, cols);
        Ok(Sums {
            kernels,
            split,
            tokens,
            shape,
            parts,
        })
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
        self.stq_launches(None)?
            .products(None, matrices, (x, listed), out)
    }

    /// Adds to each token's row of `out` the weighted outputs of its `picks` for its row of `x`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a matrix is not in STQ or not of its place's shape, or `x`, `out` or the lists do not hold the picks.
    pub(crate) fn stq_experts(
        &self,
        picks: &Picked,
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        self.stq_launches(None)?.experts(None, picks, x, out)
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
        self.stq_launches(None)?
            .picked(None, table, picks, x, runs, out)
    }
}

impl<'g> StqKernels<'g> {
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
        let shape = [like.rows(), like.cols()];
        let split = self.split(matrices, shape)?;
        assert!(
            split.rows * shape[0] <= out.len(),
            "a row of products a token"
        );
        if split.count() == 0 {
            return Ok(());
        }
        let tokens = self.prepare(&split, (x, listed), shape)?;
        let (sums, parts) = self.sums_of(parts, (matrices, &split), &tokens, shape)?;
        for pieces in split.all() {
            self.finish(pieces, (shape, parts), &sums, out)?;
        }
        Ok(())
    }

    /// [`Gpu::stq_experts`] with columns split into `parts`, or else into as many as keep the GPU busy.
    fn experts(
        &self,
        parts: Option<usize>,
        picks: &Picked,
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let Some(&([gate, ..], _)) = picks.experts.first() else {
            return Ok(());
        };
        let count = picks.weights.len();
        assert_eq!(picks.tokens.len(), count, "a token a pick");
        let [inner @ [hidden, dim], down] =
            [[gate.rows(), gate.cols()], [gate.cols(), gate.rows()]];
        // An expert's gate and up in turn, as the second finds the tokens the first read in the cache.
        let inners = (picks.experts.iter()).flat_map(|&([gate, up, _], (first, its))| {
            [(gate, (first, its)), (up, (count + first, its))]
        });
        let inners: Vec<Spanned> = inners.collect();
        let split = self.split(&inners, inner)?;
        assert!(split.rows <= 2 * count, "picks that are listed");
        let last: Vec<Spanned> = (picks.experts.iter())
            .map(|&([.., down], span)| (down, span))
            .collect();
        let lists = || {
            let turns: Vec<Turn> = (picks.experts.iter())
                .flat_map(|&(matrices, (first, its))| {
                    let [gate, up, down] = matrices.map(|matrix| self.scales(matrix));
                    let [gate, up] = [gate, up].map(|cols| cols + (dim * size_of::<f16>()) as u64);
                    (first..first + its).step_by(MANY).map(move |at| Turn {
                        gate,
                        up,
                        down,
                        first: fits(at),
                        count: fits(MANY.min(first + its - at)),
                    })
                })
                .collect();
            let split = self.split(&last, down)?;
            Ok::<_, GpuError>((self.gpu.upload(&turns)?, split))
        };
        // Before the first kernel where kernels start as dependents, as one starts early only right behind a kernel.
        // TODO: time the lists ahead of the first kernel on the other cards too.
        let ahead = self.gpu.starts_dependents().then(lists).transpose()?;
        let tokens = self.prepare(&split, (x, Some(&picks.tokens.repeat(2))), inner)?;
        let (sums, in_parts) = self.sums_of(parts, (&inners, &split), &tokens, inner)?;
        drop(tokens);
        let (turns, downs) = ahead.map_or_else(lists, Ok)?;
        // SAFETY: `stq_turn` writes the row and the owner of each pick, and no work reads another.
        let (mut activated, mut owners) = unsafe {
            (
                self.gpu.unwritten::<f16>(count * hidden)?,
                self.gpu.unwritten::<u32>(count)?,
            )
        };
        let stride = (sums.len() / in_parts) as u64;
        let [ups, width, in_parts] = [count, hidden, in_parts].map(signed);
        let mut launch = self.gpu.dependent_launcher(&self.functions.stq_turn);
        launch.arg(&mut activated).arg(&mut owners).arg(&sums);
        launch.arg(&turns).arg(picks.weights).arg(&ups);
        launch
            .arg(&width)
            .arg(&in_parts)
            .arg(&stride)
            .arg(&picks.limit);
        self.gpu.timed(c"stq_turn", sums.num_bytes(), || {
            // SAFETY: the blocks wait for the kernels before them, read every part of the sums and the weights of
            // their turn's picks and the scales of its matrices, held by the caller, and write each a row and an owner.
            unsafe { launch.launch(by_token((turns.len(), MANY), hidden)) }?;
            Ok(())
        })?;
        drop(sums);
        let (sums, parts) = self.sums_of(parts, (&last, &downs), &activated, down)?;
        drop(activated);
        let tokens = picks.order.len() / picks.per_token;
        assert_eq!(out.len(), tokens * dim, "a row a token");
        let stride = (sums.len() / parts) as u64;
        let [per_token, count, hidden, parts] = [picks.per_token, count, hidden, parts].map(signed);
        let width = signed(dim);
        let mut launch = self.gpu.dependent_launcher(&self.functions.stq_add);
        launch.arg(out).arg(&sums).arg(&turns).arg(&owners);
        launch.arg(picks.order).arg(&per_token).arg(&count);
        launch.arg(&width).arg(&hidden).arg(&parts).arg(&stride);
        self.gpu.timed(c"stq_add", sums.num_bytes(), || {
            // SAFETY: a block waits for the kernels before it, reads its token's entries of the order, every part of
            // their picks' sums and those picks' scales, held by the caller, and adds to its token's row of `out`.
            unsafe { launch.launch(by_row(tokens, dim)) }?;
            Ok(())
        })
    }

    /// The pieces of `matrices`, which are of one `shape`: rows, then columns.
    fn split<'m>(&self, matrices: &[Spanned<'m>], shape: [usize; 2]) -> Result<Split<'m>, GpuError>
    where
        'g: 'm,
    {
        let mut reads = Vec::with_capacity(matrices.len());
        let (mut few, mut many, mut rows) = (Vec::new(), Vec::new(), 0);
        for &(matrix, (start, tokens)) in matrices {
            assert_eq!([matrix.rows(), matrix.cols()], shape, "one shape");
            // TODO: take the address from `Reads`, as this and `tiles` each ask for the memory of every matrix.
            reads.push(matrix.memory.device_ptr(&self.gpu.stream).1);
            let (rate, tiles) = matrix.tiles(self.gpu);
            let end = start + tokens;
            let mut first = start;
            while first < end {
                let left = end - first;
                let (pieces, most) = if left > FEW {
                    (&mut many, MANY)
                } else {
                    (&mut few, FEW)
                };
                let count = left.min(most);
                pieces.push(Piece::new(rate, tiles, (first, count)));
                first += count;
            }
            rows = rows.max(if tokens > 0 { end } else { 0 });
        }
        let sent = |pieces: Vec<Piece>, most| {
            let Some(rate) = pieces.iter().map(Piece::rate).max() else {
                return Ok(None);
            };
            Ok::<_, GpuError>(Some(Pieces {
                on_gpu: self.gpu.upload(&pieces)?,
                most,
                bytes: pieces.iter().map(|piece| piece.bytes(shape)).sum(),
                rate,
            }))
        };
        let (few, many) = (sent(few, FEW)?, sent(many, MANY)?);
        Ok(Split {
            _reads: reads,
            few,
            many,
            rows,
        })
    }

    /// The address of the f16 that scale the columns of `matrix`, in STQ, before those that scale its rows.
    fn scales(&self, matrix: &GpuMatrix) -> u64 {
        let (rate, tiles) = matrix.tiles(self.gpu);
        let [of_tiles, _] = rate.matrix_bytes([matrix.rows(), matrix.cols()]);
        tiles + of_tiles as u64
    }

    /// The sums of `matrices`, of `shape` and in the pieces of `split`, with their rows of `tokens`, and the parts they are
    /// in: `parts`, or else as many as keep the GPU busy, or one where matrices are decoded first.
    fn sums_of(
        &self,
        parts: Option<usize>,
        (matrices, split): (&[Spanned], &Split),
        tokens: &Slice<f16>,
        shape @ [rows, cols]: [usize; 2],
    ) -> Result<(Buffer<f32>, usize), GpuError> {
        let in_tiles = || {
            let parts = parts.unwrap_or_else(|| self.parts(split.count() * rows / ROWS, cols));
            Ok((self.multiply(split, tokens, shape, parts)?, parts))
        };
        let chosen =
            parts.is_none() && self.form.is_none() && matrices.iter().any(|m| self.is_long(m));
        let kernels = if chosen { self.gpu.fp8()? } else { None };
        let decodes = kernels.filter(|kernels| kernels.experts.is_some());
        let (Some(kernels), Some(rate)) = (decodes, split.all().map(|pieces| pieces.rate).max())
        else {
            return in_tiles();
        };
        let [height, columns] = shape.map(fits);
        let choice = Choice::StqProducts {
            launched: match matrices {
                [_] => Launched::Alone,
                _ => Launched::Together,
            },
            kind: Kind::Stq(rate),
            rows: height,
            columns,
        };
        let count = 1 << split.rows.max(1).ilog2();
        let runs = |way| matches!(way, Way::Tiles | Way::DecodedToFp8);
        (self.gpu).choose(choice, count, Way::DecodedToFp8, runs, |way| match way {
            Way::DecodedToFp8 => {
                let sums = self.multiply_decoded(kernels, matrices, (tokens, split.rows), shape)?;
                Ok((sums, 1))
            }
            _ => in_tiles(),
        })
    }

    /// The sums of `matrices`, of `shape`, with their rows of the first `count` of `tokens`, in one part: those of many
    /// tokens decoded to MXFP8 and multiplied in FP8, the others as [`StqKernels::multiply`] does.
    // TODO: decode to f16 too, for yas to time where a GPU has no products in FP8 or may not take them.
    // TODO: rotate and scale the sums in the launch of the products, as Aether's `stq_prompt_mxfp8.cu` does.
    // TODO: tiles of 256 rows through bulk copies for more than 512 tokens, as that file has from Basalt's #4002.
    // TODO: round the tokens once for the pieces that `stq_many_in_fp8` multiplies too.
    fn multiply_decoded(
        &self,
        kernels: &Fp8<Kernel>,
        matrices: &[Spanned],
        (tokens, count): (&Slice<f16>, usize),
        shape @ [rows, cols]: [usize; 2],
    ) -> Result<Buffer<f32>, GpuError> {
        let experts = (kernels.experts.as_ref()).expect("kernels of experts in FP8");
        // SAFETY: the launches write the rows of each matrix's tokens, and no work reads another row.
        let mut sums = unsafe { self.gpu.unwritten::<f32>(count * rows) }?;
        let (long, short): (Vec<Spanned>, Vec<Spanned>) =
            matrices.iter().partition(|m| self.is_long(m));
        self.multiply_into(&self.split(&short, shape)?, tokens, shape, (1, &mut sums))?;
        let rounded = Fp8Rows::of_halves(self.gpu, kernels, tokens, cols)?;
        let bytes = decoded_bytes(shape);
        let ([height, width], unlisted) = (shape.map(signed), 0_u64);
        for matrices in long.chunks((DECODED_AT_ONCE.0 / bytes).max(1)) {
            let decoded = self.decoded(&experts.from_stq, matrices, shape)?;
            let (base, _read) = decoded.device_ptr(&self.gpu.stream);
            let addresses: Vec<u64> = (0..matrices.len())
                .map(|n| base + (n * bytes) as u64)
                .collect();
            let step = experts.mxfp8.tokens;
            let tiles: Vec<i32> = (matrices.iter().enumerate())
                .flat_map(|(n, &(_, (first, its)))| {
                    (0..its)
                        .step_by(step)
                        .flat_map(move |at| [n, first + at, step.min(its - at)].map(signed))
                })
                .collect();
            let config = LaunchConfig {
                grid_dim: (
                    fits(rows).div_ceil(HALF_GEMM_TILE),
                    fits(tiles.len() / 3),
                    1,
                ),
                block_dim: (HALF_THREADS, 1, 1),
                shared_mem_bytes: experts.mxfp8.shared,
            };
            let (addresses, tiles) = (self.gpu.upload(&addresses)?, self.gpu.upload(&tiles)?);
            let Kernel { name, function, .. } = &experts.mxfp8.kernel;
            let mut launch = self.gpu.launcher(function);
            launch.arg(&addresses).arg(&tiles).arg(&rounded.codes);
            launch.arg(&unlisted).arg(&mut sums);
            launch.arg(&height).arg(&width).arg(&rounded.scales);
            self.gpu.timed(name, matrices.len() * bytes, || {
                // SAFETY: the blocks read the decoded matrix and the rounded tokens of their tile, and write those
                // tokens' sums, whose rows `sums` holds.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        Ok(sums)
    }

    /// `matrices`, of `shape`, decoded by `kernel` to MXFP8, one after another.
    fn decoded(
        &self,
        kernel: &Kernel,
        matrices: &[Spanned],
        shape @ [rows, cols]: [usize; 2],
    ) -> Result<Buffer<u8>, GpuError> {
        let mut reads = Vec::with_capacity(matrices.len());
        let mut pieces = Vec::with_capacity(matrices.len());
        for &(matrix, span) in matrices {
            reads.push(matrix.memory.device_ptr(&self.gpu.stream).1);
            let (rate, tiles) = matrix.tiles(self.gpu);
            pieces.push(Piece::new(rate, tiles, span));
        }
        let read = pieces.iter().map(|piece| piece.bytes(shape)).sum();
        let on_gpu = self.gpu.upload(&pieces)?;
        let bytes = matrices.len() * decoded_bytes(shape);
        // SAFETY: the kernel writes every byte of each matrix.
        let mut decoded = unsafe { self.gpu.unwritten::<u8>(bytes) }?;
        let blocks = rows / ROWS * (cols / CHUNK) / DECODED_CHUNKS;
        let config = LaunchConfig {
            grid_dim: (fits(blocks), fits(matrices.len()), 1),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let [height, width] = shape.map(signed);
        let mut launch = self.gpu.launcher(&kernel.function);
        launch
            .arg(&on_gpu)
            .arg(&mut decoded)
            .arg(&height)
            .arg(&width);
        self.gpu.timed(kernel.name, read, || {
            // SAFETY: the blocks read their piece's matrix, held by the caller, and write as many weights in MXFP8,
            // which `decoded` holds for each.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(decoded)
    }

    /// The sums of the pieces of `split`, matrices of `shape`, with their rows of `tokens`, in `parts` parts one after
    /// another.
    fn multiply(
        &self,
        split: &Split,
        tokens: &Slice<f16>,
        shape: [usize; 2],
        parts: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        // SAFETY: the products write every part of the rows of each piece, and no work reads another row.
        let mut sums = unsafe { self.gpu.unwritten::<f32>(split.rows * shape[0] * parts) }?;
        self.multiply_into(split, tokens, shape, (parts, &mut sums))?;
        Ok(sums)
    }

    /// [`StqKernels::multiply`] into `sums`, which hold as many rows in each part or more.
    fn multiply_into(
        &self,
        split: &Split,
        tokens: &Slice<f16>,
        shape @ [rows, cols]: [usize; 2],
        (parts, sums): (usize, &mut Slice<f32>),
    ) -> Result<(), GpuError> {
        assert!(split.rows * cols <= tokens.len(), "a prepared token a row");
        let stride = sums.len() / parts;
        assert!(split.rows * rows <= stride, "a row of sums a token");
        let few = (c"stq_few", &self.functions.stq_few, None);
        let many = self.many(split.many.as_ref(), tokens, shape)?;
        for ((name, function, rounded), pieces, busy) in
            [(few, &split.few, BUSY), (many, &split.many, BUSY_MANY)]
        {
            let Some(pieces) = pieces else {
                continue;
            };
            // TODO: time a matrix's pieces side by side, so that the blocks running at once share its tiles.
            let config = by_piece(pieces.on_gpu.len(), rows, parts);
            let ([rows, cols], parts, stride) = (shape.map(signed), signed(parts), stride as u64);
            let dependent = self.ahead(config, busy);
            let ahead = i32::from(dependent);
            let mut launch = self.sums(function, dependent);
            launch.arg(&pieces.on_gpu);
            match &rounded {
                Some(Fp8Rows { codes, scales }) => launch.arg(codes).arg(scales),
                None => launch.arg(tokens),
            };
            launch.arg(&mut *sums);
            launch.arg(&rows).arg(&cols).arg(&parts).arg(&stride);
            launch.arg(&ahead);
            self.gpu.timed(name, pieces.bytes, || {
                // SAFETY: the blocks wait for the kernels before them, read their piece's matrix, held by the
                // caller, and its tokens, and write each of its tokens' sums of a part once, which `sums` holds.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// `stq_many` and its name, in the form for `pieces` of matrices of `shape`, and the prepared `tokens` rounded to FP8
    /// where that form multiplies them so.
    fn many(
        &self,
        pieces: Option<&Pieces>,
        tokens: &Slice<f16>,
        shape: [usize; 2],
    ) -> Result<(&'static CStr, &'g Function, Option<Fp8Rows>), GpuError> {
        let soonest = |pieces: &Pieces| {
            let shape = TileShape::in_stq(pieces.rate, shape.map(fits));
            let count = TileCount(fits(pieces.on_gpu.len()));
            self.gpu.tile_form(shape, count)
        };
        let form = pieces.map(|pieces| self.form.unwrap_or_else(|| soonest(pieces)));
        if form == Some(TileForm::Halves)
            && let Some(function) = self.gpu.stq_many_in_half()?
        {
            return Ok((c"stq_many_in_half", function, None));
        }
        if form == Some(TileForm::Fp8)
            && let Some(kernels) = self.gpu.fp8()?
        {
            // TODO: round only the rows of `pieces`, not those of the pieces of few tokens beside them.
            let rounded = Fp8Rows::of_halves(self.gpu, kernels, tokens, shape[1])?;
            let many = &kernels.stq_many;
            return Ok((many.name, &many.function, Some(rounded)));
        }
        Ok((c"stq_many", &self.functions.stq_many, None))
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
        // TODO: decode a matrix once for all tokens that pick it, as `stq_few` does; each pick decodes its own.
        let few = by_piece(count, rows, parts);
        let [by_input, by_output] = [cols, rows].map(|width| by_row(count, width));
        let reads = || PickedReads {
            places: listed.at_places(rows, cols).collect(),
            runs,
            sharing: 1,
        };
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
        self.gpu.timed_picks(c"stq_few_picked", ids, reads, || {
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
        let busy = self.gpu.counts().starts_from.unwrap_or(busy);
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

    /// Whether a matrix has as many tokens as one that is decoded first.
    fn is_long(&self, &(_, (_, tokens)): &Spanned) -> bool {
        tokens >= self.gpu.counts().stq_decoded_from
    }

    /// The parts that `cols` columns are split into where a part each would give `blocks` blocks.
    fn parts(&self, blocks: usize, cols: usize) -> usize {
        let busy = self.gpu.multiprocessors() as usize * BUSY;
        busy.div_ceil(blocks).min(MOST_PARTS).min(cols / CHUNK)
    }

    /// The rows of `x` for the pieces of `split`, matrices of `shape`, scaled and rotated for them: the row that `listed`
    /// names for each of theirs, or else that row.
    fn prepare(
        &self,
        split: &Split,
        (x, listed): (&Slice<f32>, Option<&[u32]>),
        shape @ [_, width]: [usize; 2],
    ) -> Result<Buffer<f16>, GpuError> {
        let held = listed.map_or(split.rows, |listed| {
            let last = listed[..split.rows].iter().max();
            last.map_or(0, |&last| last as usize + 1)
        });
        assert!(held * width <= x.len(), "tokens that are there");
        let listed = listed.map(|listed| self.gpu.upload(&listed[..split.rows]));
        let listed = listed.transpose()?;
        // SAFETY: the launches write every row of each piece, and no work reads another.
        let mut tokens = unsafe { self.gpu.unwritten::<f16>(split.rows * width) }?;
        let [rows, cols] = shape.map(signed);
        for pieces in split.all() {
            let config = by_token((pieces.on_gpu.len(), pieces.most), width);
            let mut launch = self.gpu.launcher(&self.functions.stq_prepare);
            launch.arg(&mut tokens).arg(x).arg(&pieces.on_gpu);
            let null: u64 = 0;
            match &listed {
                Some(listed) => launch.arg(listed),
                None => launch.arg(&null),
            };
            launch.arg(&rows).arg(&cols);
            let bytes = split.rows * width * size_of::<f32>();
            self.gpu.timed(c"stq_prepare", bytes, || {
                // SAFETY: the blocks read their piece's tokens, which `x` holds, and the scales of its matrix, held by
                // the caller, and write a row of `tokens` each, which has one for each row of each piece.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        Ok(tokens)
    }

    /// Adds up the parts of the rows of `sums` of `pieces`, and rotates and scales them into
    /// their rows of `out`.
    fn finish(
        &self,
        pieces: &Pieces,
        ([rows, cols], parts): ([usize; 2], usize),
        sums: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let config = by_token((pieces.on_gpu.len(), pieces.most), rows);
        let stride = (sums.len() / parts) as u64;
        let [rows, cols, parts] = [rows, cols, parts].map(signed);
        let mut launch = self.gpu.dependent_launcher(&self.functions.stq_finish);
        launch.arg(out).arg(sums).arg(&pieces.on_gpu);
        launch.arg(&rows).arg(&cols).arg(&parts).arg(&stride);
        self.gpu.timed(c"stq_finish", sums.num_bytes(), || {
            // SAFETY: the blocks wait for the kernels before them, read every part of their piece's rows of `sums`
            // and the scales of its matrix, held by the caller, and write its rows of `out`, which holds them.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// The bytes of a matrix of `rows` rows of `cols` columns decoded to MXFP8.
const fn decoded_bytes([rows, cols]: [usize; 2]) -> usize {
    let layout = NumberFormat::MXFP8.layout();
    rows * cols / layout.block * layout.bytes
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

    /// The rate of its matrix.
    fn rate(&self) -> Rate {
        let words = u8::try_from(2 * self.words).ok();
        words.and_then(Rate::new).expect("the words of a rate")
    }

    /// The bytes of the tiles of its matrix of `rows` rows of `cols` columns.
    fn bytes(&self, [rows, cols]: [usize; 2]) -> usize {
        rows * cols / 256 * self.words as usize * size_of::<u32>()
    }
}

/// GPU memory beside its input and output that a token's product takes with a matrix in STQ of `rows` by `cols`:
/// its input in f16 and its sums. Launches of few tokens add a few MiB in all for their columns' parts.
// TODO: count the input in FP8 too, as much as half of it again, where a GPU's products take it.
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

/// A launch of blocks that each take [`ROW_VALUES`] of a row of `width` values, one of the at most `most` of one of
/// `pieces` pieces.
fn by_token((pieces, most): (usize, usize), width: usize) -> LaunchConfig {
    let row = by_row(most, width);
    let (rows, blocks, _) = row.grid_dim;
    LaunchConfig {
        grid_dim: (rows, blocks, fits(pieces)),
        ..row
    }
}

pub(super) fn fits(count: usize) -> u32 {
    u32::try_from(count).expect("rows and tokens fit in u32")
}

fn signed(count: usize) -> i32 {
    i32::try_from(count).expect("a matrix's sides fit in i32")
}
