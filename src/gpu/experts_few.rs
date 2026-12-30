//! Products of a prompt's experts with the few tokens that picked each, in launches that hold any number of
//! matrices of any types: a block takes rows of one matrix and that matrix's tokens.

#[cfg(test)]
mod tests;

use super::spread::{Spans, Sums};
use super::{Bytes, Choice, DeviceRepr, Gpu, GpuError, GpuMatrix, Kind, LaunchConfig, Slice, Way};
use crate::backend::{Backend, ExpertsFew, FewBlocks};
use crate::kernels::{Kernel, Loader};
use crate::quant::WeightType;
use crate::tokens::TokenCount;

/// Rows of a matrix that a warp multiplies.
const WARP_ROWS: u32 = 16;

/// Tokens that a warp multiplies at once.
const WARP_TOKENS: usize = 8;

/// Columns the kernels take a whole number of.
const COLUMNS: usize = 128;

/// Bytes of shared memory a block takes past its tables, its warps' rows and its tokens.
const POSITIVE: usize = 16;

/// The kernels for each type, at its place in [`WeightType::ALL`].
pub(super) struct ExpertsFewKernels {
    int8: Vec<Option<ExpertsFew<Kernel>>>,
    halves: Vec<Option<ExpertsFew<Kernel>>>,
}

impl ExpertsFewKernels {
    /// Those of `backend` loaded by `loader`, for blocks of up to `shared` bytes of shared memory.
    pub(super) fn load(
        backend: &dyn Backend,
        loader: &Loader,
        shared: u32,
    ) -> Result<Self, GpuError> {
        let on_gpu = |few: Option<ExpertsFew>| {
            few.map(|few| few.load(|entry| loader.kernel_sharing(entry, shared)))
                .transpose()
        };
        let of_each = |choice: &dyn Fn(WeightType) -> Option<ExpertsFew>| {
            (WeightType::ALL.iter())
                .map(|&kind| on_gpu(choice(kind)))
                .collect::<Result<_, _>>()
        };
        Ok(Self {
            int8: of_each(&|kind| backend.experts_few(kind))?,
            halves: of_each(&|kind| backend.experts_few_halves(kind))?,
        })
    }
}

/// A matrix with its tokens, the kernels' `FewTile`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    /// The address of the matrix.
    matrix: u64,
    /// The address of the tokens' rows that its type reads.
    x: u64,
    /// The row of its first token's products.
    to: u32,
    /// Where its tokens' rows stand in the launch's list.
    first: u32,
    tokens: u32,
    /// Its type, by its place in [`WeightType::ALL`].
    kind: u32,
}

// SAFETY: addresses and counts, without padding.
unsafe impl DeviceRepr for Tile {}

/// The matrices that a launch multiplies, and what it takes for them.
struct Planned<'a> {
    blocks: FewBlocks<&'a Kernel>,
    tiles: Vec<Tile>,
    /// The most shared memory that a block takes for one of them.
    shared: Bytes,
    /// Of all the matrices.
    read: Bytes,
}

/// What a launch takes: its matrices' tiles, those of the most tokens first, so that the short ones fill
/// up the last blocks, and the rows of `x` that their tokens name.
#[derive(Debug, Default)]
struct Launch {
    tiles: Vec<Tile>,
    rows: Vec<u32>,
}

impl Launch {
    /// The launch of `tiles`, whose tokens' rows `row` gives by their rows of products.
    fn of(mut tiles: Vec<Tile>, row: impl Fn(usize) -> usize) -> Self {
        tiles.sort_by_key(|tile| std::cmp::Reverse(tile.tokens));
        let mut rows = Vec::new();
        for tile in &mut tiles {
            tile.first = u32::try_from(rows.len()).expect("tokens fit in u32");
            let named = (tile.to..tile.to + tile.tokens).map(|to| row(to as usize));
            rows.extend(named.map(|row| u32::try_from(row).expect("tokens' rows fit in u32")));
        }
        Self { tiles, rows }
    }
}

/// How the products of a prompt's experts go where that is not as the backend says for each type.
#[derive(Clone, Copy, Debug, Default)]
struct FewWays {
    /// Which matrices take blocks of a few tokens.
    takes: Option<Way>,
    /// What those blocks are.
    blocks: Option<Way>,
}

/// How many tokens' rows `spans` have, for choices: how many experts share the tokens changes with the picks.
fn rows_of(spans: &[(usize, usize)]) -> usize {
    let tokens = spans.iter().map(|(_, tokens)| tokens).sum::<usize>().max(1);
    1 << tokens.ilog2()
}

/// The most tokens of a matrix that takes blocks of a few tokens first in `way`.
const fn most_tokens(way: Way) -> Option<TokenCount> {
    match way {
        Way::UpTo8Tokens => Some(TokenCount(8)),
        Way::UpTo16Tokens => Some(TokenCount(16)),
        Way::UpTo32Tokens => Some(TokenCount(32)),
        _ => piece_tokens(way),
    }
}

/// The most tokens of a piece in `way`, where it takes experts in pieces.
const fn piece_tokens(way: Way) -> Option<TokenCount> {
    match way {
        Way::PiecesOf16Tokens => Some(TokenCount(16)),
        Way::PiecesOf32Tokens => Some(TokenCount(32)),
        _ => None,
    }
}

/// `matrices` with their `spans` of tokens, each in the fewest pieces of up to `most` tokens, as even as whole
/// [`WARP_TOKENS`] make them.
fn in_pieces<M: Copy>(
    matrices: &[M],
    spans: &[(usize, usize)],
    most: TokenCount,
) -> (Vec<M>, Vec<(usize, usize)>) {
    let of_each = matrices.iter().zip(spans);
    let pieces = of_each.flat_map(|(&matrix, &(first, tokens))| {
        let (pieces, steps) = (
            tokens.div_ceil(most.0 as usize),
            tokens.div_ceil(WARP_TOKENS),
        );
        let start = move |piece: usize| (piece * steps).div_ceil(pieces) * WARP_TOKENS;
        (0..pieces).map(move |piece| {
            let end = start(piece + 1).min(tokens);
            (matrix, (first + start(piece), end - start(piece)))
        })
    });
    pieces.unzip()
}

/// Bytes between rows of tokens of `cols` values in a block's shared memory, the kernels' `few_stride`.
fn staged_bytes(sums: Sums, kind: WeightType, cols: usize) -> usize {
    // Q2_K's minimums each multiply the sum of 16 levels, which a block keeps beside them.
    let sums_bytes = if kind == WeightType::Q2_K {
        cols / 16 * size_of::<f32>()
    } else {
        0
    };
    (sums.row_bytes(cols) + sums_bytes).next_multiple_of(128) + 16
}

/// Bytes of shared memory that a warp's rows take, `columns` of a matrix of `kind` at a time: a level a column, and a
/// scale with a minimum for each of the kernels' `Levels::SCALE` columns.
const fn warp_bytes(kind: WeightType, columns: usize) -> usize {
    let scaled = match kind {
        WeightType::Q2_K | WeightType::Q3_K | WeightType::Q6_K | WeightType::NVFP4 => 16,
        _ => 32,
    };
    WARP_ROWS as usize * (columns + columns / scaled * size_of::<[f32; 2]>())
}

/// Shared memory of one of `blocks` with `tokens` tokens for a matrix of `kind` with `cols` columns.
fn shared_bytes<K>(
    blocks: &FewBlocks<K>,
    (sums, kind, cols): (Sums, WeightType, usize),
    tokens: usize,
) -> Bytes {
    let warps = blocks.warps.0 as usize * warp_bytes(kind, blocks.columns);
    let staged = tokens * staged_bytes(sums, kind, cols);
    Bytes(blocks.tables.0 + warps + staged + POSITIVE)
}

impl Gpu {
    /// Runs `launch`, the products of `matrices`, all of one shape, with their `spans` of tokens for `sums`, by the way
    /// that those of few tokens go, none where that is the backend's own for each type, and in the pieces of that way.
    pub(super) fn for_few_tokens<'m, T>(
        &self,
        sums: Sums,
        matrices: &[&'m GpuMatrix],
        spans: &[(usize, usize)],
        launch: impl FnOnce(Option<Way>, (&[&'m GpuMatrix], &[(usize, usize)])) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let Some(largest) = matrices.iter().max_by_key(|matrix| matrix.at.len()) else {
            return launch(None, (matrices, spans));
        };
        let choice = Choice::PromptExperts {
            kind: Kind::Rows(largest.row_type()),
            rows: largest.rows.unsigned_abs(),
            columns: largest.cols.unsigned_abs(),
            halves: matches!(sums, Sums::Halves),
        };
        let few = self.blocks_of_few(sums, largest);
        let begun = match few {
            Some((few, blocks)) if few.outruns_spread => match blocks.most {
                TokenCount(8) => Way::UpTo8Tokens,
                TokenCount(16) => Way::UpTo16Tokens,
                TokenCount(32) => Way::UpTo32Tokens,
                _ => Way::SpreadFirst,
            },
            _ => Way::SpreadFirst,
        };
        let spreads = self.takes_spread(sums, largest);
        let longest = spans.iter().map(|&(_, tokens)| tokens).max().unwrap_or(0);
        let tokens = rows_of(spans);
        // Pieces that gain for some tokens lose for many more, so they go by the times of about as many.
        // TODO: time them for reads too long for passes: Flash-Next's gates and ups, 128 tokens in 692 us a layer for 780 (A40).
        let timed = self.times(choice, tokens);
        let runs = |way| match piece_tokens(way) {
            Some(most) => timed && TokenCount::of(longest) > most,
            None => few.is_some_and(|(_, blocks)| {
                most_tokens(way).map_or(spreads, |most| most <= blocks.most)
            }),
        };
        self.choose(choice, tokens, begun, runs, |way| {
            let named = (way != begun).then_some(way);
            match piece_tokens(way) {
                Some(most) => {
                    let (matrices, spans) = in_pieces(matrices, spans, most);
                    launch(named, (&matrices, &spans))
                }
                None => launch(named, (matrices, spans)),
            }
        })
    }

    /// Runs `launch`, the products of `matrices`, all of one shape, with their `spans` of tokens in FP8, of whole spans or
    /// of even pieces of them, whichever is sooner.
    pub(super) fn in_fp8_tiles<'m, T>(
        &self,
        matrices: &[&'m GpuMatrix],
        spans: &[(usize, usize)],
        launch: impl FnOnce(&[&'m GpuMatrix], &[(usize, usize)]) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let Some(largest) = matrices.iter().max_by_key(|matrix| matrix.at.len()) else {
            return launch(matrices, spans);
        };
        let choice = Choice::PromptExpertsInFp8 {
            kind: Kind::Rows(largest.row_type()),
            rows: largest.rows.unsigned_abs(),
            columns: largest.cols.unsigned_abs(),
        };
        let longest = spans.iter().map(|&(_, tokens)| tokens).max().unwrap_or(0);
        let tokens = rows_of(spans);
        // As in `Gpu::for_few_tokens`, pieces go by the times of about as many tokens.
        let timed = self.times(choice, tokens);
        let runs =
            |way| piece_tokens(way).is_none_or(|most| timed && TokenCount::of(longest) > most);
        self.choose(choice, tokens, Way::Tiles, runs, |way| {
            match piece_tokens(way) {
                Some(most) => {
                    let (matrices, spans) = in_pieces(matrices, spans, most);
                    launch(&matrices, &spans)
                }
                None => launch(matrices, spans),
            }
        })
    }

    /// The kernels of a few tokens' blocks for matrices of the type of `matrix`, and those of its width.
    fn blocks_of_few(
        &self,
        sums: Sums,
        matrix: &GpuMatrix,
    ) -> Option<(&ExpertsFew<Kernel>, &FewBlocks<Kernel>)> {
        let kernels = match sums {
            Sums::Halves => &self.experts_few.halves,
            Sums::Single | Sums::Grouped => &self.experts_few.int8,
        };
        let few = kernels[matrix.kind()? as usize].as_ref()?;
        let blocks = if matrix.cols() < few.wide_from {
            &few.narrow
        } else {
            &few.wide
        };
        Some((few, blocks))
    }

    /// The blocks that multiply `matrix` with `tokens` tokens of its own, for `sums`, in `ways`: the backend's where
    /// those of the way have no room for as many.
    fn few_of(
        &self,
        sums: Sums,
        matrix: &GpuMatrix,
        tokens: usize,
        ways: FewWays,
    ) -> Option<FewBlocks<&Kernel>> {
        let cols = matrix.cols();
        let (few, blocks) = self.blocks_of_few(sums, matrix)?;
        let first = (ways.takes).map_or(few.outruns_spread, |way| way != Way::SpreadFirst);
        let most = ways.takes.and_then(most_tokens).unwrap_or(blocks.most);
        let takes = tokens > 0
            && TokenCount::of(tokens) <= most
            && cols.is_multiple_of(COLUMNS)
            && (first || !self.takes_spread(sums, matrix));
        let named = (ways.blocks.and_then(Way::block)).and_then(|(warps, at)| blocks.of(warps, at));
        let mut either = named.into_iter().chain([blocks.as_ref()]);
        either.find(|blocks| takes && self.has_room(blocks, (sums, matrix), tokens))
    }

    /// Whether one of `blocks` takes `tokens` tokens of `matrix`.
    fn has_room<K>(
        &self,
        blocks: &FewBlocks<K>,
        (sums, matrix): (Sums, &GpuMatrix),
        tokens: usize,
    ) -> bool {
        let room = blocks.shared.min(Bytes(self.spread_shared));
        TokenCount::of(tokens) <= blocks.most
            && shared_bytes(blocks, (sums, matrix.row_type(), matrix.cols()), tokens) <= room
    }

    /// Multiplies those of `matrices`, all of one shape, that few tokens read, as many as [`Gpu::few_of`]
    /// takes in `way`, as [`Gpu::spread_few`] does, in the blocks that go soonest, and gives the other matrices with
    /// their spans.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn multiply_experts_few<'m, 'x, T: DeviceRepr + 'x>(
        &self,
        sums: Sums,
        way: Option<Way>,
        all: (&[&'m GpuMatrix], &[(usize, usize)]),
        x: &impl Fn(WeightType) -> &'x Slice<T>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<Spans<'m>, GpuError> {
        let (matrices, spans) = all;
        let ways = |blocks| FewWays { takes: way, blocks };
        let mut few = matrices.iter().zip(spans);
        let takes =
            few.any(|(matrix, span)| self.few_of(sums, matrix, span.1, ways(None)).is_some());
        let largest = matrices.iter().max_by_key(|matrix| matrix.at.len());
        let largest = largest.filter(|_| takes);
        let blocks =
            largest.and_then(|largest| Some((largest, self.blocks_of_few(sums, largest)?.1)));
        let Some((largest, blocks)) = blocks else {
            return self.multiply_in_blocks(sums, ways(None), all, x, listed, out);
        };
        let choice = Choice::PromptBlocks {
            kind: Kind::Rows(largest.row_type()),
            rows: largest.rows.unsigned_abs(),
            columns: largest.cols.unsigned_abs(),
            halves: matches!(sums, Sums::Halves),
            pieces: way.and_then(piece_tokens),
        };
        // TODO: find why blocks take 101 us in their race and 129 after it: Q6_K, 512 x 2048, 16 tokens (A40).
        let begun = Way::of_block(blocks.warps, blocks.at_a_time());
        let runs = |way: Way| {
            let named = way.block().and_then(|(warps, at)| blocks.of(warps, at));
            named.is_some_and(|blocks| self.has_room(&blocks, (sums, largest), 1))
        };
        self.choose(choice, rows_of(spans), begun, runs, |way| {
            let named = (way != begun).then_some(way);
            self.multiply_in_blocks(sums, ways(named), all, x, listed, out)
        })
    }

    /// [`Gpu::multiply_experts_few`] in `ways`, a launch for each kernel and count of warps.
    fn multiply_in_blocks<'m, 'x, T: DeviceRepr + 'x>(
        &self,
        sums: Sums,
        ways: FewWays,
        (matrices, spans): (&[&'m GpuMatrix], &[(usize, usize)]),
        x: &impl Fn(WeightType) -> &'x Slice<T>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<Spans<'m>, GpuError> {
        let mut others = Spans::default();
        let mut launches: Vec<Planned> = Vec::new();
        let mut read = Vec::new();
        let row = |token: usize| listed.map_or(token, |listed| listed[token] as usize);
        for (&matrix, &(first, tokens)) in matrices.iter().zip(spans) {
            let Some(blocks) = self.few_of(sums, matrix, tokens, ways) else {
                others.0.push(matrix);
                others.1.push((first, tokens));
                continue;
            };
            let (kind, cols) = (matrix.row_type(), matrix.cols());
            let like = matrices[0];
            assert_eq!(
                (matrix.rows, matrix.cols),
                (like.rows, like.cols),
                "one shape"
            );
            assert!(
                out.len() >= (first + tokens) * matrix.rows(),
                "a row of products a token"
            );
            let x = x(kind);
            let held = x.len() * size_of::<T>() / sums.row_bytes(cols);
            assert!(
                (first..first + tokens).all(|token| row(token) < held),
                "the tokens' rows"
            );
            let (base, matrix_read) = matrix.memory.device_ptr(&self.stream);
            let (x, x_read) = x.device_ptr(&self.stream);
            read.extend([matrix_read, x_read]);
            let tile = Tile {
                matrix: base + matrix.at.start as u64,
                x,
                to: u32::try_from(first).expect("rows of products fit in u32"),
                first: 0,
                tokens: u32::try_from(tokens).expect("a few tokens"),
                kind: kind as u32,
            };
            let shared = shared_bytes(&blocks, (sums, kind, cols), tokens);
            let same = |of: &FewBlocks<&Kernel>| {
                (of.kernel.name, of.warps) == (blocks.kernel.name, blocks.warps)
            };
            let bytes = matrix.at.len();
            if let Some(planned) = launches.iter_mut().find(|planned| same(&planned.blocks)) {
                planned.tiles.push(tile);
                planned.shared = shared.max(planned.shared);
                planned.read.0 += bytes;
            } else {
                launches.push(Planned {
                    blocks,
                    tiles: vec![tile],
                    shared,
                    read: Bytes(bytes),
                });
            }
        }
        for Planned {
            blocks,
            tiles,
            shared,
            read,
        } in launches
        {
            let launch = Launch::of(tiles, row);
            self.launch_experts_few(&blocks, &launch, (shared, read), matrices[0], out)?;
        }
        drop(read);
        Ok(others)
    }

    /// Runs `launch` of matrices of the shape of `like`, `read` in all, in `blocks` with `shared` memory each.
    fn launch_experts_few(
        &self,
        blocks: &FewBlocks<&Kernel>,
        launch: &Launch,
        (shared, read): (Bytes, Bytes),
        like: &GpuMatrix,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let Kernel { name, function, .. } = blocks.kernel;
        let (tiles, rows) = (self.upload(&launch.tiles)?, self.upload(&launch.rows)?);
        let config = LaunchConfig {
            grid_dim: (
                like.rows
                    .unsigned_abs()
                    .div_ceil(blocks.warps.0 * WARP_ROWS),
                u32::try_from(launch.tiles.len()).expect("tiles fit in u32"),
                1,
            ),
            block_dim: (blocks.warps.threads(), 1, 1),
            shared_mem_bytes: u32::try_from(shared.0).expect("a block's shared memory fits in u32"),
        };
        let mut builder = self.launcher(function);
        (builder.arg(&tiles).arg(&rows).arg(&mut *out))
            .arg(&like.rows)
            .arg(&like.cols);
        self.timed(name, read.0, || {
            // SAFETY: each block reads rows of its tile's matrix and of `x` that `rows` names within it, and
            // writes those rows' products with the tile's tokens, which `out` holds.
            unsafe { builder.launch(config) }?;
            Ok(())
        })
    }
}
