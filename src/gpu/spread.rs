//! Products of matrices with a few int8 or f16 tokens each, in launches that spread the rows of all their
//! matrices over the GPU's multiprocessors.

mod forms;
#[cfg(test)]
mod tests;

use self::forms::Spreaders;
use super::choices::{Choice, Way};
use super::{
    Bytes, Gpu, GpuError, GpuMatrix, Kind, MOST_MATRICES, MatrixTable, OfKind, OneRow, Reads,
    TokenPicks, int8_row_bytes, picked,
};
use crate::backend::{Few, Grouped, Levels, SpreadPicked, SpreadRow, Warps};
use crate::gpu::{DeviceRepr, LaunchConfig, Slice, ViewMut};
use crate::kernels::Kernel;
use crate::quant::WeightType;
use crate::tokens::TokenCount;
use half::f16;

/// Most matrices a launch takes, the kernels' `SPREAD_MATRICES`.
const MATRICES: usize = 64;

/// Most tokens of all its matrices a launch takes, the kernels' `SPREAD_PICKS`.
const PICKS: usize = 256;

/// Most rows of tokens a launch stages, the kernels' `SPREAD_ROWS`.
const ROWS: usize = 128;

/// Most tokens a matrix takes in a launch of few-bit ones or for [`Sums::Grouped`], the kernels'
/// `SPREAD_FEW`.
const FEW: usize = 4;

/// Most tokens a matrix of any other launch takes, the kernels' `SPREAD_MOST`.
const MOST: usize = 8;

/// Threads in a block, the kernels' `SPREAD_THREADS`.
pub(super) const THREADS: u32 = 24 * 32;

/// Lanes of a warp.
const LANES: usize = 32;

/// What a staged row starts at a multiple of in a block's shared memory.
const STAGED_ALIGN: usize = 64;

/// Bytes of shared memory a block takes past its tables and staged rows.
pub(super) const POSITIVE: usize = size_of::<u32>();

/// Columns the kernels take a whole number of.
const COLUMNS: usize = 256;

/// Columns of a lane's chunk, which the kernels of a warp to a row take a whole number of.
const CHUNK: usize = 64;

/// Whose floats the products are: the order a row's sum adds its parts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sums {
    /// Those of the single-token int8 kernels.
    Single,
    /// Those of the [`Grouped::Whole`] kernels, or else of the int8 tiles.
    Grouped,
    /// Those of the [`Grouped::Halves`] kernels, from f16 tokens.
    Halves,
}

impl Sums {
    /// Bytes of a token's row of `cols` values.
    pub(super) const fn row_bytes(self, cols: usize) -> usize {
        match self {
            Self::Single | Self::Grouped => int8_row_bytes(cols),
            Self::Halves => cols * size_of::<f16>(),
        }
    }

    /// Bytes a token's row of `cols` values takes in a block's shared memory.
    pub(super) const fn staged_bytes(self, cols: usize) -> usize {
        self.row_bytes(cols).next_multiple_of(STAGED_ALIGN)
    }
}

/// Matrices and the span of tokens that each reads.
pub(super) type Spans<'m> = (Vec<&'m GpuMatrix>, Vec<(usize, usize)>);

/// What gives one order of sums of matrices of one type and shape.
struct Spreading<'a> {
    kernels: Spreaders<'a>,
    /// Those that load 8 bytes at a time, for yas to time.
    by_8_bytes: Option<Spreaders<'a>>,
    /// Bytes of shared memory a block's tables take.
    tables: usize,
    /// Most rows of tokens a block stages beside them.
    most_rows: usize,
    /// Most tokens a matrix of a launch takes.
    most_tokens: usize,
    /// Whether a single token's products come sooner so too.
    single: bool,
}

/// The kernels that spread matrices of one type that tokens pick from a table on the GPU.
#[derive(Clone, Copy)]
pub(super) struct SpreadsPicked<'a> {
    pub(super) wide: &'a SpreadPicked<Kernel>,
    /// For rows whose steps eight lanes do not divide.
    pub(super) narrow: &'a SpreadPicked<Kernel>,
    /// Bytes of shared memory a block's tables take.
    pub(super) tables: usize,
}

impl Levels<Kernel> {
    /// What gives `sums` of matrices of `rows` rows of `cols` columns, in blocks of up to `shared`
    /// bytes of shared memory.
    fn spreading(
        &self,
        sums: Sums,
        (rows, cols): (usize, usize),
        shared: usize,
    ) -> Option<Spreading<'_>> {
        // Kernels of a warp to a row take any rows.
        let (kernels, tables, most_tokens, at_once, columns) = match (sums, &self.few) {
            (Sums::Halves, _) => match &self.grouped {
                Grouped::Halves { few, tables, .. } => ([few; 2], *tables, MOST, 16, COLUMNS),
                Grouped::Whole { .. } | Grouped::Tiles => return None,
            },
            (Sums::Single, Few::Row(rows) | Few::RowAndTiles { rows, .. }) => {
                ([&rows.row; 2], 0, MOST, 1, CHUNK)
            }
            (Sums::Single, Few::Rows { rows, tables, .. }) if chunks_left(cols) <= 16 => {
                (rows.spreaders(sums, cols), *tables, FEW, 8, COLUMNS)
            }
            (Sums::Grouped, Few::RowAndTiles { tiles, .. }) => ([tiles; 2], 0, FEW, 8, COLUMNS),
            (Sums::Grouped, Few::Rows { rows, tables, .. }) => {
                (rows.spreaders(sums, cols), *tables, FEW, 8, COLUMNS)
            }
            (_, Few::Row(_) | Few::Rows { .. } | Few::Apart) => return None,
        };
        let by_8_bytes = match (sums, &self.few) {
            (Sums::Single | Sums::Grouped, Few::Rows { by_8_bytes, .. }) => by_8_bytes.as_ref(),
            _ => None,
        };
        let most_rows = (shared - tables - POSITIVE) / sums.staged_bytes(cols);
        (cols.is_multiple_of(columns) && rows.is_multiple_of(at_once) && most_rows >= FEW)
            .then_some(Spreading {
                kernels,
                by_8_bytes: by_8_bytes.map(|rows| rows.spreaders(sums, cols)),
                tables,
                most_rows,
                // TODO: stage only the levels of rows too wide for 8 tokens: one launch for them all.
                most_tokens: most_tokens.min(most_rows),
                // Two rows fill a warp's lanes.
                single: at_once > 1 && 2 * chunks(cols) >= LANES,
            })
    }
}

/// Chunks of 64 of a row's `cols` columns, each a lane's.
const fn chunks(cols: usize) -> usize {
    cols / 64
}

/// Chunks of a row's `cols` columns left over by steps of all lanes.
const fn chunks_left(cols: usize) -> usize {
    chunks(cols) % LANES
}

/// The matrices of a launch with their tokens, laid out as the kernels' `Spread`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Spread {
    staged: [u32; ROWS],
    at: [u64; MATRICES],
    out: [u32; MATRICES],
    first: [u16; MATRICES + 1],
    row: [u8; PICKS],
}

// SAFETY: addresses and counts, which the kernel takes by value.
unsafe impl DeviceRepr for Spread {}

/// A matrix of a launch with as many tokens as one takes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Piece {
    /// The matrix's address.
    at: u64,
    /// The row of its first token's products.
    out: u32,
    /// Its tokens' int8 rows.
    rows: Vec<u32>,
}

/// The tokens all `pieces` read as one run of rows, where [`Gpu::one_row_spread`]'s kernel takes them.
fn same_tokens(sums: Sums, pieces: &[Piece], step: usize) -> Option<TokenCount> {
    let rows = &pieces.first()?.rows;
    // TODO: time a kernel of a run of tokens for the grouped sums too (`int8_spread_tiles_<type>`).
    let run = rows.windows(2).all(|pair| pair[1] == pair[0] + 1);
    let same = pieces.iter().all(|piece| piece.rows == *rows);
    let takes =
        sums == Sums::Single && pieces.len() <= MOST_MATRICES && (step == 1 || rows.len() == 1);
    (takes && run && same).then(|| TokenCount::of(rows.len()))
}

/// A launch's matrices, in groups of as many matrices and staged rows each, which share out the
/// GPU's multiprocessors.
#[derive(Debug)]
struct Launch {
    spread: Spread,
    groups: usize,
    /// The matrices of all groups.
    matrices: usize,
    /// The rows of tokens that all groups stage.
    staged: usize,
}

impl Launch {
    const fn new() -> Self {
        Self {
            spread: Spread {
                staged: [0; ROWS],
                at: [0; MATRICES],
                out: [0; MATRICES],
                first: [0; MATRICES + 1],
                row: [0; PICKS],
            },
            groups: 1,
            matrices: 0,
            staged: 0,
        }
    }

    /// `pieces` in `groups` groups, where one launch holds them with up to `most_rows` rows staged
    /// by each.
    fn grouped(pieces: &[Piece], groups: usize, most_rows: usize) -> Option<Self> {
        let (mut launch, mut each) = (Self::new(), None);
        for group in pieces.chunks(pieces.len() / groups) {
            let from = launch.staged;
            let taken = (group.iter()).all(|piece| launch.takes(piece, from, most_rows));
            let staged = launch.staged - from;
            if !taken || *each.get_or_insert(staged) != staged {
                return None;
            }
        }
        launch.groups = groups;
        Some(launch)
    }

    /// The tokens of all its matrices.
    fn picks(&self) -> usize {
        usize::from(self.spread.first[self.matrices])
    }

    /// Adds `piece` to the group that stages its rows from `from` on, where the launch holds it
    /// with up to `most_rows` of them.
    fn takes(&mut self, piece: &Piece, from: usize, most_rows: usize) -> bool {
        let (m, picks, staged) = (self.matrices, self.picks(), self.staged);
        let end = picks + piece.rows.len();
        if m == MATRICES || end > PICKS {
            return false;
        }
        for (to, &row) in self.spread.row[picks..end].iter_mut().zip(&piece.rows) {
            let held = &self.spread.staged[from..self.staged];
            let place = held.iter().position(|&held| held == row);
            let place = place.unwrap_or(held.len());
            if place == most_rows || from + place == ROWS {
                self.staged = staged;
                return false;
            }
            self.spread.staged[from + place] = row;
            self.staged = self.staged.max(from + place + 1);
            *to = u8::try_from(place).expect("at most ROWS rows");
        }
        self.spread.at[m] = piece.at;
        self.spread.out[m] = piece.out;
        self.spread.first[m + 1] = u16::try_from(end).expect("at most PICKS tokens");
        self.matrices += 1;
        true
    }
}

/// A block's warps for `rows` rows over `blocks` blocks: the fewest in `most`'s rounds, but `least` where it allows them.
fn even_warps(rows: usize, blocks: u32, [least, most]: [Warps; 2]) -> Warps {
    let each = rows.div_ceil(blocks as usize).max(1);
    let rounds = each.div_ceil(most.0 as usize);
    let even = u32::try_from(each.div_ceil(rounds)).expect("no more than the most");
    Warps(even.max(least.0.min(most.0)))
}

/// The launches that give `pieces` with up to `most_rows` rows staged by a block: one, where it
/// holds them all in as few groups as that takes, or several filled in turn.
fn launches(pieces: &[Piece], most_rows: usize) -> Vec<Launch> {
    // TODO: time more groups, each staging its own tokens: 0.08 ms less a drafted step for DeepSeek's `out_a` (A40, calculated).
    let groups = (1..=pieces.len()).filter(|&groups| pieces.len().is_multiple_of(groups));
    if let Some(launch) = { groups }.find_map(|g| Launch::grouped(pieces, g, most_rows)) {
        return vec![launch];
    }
    let mut all: Vec<Launch> = Vec::new();
    for piece in pieces {
        let last = all.last_mut();
        if !last.is_some_and(|launch| launch.takes(piece, 0, most_rows)) {
            let mut launch = Launch::new();
            let held = launch.takes(piece, 0, most_rows);
            assert!(held, "room for a matrix's tokens");
            all.push(launch);
        }
    }
    all
}

impl Gpu {
    /// What gives `sums` of matrices of `kind` with `rows` rows of `cols` columns.
    fn spreading(
        &self,
        sums: Sums,
        kind: WeightType,
        (rows, cols): (usize, usize),
    ) -> Option<Spreading<'_>> {
        (self.levels_of(kind)?).spreading(sums, (rows, cols), self.spread_shared)
    }

    /// What gives `sums` of matrices like `matrix`.
    fn spreading_of(&self, sums: Sums, matrix: &GpuMatrix) -> Option<Spreading<'_>> {
        self.spreading(sums, matrix.kind()?, (matrix.rows(), matrix.cols()))
    }

    /// Whether [`Gpu::spread_products`] gives `sums` of matrices like `matrix`.
    pub(super) fn takes_spread(&self, sums: Sums, matrix: &GpuMatrix) -> bool {
        self.spreading_of(sums, matrix).is_some()
    }

    /// Whether [`Gpu::spread_products`] is to give `sums` of matrices like `matrix` with `tokens`
    /// tokens in all: from two on, and one where two rows fill a warp's lanes.
    pub(super) fn spreads(&self, sums: Sums, matrix: &GpuMatrix, tokens: usize) -> bool {
        // TODO: have yas time these launches both ways, as `Gpu::choose` does one matrix's.
        // TODO: one token too where a row takes a warp: DeepSeek's shared gate and up in 30.4 us for 32.6 on an A40.
        (self.spreading_of(sums, matrix)).is_some_and(|spreading| tokens > 1 || spreading.single)
    }

    /// The kernels that spread `matrices` reading the same `tokens` tokens, and a block's shared memory.
    pub(super) fn one_row_spread(
        &self,
        matrices: &[&GpuMatrix],
        tokens: usize,
    ) -> Option<(&SpreadRow<Kernel>, Bytes)> {
        let first = matrices.first()?;
        let kernels = match &self.levels_of(first.kind()?)?.few {
            Few::Row(rows) | Few::RowAndTiles { rows, .. } => rows,
            Few::Rows { .. } | Few::Apart => return None,
        };
        let shared = Bytes(tokens * Sums::Single.staged_bytes(first.cols()));
        // The kernel counts a row's place in its matrix in a u32 of bytes.
        let near = |matrix: &&GpuMatrix| u32::try_from(matrix.at.len()).is_ok();
        let takes = tokens <= MOST
            && first.cols().is_multiple_of(CHUNK)
            && shared.0 <= self.spread_shared
            && matrices.iter().all(near);
        takes.then_some((kernels, shared))
    }

    /// Multiplies those of `matrices`, all of one shape, whose spans of the rows that `x` gives for
    /// their type, or of those of them that `listed` names, a launch for `sums` takes whole, into the same rows of `out`,
    /// and gives the other matrices with their spans.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn spread_few<'m, 'x, T: DeviceRepr + 'x>(
        &self,
        sums: Sums,
        (matrices, spans): (&[&'m GpuMatrix], &[(usize, usize)]),
        x: &impl Fn(WeightType) -> &'x Slice<T>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<Spans<'m>, GpuError> {
        let few = |&(matrix, &(_, tokens)): &(&GpuMatrix, &(usize, usize))| {
            (self.spreading_of(sums, matrix))
                .is_some_and(|spreading| tokens <= spreading.most_tokens)
        };
        let all = matrices.iter().copied().zip(spans);
        let (few, many): (Vec<_>, Vec<_>) = all.partition(few);
        let (few, its): (Vec<_>, Vec<_>) = few.into_iter().unzip();
        let row = |token: usize| listed.map_or(token, |listed| listed[token] as usize);
        self.spread_products(sums, &few, (&its, 1), row, x, &mut out.slice_mut(..))?;
        Ok(many.into_iter().unzip())
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of tokens: token `i` of a span
    /// `(first, tokens)` into row `first + i * step` of products in `out`, reading the row of what
    /// `x` gives for its type, of the form `sums` takes, that `row` gives for that row of products.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::spreads`] refuses a matrix, or the slices do not hold the tokens' rows.
    pub(super) fn spread_products<'x, T: DeviceRepr + 'x>(
        &self,
        sums: Sums,
        matrices: &[&GpuMatrix],
        (spans, step): (&[(usize, usize)], usize),
        row: impl Fn(usize) -> usize,
        x: &impl Fn(WeightType) -> &'x Slice<T>,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let Some(&like) = matrices.first() else {
            return Ok(());
        };
        let (rows, cols) = (like.rows(), like.cols());
        // TODO: time one launch for the types that Strata's files mix, as for the picks of a table.
        for &kind in WeightType::ALL {
            if !matrices
                .iter()
                .any(|matrix| matrix.kind == Kind::Rows(kind))
            {
                continue;
            }
            let x = x(kind);
            let held = x.len() * size_of::<T>() / sums.row_bytes(cols);
            let spreading =
                (self.spreading(sums, kind, (rows, cols))).expect("a shape that spreads");
            let mut read = Reads::new(&self.stream);
            let mut pieces = Vec::new();
            let mut its = Vec::new();
            for (matrix, &(first, tokens)) in matrices.iter().zip(spans) {
                if matrix.kind != Kind::Rows(kind) || tokens == 0 {
                    continue;
                }
                assert_eq!((matrix.rows(), matrix.cols()), (rows, cols), "one shape");
                its.push(*matrix);
                let last = first + (tokens - 1) * step;
                assert!(out.len() >= (last + 1) * rows, "a row of products a token");
                let at = read.address(matrix);
                let places: Vec<usize> = (first..=last).step_by(step).collect();
                pieces.extend(places.chunks(spreading.most_tokens).map(|places| {
                    Piece {
                        at,
                        out: u32::try_from(places[0]).expect("rows of products fit in u32"),
                        rows: (places.iter())
                            .map(|&place| {
                                let row = row(place);
                                assert!(row < held, "a token's row");
                                u32::try_from(row).expect("tokens' rows fit in u32")
                            })
                            .collect(),
                    }
                }));
            }
            let together = same_tokens(sums, &pieces, step)
                .and_then(|TokenCount(tokens)| self.one_row_spread(&its, tokens as usize));
            if let Some(spread) = together {
                // A run of tokens takes the kernel that reads them in order, sooner on the GPUs timed.
                self.launch_together(spread, (&pieces, like), x, out)?;
                continue;
            }
            let launches = launches(&pieces, spreading.most_rows);
            let picks = launches.iter().map(Launch::picks).sum();
            self.by_loads(&spreading, (sums, kind, like), picks, |[kernel, ones]| {
                for launch in &launches {
                    let kernel = if launch.matrices == launch.picks() {
                        ones
                    } else {
                        kernel
                    };
                    let rows = launch.staged / launch.groups;
                    let shared = spreading.tables + rows * sums.staged_bytes(cols) + POSITIVE;
                    // Kernels of a warp to a row without tables stage the tokens with any warps.
                    let even = sums == Sums::Single && spreading.tables == 0;
                    self.launch_spread(kernel, launch, (like, step), (shared, even), x, out)?;
                }
                Ok(())
            })?;
            drop(read);
        }
        Ok(())
    }

    /// What spreads the matrices of `kind` that tokens pick from a table; none where no kernel does.
    pub(super) fn spreads_picked(&self, kind: WeightType) -> Option<SpreadsPicked<'_>> {
        match &self.levels_of(kind)?.few {
            Few::Rows {
                picked,
                picked_narrow,
                tables,
                ..
            } => Some(SpreadsPicked {
                wide: picked,
                narrow: picked_narrow,
                tables: *tables,
            }),
            _ => None,
        }
    }

    /// Multiplies the matrices `of` a type of `table` that `picks` name as [`Gpu::picked_int8_products`] does, the
    /// rows of `rounded` one after another, in blocks of `kernel` with `shared` bytes of shared memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn spread_picked(
        &self,
        (kernel, shared): (&Kernel, usize),
        (table, of): (&MatrixTable, &OfKind),
        picks: TokenPicks,
        rounded: &Slice<u8>,
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        // TODO: time blocks of as many warps as fill each round evenly, as `in_even_warps` gives other matrices.
        let config = LaunchConfig {
            grid_dim: (self.multiprocessors, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(shared).expect("a block's shared memory fits in u32"),
        };
        let count = picks.ids.len();
        let [per_row, count_arg, span, runs_arg] = [picks.per_row, count, table.len() / runs, runs]
            .map(|n| i32::try_from(n).expect("fits in i32"));
        let mut launch = self.launcher(&kernel.function);
        launch
            .arg(&*of.on_gpu)
            .arg(picks.ids)
            .arg(rounded)
            .arg(out)
            .arg(&table.rows)
            .arg(&table.cols)
            .arg(&per_row)
            .arg(&count_arg)
            .arg(&span)
            .arg(&runs_arg);
        let reads = || picked::PickedReads {
            places: of.at_places().collect(),
            runs,
            sharing: picked::SHARING,
        };
        self.timed_picks(kernel.name, picks.ids, reads, || {
            // SAFETY: the blocks read the matrices the picks name in each run, held by the table, and
            // the picks' rows of `rounded`, and write each pick's `rows` floats of `out` once.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The architecture's most warps of a block for rows like `like`'s; none in STQ or EXL3, whose kernels deal no rows.
    fn most_warps(&self, like: &GpuMatrix) -> Option<Warps> {
        let kind = like.kind()?;
        Some((self.backend()).spread_warps(kind, like.cols()))
    }

    /// Runs `work`, a layer's for a few `tokens` whose `picks` of `experts` run beside its mixer and its shared expert, of
    /// the last matrix `down`. From two tokens on, all of its launches that spread rows do so in blocks of up to as many
    /// warps as it ran the soonest with, and until that is timed of up to the architecture's; with `down` in STQ or EXL3
    /// each launch goes by its own fastest.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it in a trial, and `work`'s own errors.
    pub(crate) fn in_blocks_beside<T>(
        &self,
        down: &GpuMatrix,
        (experts, picks): (usize, usize),
        tokens: usize,
        work: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        // TODO: choose the blocks of a single token's products too, where they spread.
        let Some(most) = self.most_warps(down).filter(|_| tokens > 1) else {
            return work();
        };
        let choice = Choice::blocks_beside(down, experts, picks);
        let begun = Way::of_most_warps(most);
        let any = |_| true;
        self.choose(choice, tokens, begun, any, |way| {
            let outer = self.choose_warps(way.most_warps());
            let done = work();
            self.choose_warps(outer);
            done
        })
    }

    /// Runs `launch` with the warps of each multiprocessor's block that deal `rows` rows like `like`'s for `tokens`
    /// tokens: [`even_warps`] up to the most that the work around it chose, or else that ran the soonest, and until that
    /// is timed up to the architecture's.
    fn in_even_warps<T>(
        &self,
        like: &GpuMatrix,
        rows: usize,
        tokens: usize,
        launch: impl FnOnce(Warps) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let most = (self.most_warps(like)).expect("rows that are dealt lie one after another");
        let up_to = |most| {
            let least = self.counts.least_warps;
            even_warps(rows, self.multiprocessors, [least, most])
        };
        let warps = |way: Way| up_to(way.most_warps().unwrap_or(most));
        if let Some(chosen) = self.chosen_warps() {
            return launch(up_to(Warps(chosen.0.min(most.0))));
        }
        let begun = Way::of_most_warps(most);
        let choice = Choice::SpreadBlocks {
            kind: like.kind,
            rows: u32::try_from(rows).expect("rows fit in u32"),
            columns: like.cols.unsigned_abs(),
        };
        // Ways with as many warps are one, that of the more.
        let differs = |way: Way| {
            let more = Way::MOST_WARPS.iter().take_while(|of| **of != way);
            warps(way) != warps(begun) && !more.clone().any(|&of| warps(of) == warps(way))
        };
        self.choose(choice, tokens, begun, differs, |way| launch(warps(way)))
    }

    /// Runs `launch` with [`Gpu::one_row_spread`]'s blocks for `rows` rows like `like`'s with `tokens` tokens, each
    /// with `shared` memory, and the way of its kernels that ran the soonest: until that is timed, those that stage the
    /// tokens first.
    pub(crate) fn in_one_row_blocks<T>(
        &self,
        like: &GpuMatrix,
        (rows, shared): (usize, Bytes),
        tokens: usize,
        launch: impl FnOnce(Way, LaunchConfig) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        self.in_even_warps(like, rows, tokens, |warps| {
            let config = LaunchConfig {
                // TODO: time a pass with four multiprocessors left to its small kernels on Ampere.
                grid_dim: (self.multiprocessors, 1, 1),
                block_dim: (warps.threads(), 1, 1),
                shared_mem_bytes: u32::try_from(shared.0)
                    .expect("a block's shared memory fits in u32"),
            };
            self.by_first_chunk(like, rows, tokens, |way| launch(way, config))
        })
    }

    /// A block's shared memory for [`Gpu::streams_spread`] to add `matrix`'s products with `tokens` tokens to their
    /// streams, where the GPU has kernels for it.
    pub(crate) fn spreads_to_streams(&self, matrix: &GpuMatrix, tokens: usize) -> Option<Bytes> {
        (self.one_row_spread(&[matrix], tokens)).map(|(_, shared)| shared)
    }

    /// The kernel that adds `matrix`'s products with `tokens` tokens to their streams in `way`, loaded when first asked
    /// for.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load it.
    ///
    /// # Panics
    ///
    /// When [`Gpu::spreads_to_streams`] refuses `matrix`.
    pub(crate) fn streams_spread(
        &self,
        matrix: &GpuMatrix,
        tokens: usize,
        way: Way,
    ) -> Result<&Kernel, GpuError> {
        let (kernels, _) = self
            .one_row_spread(&[matrix], tokens)
            .expect("a type that spreads");
        let entry = kernels.same_in(way).streams;
        let place = Way::FIRST_CHUNK.iter().position(|&first| first == way);
        let slot =
            &self.streams[matrix.row_type() as usize][place.expect("a way of these kernels")];
        if let Some(kernel) = slot.get() {
            return Ok(kernel);
        }
        let most = u32::try_from(self.spread_shared).expect("a block's shared memory fits in u32");
        let kernel = self.kernels.kernel_sharing(entry, most)?;
        Ok(slot.get_or_init(|| kernel))
    }

    /// Runs one of [`Gpu::one_row_spread`]'s `kernels` for `pieces` like `like` that read one run of rows of `x`.
    fn launch_together<T: DeviceRepr>(
        &self,
        (kernels, shared): (&SpreadRow<Kernel>, Bytes),
        (pieces, like): (&[Piece], &GpuMatrix),
        x: &Slice<T>,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let (rows, tokens) = (like.rows(), &pieces[0].rows);
        let (base, written) = out.device_ptr_mut(&self.stream);
        let mut table = OneRow {
            at: [0; MOST_MATRICES],
            out: [0; MOST_MATRICES],
            rows: [0; MOST_MATRICES],
            first: [i32::MAX; MOST_MATRICES],
        };
        for (m, piece) in pieces.iter().enumerate() {
            table.at[m] = piece.at;
            table.out[m] = base + (piece.out as usize * rows * size_of::<f32>()) as u64;
            table.rows[m] = like.rows;
            table.first[m] = i32::try_from(m * rows).expect("rows fit in i32");
        }
        let first = tokens[0] as usize * Sums::Single.row_bytes(like.cols()) / size_of::<T>();
        let x = x.slice(first..);
        let count = i32::try_from(tokens.len()).expect("a few tokens fit in i32");
        let all_rows = i32::try_from(pieces.len() * rows).expect("rows fit in i32");
        let of = (pieces.len() * rows, shared);
        self.in_one_row_blocks(like, of, tokens.len(), |way, config| {
            let kernel = &kernels.same_in(way).one_row;
            let mut launch = self.launcher(&kernel.function);
            launch
                .arg(&table)
                .arg(&x)
                .arg(&like.cols)
                .arg(&count)
                .arg(&all_rows);
            self.timed(kernel.name, pieces.len() * like.at.len(), || {
                // SAFETY: the blocks read each piece's matrix and the tokens' rows of `x`, and write
                // each piece's products of its tokens, which `out` holds.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
        })?;
        drop(written);
        Ok(())
    }

    /// Runs `launch` of matrices like `like`, a matrix's products `step` rows apart, in blocks with
    /// `shared` bytes of shared memory and [`THREADS`] threads, or where `even` those of [`even_warps`] up to the architecture's most.
    fn launch_spread<T: DeviceRepr>(
        &self,
        Kernel { name, function, .. }: &Kernel,
        launch: &Launch,
        (like, step): (&GpuMatrix, usize),
        (shared, even): (usize, bool),
        x: &Slice<T>,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let groups = u32::try_from(launch.groups).expect("at most MATRICES");
        let blocks = (self.multiprocessors / groups).max(1);
        let dealt = like.rows() * launch.matrices / launch.groups;
        // TODO: time these warps as `Gpu::in_even_warps` does, by sizes that stay the same whatever is picked.
        let most = self.most_warps(like).filter(|_| even);
        let warps = most.map(|most| even_warps(dealt, blocks, [self.counts.least_warps, most]));
        let threads = warps.map_or(THREADS, Warps::threads);
        let config = LaunchConfig {
            grid_dim: (blocks, groups, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: u32::try_from(shared).expect("a block's shared memory fits in u32"),
        };
        let each = |all: usize| i32::try_from(all / launch.groups).expect("at most PICKS");
        let (count, staged) = (each(launch.matrices), each(launch.staged));
        let step = i32::try_from(step).expect("rows of products fit in i32");
        let mut builder = self.launcher(function);
        builder
            .arg(&like.rows)
            .arg(&like.cols)
            .arg(&count)
            .arg(&staged)
            .arg(&step)
            .arg(x)
            .arg(out)
            .arg(&launch.spread);
        self.timed(name, launch.matrices * like.at.len(), || {
            // SAFETY: the blocks read the rows of the launch's matrices and the rows of `x`
            // it names, and write each matrix's products for its tokens, which `out` holds.
            unsafe { builder.launch(config) }?;
            Ok(())
        })
    }
}
