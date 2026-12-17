//! Products of matrices with a few int8 tokens each, in launches that spread the rows of all their
//! matrices over the GPU's multiprocessors.

#[cfg(test)]
mod tests;

use super::{Architecture, Gpu, GpuError, GpuMatrix, int8_row_bytes};
use crate::gguf::GgmlType;
use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaViewMut, DevicePtr, DeviceRepr,
    DriverError, LaunchConfig, PushKernelArg,
};
use std::ffi::CStr;
use std::sync::Arc;

/// Most matrices a launch takes, the kernels' `SPREAD_MATRICES`.
const MATRICES: usize = 64;

/// Most tokens of all its matrices a launch takes, the kernels' `SPREAD_PICKS`.
const PICKS: usize = 256;

/// Most rows of tokens a launch stages, the kernels' `SPREAD_ROWS`.
const ROWS: usize = 128;

/// Most tokens a few-bit matrix of a launch takes, the kernels' `SPREAD_FEW`.
pub(super) const FEW: usize = 4;

/// Most tokens any other matrix of a launch takes, the kernels' `SPREAD_MOST`.
const MOST: usize = 8;

/// Threads in a block, the kernels' `SPREAD_THREADS`.
const THREADS: u32 = 24 * 32;

/// What a staged row starts at a multiple of in a block's shared memory.
const STAGED_ALIGN: usize = 64;

/// Bytes of shared memory a block takes past its tables and staged rows.
const POSITIVE: usize = size_of::<u32>();

/// Columns the kernels take a whole number of.
const COLUMNS: usize = 256;

/// The kernels of `kernels/spread.cuh`.
const KERNELS: [Names; 7] = [
    Names::few_bit(
        GgmlType::IQ2_XXS,
        (256 + 128) * 4,
        [
            c"int8_spread_iq2_xxs_2",
            c"int8_spread_iq2_xxs_8",
            c"int8_spread_whole_iq2_xxs",
        ],
    ),
    Names::few_bit(
        GgmlType::IQ2_XS,
        (512 + 128) * 4,
        [
            c"int8_spread_iq2_xs_2",
            c"int8_spread_iq2_xs_8",
            c"int8_spread_whole_iq2_xs",
        ],
    ),
    Names::few_bit(
        GgmlType::IQ1_M,
        2 * 2048 * 4,
        [
            c"int8_spread_iq1_m_2",
            c"int8_spread_iq1_m_8",
            c"int8_spread_whole_iq1_m",
        ],
    ),
    Names::row(GgmlType::Q4_K, c"int8_spread_q4_k"),
    Names::row(GgmlType::Q5_K, c"int8_spread_q5_k"),
    Names::row(GgmlType::Q6_K, c"int8_spread_q6_k"),
    Names::row(GgmlType::Q8_0, c"int8_spread_q8_0"),
];

/// The names of the kernels that read matrices of `kind`.
struct Names {
    kind: GgmlType,
    /// Bytes of their tables in shared memory, their decoder's `TABLES`.
    tables: usize,
    warps: Warps<&'static CStr>,
}

impl Names {
    const fn few_bit(kind: GgmlType, tables: usize, names: [&'static CStr; 3]) -> Self {
        let [two, eight, whole] = names;
        let whole = Some(whole);
        Self {
            kind,
            tables,
            warps: Warps::Rows { two, eight, whole },
        }
    }

    const fn row(kind: GgmlType, name: &'static CStr) -> Self {
        Self {
            kind,
            tables: 0,
            warps: Warps::Row(name),
        }
    }
}

/// A type's kernels `K`, by the rows a warp takes.
enum Warps<K> {
    /// One, with up to [`MOST`] tokens, for [`Sums::Single`].
    Row(K),
    /// Several, with up to [`FEW`] tokens.
    Rows {
        /// Two, for [`Sums::Single`].
        two: K,
        /// Eight that each read one token, for [`Sums::Single`] where a row ends in a few chunks.
        eight: K,
        /// Eight, for [`Sums::Whole`], on a GPU that has the kernels of [`super::WHOLE_KERNELS`].
        whole: Option<K>,
    },
}

/// Whose floats the products are: the order a row's sum adds its parts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sums {
    /// Those of the single-token int8 kernels.
    Single,
    /// Those of the kernels of [`super::WHOLE_KERNELS`].
    Whole,
}

/// The loaded kernels for matrices of `kind`.
struct Kernels {
    kind: GgmlType,
    tables: usize,
    warps: Warps<(&'static CStr, CudaFunction)>,
}

impl Kernels {
    /// Whether they give `sums` of matrices of `rows` rows of `cols` columns.
    fn take(&self, sums: Sums, rows: usize, cols: usize) -> bool {
        cols.is_multiple_of(COLUMNS)
            && match &self.warps {
                Warps::Row(_) => sums == Sums::Single,
                Warps::Rows { whole, .. } => {
                    rows.is_multiple_of(8)
                        && match sums {
                            Sums::Single => chunks_left(cols) <= 16,
                            Sums::Whole => whole.is_some(),
                        }
                }
            }
    }

    /// Whether their matrices take more to decode than to read.
    const fn few_bit(&self) -> bool {
        matches!(self.warps, Warps::Rows { .. })
    }

    /// The kernel for `sums` of matrices of `cols` columns, that each read one token if `ones`.
    fn kernel(&self, sums: Sums, cols: usize, ones: bool) -> &(&'static CStr, CudaFunction) {
        match (&self.warps, sums) {
            (Warps::Row(row), _) => row,
            // A few chunks left over fill the lanes of eight rows' last step.
            (Warps::Rows { eight, .. }, Sums::Single)
                if ones && (1..=4).contains(&chunks_left(cols)) =>
            {
                eight
            }
            (Warps::Rows { two, .. }, Sums::Single) => two,
            (Warps::Rows { whole, .. }, Sums::Whole) => {
                whole.as_ref().expect("checked by `Kernels::take`")
            }
        }
    }
}

/// A GPU's kernels that spread the rows of a launch's matrices over its multiprocessors.
pub(super) struct Spreading {
    kernels: Vec<Kernels>,
    /// Bytes of shared memory a block may take.
    shared: usize,
}

impl Spreading {
    /// The kernels of `module`, loaded for `architecture` in `context`.
    pub(super) fn load(
        context: &CudaContext,
        module: &Arc<CudaModule>,
        architecture: Architecture,
    ) -> Result<Self, DriverError> {
        let shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
        let function = |name: &'static CStr| {
            let function = module.load_function(&name.to_string_lossy())?;
            function.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared,
            )?;
            Ok::<_, DriverError>((name, function))
        };
        let load = |names: &Names| {
            let warps = match names.warps {
                Warps::Row(row) => Warps::Row(function(row)?),
                Warps::Rows { two, eight, whole } => Warps::Rows {
                    two: function(two)?,
                    eight: function(eight)?,
                    whole: whole
                        .filter(|_| architecture == Architecture::Ampere)
                        .map(function)
                        .transpose()?,
                },
            };
            Ok(Kernels {
                kind: names.kind,
                tables: names.tables,
                warps,
            })
        };
        Ok(Self {
            kernels: KERNELS
                .iter()
                .map(load)
                .collect::<Result<_, DriverError>>()?,
            shared: shared.unsigned_abs() as usize,
        })
    }

    /// The kernels that give `sums` of matrices of `kind` with `rows` rows of `cols` columns.
    fn for_shape(&self, sums: Sums, kind: GgmlType, rows: usize, cols: usize) -> Option<&Kernels> {
        let kernels = self.kernels.iter().find(|kernels| kernels.kind == kind)?;
        let fits = self.most_rows(kernels, cols) >= FEW;
        (kernels.take(sums, rows, cols) && fits).then_some(kernels)
    }

    /// Rows of tokens of `cols` values that a block of `kernels` stages at most.
    fn most_rows(&self, kernels: &Kernels, cols: usize) -> usize {
        (self.shared - kernels.tables - POSITIVE) / staged_bytes(cols)
    }
}

/// Chunks of 64 of a row's `cols` columns left over by steps of 32 lanes.
const fn chunks_left(cols: usize) -> usize {
    cols / 64 % 32
}

/// Bytes a token's row of `cols` values takes in a block's shared memory.
const fn staged_bytes(cols: usize) -> usize {
    int8_row_bytes(cols).next_multiple_of(STAGED_ALIGN)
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

/// The launches that give `pieces` with up to `most_rows` rows staged by a block: one, where it
/// holds them all in as few groups as that takes, or several filled in turn.
fn launches(pieces: &[Piece], most_rows: usize) -> Vec<Launch> {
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
    /// Whether [`Gpu::spread_products`] gives `sums` of matrices like `matrix` with `tokens` tokens
    /// in all, and sooner than a warp to each row does.
    pub(super) fn spreads(&self, sums: Sums, matrix: &GpuMatrix, tokens: usize) -> bool {
        let (rows, cols) = (matrix.rows(), matrix.cols());
        (self.spreading.for_shape(sums, matrix.kind, rows, cols))
            .is_some_and(|kernels| tokens > 1 || kernels.few_bit())
    }

    /// Whether a launch for `matrix` alone gives `tokens` tokens' products sooner than a warp to each
    /// row does: Ampere's caches keep two tokens beside the matrix, Turing's one.
    pub(super) fn spreads_alone(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        let kept = match self.architecture {
            Architecture::Turing => 1,
            Architecture::Ampere => 2,
        };
        tokens > kept && self.spreads(Sums::Single, matrix, tokens)
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of tokens: token `i` of a span
    /// `(first, tokens)` into row `first + i * step` of products in `out`, reading the int8 row of
    /// `rounded` that `row` gives for that row of products.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::spreads`] refuses a matrix, or the slices do not hold the tokens' rows.
    pub(super) fn spread_products(
        &self,
        sums: Sums,
        matrices: &[&GpuMatrix],
        (spans, step): (&[(usize, usize)], usize),
        row: impl Fn(usize) -> usize,
        rounded: &CudaSlice<u8>,
        out: &mut CudaViewMut<f32>,
    ) -> Result<(), GpuError> {
        let Some(&like) = matrices.first() else {
            return Ok(());
        };
        let (rows, cols) = (like.rows(), like.cols());
        let held = rounded.len() / int8_row_bytes(cols);
        for kernels in &self.spreading.kernels {
            let most_rows = self.spreading.most_rows(kernels, cols);
            let most_tokens = most_rows.min(if kernels.few_bit() { FEW } else { MOST });
            let mut read = Vec::new();
            let mut pieces = Vec::new();
            for (matrix, &(first, tokens)) in matrices.iter().zip(spans) {
                if matrix.kind != kernels.kind || tokens == 0 {
                    continue;
                }
                assert!(kernels.take(sums, rows, cols), "a shape the kernels take");
                assert_eq!((matrix.rows(), matrix.cols()), (rows, cols), "one shape");
                let last = first + (tokens - 1) * step;
                assert!(out.len() >= (last + 1) * rows, "a row of products a token");
                let (base, sync) = matrix.memory.device_ptr(&self.stream);
                read.push(sync);
                let places: Vec<usize> = (first..=last).step_by(step).collect();
                pieces.extend(places.chunks(most_tokens).map(|places| {
                    Piece {
                        at: base + matrix.at.start as u64,
                        out: u32::try_from(places[0]).expect("rows of products fit in u32"),
                        rows: (places.iter())
                            .map(|&place| {
                                let row = row(place);
                                assert!(row < held, "a token's int8 row");
                                u32::try_from(row).expect("int8 rows fit in u32")
                            })
                            .collect(),
                    }
                }));
            }
            for launch in launches(&pieces, most_rows) {
                let ones = launch.matrices == launch.picks();
                let kernel = kernels.kernel(sums, cols, ones);
                let rows = launch.staged / launch.groups;
                let shared = kernels.tables + rows * staged_bytes(cols) + POSITIVE;
                self.launch_spread(kernel, &launch, (like, step), shared, rounded, out)?;
            }
            drop(read);
        }
        Ok(())
    }

    /// Runs `launch` of matrices of the shape of `like` with `shared` bytes of shared memory a
    /// block, a matrix's tokens' products `step` rows apart.
    fn launch_spread(
        &self,
        (name, function): &(&'static CStr, CudaFunction),
        launch: &Launch,
        (like, step): (&GpuMatrix, usize),
        shared: usize,
        rounded: &CudaSlice<u8>,
        out: &mut CudaViewMut<f32>,
    ) -> Result<(), GpuError> {
        let groups = u32::try_from(launch.groups).expect("at most MATRICES");
        let config = LaunchConfig {
            grid_dim: ((self.multiprocessors / groups).max(1), groups, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(shared).expect("a block's shared memory fits in u32"),
        };
        let each = |all: usize| i32::try_from(all / launch.groups).expect("at most PICKS");
        let (count, staged) = (each(launch.matrices), each(launch.staged));
        let step = i32::try_from(step).expect("rows of products fit in i32");
        let mut builder = self.stream.launch_builder(function);
        builder
            .arg(&like.rows)
            .arg(&like.cols)
            .arg(&count)
            .arg(&staged)
            .arg(&step)
            .arg(rounded)
            .arg(out)
            .arg(&launch.spread);
        self.timed(name, launch.matrices * like.at.len(), || {
            // SAFETY: the blocks read the rows of the launch's matrices and the rows of `rounded`
            // it names, and write each matrix's products for its tokens, which `out` holds.
            unsafe { builder.launch(config) }?;
            Ok(())
        })
    }
}
