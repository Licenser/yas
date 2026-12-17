//! A GPU: its device, the stream its work is queued on in order, and the kernels of `kernels/`.

#[cfg(test)]
mod tests;

mod arena;
mod graph;
mod spread;

pub use arena::{Arena, Holes};
pub use graph::Graph;

use crate::backend::{Ampere, Backend, Turing};
use crate::gguf::GgmlType;
use crate::kernels::{Entry, Loader};
use crate::matrix::Matrix;
use crate::probes;
use crate::quant::grids;
use cudarc::driver::sys::{self, CUdevice_attribute, CUevent_flags};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr, DevicePtrMut, DeviceRepr, DriverError, LaunchArgs, LaunchConfig, PinnedHostSlice,
    PushKernelArg, ValidAsZeroBits, result,
};
use cudarc::nvrtc::Ptx;
use half::f16;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::fmt;
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop};
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Arc, Mutex, PoisonError};
use std::{ptr, slice};

use spread::{Spreading, Sums};

/// The instruction sets the kernels are compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Architecture {
    /// Compute capability 7.5.
    Turing,
    /// Compute capability 8 on: asynchronous copies, and int8 tiles of 16 × 8 × 32 on the tensor
    /// cores.
    Ampere,
}

impl Architecture {
    /// The architecture whose kernels a GPU of compute capability `major`.x runs.
    fn of(major: i32) -> Self {
        if major >= AMPERE_CAPABILITY {
            Self::Ampere
        } else {
            Self::Turing
        }
    }

    /// What its GPUs run for every operation.
    fn backend(self) -> &'static dyn Backend {
        match self {
            Self::Turing => &Turing,
            Self::Ampere => &Ampere,
        }
    }
}

/// A kernel source compiled by the build script into a module for each architecture.
struct Modules {
    ampere: &'static [u8],
    turing: &'static [u8],
}

impl Modules {
    /// The module of `architecture`.
    fn of(&self, architecture: Architecture) -> &'static [u8] {
        match architecture {
            Architecture::Turing => self.turing,
            Architecture::Ampere => self.ampere,
        }
    }
}

/// The matrix kernels, compiled from `kernels/<architecture>/matrix.cu` by the build script.
const MATRIX: Modules = Modules {
    ampere: include_bytes!(concat!(env!("OUT_DIR"), "/ampere/matrix.fatbin")),
    turing: include_bytes!(concat!(env!("OUT_DIR"), "/turing/matrix.fatbin")),
};

/// The kernels of `kernels/matrix.cuh`, by the type of the matrices they read.
const MATRIX_KERNELS: [(GgmlType, &CStr); 14] = [
    (GgmlType::F32, c"matrix_f32"),
    (GgmlType::BF16, c"matrix_bf16"),
    (GgmlType::Q8_0, c"matrix_q8_0"),
    (GgmlType::Q4_K, c"matrix_q4_k"),
    (GgmlType::Q5_K, c"matrix_q5_k"),
    (GgmlType::Q6_K, c"matrix_q6_k"),
    (GgmlType::IQ2_XXS, c"matrix_iq2_xxs"),
    (GgmlType::IQ2_XS, c"matrix_iq2_xs"),
    (GgmlType::IQ1_M, c"matrix_iq1_m"),
    (GgmlType::MXFP4, c"matrix_mxfp4"),
    (GgmlType::IQ3_XXS, c"matrix_iq3_xxs"),
    (GgmlType::IQ1_S, c"matrix_iq1_s"),
    (GgmlType::IQ3_S, c"matrix_iq3_s"),
    (GgmlType::IQ2_S, c"matrix_iq2_s"),
];

/// The kernels of `kernels/matrix.cuh` that multiply many tokens with float matrices in tiles,
/// each block reusing its tokens and rows from shared memory.
const TILED_KERNELS: [(GgmlType, &CStr); 2] = [
    (GgmlType::F32, c"tiled_f32"),
    (GgmlType::BF16, c"tiled_bf16"),
];

/// Threads in a block of the tiled kernels.
const TILE_THREADS: u32 = 256;

/// Rows of the matrix a block of the tiled kernels multiplies.
const TILE_ROWS: usize = 64;

/// Tokens a block of the tiled kernels multiplies.
const TILE_TOKENS: u32 = 128;

/// Columns the tiled kernels take a step, in 16-byte loads of the matrix and the tokens.
const TILE_COLS: usize = 32;

/// Bytes a matrix's start aligns to for the tiled kernels' loads.
const TILE_ALIGN: usize = 16;

/// Tokens from which the tiled kernels outrun a warp a row: fewer leave too few blocks.
const TILED_FROM: usize = 512;

/// The kernels of `kernels/matrix.cuh` that multiply a chunk's tokens in int8 on the tensor cores,
/// by the type of the matrices they read: in tiles of 128 tokens and of 32, alone and grouped, then
/// a single token's, alone, grouped and picked from a table, and a few tokens', alone, grouped and
/// in spans.
const INT8_KERNELS: [Int8Names; 12] = [
    Int8Names {
        kind: GgmlType::IQ2_XXS,
        wide: c"int8_iq2_xxs",
        narrow: c"int8_iq2_xxs_32",
        grouped: c"int8_grouped_iq2_xxs",
        grouped_wide: c"int8_grouped_iq2_xxs_128",
        single: c"int8_iq2_xxs_1",
        grouped_single: c"int8_grouped_iq2_xxs_1",
        grouped_few: c"int8_grouped_iq2_xxs_8",
        spans_few: c"int8_spans_iq2_xxs_8",
        picked: c"int8_picked_iq2_xxs_1",
        one_row: c"int8_one_row_iq2_xxs_1",
        one_row_few: c"int8_one_row_iq2_xxs_8",
        few: c"int8_iq2_xxs_8",
    },
    Int8Names {
        kind: GgmlType::IQ2_XS,
        wide: c"int8_iq2_xs",
        narrow: c"int8_iq2_xs_32",
        grouped: c"int8_grouped_iq2_xs",
        grouped_wide: c"int8_grouped_iq2_xs_128",
        single: c"int8_iq2_xs_1",
        grouped_single: c"int8_grouped_iq2_xs_1",
        grouped_few: c"int8_grouped_iq2_xs_8",
        spans_few: c"int8_spans_iq2_xs_8",
        picked: c"int8_picked_iq2_xs_1",
        one_row: c"int8_one_row_iq2_xs_1",
        one_row_few: c"int8_one_row_iq2_xs_8",
        few: c"int8_iq2_xs_8",
    },
    Int8Names {
        kind: GgmlType::IQ1_M,
        wide: c"int8_iq1_m",
        narrow: c"int8_iq1_m_32",
        grouped: c"int8_grouped_iq1_m",
        grouped_wide: c"int8_grouped_iq1_m_128",
        single: c"int8_iq1_m_1",
        grouped_single: c"int8_grouped_iq1_m_1",
        grouped_few: c"int8_grouped_iq1_m_8",
        spans_few: c"int8_spans_iq1_m_8",
        picked: c"int8_picked_iq1_m_1",
        one_row: c"int8_one_row_iq1_m_1",
        one_row_few: c"int8_one_row_iq1_m_8",
        few: c"int8_iq1_m_8",
    },
    Int8Names {
        kind: GgmlType::Q4_K,
        wide: c"int8_q4_k",
        narrow: c"int8_q4_k_32",
        grouped: c"int8_grouped_q4_k",
        grouped_wide: c"int8_grouped_q4_k_128",
        single: c"int8_q4_k_1",
        grouped_single: c"int8_grouped_q4_k_1",
        grouped_few: c"int8_grouped_q4_k_8",
        spans_few: c"int8_spans_q4_k_8",
        picked: c"int8_picked_q4_k_1",
        one_row: c"int8_one_row_q4_k_1",
        one_row_few: c"int8_one_row_q4_k_8",
        few: c"int8_q4_k_8",
    },
    Int8Names {
        kind: GgmlType::Q5_K,
        wide: c"int8_q5_k",
        narrow: c"int8_q5_k_32",
        grouped: c"int8_grouped_q5_k",
        grouped_wide: c"int8_grouped_q5_k_128",
        single: c"int8_q5_k_1",
        grouped_single: c"int8_grouped_q5_k_1",
        grouped_few: c"int8_grouped_q5_k_8",
        spans_few: c"int8_spans_q5_k_8",
        picked: c"int8_picked_q5_k_1",
        one_row: c"int8_one_row_q5_k_1",
        one_row_few: c"int8_one_row_q5_k_8",
        few: c"int8_q5_k_8",
    },
    Int8Names {
        kind: GgmlType::Q6_K,
        wide: c"int8_q6_k",
        narrow: c"int8_q6_k_32",
        grouped: c"int8_grouped_q6_k",
        grouped_wide: c"int8_grouped_q6_k_128",
        single: c"int8_q6_k_1",
        grouped_single: c"int8_grouped_q6_k_1",
        grouped_few: c"int8_grouped_q6_k_8",
        spans_few: c"int8_spans_q6_k_8",
        picked: c"int8_picked_q6_k_1",
        one_row: c"int8_one_row_q6_k_1",
        one_row_few: c"int8_one_row_q6_k_8",
        few: c"int8_q6_k_8",
    },
    Int8Names {
        kind: GgmlType::Q8_0,
        wide: c"int8_q8_0",
        narrow: c"int8_q8_0_32",
        grouped: c"int8_grouped_q8_0",
        grouped_wide: c"int8_grouped_q8_0_128",
        single: c"int8_q8_0_1",
        grouped_single: c"int8_grouped_q8_0_1",
        grouped_few: c"int8_grouped_q8_0_8",
        spans_few: c"int8_spans_q8_0_8",
        picked: c"int8_picked_q8_0_1",
        one_row: c"int8_one_row_q8_0_1",
        one_row_few: c"int8_one_row_q8_0_8",
        few: c"int8_q8_0_8",
    },
    Int8Names {
        kind: GgmlType::MXFP4,
        wide: c"int8_mxfp4",
        narrow: c"int8_mxfp4_32",
        grouped: c"int8_grouped_mxfp4",
        grouped_wide: c"int8_grouped_mxfp4_128",
        single: c"int8_mxfp4_1",
        grouped_single: c"int8_grouped_mxfp4_1",
        grouped_few: c"int8_grouped_mxfp4_8",
        spans_few: c"int8_spans_mxfp4_8",
        picked: c"int8_picked_mxfp4_1",
        one_row: c"int8_one_row_mxfp4_1",
        one_row_few: c"int8_one_row_mxfp4_8",
        few: c"int8_mxfp4_8",
    },
    Int8Names {
        kind: GgmlType::IQ3_XXS,
        wide: c"int8_iq3_xxs",
        narrow: c"int8_iq3_xxs_32",
        grouped: c"int8_grouped_iq3_xxs",
        grouped_wide: c"int8_grouped_iq3_xxs_128",
        single: c"int8_iq3_xxs_1",
        grouped_single: c"int8_grouped_iq3_xxs_1",
        grouped_few: c"int8_grouped_iq3_xxs_8",
        spans_few: c"int8_spans_iq3_xxs_8",
        picked: c"int8_picked_iq3_xxs_1",
        one_row: c"int8_one_row_iq3_xxs_1",
        one_row_few: c"int8_one_row_iq3_xxs_8",
        few: c"int8_iq3_xxs_8",
    },
    Int8Names {
        kind: GgmlType::IQ1_S,
        wide: c"int8_iq1_s",
        narrow: c"int8_iq1_s_32",
        grouped: c"int8_grouped_iq1_s",
        grouped_wide: c"int8_grouped_iq1_s_128",
        single: c"int8_iq1_s_1",
        grouped_single: c"int8_grouped_iq1_s_1",
        grouped_few: c"int8_grouped_iq1_s_8",
        spans_few: c"int8_spans_iq1_s_8",
        picked: c"int8_picked_iq1_s_1",
        one_row: c"int8_one_row_iq1_s_1",
        one_row_few: c"int8_one_row_iq1_s_8",
        few: c"int8_iq1_s_8",
    },
    Int8Names {
        kind: GgmlType::IQ3_S,
        wide: c"int8_iq3_s",
        narrow: c"int8_iq3_s_32",
        grouped: c"int8_grouped_iq3_s",
        grouped_wide: c"int8_grouped_iq3_s_128",
        single: c"int8_iq3_s_1",
        grouped_single: c"int8_grouped_iq3_s_1",
        grouped_few: c"int8_grouped_iq3_s_8",
        spans_few: c"int8_spans_iq3_s_8",
        picked: c"int8_picked_iq3_s_1",
        one_row: c"int8_one_row_iq3_s_1",
        one_row_few: c"int8_one_row_iq3_s_8",
        few: c"int8_iq3_s_8",
    },
    Int8Names {
        kind: GgmlType::IQ2_S,
        wide: c"int8_iq2_s",
        narrow: c"int8_iq2_s_32",
        grouped: c"int8_grouped_iq2_s",
        grouped_wide: c"int8_grouped_iq2_s_128",
        single: c"int8_iq2_s_1",
        grouped_single: c"int8_grouped_iq2_s_1",
        grouped_few: c"int8_grouped_iq2_s_8",
        spans_few: c"int8_spans_iq2_s_8",
        picked: c"int8_picked_iq2_s_1",
        one_row: c"int8_one_row_iq2_s_1",
        one_row_few: c"int8_one_row_iq2_s_8",
        few: c"int8_iq2_s_8",
    },
];

/// The names of a type's int8 kernels in the modules.
struct Int8Names {
    kind: GgmlType,
    wide: &'static CStr,
    narrow: &'static CStr,
    grouped: &'static CStr,
    grouped_wide: &'static CStr,
    single: &'static CStr,
    grouped_single: &'static CStr,
    grouped_few: &'static CStr,
    spans_few: &'static CStr,
    picked: &'static CStr,
    one_row: &'static CStr,
    one_row_few: &'static CStr,
    few: &'static CStr,
}

/// Most tokens the few-token int8 kernels multiply, the kernels' `FEW_TOKENS`.
const FEW_TOKENS: usize = 8;

/// The kernels of `kernels/matrix.cuh` that multiply a chunk's tokens in f16 on the tensor cores,
/// grouped, by the type of the matrices they read: in tiles of 32 tokens and of 128. They serve the
/// types whose f16 kernels outrun their int8 ones.
const HALF_KERNELS: [(GgmlType, &CStr, &CStr); 3] = [
    (
        GgmlType::IQ3_XXS,
        c"half_grouped_iq3_xxs",
        c"half_grouped_iq3_xxs_128",
    ),
    (
        GgmlType::IQ1_S,
        c"half_grouped_iq1_s",
        c"half_grouped_iq1_s_128",
    ),
    (
        GgmlType::IQ2_S,
        c"half_grouped_iq2_s",
        c"half_grouped_iq2_s_128",
    ),
];

/// The kernels of `kernels/matrix.cuh` that multiply a chunk's tokens in int8 on the tensor cores a
/// whole block of the matrix at a time, grouped as the int8 kernels are, by the type of the
/// matrices they read: one kernel to both widths of tile.
const WHOLE_KERNELS: [(GgmlType, &CStr); 3] = [
    (GgmlType::IQ2_XXS, c"int8_whole_iq2_xxs"),
    (GgmlType::IQ2_XS, c"int8_whole_iq2_xs"),
    (GgmlType::IQ1_M, c"int8_whole_iq1_m"),
];

/// Bytes of shared memory a block of [`WHOLE_KERNELS`] takes, the kernels' `WHOLE_SHARED`: its ring
/// of stages and its tables of levels.
const WHOLE_SHARED: u32 = 48 * 1024;

/// Tokens a block of [`WHOLE_KERNELS`] multiplies, the kernels' `WHOLE_TOKENS`: two blocks to a
/// multiprocessor hide each other's decoding.
const WHOLE_TOKENS: usize = 64;

/// The kernels of `kernels/matrix.cuh` that decode a whole matrix of a type to f16 rows, for
/// [`HALF_GEMM`] to multiply.
const DECODE_HALF_KERNELS: [(GgmlType, &CStr); 4] = [
    (GgmlType::Q4_K, c"decode_half_q4_k"),
    (GgmlType::Q5_K, c"decode_half_q5_k"),
    (GgmlType::Q6_K, c"decode_half_q6_k"),
    (GgmlType::Q8_0, c"decode_half_q8_0"),
];

/// The kernel of `kernels/matrix.cuh` that multiplies tokens with a matrix decoded to f16.
const HALF_GEMM: &CStr = c"half_gemm";

/// Rows, and tokens, in a block of [`HALF_GEMM`].
const HALF_GEMM_TILE: u32 = 128;

/// Bytes of [`HALF_GEMM`]'s ring of three steps' tiles of tokens and rows, 32 f16 columns a step.
const HALF_GEMM_SHARED: u32 = 3 * 2 * HALF_GEMM_TILE * 32 * 2;

/// Threads in a block of [`HALF_GEMM`], two blocks to a multiprocessor.
const HALF_GEMM_THREADS: u32 = 128;

/// Tokens from which decoding a matrix to f16 once outruns the int8 kernels, which decode it again
/// for each tile of tokens.
const HALF_GEMM_FROM: usize = 1024;

/// Threads in a block of the kernels converting tokens and matrices to f16.
const HALF_THREADS: u32 = 256;

/// The first compute capability of [`Architecture::Ampere`].
const AMPERE_CAPABILITY: i32 = 8;

/// Rows a block of the single-token int8 kernels multiplies for matrices of `kind`, a warp each:
/// the `ROWS` of the type's levels in `kernels/levels.cuh` and `kernels/matrix.cuh`.
pub(crate) const fn single_int8_rows(kind: GgmlType) -> u32 {
    match kind {
        GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::MXFP4 => 1,
        GgmlType::Q4_K => 2,
        GgmlType::Q5_K => 4,
        _ => 8,
    }
}

/// Blocks the single-token int8 kernels take for `rows` rows of `cols` columns of `kind`.
pub(crate) fn single_blocks(kind: GgmlType, rows: usize, cols: usize) -> u32 {
    let rows = u32::try_from(rows).expect("rows fit in u32");
    rows.div_ceil(single_block_rows(kind, cols))
}

/// Rows of `cols` columns of `kind` a block of the single-token int8 kernels takes: a warp holds
/// `32 / single_lanes`, as `single_lanes` in `kernels/levels.cuh` gives them.
fn single_block_rows(kind: GgmlType, cols: usize) -> u32 {
    let steps = cols / 64;
    let lanes = if steps < 32 && steps.is_power_of_two() {
        steps
    } else {
        32
    };
    single_int8_rows(kind) * u32::try_from(32 / lanes).expect("at most 32 rows")
}

/// Most matrices a launch of the grouped single-token int8 kernels takes, the kernels'
/// `MOST_MATRICES`.
const MOST_MATRICES: usize = 8;

/// Tokens a block of the narrow int8 kernels multiplies.
const INT8_NARROW: u32 = 32;

/// Tokens a block of the wide int8 kernels multiplies.
const INT8_WIDE: u32 = 128;

/// Rows of the matrix a block of the int8 kernels multiplies.
const INT8_ROWS: u32 = 128;

/// Threads in a block of the int8 kernels, and of the kernel rounding tokens for them.
const INT8_THREADS: u32 = 256;

/// The blocks of a tile of tokens that a matrix split by its columns fills: with a chunk's tiles,
/// enough to keep each multiprocessor busy.
const SPLIT_BLOCKS: u32 = 48;

/// The fewest steps of 128 columns a part of a split matrix takes.
const SPLIT_STEPS: u32 = 4;

/// Values of a token that share an int8 scale.
pub(crate) const INT8_GROUP: usize = 32;

/// Bytes of a matrix the host stages for the GPU at a time.
const STAGE: usize = 64 << 20;

/// Bytes of a stage a worker fills at a time.
const PIECE: usize = 2 << 20;

/// Events the host waits on asleep.
const STAGED: Option<CUevent_flags> = Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC);

/// Events the host waits on awake, as soon as the GPU reaches them.
const LANDED: Option<CUevent_flags> = Some(CUevent_flags::CU_EVENT_DISABLE_TIMING);

/// The least page-locked memory a queued download locks, so that small downloads share it.
const LANDING: usize = 4 << 10;

/// Rows a block of a matrix kernel computes, a warp each.
const ROWS_PER_BLOCK: u32 = 8;

/// Tokens a warp of a matrix kernel multiplies at once, the kernels' `TOKENS`.
const TOKENS_PER_WARP: u32 = 8;

/// Blocks of a matrix kernel a multiprocessor runs at once, as the kernels' launch bounds allow.
const BLOCKS_PER_MULTIPROCESSOR: u32 = 4;

/// Why the GPU could not do its work.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("CUDA failed: {0}")]
    Driver(#[from] DriverError),
    #[error("there is no GPU")]
    NoDevice,
    #[error("the GPU has no kernel for {0:?} matrices")]
    Unsupported(GgmlType),
    #[error("a matrix of {rows} × {cols} is too large for the GPU's kernels")]
    TooLarge { rows: usize, cols: usize },
    #[error("host memory the GPU copies into is not page-locked for it")]
    Unlocked,
    #[error("the GPU has no kernel for a {0}")]
    Shape(String),
}

/// A GPU, with a stream and the kernels loaded onto it.
pub struct Gpu {
    ordinal: usize,
    stream: Arc<CudaStream>,
    timing: Mutex<Timing>,
    /// A stream that copies host matrices while `stream` works; work that reads a copy waits for it.
    copies: Arc<CudaStream>,
    copy_timing: Mutex<Timing>,
    staging: Mutex<Staging>,
    filled: Mutex<Filled>,
    /// The page-locked memory of the uploads on `copies`.
    copies_filled: Mutex<Filled>,
    /// Page-locked memory that queued downloads copy into, kept for later ones.
    landings: Mutex<Vec<PinnedHostSlice<u8>>>,
    /// Memory freed in untracked passes, for the next to take.
    spare: Arc<Mutex<Spare>>,
    /// The memory of buffers that outlast passes.
    lasting: Pool,
    /// Holds the memory the passes leave unused while it is lent to copies.
    lent: Pool,
    matrix_kernels: Vec<Kernel>,
    tiled_kernels: Vec<Kernel>,
    /// Rounds tokens to rows of int8 values for the int8 kernels.
    round_to_int8: CudaFunction,
    /// Sums the parts of products split by columns.
    sum_parts: CudaFunction,
    /// The architecture of the kernels loaded.
    architecture: Architecture,
    kernels: Loader,
    int8_kernels: Vec<Int8Kernels>,
    /// Converts tokens to f16 for the f16 kernels.
    to_half: CudaFunction,
    /// Copies listed rows of a matrix into a matrix of their own.
    gather_row_bytes: CudaFunction,
    /// The grouped f16 kernels, on the same GPUs as the int8 ones.
    half_kernels: Vec<HalfKernels>,
    /// The kernels of [`WHOLE_KERNELS`], on a GPU whose tensor cores multiply int8 tiles.
    whole_kernels: Vec<WholeKernel>,
    /// The kernels that spread the rows of many matrices over the GPU, for a few tokens each.
    spreading: Spreading,
    /// The kernels decoding matrices to f16, on the same GPUs as the int8 ones.
    decode_half_kernels: Vec<Kernel>,
    /// Multiplies tokens with a matrix decoded to f16, beside the decoding kernels.
    half_gemm: Option<CudaFunction>,
    /// Blocks of a matrix kernel the whole GPU runs at once.
    resident_blocks: u32,
    /// The GPU's multiprocessors.
    multiprocessors: u32,
    capture: graph::Capture,
}

/// The most bytes a piece of an upload holds, as pieces this small pass the copy engine's queue.
const INLINE_PIECE: usize = 64 << 10;

/// The most bytes an upload sends in pieces of [`INLINE_PIECE`].
const INLINE_UPLOADS: usize = 32 << 20;

/// The most bytes [`Gpu::upload_filled`] sends in pieces of [`INLINE_PIECE`]: the rows of a few
/// tokens' pass.
const INLINE_FILLED: usize = 1 << 20;

/// Bytes of a token's int8 row of `cols` values: the levels, then a scale and a sum to each group.
pub(crate) const fn int8_row_bytes(cols: usize) -> usize {
    cols + cols / INT8_GROUP * 2 * size_of::<f32>()
}

/// What a matrix's bytes on the GPU start at a multiple of: the kernels read blocks in loads of up
/// to this many bytes.
pub(crate) const MATRIX_ALIGN: usize = 16;

/// Where each span of [`Gpu::copy_within`] starts, a multiple of the alignment CUDA allocates at.
pub(crate) const SPAN_ALIGN: usize = 256;

/// GPU memory that [`Gpu::copy_within`] copies matrices into, taken again for later copies once
/// the matrices copied into it are dropped.
#[derive(Debug, Default)]
pub struct CopyMemory(Option<Arc<CudaSlice<u8>>>);

impl CopyMemory {
    /// `bytes` of memory on `gpu`, none when `bytes` is 0.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn new(gpu: &Gpu, bytes: usize) -> Result<Self, GpuError> {
        // SAFETY: a copy writes the bytes its matrices read before any work reads them.
        let memory = (bytes > 0).then(|| unsafe { gpu.copies.alloc::<u8>(bytes) });
        Ok(Self(memory.transpose()?.map(Arc::new)))
    }

    /// `bytes` of the memory the passes leave unused on `gpu`, which [`Gpu::take_back`] gives them
    /// back whole once this and the matrices copied into it are dropped.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn lent(gpu: &Gpu, bytes: Bytes) -> Result<Self, GpuError> {
        gpu.hand_back()?;
        let queue = gpu.copies.cu_stream();
        let mut at = 0;
        // SAFETY: the driver writes the memory's address to `at`, for work queued on the stream.
        unsafe { sys::cuMemAllocFromPoolAsync(&raw mut at, bytes.0, gpu.lent.0, queue) }
            .result()?;
        // SAFETY: the memory is the stream's, and a copy writes what its matrices read of it.
        let memory = unsafe { gpu.copies.upgrade_device_ptr(at, bytes.0) };
        Ok(Self(Some(Arc::new(memory))))
    }

    /// How many bytes it holds.
    #[must_use]
    pub fn size(&self) -> Bytes {
        Bytes(self.0.as_ref().map_or(0, |memory| memory.len()))
    }
}

/// Keeps cudarc from syncing a GPU's queues, which costs events on each use of a slice, and keeps
/// the buffers freed meanwhile for the next allocations of their size, until dropped; dropped, it
/// waits for the work queued meanwhile.
pub struct Untracked<'g>(&'g Gpu);

impl Drop for Untracked<'_> {
    fn drop(&mut self) {
        // Done, the work's reads need no events for the copies and frees queued after.
        self.0.stream.synchronize().ok();
        self.0
            .spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
        // SAFETY: the slices made meanwhile are on the work's queue alone.
        unsafe { self.0.stream.context().enable_event_tracking() };
    }
}

/// Values in GPU memory; dropped, freed, or kept for the next allocation of their size while an
/// untracked pass runs.
pub struct Buffer<T> {
    slice: ManuallyDrop<CudaSlice<T>>,
    spare: Arc<Mutex<Spare>>,
}

impl<T> Deref for Buffer<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &CudaSlice<T> {
        &self.slice
    }
}

impl<T: fmt::Debug> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.slice, f)
    }
}

impl<T: DeviceRepr> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Self {
            slice: ManuallyDrop::new((*self.slice).clone()),
            spare: Arc::clone(&self.spare),
        }
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.slice
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: dropped, the buffer uses its slice no more.
        let slice = unsafe { ManuallyDrop::take(&mut self.slice) };
        let mut spare = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        let freed = spare.keep(slice);
        drop(spare);
        drop(freed);
    }
}

// SAFETY: the slice's own argument, which it pushes.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b Buffer<T>> for LaunchArgs<'a> {
    fn arg(&mut self, arg: &'b Buffer<T>) -> &mut Self {
        self.arg(&*arg.slice)
    }
}

// SAFETY: the slice's own argument, which it pushes.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b mut Buffer<T>> for LaunchArgs<'a> {
    fn arg(&mut self, arg: &'b mut Buffer<T>) -> &mut Self {
        self.arg(&mut *arg.slice)
    }
}

/// Memory of the work's queue freed during untracked passes, by size, for the allocations of the
/// next.
struct Spare {
    stream: Arc<CudaStream>,
    /// Whether an untracked pass runs.
    open: bool,
    /// Freed in the running pass.
    now: BTreeMap<Bytes, Vec<sys::CUdeviceptr>>,
    /// Freed in the pass before, for the running pass to take.
    before: BTreeMap<Bytes, Vec<sys::CUdeviceptr>>,
    /// Freed while work is captured, for the captured work alone until its launch.
    held: Option<Freed>,
    /// Freed while work runs beside other work, for the work queued after both.
    aside: Vec<Freed>,
}

/// GPU memory freed, by size.
type Freed = BTreeMap<Bytes, Vec<sys::CUdeviceptr>>;

/// Adds `freed` to the memory `kept`.
fn add(kept: &mut Freed, freed: Freed) {
    for (bytes, mut memory) in freed {
        kept.entry(bytes).or_default().append(&mut memory);
    }
}

/// Memory of `bytes` taken from `kept`.
fn pop(kept: &mut Freed, bytes: Bytes) -> Option<sys::CUdeviceptr> {
    kept.get_mut(&bytes)?.pop()
}

impl Spare {
    fn new(stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            open: false,
            now: BTreeMap::new(),
            before: BTreeMap::new(),
            held: None,
            aside: Vec::new(),
        }
    }

    /// Starts a pass, freeing what the pass before went without.
    fn open(&mut self) {
        let unused = mem::replace(&mut self.before, mem::take(&mut self.now));
        self.free(unused);
        self.open = true;
    }

    fn close(&mut self) {
        self.open = false;
    }

    /// Memory of `bytes` of `stream` freed earlier, while a pass runs.
    fn take(&mut self, stream: &Arc<CudaStream>, bytes: Bytes) -> Option<sys::CUdeviceptr> {
        if self.open
            && Arc::ptr_eq(stream, &self.stream)
            && let Some(at) = self.held.as_mut().and_then(|held| pop(held, bytes))
        {
            return Some(at);
        }
        self.take_ahead(stream, bytes)
    }

    /// [`Spare::take`], of memory the work captured has not used, which its uploads write first.
    fn take_ahead(&mut self, stream: &Arc<CudaStream>, bytes: Bytes) -> Option<sys::CUdeviceptr> {
        if !self.open || !Arc::ptr_eq(stream, &self.stream) {
            return None;
        }
        pop(&mut self.now, bytes).or_else(|| pop(&mut self.before, bytes))
    }

    /// Keeps `slice`'s memory while a pass runs; else gives `slice` back, to be freed.
    fn keep<T>(&mut self, slice: CudaSlice<T>) -> Option<CudaSlice<T>> {
        if !self.open || !Arc::ptr_eq(slice.stream(), &self.stream) {
            return Some(slice);
        }
        let bytes = Bytes(slice.len() * size_of::<T>());
        let kept = match (self.aside.last_mut(), &mut self.held) {
            (Some(aside), _) => aside,
            (None, Some(held)) => held,
            (None, None) => &mut self.now,
        };
        kept.entry(bytes).or_default().push(slice.leak());
        None
    }

    /// Keeps the memory freed from now on for the work captured, until [`Spare::held`].
    fn hold(&mut self) {
        self.held = Some(Freed::new());
    }

    /// The memory freed since [`Spare::hold`], which the captured work may still read.
    fn held(&mut self) -> Freed {
        self.held.take().unwrap_or_default()
    }

    /// Gives `freed` to the work queued from now on.
    fn give(&mut self, freed: Freed) {
        add(&mut self.now, freed);
    }

    /// Sets the memory freed from now on aside from all work, until [`Spare::rejoin`].
    fn set_aside(&mut self) {
        self.aside.push(Freed::new());
    }

    /// Gives the memory last set aside to the work queued from now on, captured or not, or sets it
    /// aside with the memory around it.
    fn rejoin(&mut self) {
        let freed = self.aside.pop().unwrap_or_default();
        let outer = self.aside.last_mut().or(self.held.as_mut());
        add(outer.unwrap_or(&mut self.now), freed);
    }

    /// Frees all the memory kept.
    fn free_all(&mut self) {
        let (now, before) = (mem::take(&mut self.now), mem::take(&mut self.before));
        self.free(now);
        self.free(before);
    }

    fn free(&self, kept: BTreeMap<Bytes, Vec<sys::CUdeviceptr>>) {
        for (Bytes(bytes), memory) in kept {
            for at in memory {
                // SAFETY: `at` is `bytes` of the stream's memory, which no work queued after uses.
                drop(unsafe { self.stream.upgrade_device_ptr::<u8>(at, bytes) });
            }
        }
    }

    /// The memory kept.
    #[cfg(test)]
    fn bytes(&self) -> Bytes {
        let kept = self.now.iter().chain(&self.before);
        Bytes(
            kept.map(|(Bytes(bytes), memory)| bytes * memory.len())
                .sum(),
        )
    }
}

impl Drop for Spare {
    fn drop(&mut self) {
        while !self.aside.is_empty() {
            self.rejoin();
        }
        let held = self.held();
        self.give(held);
        self.free_all();
    }
}

/// Which of a GPU's queues work goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// The queue of its work.
    Work,
    /// The queue of its copies, beside its work.
    Copies,
}

/// A point in the queue of a GPU's copies, which it reaches once the copies queued before are done.
#[derive(Debug)]
pub struct Marker(CudaEvent);

impl Marker {
    /// Whether the GPU is past it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell.
    pub fn reached(&self) -> Result<bool, GpuError> {
        Ok(self.0.try_is_complete()?)
    }
}

/// Two buffers of pinned host memory: the host fills one while the GPU copies out of the other.
#[derive(Default)]
struct Staging {
    buffers: Vec<PinnedHostSlice<u8>>,
    /// When the GPU is done copying out of each buffer.
    copied: [Option<CudaEvent>; 2],
    next: usize,
}

impl Staging {
    /// The next buffer to fill, once the GPU is done copying out of it.
    fn next(&mut self, context: &Arc<CudaContext>) -> Result<&mut [u8], DriverError> {
        if let Some(copied) = self.copied[self.next].take() {
            copied.synchronize()?;
        }
        if self.buffers.len() == self.next {
            // SAFETY: a stage's bytes are written before the GPU copies them.
            self.buffers.push(unsafe { context.alloc_pinned(STAGE) }?);
        }
        self.buffers[self.next].as_mut_slice()
    }

    /// Hands the buffer [`Staging::next`] gave to the GPU until it reaches `copied`.
    fn copying(&mut self, copied: CudaEvent) {
        self.copied[self.next] = Some(copied);
        self.next = 1 - self.next;
    }
}

impl Drop for Staging {
    /// Waits for the copies out of the buffers before they are freed.
    fn drop(&mut self) {
        for copied in self.copied.iter().flatten() {
            copied.synchronize().ok();
        }
    }
}

/// Page-locked memory that [`Gpu::upload_filled`] fills, kept for the next upload, and when the
/// GPU is done copying out of it.
#[derive(Default)]
struct Filled {
    memory: Option<PinnedHostSlice<f32>>,
    copied: Option<CudaEvent>,
}

impl Drop for Filled {
    /// Waits for the copy out of the memory before it is freed.
    fn drop(&mut self) {
        if let Some(copied) = &self.copied {
            copied.synchronize().ok();
        }
    }
}

/// Values on their way to the host, copied behind the work queued before them while the work
/// queued after runs on.
pub struct Download<'g, T> {
    gpu: &'g Gpu,
    /// Handed back to the GPU's landings when the download drops.
    memory: ManuallyDrop<PinnedHostSlice<u8>>,
    len: usize,
    done: Arc<CudaEvent>,
    values: PhantomData<T>,
}

impl<T: DeviceRepr> Download<'_, T> {
    /// The values where their copy lies, once it is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy fails.
    pub fn read(&self) -> Result<&[T], GpuError> {
        self.done.synchronize()?;
        let bytes = &self.memory.as_slice()?[..self.len * size_of::<T>()];
        // SAFETY: the copy wrote `len` values there, and page-locked memory starts at a page.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), self.len) })
    }

    /// The values, once their copy is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy fails.
    pub fn values(self) -> Result<Vec<T>, GpuError> {
        self.done.synchronize()?;
        let bytes = &self.memory.as_slice()?[..self.len * size_of::<T>()];
        let mut values: Vec<T> = Vec::with_capacity(self.len);
        // SAFETY: the copy wrote the values' bytes as the GPU holds them, read as cudarc's
        // downloads read them.
        unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                values.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
            values.set_len(self.len);
        }
        Ok(values)
    }
}

impl<T> Drop for Download<'_, T> {
    /// Hands the memory back for later downloads once the copy into it is done.
    fn drop(&mut self) {
        // SAFETY: the memory is taken once, here, and not touched after.
        let memory = unsafe { ManuallyDrop::take(&mut self.memory) };
        if self.done.synchronize().is_ok() {
            (self.gpu.landings.lock())
                .unwrap_or_else(PoisonError::into_inner)
                .push(memory);
        }
    }
}

/// Page-locked host memory, which every GPU copies from directly.
pub struct Pinned(PinnedHostSlice<u8>);

impl Pinned {
    /// The memory's bytes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot hand them out.
    pub fn bytes(&mut self) -> Result<&mut [u8], GpuError> {
        Ok(self.0.as_mut_slice()?)
    }
}

/// Host memory the process owns, page-locked for every GPU until this drops, which must come
/// before the memory goes.
pub struct Locked {
    context: Arc<CudaContext>,
    at: usize,
}

impl Drop for Locked {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // SAFETY: `at` starts memory this lock registered.
            let unlocked =
                unsafe { sys::cuMemHostUnregister(ptr::without_provenance_mut(self.at)) };
            if let Err(error) = unlocked.result() {
                tracing::warn!(%error, "memory locked for the GPUs could not be let go");
            }
        }
    }
}

/// A kernel loaded onto a GPU, which multiplies matrices of `kind`.
struct Kernel {
    kind: GgmlType,
    name: &'static CStr,
    function: CudaFunction,
}

/// The kernels that multiply a chunk's tokens with matrices of `kind` in int8.
struct Int8Kernels {
    kind: GgmlType,
    single: (&'static CStr, CudaFunction),
    /// The single-token kernel over several matrices, a token each.
    grouped_single: (&'static CStr, CudaFunction),
    /// The kernel of up to [`FEW_TOKENS`] tokens over several matrices, a row of each token each.
    grouped_few: (&'static CStr, CudaFunction),
    /// The kernel over matrices that read a span of up to [`FEW_TOKENS`] tokens each.
    spans_few: (&'static CStr, CudaFunction),
    /// The single-token kernel over matrices it picks from a table on the GPU, a token each.
    picked_single: (&'static CStr, CudaFunction),
    /// The single-token kernel over matrices of any rows that read one token.
    one_row: (&'static CStr, CudaFunction),
    /// The kernel over matrices of any rows that read up to [`FEW_TOKENS`] tokens.
    one_row_few: (&'static CStr, CudaFunction),
    /// The kernel of up to [`FEW_TOKENS`] tokens.
    few: (&'static CStr, CudaFunction),
    /// The kernels of several tokens, where the GPU's module holds them.
    tiles: Option<Int8Tiles>,
}

impl Int8Kernels {
    /// The int8 kernels of `module` for each type, with those of several tokens where the module
    /// holds them.
    fn load(module: &Arc<CudaModule>) -> Result<Vec<Self>, DriverError> {
        let function = |name: &CStr| module.load_function(&name.to_string_lossy());
        let load = |names: &Int8Names| {
            let Int8Names {
                kind,
                wide,
                narrow,
                grouped,
                grouped_wide,
                single,
                grouped_single,
                grouped_few,
                spans_few,
                picked,
                one_row,
                one_row_few,
                few,
            } = *names;
            // A module holds all four tile kernels of a type, or none.
            let tile_kernels = |wide_kernel| {
                Ok::<_, DriverError>(Int8Tiles {
                    narrow: (narrow, function(narrow)?),
                    wide: (wide, wide_kernel),
                    grouped: (grouped, function(grouped)?),
                    grouped_wide: (grouped_wide, function(grouped_wide)?),
                })
            };
            Ok(Self {
                kind,
                single: (single, function(single)?),
                grouped_single: (grouped_single, function(grouped_single)?),
                grouped_few: (grouped_few, function(grouped_few)?),
                spans_few: (spans_few, function(spans_few)?),
                picked_single: (picked, function(picked)?),
                one_row: (one_row, function(one_row)?),
                one_row_few: (one_row_few, function(one_row_few)?),
                few: (few, function(few)?),
                tiles: held(module, wide)?.map(tile_kernels).transpose()?,
            })
        };
        INT8_KERNELS.iter().map(load).collect()
    }
}

/// The kernel `name` of `module`, where the module holds it.
fn held(module: &Arc<CudaModule>, name: &CStr) -> Result<Option<CudaFunction>, DriverError> {
    match module.load_function(&name.to_string_lossy()) {
        Ok(function) => Ok(Some(function)),
        Err(DriverError(sys::CUresult::CUDA_ERROR_NOT_FOUND)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The kernels that multiply several tokens with a matrix in int8 on the tensor cores: in `narrow`
/// tiles of tokens and in `wide`.
struct Int8Tiles {
    narrow: (&'static CStr, CudaFunction),
    wide: (&'static CStr, CudaFunction),
    grouped: (&'static CStr, CudaFunction),
    grouped_wide: (&'static CStr, CudaFunction),
}

/// Matrices of one type and shape that the GPU multiplies a single token with in int8, by their
/// addresses on the GPU, for a kernel to pick among there.
pub(crate) struct MatrixTable {
    addresses: Buffer<u64>,
    kind: GgmlType,
    rows: i32,
    cols: i32,
    /// Bytes of each matrix.
    bytes: usize,
    /// The memory the addresses point into, held as long as the table.
    held: Vec<Arc<CudaSlice<u8>>>,
}

impl MatrixTable {
    /// Rows of each matrix.
    pub(crate) fn rows(&self) -> usize {
        self.rows.unsigned_abs() as usize
    }
}

impl fmt::Debug for MatrixTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatrixTable")
            .field("kind", &self.kind)
            .field("matrices", &self.held.len())
            .finish_non_exhaustive()
    }
}

/// The matrices of a launch of the grouped single-token int8 kernels, laid out as the kernels'
/// `Matrices`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Matrices {
    at: [u64; MOST_MATRICES],
}

// SAFETY: addresses, which the kernel takes by value.
unsafe impl DeviceRepr for Matrices {}

/// The matrices of a launch of the single-token int8 kernels that read one token row, as the
/// kernels' `OneRow`: each one's address, output, rows and first block.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct OneRow {
    at: [u64; MOST_MATRICES],
    out: [u64; MOST_MATRICES],
    rows: [i32; MOST_MATRICES],
    first: [i32; MOST_MATRICES],
}

// SAFETY: addresses and counts, which the kernel takes by value.
unsafe impl DeviceRepr for OneRow {}

/// Tokens' rows as the grouped kernels read them: rounded to int8, or as f16.
pub(crate) enum TokenRows<'a> {
    Int8(Int8Rows<'a>),
    Half(Buffer<f16>),
}

/// Tokens' int8 rows as [`Gpu::rounded_to_int8`] gives them: those given with the tokens, or
/// rounded here.
pub(crate) enum Int8Rows<'a> {
    Given(&'a CudaSlice<u8>),
    Own(Buffer<u8>),
}

impl Deref for Int8Rows<'_> {
    type Target = CudaSlice<u8>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Given(rows) => rows,
            Self::Own(rows) => rows,
        }
    }
}

/// A chunk's tokens as a product takes them: in f32, in f16 as the f16 products read them, in
/// both, or in f32 with their int8 rows as [`Gpu::rounded_to_int8`] gives them.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    Floats(&'a CudaSlice<f32>),
    Halves(&'a CudaSlice<f16>),
    Both(&'a CudaSlice<f32>, &'a CudaSlice<f16>),
    Rounded(&'a CudaSlice<f32>, &'a CudaSlice<u8>),
}

impl<'a> Tokens<'a> {
    /// How many values the tokens hold.
    ///
    /// # Panics
    ///
    /// When both are given and differ in length.
    #[must_use]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Floats(floats) | Self::Rounded(floats, _) => floats.len(),
            Self::Halves(halves) => halves.len(),
            Self::Both(floats, halves) => {
                assert_eq!(floats.len(), halves.len(), "an f16 a float");
                floats.len()
            }
        }
    }

    /// The tokens in f32, where given.
    #[must_use]
    pub fn floats(self) -> Option<&'a CudaSlice<f32>> {
        match self {
            Self::Floats(floats) | Self::Both(floats, _) | Self::Rounded(floats, _) => Some(floats),
            Self::Halves(_) => None,
        }
    }

    /// The tokens' int8 rows, `cols` values each: rounded on `gpu` where not given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the tokens are in f16 alone.
    pub(crate) fn int8_rows(self, gpu: &Gpu, cols: usize) -> Result<Int8Rows<'a>, GpuError> {
        Ok(match self {
            Self::Rounded(_, rounded) => Int8Rows::Given(rounded),
            Self::Floats(_) | Self::Halves(_) | Self::Both(..) => {
                let floats = self.floats().expect("tokens in f32 to round");
                Int8Rows::Own(gpu.rounded_to_int8(floats, cols)?)
            }
        })
    }

    /// The tokens in f16, where given.
    #[must_use]
    pub fn halves(self) -> Option<&'a CudaSlice<f16>> {
        match self {
            Self::Halves(halves) | Self::Both(_, halves) => Some(halves),
            Self::Floats(_) | Self::Rounded(..) => None,
        }
    }
}

impl<'a> From<&'a CudaSlice<f32>> for Tokens<'a> {
    fn from(floats: &'a CudaSlice<f32>) -> Self {
        Self::Floats(floats)
    }
}

impl<'a> From<&'a Buffer<f32>> for Tokens<'a> {
    fn from(floats: &'a Buffer<f32>) -> Self {
        Self::Floats(floats)
    }
}

/// Tokens' rows in f32 on a GPU, with their int8 rows where the products that take them read those.
#[derive(Debug)]
pub struct TokenFloats {
    pub(crate) floats: Buffer<f32>,
    pub(crate) rounded: Option<Buffer<u8>>,
}

impl TokenFloats {
    #[must_use]
    pub fn floats(&self) -> &CudaSlice<f32> {
        &self.floats
    }

    #[must_use]
    pub fn into_floats(self) -> Buffer<f32> {
        self.floats
    }

    /// The rows as products take them.
    #[must_use]
    pub fn tokens(&self) -> Tokens<'_> {
        match &self.rounded {
            Some(rounded) => Tokens::Rounded(&self.floats, rounded),
            None => Tokens::Floats(&self.floats),
        }
    }
}

/// A type's grouped kernels as [`Gpu::grouped_with`] launches them: the wide one for spans of more
/// than [`INT8_NARROW`] tokens, in tiles of `wide` tokens, the narrow one for the others, and what
/// a block of either takes: rows of the matrix, threads and shared memory.
struct GroupedKernels<'a> {
    kernels: [&'a (&'static CStr, CudaFunction); 2],
    wide: usize,
    rows: u32,
    threads: u32,
    shared: u32,
}

/// The grouped kernel that multiplies a chunk's tokens with matrices of `kind` in int8, a whole
/// block of the matrix at a time.
struct WholeKernel {
    kind: GgmlType,
    grouped: (&'static CStr, CudaFunction),
}

/// The grouped kernels that multiply a chunk's tokens with matrices of `kind` in f16.
struct HalfKernels {
    kind: GgmlType,
    grouped: (&'static CStr, CudaFunction),
    grouped_wide: (&'static CStr, CudaFunction),
}

impl Gpu {
    /// The GPU CUDA numbers `ordinal`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot open the GPU or load the kernels onto it.
    pub fn new(ordinal: usize) -> Result<Self, GpuError> {
        let context = CudaContext::new(ordinal)?;
        keep_freed_memory(&context)?;
        let major =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let architecture = Architecture::of(major);
        let matrix = context.load_module(Ptx::from_binary(MATRIX.of(architecture).to_vec()))?;
        let stream = first_stream(&context)?;
        let copies = context.new_stream()?;
        upload_grids(&matrix, &stream)?;
        let load = |&(kind, name): &(GgmlType, &'static CStr)| -> Result<Kernel, GpuError> {
            let function = matrix.load_function(&name.to_string_lossy())?;
            Ok(Kernel {
                kind,
                name,
                function,
            })
        };
        let function = |name: &CStr| matrix.load_function(&name.to_string_lossy());
        // Only the Ampere module holds the f16 kernels on the tensor cores.
        let ampere = architecture == Architecture::Ampere;
        let int8_kernels = Int8Kernels::load(&matrix)?;
        let half_kernels = if ampere {
            let load =
                |&(kind, grouped, grouped_wide): &(GgmlType, &'static CStr, &'static CStr)| {
                    Ok::<_, DriverError>(HalfKernels {
                        kind,
                        grouped: (grouped, function(grouped)?),
                        grouped_wide: (grouped_wide, function(grouped_wide)?),
                    })
                };
            HALF_KERNELS.iter().map(load).collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let whole_kernels = if ampere {
            let load = |&(kind, name): &(GgmlType, &'static CStr)| {
                let function = function(name)?;
                function.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    WHOLE_SHARED.cast_signed(),
                )?;
                Ok::<_, DriverError>(WholeKernel {
                    kind,
                    grouped: (name, function),
                })
            };
            WHOLE_KERNELS.iter().map(load).collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let (decode_half_kernels, half_gemm) = if ampere {
            let gemm = function(HALF_GEMM)?;
            gemm.set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                HALF_GEMM_SHARED.cast_signed(),
            )?;
            let decoders = DECODE_HALF_KERNELS.iter().map(load);
            (decoders.collect::<Result<_, _>>()?, Some(gemm))
        } else {
            (Vec::new(), None)
        };
        let spreading = Spreading::load(&context, &matrix)?;
        let multiprocessors =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(Self {
            ordinal,
            spare: Arc::new(Mutex::new(Spare::new(Arc::clone(&stream)))),
            stream,
            timing: Mutex::default(),
            copies,
            copy_timing: Mutex::default(),
            staging: Mutex::default(),
            filled: Mutex::default(),
            copies_filled: Mutex::default(),
            landings: Mutex::default(),
            lasting: Pool::new(ordinal)?,
            lent: Pool::new(ordinal)?,
            matrix_kernels: MATRIX_KERNELS.iter().map(load).collect::<Result<_, _>>()?,
            tiled_kernels: TILED_KERNELS.iter().map(load).collect::<Result<_, _>>()?,
            round_to_int8: function(c"round_to_int8")?,
            sum_parts: function(c"sum_parts")?,
            architecture,
            kernels: Loader::new(Arc::clone(&context)),
            int8_kernels,
            to_half: function(c"to_half")?,
            gather_row_bytes: function(c"gather_row_bytes")?,
            half_kernels,
            whole_kernels,
            spreading,
            decode_half_kernels,
            half_gemm,
            resident_blocks: multiprocessors.unsigned_abs() * BLOCKS_PER_MULTIPROCESSOR,
            multiprocessors: multiprocessors.unsigned_abs(),
            capture: graph::Capture::new(&context)?,
        })
    }

    /// The tiled kernel for `tokens` tokens of a matrix of `kind` with `rows` rows of `cols`
    /// values, which starts `start` bytes into its memory.
    fn tiled_kernel(
        &self,
        kind: GgmlType,
        rows: usize,
        cols: usize,
        tokens: usize,
        start: usize,
    ) -> Option<&Kernel> {
        let fits = tokens >= TILED_FROM && rows >= TILE_ROWS && cols.is_multiple_of(TILE_COLS);
        (fits && start.is_multiple_of(TILE_ALIGN))
            .then(|| self.tiled_kernels.iter().find(|kernel| kernel.kind == kind))
            .flatten()
    }

    /// The kernel that multiplies matrices of `kind`.
    fn matrix_kernel(&self, kind: GgmlType) -> Option<&Kernel> {
        self.matrix_kernels
            .iter()
            .find(|kernel| kernel.kind == kind)
    }

    /// The kernels that multiply `tokens` tokens with matrices of `kind` in int8: a single token's
    /// on any GPU, several tokens' on one whose module holds the tile kernels.
    fn int8_kernels(&self, kind: GgmlType, tokens: usize) -> Option<&Int8Kernels> {
        let kernels = (self.int8_kernels.iter()).find(|kernels| kernels.kind == kind)?;
        (tokens <= FEW_TOKENS || kernels.tiles.is_some()).then_some(kernels)
    }

    /// The GPU's multiprocessors, each running at least one block at a time.
    pub(crate) fn multiprocessors(&self) -> u32 {
        self.multiprocessors
    }

    /// Whether [`Gpu::grouped_products`] takes matrices of `kind`.
    pub(crate) fn groups(&self, kind: GgmlType) -> bool {
        self.int8_kernels(kind, 2)
            .is_some_and(|kernels| kernels.tiles.is_some())
    }

    /// The int8 kernels for `tokens` tokens of a matrix of `kind` with `cols` columns, which the
    /// kernels take 128 a step.
    fn int8_for(&self, kind: GgmlType, tokens: usize, cols: usize) -> Option<&Int8Kernels> {
        self.int8_kernels(kind, tokens)
            .filter(|_| cols.is_multiple_of(128))
    }

    /// Whether the GPU multiplies `tokens` tokens with a matrix of `kind` with `cols` columns in
    /// int8.
    #[cfg(test)]
    pub(crate) fn multiplies_in_int8(&self, kind: GgmlType, tokens: usize, cols: usize) -> bool {
        self.int8_for(kind, tokens, cols).is_some()
    }

    /// Each `cols`-wide token of `x` as an int8 row: its values, then a scale and a sum of each
    /// group of them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn rounded_to_int8(
        &self,
        x: &CudaSlice<f32>,
        cols: usize,
    ) -> Result<Buffer<u8>, GpuError> {
        let tokens = x.len() / cols;
        // SAFETY: the rounding below writes every byte before anything reads them.
        let mut rounded = unsafe { self.unwritten::<u8>(tokens * int8_row_bytes(cols)) }?;
        self.round_to_int8(&x.slice(..), cols, &mut rounded.slice_mut(..))?;
        Ok(rounded)
    }

    /// Rounds the tokens of `x`, each `cols` floats, into their int8 rows at the start of
    /// `rounded`, as [`Gpu::rounded_to_int8`] gives them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn round_to_int8(
        &self,
        x: &CudaView<f32>,
        cols: usize,
        rounded: &mut CudaViewMut<u8>,
    ) -> Result<(), GpuError> {
        let tokens = x.len() / cols;
        assert!(
            rounded.len() >= tokens * int8_row_bytes(cols),
            "an int8 row per token"
        );
        if tokens == 0 {
            return Ok(());
        }
        let too_large = || GpuError::TooLarge { rows: 0, cols };
        let groups = u32::try_from(cols / INT8_GROUP).map_err(|_| too_large())?;
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let config = LaunchConfig {
            grid_dim: (count, groups.div_ceil(INT8_THREADS / 32), 1),
            block_dim: (INT8_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let cols = i32::try_from(cols).map_err(|_| too_large())?;
        let mut launch = self.stream.launch_builder(&self.round_to_int8);
        launch.arg(rounded).arg(x).arg(&cols);
        self.timed(c"round_to_int8", x.len() * size_of::<f32>(), || {
            // SAFETY: the kernel reads `tokens` tokens of `cols` floats from `x` and writes each
            // token's int8 row to `rounded`, which holds `tokens` of them.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Sums the `parts` parts of `split`, each as long as `out`, into `out`, in order.
    fn sum_parts(
        &self,
        split: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        parts: u32,
    ) -> Result<(), GpuError> {
        let n = out.len();
        assert_eq!(split.len(), parts as usize * n, "whole parts");
        let too_large = || GpuError::TooLarge { rows: n, cols: 1 };
        let count = i32::try_from(n).map_err(|_| too_large())?;
        let config = LaunchConfig {
            grid_dim: (count.unsigned_abs().div_ceil(INT8_THREADS), 1, 1),
            block_dim: (INT8_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let parts = parts.cast_signed();
        let mut launch = self.stream.launch_builder(&self.sum_parts);
        launch.arg(split).arg(&mut *out).arg(&count).arg(&parts);
        self.timed(c"sum_parts", split.len() * size_of::<f32>(), || {
            // SAFETY: a thread reads one float of each part of `split` and writes one of `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of the int8 rows in
    /// `rounded`, or of the rows of it that `listed` names, into the same rows of `out`: a launch
    /// for each type of them and width of tile.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn grouped_products(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        rounded: &CudaSlice<u8>,
        listed: Option<&[u32]>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        // A tile takes as long for one token as for a whole tile of them.
        let few = |&(matrix, &(_, tokens)): &(&GpuMatrix, &(usize, usize))| {
            tokens <= spread::FEW && self.spreads(Sums::Whole, matrix, tokens)
        };
        let all = matrices.iter().copied().zip(spans);
        let (few, many): (Vec<_>, Vec<_>) = all.partition(few);
        if !few.is_empty() {
            let (matrices, spans): (Vec<_>, Vec<_>) = few.into_iter().unzip();
            let row = |token: usize| listed.map_or(token, |listed| listed[token] as usize);
            let out = &mut out.slice_mut(..);
            self.spread_products(Sums::Whole, &matrices, (&spans, 1), row, rounded, out)?;
        }
        let (matrices, spans): (Vec<_>, Vec<_>) = many.into_iter().unzip();
        self.grouped_with(&matrices, &spans, rounded, listed, out, |kind| {
            if let Some(whole) = self.whole_kernel(kind) {
                return GroupedKernels {
                    kernels: [&whole.grouped, &whole.grouped],
                    wide: WHOLE_TOKENS,
                    rows: INT8_ROWS,
                    threads: INT8_THREADS,
                    shared: WHOLE_SHARED,
                };
            }
            let tiles = (self.int8_kernels(kind, 2))
                .and_then(|kernels| kernels.tiles.as_ref())
                .expect("an int8 kernel for each expert");
            GroupedKernels {
                kernels: [&tiles.grouped_wide, &tiles.grouped],
                wide: INT8_WIDE as usize,
                rows: INT8_ROWS,
                threads: INT8_THREADS,
                shared: 0,
            }
        })
    }

    /// Whether [`Gpu::few_grouped_products`] takes `matrix` and spans of `tokens` tokens.
    pub(crate) fn takes_few(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        tokens <= FEW_TOKENS && self.int8_for(matrix.kind, 1, matrix.cols()).is_some()
    }

    /// [`Gpu::grouped_products`] for spans of up to [`FEW_TOKENS`] tokens, quickest where most
    /// matrices read one: each token's products are the floats it gives alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a span holds more tokens, or the GPU does not multiply a matrix in int8.
    pub(crate) fn few_grouped_products(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        rounded: &CudaSlice<u8>,
        listed: Option<&[u32]>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            (matrices.iter().zip(spans)).all(|(m, &(_, tokens))| self.takes_few(m, tokens)),
            "int8 matrices that read a few tokens each"
        );
        let tokens = spans.iter().map(|&(_, tokens)| tokens).sum();
        if matrices
            .iter()
            .all(|m| self.spreads(Sums::Single, m, tokens))
        {
            let row = |token: usize| listed.map_or(token, |listed| listed[token] as usize);
            let out = &mut out.slice_mut(..);
            return self.spread_products(Sums::Single, matrices, (spans, 1), row, rounded, out);
        }
        let cols = matrices.first().map_or(0, |matrix| matrix.cols());
        self.grouped_with(matrices, spans, rounded, listed, out, |kind| {
            let kernels = self.int8_for(kind, 1, cols).expect("checked above");
            GroupedKernels {
                kernels: [&kernels.spans_few; 2],
                wide: FEW_TOKENS,
                rows: single_block_rows(kind, cols),
                threads: single_int8_rows(kind) * 32,
                shared: 0,
            }
        })
    }

    /// Whether [`Gpu::few_int8_products`] takes `matrices` and `tokens` tokens: as many as
    /// [`Gpu::multiplies_singles`] takes, and up to [`FEW_TOKENS`].
    pub(crate) fn multiplies_few(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        (1..=FEW_TOKENS).contains(&tokens) && self.multiplies_singles(matrices)
    }

    /// Whether [`Gpu::single_int8_products`] takes `matrices`: of one type and shape, which the GPU
    /// multiplies a single token with in int8, and up to [`MOST_MATRICES`] or ones that spread.
    pub(crate) fn multiplies_singles(&self, matrices: &[&GpuMatrix]) -> bool {
        let Some(first) = matrices.first() else {
            return false;
        };
        let alike =
            |m: &&GpuMatrix| (m.kind, m.rows, m.cols) == (first.kind, first.rows, first.cols);
        (matrices.len() <= MOST_MATRICES || self.spreads(Sums::Single, first, 1))
            && self.int8_for(first.kind, 1, first.cols()).is_some()
            && matrices.iter().all(alike)
    }

    /// Multiplies each of `matrices` with an int8 row of `rounded`, `stride` bytes after the row of
    /// the matrix before, into its rows of `out`, a matrix's after another's: one launch.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::multiplies_singles`] refuses `matrices`, `rounded` does not hold their rows, or
    /// `out` does not hold their products.
    pub(crate) fn single_int8_products(
        &self,
        matrices: &[&GpuMatrix],
        rounded: &CudaSlice<u8>,
        stride: usize,
        out: &mut CudaViewMut<f32>,
    ) -> Result<(), GpuError> {
        self.few_int8_products(matrices, rounded, stride, 1, out)
    }

    /// As [`Gpu::single_int8_products`] for `tokens` tokens, up to [`FEW_TOKENS`]: a token's int8
    /// rows, one for each of `matrices`, after another's, and its products alike in `out`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Gpu::single_int8_products`], and when `tokens` is none or past [`FEW_TOKENS`].
    pub(crate) fn few_int8_products(
        &self,
        matrices: &[&GpuMatrix],
        rounded: &CudaSlice<u8>,
        stride: usize,
        tokens: usize,
        out: &mut CudaViewMut<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            self.multiplies_few(matrices, tokens),
            "int8 matrices of one type and shape, and a few tokens"
        );
        let first = matrices[0];
        let (rows, cols) = (first.rows(), first.cols());
        let last = (tokens * matrices.len() - 1) * stride;
        assert!(
            rounded.len() >= last + int8_row_bytes(cols),
            "an int8 row for each matrix and token"
        );
        let products = tokens * matrices.len() * rows;
        assert_eq!(out.len(), products, "the matrices' rows for each token");
        let row_bytes = int8_row_bytes(cols);
        if stride.is_multiple_of(row_bytes) && self.spreads(Sums::Single, first, tokens) {
            let count = matrices.len();
            let spans: Vec<(usize, usize)> = (0..count).map(|m| (m, tokens)).collect();
            let (spans, row) = ((&spans[..], count), |product| product * stride / row_bytes);
            return self.spread_products(Sums::Single, matrices, spans, row, rounded, out);
        }
        assert!(matrices.len() <= MOST_MATRICES, "a launch's matrices");
        let mut addresses = Matrices {
            at: [0; MOST_MATRICES],
        };
        let mut read = Vec::with_capacity(matrices.len());
        for (matrix, at) in matrices.iter().zip(&mut addresses.at) {
            let (base, sync) = matrix.memory.device_ptr(&self.stream);
            *at = base + matrix.at.start as u64;
            read.push(sync);
        }
        let kernels = (self.int8_for(first.kind, 1, cols)).expect("checked above");
        let (name, function) = if tokens == 1 {
            &kernels.grouped_single
        } else {
            &kernels.grouped_few
        };
        let block_rows = single_int8_rows(first.kind);
        let config = LaunchConfig {
            grid_dim: (
                single_blocks(first.kind, rows, cols),
                u32::try_from(matrices.len()).expect("at most MOST_MATRICES"),
                1,
            ),
            block_dim: (block_rows * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let stride = i32::try_from(stride).expect("a row's bytes fit in i32");
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = self.stream.launch_builder(function);
        launch
            .arg(&addresses)
            .arg(rounded)
            .arg(out)
            .arg(&first.rows)
            .arg(&first.cols)
            .arg(&stride);
        if tokens > 1 {
            launch.arg(&count);
        }
        let bytes = matrices.iter().map(|m| m.at.len()).sum();
        self.timed(name, bytes, || {
            // SAFETY: each block reads its matrix, `rows` rows of `cols` values of their type, and
            // each token's int8 row of `rounded` for it, and writes its rows of that matrix's
            // products for each token in `out`, which holds `rows` floats a matrix and token.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(read);
        Ok(())
    }

    /// Whether [`Gpu::one_row_int8_products`] takes `matrices` and `tokens` tokens: up to
    /// [`MOST_MATRICES`] of one type and width that the GPU multiplies a single token with in
    /// int8, and up to [`FEW_TOKENS`].
    pub(crate) fn multiplies_one_row(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        let Some(first) = matrices.first() else {
            return false;
        };
        (1..=FEW_TOKENS).contains(&tokens)
            && matrices.len() <= MOST_MATRICES
            && self.int8_for(first.kind, 1, first.cols()).is_some()
            && (matrices.iter()).all(|m| (m.kind, m.cols) == (first.kind, first.cols))
    }

    /// Multiplies each of `matrices` with the `tokens` int8 rows of `rounded`, up to
    /// [`FEW_TOKENS`], into its own of `outs`, a token's products after another's: one launch.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::multiplies_one_row`] refuses `matrices`, `rounded` does not hold their rows, or
    /// an output does not hold its matrix's products.
    pub(crate) fn one_row_int8_products(
        &self,
        matrices: &[&GpuMatrix],
        rounded: &CudaSlice<u8>,
        tokens: usize,
        outs: &mut [&mut CudaSlice<f32>],
    ) -> Result<(), GpuError> {
        assert!(
            self.multiplies_one_row(matrices, tokens),
            "int8 matrices of one type and width, and a few tokens"
        );
        assert_eq!(matrices.len(), outs.len(), "an output for each matrix");
        let first = matrices[0];
        let cols = first.cols();
        assert!(
            rounded.len() >= tokens * int8_row_bytes(cols),
            "an int8 row a token"
        );
        let mut table = OneRow {
            at: [0; MOST_MATRICES],
            out: [0; MOST_MATRICES],
            rows: [0; MOST_MATRICES],
            first: [i32::MAX; MOST_MATRICES],
        };
        let mut blocks = 0;
        let mut held = Vec::with_capacity(2 * matrices.len());
        for (m, (matrix, out)) in matrices.iter().zip(outs.iter_mut()).enumerate() {
            assert_eq!(out.len(), tokens * matrix.rows(), "the matrix's products");
            let (base, read) = matrix.memory.device_ptr(&self.stream);
            let (at, written) = out.device_ptr_mut(&self.stream);
            table.at[m] = base + matrix.at.start as u64;
            table.out[m] = at;
            table.rows[m] = matrix.rows;
            table.first[m] = i32::try_from(blocks).expect("blocks fit in i32");
            blocks += single_blocks(matrix.kind, matrix.rows(), cols);
            held.extend([read, written]);
        }
        let kernels = (self.int8_for(first.kind, 1, cols)).expect("checked above");
        let (name, function) = if tokens == 1 {
            &kernels.one_row
        } else {
            &kernels.one_row_few
        };
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (single_int8_rows(first.kind) * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = self.stream.launch_builder(function);
        launch.arg(&table).arg(rounded).arg(&first.cols);
        if tokens > 1 {
            launch.arg(&count);
        }
        let bytes = matrices.iter().map(|m| m.at.len()).sum();
        self.timed(name, bytes, || {
            // SAFETY: each block reads its matrix, `rows` rows of `cols` values of their type, and
            // the tokens' int8 rows of `rounded`, and writes its rows of its matrix's output for
            // each token, which holds the matrix's rows a token.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(held);
        Ok(())
    }

    /// The table of `matrices`, of one type and shape that the GPU multiplies a single token with in
    /// int8, for [`Gpu::picked_int8_products`] to pick among on the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the table.
    ///
    /// # Panics
    ///
    /// When `matrices` is empty, or not of one such type and shape.
    pub(crate) fn matrix_table(&self, matrices: &[&GpuMatrix]) -> Result<MatrixTable, GpuError> {
        let first = matrices.first().expect("a matrix for the table");
        let alike =
            |m: &&GpuMatrix| (m.kind, m.rows, m.cols) == (first.kind, first.rows, first.cols);
        assert!(
            self.int8_for(first.kind, 1, first.cols()).is_some() && matrices.iter().all(alike),
            "int8 matrices of one type and shape"
        );
        let addresses: Vec<u64> = (matrices.iter())
            .map(|matrix| matrix.memory.device_ptr(&self.stream).0 + matrix.at.start as u64)
            .collect();
        Ok(MatrixTable {
            addresses: self.upload(&addresses)?,
            kind: first.kind,
            rows: first.rows,
            cols: first.cols,
            bytes: first.at.len(),
            held: matrices.iter().map(|m| Arc::clone(&m.memory)).collect(),
        })
    }

    /// Multiplies the matrix of `table` that each of `picks` names with an int8 row of `rounded`,
    /// each `per_row` picks in turn reading the row `stride` bytes after the row before, into its
    /// rows of `out`, a pick's after another's: one launch. The picks name matrices in each of
    /// `runs` equal runs of `table` in turn, a run's products after the run's before.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `picks` is empty, `table` is not `runs` equal runs, `rounded` does not hold the picks'
    /// rows, or `out` does not hold their products.
    pub(crate) fn picked_int8_products(
        &self,
        table: &MatrixTable,
        picks: &CudaSlice<u32>,
        rounded: &CudaSlice<u8>,
        (stride, per_row): (usize, usize),
        runs: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let count = picks.len();
        let matrices = table.addresses.len();
        assert!(
            runs > 0 && matrices.is_multiple_of(runs),
            "{runs} equal runs of {matrices} matrices"
        );
        let (rows, cols) = (
            table.rows.unsigned_abs(),
            table.cols.unsigned_abs() as usize,
        );
        assert!(
            count > 0
                && per_row > 0
                && rounded.len() >= (count - 1) / per_row * stride + int8_row_bytes(cols),
            "an int8 row for each pick"
        );
        assert_eq!(out.len(), runs * count * rows as usize, "the picks' rows");
        let kernels = (self.int8_for(table.kind, 1, cols)).expect("checked by the table");
        let (name, function) = &kernels.picked_single;
        let block_rows = single_int8_rows(table.kind);
        let config = LaunchConfig {
            grid_dim: (
                single_blocks(table.kind, rows as usize, cols),
                u32::try_from(runs * count).expect("picks fit in u32"),
                1,
            ),
            block_dim: (block_rows * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let stride = i32::try_from(stride).expect("a row's bytes fit in i32");
        let [per_row, count_arg, span] =
            [per_row, count, matrices / runs].map(|n| i32::try_from(n).expect("fits in i32"));
        let mut launch = self.stream.launch_builder(function);
        launch
            .arg(&*table.addresses)
            .arg(picks)
            .arg(rounded)
            .arg(out)
            .arg(&table.rows)
            .arg(&table.cols)
            .arg(&stride)
            .arg(&per_row)
            .arg(&count_arg)
            .arg(&span);
        self.timed(name, runs * count * table.bytes, || {
            // SAFETY: each block reads the matrix its pick names in its run, held by the table, `rows`
            // rows of `cols` values of their type, and its int8 row of `rounded`, and writes its
            // pick's `rows` floats of `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The kernel of [`WHOLE_KERNELS`] that [`Gpu::grouped_products`] takes for matrices of `kind`.
    fn whole_kernel(&self, kind: GgmlType) -> Option<&WholeKernel> {
        self.whole_kernels.iter().find(|kernel| kernel.kind == kind)
    }

    /// Whether [`Gpu::grouped_half_products`] takes matrices of `kind`, and then outruns
    /// [`Gpu::grouped_products`] on them.
    pub(crate) fn halves(&self, kind: GgmlType) -> bool {
        self.half_kernels.iter().any(|k| k.kind == kind)
    }

    /// The tokens of `x`, each `cols` values, as the grouped kernels read them, in f16 where
    /// `half`, in a buffer for `capacity` tokens that those of `x` start.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn token_rows(
        &self,
        x: &CudaView<f32>,
        cols: usize,
        capacity: usize,
        half: bool,
    ) -> Result<TokenRows<'static>, GpuError> {
        if half {
            Ok(TokenRows::Half(self.halved(x, capacity * cols)?))
        } else {
            // SAFETY: the rounding writes the rows of `x`'s tokens; only those are read.
            let mut rows = unsafe { self.unwritten::<u8>(capacity * int8_row_bytes(cols)) }?;
            self.round_to_int8(x, cols, &mut rows.slice_mut(..))?;
            Ok(TokenRows::Int8(Int8Rows::Own(rows)))
        }
    }

    /// [`Gpu::grouped_products`] or [`Gpu::grouped_half_products`], as `x` holds the rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn grouped(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &TokenRows,
        listed: Option<&[u32]>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        match x {
            TokenRows::Int8(rounded) => {
                self.grouped_products(matrices, spans, rounded, listed, out)
            }
            TokenRows::Half(half) => self.grouped_half_products(matrices, spans, half, listed, out),
        }
    }

    /// Each value of `x` as an f16, at the start of a buffer of `len`.
    pub(crate) fn halved(&self, x: &CudaView<f32>, len: usize) -> Result<Buffer<f16>, GpuError> {
        // SAFETY: the conversion writes the values of `x`; only those are read.
        let mut half = unsafe { self.unwritten::<f16>(len) }?;
        self.halve(x, &mut half.slice_mut(..))?;
        Ok(half)
    }

    /// Whether `matrix` multiplies `tokens` tokens from their int8 rows.
    pub(crate) fn takes_int8(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        let (kind, cols) = (matrix.kind, matrix.cols());
        self.decode_half_for(kind, tokens, cols).is_none()
            && self.int8_for(kind, tokens, cols).is_some()
    }

    /// The kernel that decodes matrices of `kind` with `cols` columns to f16 for `tokens` tokens,
    /// where that outruns the int8 kernels.
    fn decode_half_for(&self, kind: GgmlType, tokens: usize, cols: usize) -> Option<&Kernel> {
        let fits = tokens >= HALF_GEMM_FROM && cols.is_multiple_of(64);
        let kernel = || self.decode_half_kernels.iter().find(|k| k.kind == kind);
        fits.then(kernel).flatten()
    }

    /// Writes each value of `x` as an f16 to the start of `half`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `half` is shorter than `x`.
    pub(crate) fn halve(
        &self,
        x: &CudaView<f32>,
        half: &mut CudaViewMut<f16>,
    ) -> Result<(), GpuError> {
        assert!(half.len() >= x.len(), "an f16 per value");
        let len = x.len();
        if len == 0 {
            return Ok(());
        }
        let blocks = len.div_ceil(8).div_ceil(HALF_THREADS as usize);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.to_half);
        launch.arg(half).arg(x).arg(&len);
        self.timed(c"to_half", len * size_of::<f32>(), || {
            // SAFETY: the kernel reads `len` floats from `x` and writes `len` f16 to `half`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// A matrix of the rows of `matrix` that `rows` names, in the list's order, in memory of its
    /// own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    ///
    /// # Panics
    ///
    /// When the list is empty or names a row `matrix` does not have.
    pub fn gathered_rows(&self, matrix: &GpuMatrix, rows: &[u32]) -> Result<GpuMatrix, GpuError> {
        let held = matrix.rows();
        assert!(!rows.is_empty(), "a row");
        assert!(rows.iter().all(|&row| (row as usize) < held), "rows it has");
        let width = matrix.at.len() / held;
        let listed = self.upload(rows)?;
        let len = rows.len() * width;
        let mut to = self.stream.alloc_zeros::<u8>(len)?;
        let blocks = len.div_ceil(HALF_THREADS as usize);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let [count, width_arg] =
            [rows.len(), width].map(|n| i32::try_from(n).expect("fits in i32"));
        let from = matrix.bytes();
        let mut launch = self.stream.launch_builder(&self.gather_row_bytes);
        launch
            .arg(&from)
            .arg(&*listed)
            .arg(&mut to)
            .arg(&count)
            .arg(&width_arg);
        self.timed(c"gather_row_bytes", len, || {
            // SAFETY: a thread copies a byte of a listed row, each a row of `matrix`, into `to`,
            // which holds a row a name.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        let rows = i32::try_from(rows.len()).map_err(|_| GpuError::TooLarge {
            rows: rows.len(),
            cols: matrix.cols(),
        })?;
        Ok(GpuMatrix {
            kind: matrix.kind,
            rows,
            cols: matrix.cols,
            at: 0..len,
            memory: Arc::new(to),
            column_parts: 1,
        })
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of the f16 rows in `x`, or
    /// of the rows of it that `listed` names, into the same rows of `out`, as
    /// [`Gpu::grouped_products`] does with int8 rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn grouped_half_products(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &CudaSlice<f16>,
        listed: Option<&[u32]>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        self.grouped_with(matrices, spans, x, listed, out, |kind| {
            let kernels = (self.half_kernels.iter())
                .find(|kernels| kernels.kind == kind)
                .expect("an f16 kernel for each expert");
            GroupedKernels {
                kernels: [&kernels.grouped_wide, &kernels.grouped],
                wide: INT8_WIDE as usize,
                rows: INT8_ROWS,
                threads: INT8_THREADS,
                shared: 0,
            }
        })
    }

    /// Launches `kernels(kind)` for each type of `matrices` over their spans of the tokens' rows in
    /// `x`.
    fn grouped_with<'a, T: DeviceRepr>(
        &'a self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &CudaSlice<T>,
        listed: Option<&[u32]>,
        out: &mut CudaSlice<f32>,
        kernels: impl Fn(GgmlType) -> GroupedKernels<'a>,
    ) -> Result<(), GpuError> {
        use cudarc::driver::DevicePtr;
        // The kernels read row `i` of `x` for token `i` without a list.
        let unlisted = 0_u64;
        let Some(first) = matrices.first() else {
            return Ok(());
        };
        let listed = listed.map(|listed| self.upload(listed)).transpose()?;
        let (rows, cols) = (first.rows, first.cols);
        let mut kinds: Vec<GgmlType> = Vec::new();
        for matrix in matrices {
            if !kinds.contains(&matrix.kind) {
                kinds.push(matrix.kind);
            }
        }
        for kind in kinds {
            let GroupedKernels {
                kernels: [wide, narrow],
                wide: wide_tokens,
                rows: block_rows,
                threads,
                shared: shared_mem_bytes,
            } = kernels(kind);
            let mut pointers = Vec::new();
            let mut syncs = Vec::new();
            let (mut tiles, mut wide_tiles): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
            for (matrix, &(first_token, count)) in matrices.iter().zip(spans) {
                if matrix.kind != kind || count == 0 {
                    continue;
                }
                assert_eq!(
                    (matrix.rows, matrix.cols),
                    (rows, cols),
                    "matrices of one shape"
                );
                let (base, sync) = matrix.memory.device_ptr(&self.stream);
                let index = i32::try_from(pointers.len()).expect("matrices fit in i32");
                pointers.push(base + matrix.at.start as u64);
                syncs.push(sync);
                // A wide tile decodes the matrix once for more tokens.
                let (step, into) = if count > INT8_NARROW as usize {
                    (wide_tokens, &mut wide_tiles)
                } else {
                    (INT8_NARROW as usize, &mut tiles)
                };
                for start in (0..count).step_by(step) {
                    let take = (count - start).min(step);
                    let at = i32::try_from(first_token + start).expect("tokens fit in i32");
                    into.extend([index, at, i32::try_from(take).expect("a tile fits in i32")]);
                }
            }
            let pointers = self.upload(&pointers)?;
            for (tiles, (name, function)) in [(wide_tiles, wide), (tiles, narrow)] {
                if tiles.is_empty() {
                    continue;
                }
                let tiles = self.upload(&tiles)?;
                let config = LaunchConfig {
                    grid_dim: (
                        rows.unsigned_abs().div_ceil(block_rows),
                        u32::try_from(tiles.len() / 3).expect("tiles fit in u32"),
                        1,
                    ),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes,
                };
                let mut launch = self.stream.launch_builder(function);
                launch.arg(&pointers).arg(&tiles).arg(x);
                match &listed {
                    Some(listed) => launch.arg(&**listed),
                    None => launch.arg(&unlisted),
                };
                launch.arg(&mut *out).arg(&rows).arg(&cols);
                self.timed(name, 0, || {
                    // SAFETY: each tile reads its matrix, `rows` rows of `cols` values, and its tokens'
                    // rows of `x`, which `listed` names within it, and writes those tokens' `rows`
                    // outputs to `out`.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })?;
            }
            drop(syncs);
        }
        Ok(())
    }

    /// The memory still free on the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn free(&self) -> Result<Bytes, GpuError> {
        let (free, _) = self.stream.context().mem_get_info()?;
        Ok(Bytes(free))
    }

    /// The GPU's memory: what is still free, and all there is. A thread in a CUDA context stays in
    /// it, as its work on another GPU counts on.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn memory(&self) -> Result<Memory, GpuError> {
        let before = result::ctx::get_current()?;
        let told = self.stream.context().mem_get_info();
        if let Some(before) = before {
            // SAFETY: the context was current when the call began, and nothing has ended it since.
            unsafe { result::ctx::set_current(before) }?;
        }
        let (free, total) = told?;
        Ok(Memory {
            free: Bytes(free),
            total: Bytes(total),
        })
    }

    /// The number CUDA gives the GPU.
    #[must_use]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// The GPU's name, as CUDA gives it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn name(&self) -> Result<String, GpuError> {
        Ok(self.stream.context().name()?)
    }

    /// The ordinal of the GPU with the most memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] without a GPU, [`GpuError::Driver`] when CUDA cannot list them.
    pub fn roomiest() -> Result<usize, GpuError> {
        result::init()?;
        let mut roomiest = None;
        for (index, ordinal) in (0..result::device::get_count()?).enumerate() {
            let device = result::device::get(ordinal)?;
            // SAFETY: `device` is a device handle CUDA just gave out.
            let memory = unsafe { result::device::total_mem(device) }?;
            if roomiest.is_none_or(|(most, _)| memory > most) {
                roomiest = Some((memory, index));
            }
        }
        let (_, index) = roomiest.ok_or(GpuError::NoDevice)?;
        Ok(index)
    }

    /// The ordinal of the roomiest GPU of each architecture the machine has, the roomiest of all
    /// first, for the tests to run each architecture's module.
    #[cfg(test)]
    pub(crate) fn roomiest_of_each_architecture() -> Result<Vec<usize>, GpuError> {
        result::init()?;
        let mut roomiest: Vec<(Architecture, usize, usize)> = Vec::new();
        for (index, ordinal) in (0..result::device::get_count()?).enumerate() {
            let device = result::device::get(ordinal)?;
            let capability = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR;
            // SAFETY: `device` is a device handle CUDA just gave out.
            let (memory, major) = unsafe {
                let memory = result::device::total_mem(device)?;
                (memory, result::device::get_attribute(device, capability)?)
            };
            let architecture = Architecture::of(major);
            match roomiest.iter_mut().find(|(of, ..)| *of == architecture) {
                Some(most) if memory <= most.1 => {}
                Some(most) => *most = (architecture, memory, index),
                None => roomiest.push((architecture, memory, index)),
            }
        }
        roomiest.sort_by_key(|&(_, memory, _)| std::cmp::Reverse(memory));
        Ok(roomiest.into_iter().map(|(.., index)| index).collect())
    }

    /// Copies `values` into GPU memory, once the work queued before is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload<T: DeviceRepr>(&self, values: &[T]) -> Result<Buffer<T>, GpuError> {
        self.copied(values)
    }

    /// Copies the `len` values `fill` writes into GPU memory, once the work queued before is done:
    /// `fill` writes them into page-locked memory, which the GPU copies from at full speed; values
    /// of up to [`INLINE_FILLED`] bytes go over in pieces, past the copy engine's queue.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload_filled(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        if len * size_of::<f32>() <= INLINE_FILLED {
            let mut values = vec![0.0; len];
            fill(&mut values);
            return self.upload(&values);
        }
        self.filled_on(&self.stream, &self.timing, &self.filled, len, fill)
    }

    /// [`Gpu::upload_filled`] among the copies of matrices, ahead of those queued after; the work
    /// that reads the values waits for their copy. While [`Gpu::untracked`], on the work's queue.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn copy_filled(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        // Unsynced, the work would read the values before their copy is done.
        if !self.copies.context().is_managing_stream_synchronization() {
            return self.upload_filled(len, fill);
        }
        self.filled_on(
            &self.copies,
            &self.copy_timing,
            &self.copies_filled,
            len,
            fill,
        )
    }

    /// The `len` values `fill` writes into the page-locked memory of `filled`, copied into memory
    /// of `stream` on it, timed in `timing`.
    fn filled_on(
        &self,
        stream: &Arc<CudaStream>,
        timing: &Mutex<Timing>,
        filled: &Mutex<Filled>,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        let mut filled = filled.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(copied) = filled.copied.take() {
            copied.synchronize()?;
        }
        let Filled { memory, copied } = &mut *filled;
        let memory = match memory {
            Some(memory) if memory.len() >= len => memory,
            kept => {
                *kept = None;
                // Cached, as `fill` may read what it writes.
                let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
                let context = self.stream.context();
                // SAFETY: `fill` writes the values before the GPU copies them.
                kept.insert(unsafe { context.alloc_pinned_with_flags(len.max(1), flags) }?)
            }
        };
        let values = &mut memory.as_mut_slice()?[..len];
        fill(values);
        // SAFETY: the copy below writes every value before any work can read one.
        let mut copy = unsafe { self.alloc_on(stream, len) }?;
        timed_on(timing, stream, c"upload", size_of_val(values), || {
            Ok(stream.memcpy_htod(&*values, &mut *copy)?)
        })?;
        *copied = Some(stream.record_event(STAGED)?);
        Ok(copy)
    }

    /// Copies `values` into `to` from index `at` on, once the work queued before is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take the values.
    ///
    /// # Panics
    ///
    /// When the values run past the end of `to`.
    pub fn upload_at<T: DeviceRepr>(
        &self,
        values: &[T],
        to: &mut CudaSlice<T>,
        at: usize,
    ) -> Result<(), GpuError> {
        let mut place = to.slice_mut(at..at + values.len());
        self.timed(c"upload", size_of_val(values), || {
            Ok(self.stream.memcpy_htod(values, &mut place)?)
        })
    }

    /// `len` values in GPU memory, as they happen to be.
    ///
    /// # Safety
    ///
    /// The work queued next writes each value before any work reads it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub(crate) unsafe fn unwritten<T: DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        // SAFETY: the caller writes each value before reading it.
        let memory = unsafe { self.alloc_on(&self.stream, len) }?;
        // Tests read a value left unwritten as NaN.
        #[cfg(test)]
        let memory = self.all_ones(memory)?;
        Ok(memory)
    }

    /// `len` values in memory of `stream`, as they happen to be: memory freed earlier in a single
    /// token's pass, else fresh.
    ///
    /// # Safety
    ///
    /// The work queued next writes each value before any work reads it.
    unsafe fn alloc_on<T: DeviceRepr>(
        &self,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let bytes = Bytes(len * size_of::<T>());
        let kept = (self.spare.lock().unwrap_or_else(PoisonError::into_inner)).take(stream, bytes);
        // SAFETY: the caller writes each value before reading it.
        unsafe { self.alloc_or(kept, stream, len) }
    }

    /// `len` values in the memory `kept`, else in fresh memory of `stream`, as they happen to be.
    ///
    /// # Safety
    ///
    /// `kept` is of as many values, and the work queued next writes each before any work reads it.
    unsafe fn alloc_or<T: DeviceRepr>(
        &self,
        kept: Option<sys::CUdeviceptr>,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let slice = match kept {
            // SAFETY: the memory is `len` values of the stream's, after the work that used it.
            Some(at) => unsafe { stream.upgrade_device_ptr(at, len) },
            None if self.is_capturing() => {
                // SAFETY: the caller writes each value before reading it.
                let slice = unsafe { self.capture.allocating.alloc::<T>(len) }?;
                self.capture.allocating.synchronize()?;
                // SAFETY: the memory is `len` values, allocated before any work queued after.
                unsafe { stream.upgrade_device_ptr(slice.leak(), len) }
            }
            // SAFETY: the caller writes each value before reading it.
            None => retrying(
                || unsafe { stream.alloc(len) },
                || Ok(stream.synchronize()?),
                || self.hand_back(),
            )?,
        };
        Ok(self.buffer(slice))
    }

    /// `slice` as a buffer of this GPU.
    fn buffer<T>(&self, slice: CudaSlice<T>) -> Buffer<T> {
        Buffer {
            slice: ManuallyDrop::new(slice),
            spare: Arc::clone(&self.spare),
        }
    }

    /// `memory` with every bit set.
    #[cfg(test)]
    fn all_ones<T>(&self, mut memory: Buffer<T>) -> Result<Buffer<T>, GpuError> {
        let bytes = memory.num_bytes();
        {
            let (at, _written) = memory.device_ptr_mut(&self.stream);
            // SAFETY: the bytes lie within the allocation.
            unsafe { result::memset_d8_async(at, 0xFF, bytes, self.stream.cu_stream()) }?;
        }
        Ok(memory)
    }

    /// `len` zeros in GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn zeros(&self, len: usize) -> Result<Buffer<f32>, GpuError> {
        self.zeroed(len)
    }

    /// `len` zeroed values in GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn zeroed<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        // SAFETY: the zeroing writes every value.
        let mut zeros = unsafe { self.alloc_on(&self.stream, len) }?;
        self.timed(c"zero", len * size_of::<T>(), || {
            Ok(self.stream.memset_zeros(&mut *zeros)?)
        })?;
        Ok(zeros)
    }

    /// `len` zeroed values in GPU memory of their own pool, for a buffer that outlasts passes; a full
    /// GPU waits for the stream's work, then for the passes' pool to hand back its unused memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn lasting_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let bytes = len.max(1) * size_of::<T>();
        let at = retrying(
            || self.lasting_memory(bytes),
            || Ok(self.stream.synchronize()?),
            || self.hand_back(),
        )?;
        // SAFETY: `at` holds `len` values of the stream's, which the zeroing writes before any read.
        let mut zeros = unsafe { self.stream.upgrade_device_ptr::<T>(at, len) };
        self.timed(c"zero", bytes, || {
            Ok(self.stream.memset_zeros(&mut zeros)?)
        })?;
        Ok(self.buffer(zeros))
    }

    /// `bytes` of GPU memory from the pool of buffers that outlast passes.
    fn lasting_memory(&self, bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
        let mut at = 0;
        let capturing = self.is_capturing();
        let stream = if capturing {
            &self.capture.allocating
        } else {
            &self.stream
        };
        let queue = stream.cu_stream();
        // SAFETY: the driver writes the memory's address to `at`, for work queued on the stream.
        unsafe { sys::cuMemAllocFromPoolAsync(&raw mut at, bytes, self.lasting.0, queue) }
            .result()?;
        if capturing {
            stream.synchronize()?;
        }
        Ok(at)
    }

    /// Hands the memory the passes' pool holds unused back to the GPU, once all its streams' work,
    /// frees included, is done.
    fn hand_back(&self) -> Result<(), GpuError> {
        self.free_spare();
        self.wait_for_streams()?;
        let mut pool = ptr::null_mut();
        let device = self.stream.context().cu_device();
        // SAFETY: the driver writes the device's pool to `pool`.
        unsafe { sys::cuDeviceGetDefaultMemPool(&raw mut pool, device) }.result()?;
        // SAFETY: trimming releases only memory no buffer holds.
        unsafe { sys::cuMemPoolTrimTo(pool, 0) }.result()?;
        Ok(())
    }

    /// Gives the memory of each dropped [`CopyMemory::lent`] back to the GPU, for passes to take,
    /// once the work that used it is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when work queued before fails.
    pub fn take_back(&self) -> Result<(), GpuError> {
        self.synchronize()?;
        // SAFETY: trimming releases only memory no copy holds.
        Ok(unsafe { sys::cuMemPoolTrimTo(self.lent.0, 0) }.result()?)
    }

    /// Copies `from` to the start of `to`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn copy_into<T>(
        &self,
        from: &CudaView<T>,
        to: &mut CudaViewMut<T>,
    ) -> Result<(), GpuError> {
        let bytes = from.len() * size_of::<T>();
        self.timed(c"copy", bytes, || Ok(self.stream.memcpy_dtod(from, to)?))
    }

    /// The values of `values` from `from` on, in a buffer of their own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn suffix<T: DeviceRepr>(
        &self,
        values: &CudaSlice<T>,
        from: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let values = values.slice(from..);
        // SAFETY: the copy writes every value.
        let mut copy = unsafe { self.alloc_on(&self.stream, values.len()) }?;
        let bytes = values.len() * size_of::<T>();
        self.timed(c"copy", bytes, || {
            Ok(self.stream.memcpy_dtod(&values, &mut *copy)?)
        })?;
        Ok(copy)
    }

    /// Waits for the work queued so far, then copies `values` out of GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    pub fn download<T: DeviceRepr>(&self, values: &CudaSlice<T>) -> Result<Vec<T>, GpuError> {
        self.download_first(values, values.len())
    }

    /// [`Gpu::download`] of the first `len` of `values`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    ///
    /// # Panics
    ///
    /// When `values` holds fewer than `len`.
    pub fn download_first<T: DeviceRepr>(
        &self,
        values: &CudaSlice<T>,
        len: usize,
    ) -> Result<Vec<T>, GpuError> {
        let (first, bytes) = (values.slice(..len), len * size_of::<T>());
        let values = self.timed(c"download", bytes, || Ok(self.stream.clone_dtoh(&first)?))?;
        self.report()?;
        Ok(values)
    }

    /// As [`Gpu::download`], `values` split into `rows` equal rows, each copied into its own
    /// vector.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a copy or any work queued before it fails.
    ///
    /// # Panics
    ///
    /// When `values` is not `rows` whole rows.
    pub fn download_rows<T: DeviceRepr>(
        &self,
        values: &CudaSlice<T>,
        rows: usize,
    ) -> Result<Vec<Vec<T>>, GpuError> {
        assert!(rows > 0 && values.len().is_multiple_of(rows), "whole rows");
        let n = values.len() / rows;
        let copied = self.timed(c"download", values.len() * size_of::<T>(), || {
            (0..rows)
                .map(|row| {
                    Ok(self
                        .stream
                        .clone_dtoh(&values.slice(row * n..(row + 1) * n))?)
                })
                .collect()
        })?;
        self.report()?;
        Ok(copied)
    }

    /// `len` values in GPU memory that outlasts passes, `values` first and zeros after them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    ///
    /// # Panics
    ///
    /// When `values` holds more than `len`.
    pub fn lasting_upload<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        values: &[T],
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let mut buffer = self.lasting_zeros(len)?;
        if !values.is_empty() {
            self.upload_at(values, &mut buffer, 0)?;
        }
        Ok(buffer)
    }

    /// Queues a copy of `values` to the host behind the work queued so far; the host waits for it
    /// alone, while the work queued after runs on.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the copy or lock memory for it.
    pub fn queue_download<T: DeviceRepr>(
        &self,
        values: &CudaSlice<T>,
    ) -> Result<Download<'_, T>, GpuError> {
        let bytes = values.len() * size_of::<T>();
        let mut memory = self.landing(bytes)?;
        let to = &mut memory.as_mut_slice()?[..bytes];
        self.timed(c"download", bytes, || {
            let (from, _read) = values.device_ptr(&self.stream);
            // SAFETY: `to` holds the values' bytes; the copy lands after this returns, as the
            // memory is page-locked, and the download holds it until the GPU reaches `done`.
            unsafe { result::memcpy_dtoh_async(to, from, self.stream.cu_stream()) }?;
            Ok(())
        })?;
        Ok(Download {
            gpu: self,
            memory: ManuallyDrop::new(memory),
            len: values.len(),
            done: self.landed()?,
            values: PhantomData,
        })
    }

    /// `len` values that the work `write` queues puts in host memory itself, from the address it is
    /// given on; the host waits for it alone, while the work queued after runs on.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot lock memory for the values, and `write`'s own
    /// errors.
    pub(crate) fn queue_written<T: DeviceRepr>(
        &self,
        len: usize,
        write: impl FnOnce(u64) -> Result<(), GpuError>,
    ) -> Result<Download<'_, T>, GpuError> {
        let mut memory = self.landing(len * size_of::<T>())?;
        // Kernels reach page-locked memory at its address on the host.
        write(memory.as_mut_ptr()?.expose_provenance() as u64)?;
        Ok(Download {
            gpu: self,
            memory: ManuallyDrop::new(memory),
            len,
            done: self.landed()?,
            values: PhantomData,
        })
    }

    /// An event the GPU reaches after the work queued so far; in a capture, the graph's own, which
    /// each launch records.
    fn landed(&self) -> Result<Arc<CudaEvent>, GpuError> {
        let mut capturing = self.capturing();
        let Some(held) = capturing.as_mut() else {
            return Ok(Arc::new(self.stream.record_event(LANDED)?));
        };
        let event = held.event(self.stream.context())?;
        let external = sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as u32;
        // SAFETY: both are live; recorded as a node of the graph, for the host to wait on.
        unsafe { sys::cuEventRecordWithFlags(event.cu_event(), self.stream.cu_stream(), external) }
            .result()?;
        Ok(event)
    }

    /// Page-locked memory for `bytes` bytes: an earlier download's, or locked anew.
    fn landing(&self, bytes: usize) -> Result<PinnedHostSlice<u8>, GpuError> {
        let mut landings = self.landings.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = landings.iter().position(|memory| memory.len() >= bytes) {
            return Ok(landings.swap_remove(at));
        }
        drop(landings);
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        // SAFETY: a download's copy writes its bytes before the host reads them.
        let memory = unsafe {
            (self.stream.context()).alloc_pinned_with_flags::<u8>(bytes.max(LANDING), flags)
        }?;
        Ok(memory)
    }

    /// Whether the GPU has a kernel that multiplies matrices of `kind`.
    #[must_use]
    pub fn multiplies(&self, kind: GgmlType) -> bool {
        self.matrix_kernel(kind).is_some()
    }

    /// GPU memory for `matrix`, zeroed until its bytes are copied in.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unsupported`] when no kernel reads the matrix's type, [`GpuError::TooLarge`]
    /// when its sizes exceed the kernels' integers, [`GpuError::Driver`] when the GPU cannot hold
    /// it.
    pub fn reserve(&self, matrix: &Matrix) -> Result<GpuMatrix, GpuError> {
        let (rows, cols) = self.shape(matrix)?;
        let len = matrix.bytes().len();
        Ok(GpuMatrix {
            kind: matrix.kind(),
            rows,
            cols,
            memory: Arc::new(self.stream.alloc_zeros(len)?),
            at: 0..len,
            column_parts: 1,
        })
    }

    /// A copy of `matrix` in fresh GPU memory, queued on the GPU's stream of copies, which runs
    /// beside its work.
    ///
    /// # Safety
    ///
    /// `matrix`'s bytes stay as they are until the GPU has done the copy: from page-locked memory
    /// the GPU copies after this returns.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub unsafe fn copy_matrix(&self, matrix: &Matrix) -> Result<GpuMatrix, GpuError> {
        let (rows, cols) = self.shape(matrix)?;
        let len = matrix.bytes().len();
        // SAFETY: the copy queued next writes every byte before any later work reads them.
        let mut bytes = retrying(
            || unsafe { self.copies.alloc::<u8>(len) },
            || self.synchronize(),
            || self.hand_back(),
        )?;
        timed_on(&self.copy_timing, &self.copies, c"upload", len, || {
            Ok(self.copies.memcpy_htod(matrix.bytes(), &mut bytes)?)
        })?;
        Ok(GpuMatrix {
            kind: matrix.kind(),
            rows,
            cols,
            memory: Arc::new(bytes),
            at: 0..len,
            column_parts: 1,
        })
    }

    /// Copies of `matrices`, each of which lies within one of `spans`, made by a copy of each span
    /// into `memory`, one after another, on the stream of copies.
    ///
    /// # Safety
    ///
    /// `spans` stay as they are until the GPU has done the copies: from page-locked memory the GPU
    /// copies after this returns.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    ///
    /// # Panics
    ///
    /// When a matrix's bytes lie outside every span.
    pub unsafe fn copy_within(
        &self,
        spans: &[&[u8]],
        matrices: &[Matrix],
        memory: &mut CopyMemory,
    ) -> Result<Vec<GpuMatrix>, GpuError> {
        let shapes = (matrices.iter())
            .map(|matrix| self.shape(matrix))
            .collect::<Result<Vec<_>, _>>()?;
        let mut starts = Vec::with_capacity(spans.len());
        let mut end = 0_usize;
        for span in spans {
            starts.push(end.next_multiple_of(SPAN_ALIGN));
            end = starts.last().expect("a start for each span") + span.len();
        }
        let place = |matrix: &Matrix| {
            let bytes = matrix.bytes().as_ptr_range();
            let (span, start) = (spans.iter().zip(&starts))
                .find(|(span, _)| span.as_ptr_range().contains(&bytes.start))
                .expect("a matrix within a span");
            let offset = bytes.start.addr() - span.as_ptr().addr();
            assert!(
                offset + matrix.bytes().len() <= span.len(),
                "a matrix within its span"
            );
            assert!(
                offset.is_multiple_of(MATRIX_ALIGN),
                "a matrix aligned within its span"
            );
            start + offset..start + offset + matrix.bytes().len()
        };
        let places: Vec<Range<usize>> = matrices.iter().map(place).collect();
        let fits = (memory.0.as_mut().and_then(Arc::get_mut)).is_some_and(|m| m.len() >= end);
        if !fits {
            // Let go of it first, so that memory held by nothing else goes back to the pool.
            memory.0 = None;
            // SAFETY: the copies queued next write every byte the matrices read.
            memory.0 = Some(Arc::new(unsafe { self.copies.alloc::<u8>(end.max(1)) }?));
        }
        let shared = memory.0.as_mut().expect("memory for the copies");
        let whole = Arc::get_mut(shared).expect("memory the copies hold alone");
        timed_on(&self.copy_timing, &self.copies, c"upload", end, || {
            for (span, &start) in spans.iter().zip(&starts) {
                let mut to = whole.slice_mut(start..start + span.len());
                self.copies.memcpy_htod(*span, &mut to)?;
            }
            Ok(())
        })?;
        let memory = Arc::clone(shared);
        Ok((matrices.iter().zip(shapes).zip(places))
            .map(|((matrix, (rows, cols)), at)| GpuMatrix {
                kind: matrix.kind(),
                rows,
                cols,
                memory: Arc::clone(&memory),
                at,
                column_parts: 1,
            })
            .collect())
    }

    /// A copy of `matrix` over the memory of `old`, which holds as many bytes, queued on the stream
    /// of copies once the work queued so far is done; work reads it once a [`Marker`] after it is
    /// reached.
    ///
    /// # Safety
    ///
    /// `matrix`'s bytes stay as they are until the GPU has done the copy: from page-locked memory
    /// the GPU copies after this returns.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    ///
    /// # Panics
    ///
    /// When `matrix` holds other than `old`'s count of bytes.
    pub unsafe fn copy_over(&self, matrix: &Matrix, old: GpuMatrix) -> Result<GpuMatrix, GpuError> {
        let (rows, cols) = self.shape(matrix)?;
        let bytes = matrix.bytes();
        assert_eq!(
            bytes.len(),
            old.at.len(),
            "the bytes of the matrix copied over"
        );
        self.copies.join(&self.stream)?;
        {
            let (memory, _read) = old.memory.device_ptr(&self.copies);
            let to = memory + old.at.start as u64;
            timed_on(
                &self.copy_timing,
                &self.copies,
                c"upload",
                bytes.len(),
                || {
                    // SAFETY: `old`'s memory holds the bytes from `to` on, which no work reads meanwhile.
                    Ok(unsafe { result::memcpy_htod_async(to, bytes, self.copies.cu_stream()) }?)
                },
            )?;
        }
        Ok(GpuMatrix {
            kind: matrix.kind(),
            rows,
            cols,
            memory: old.memory,
            at: old.at,
            column_parts: 1,
        })
    }

    /// Copies the bytes of `matrix` into `to`, host memory of as many bytes, on the stream of
    /// copies once the work queued so far is done.
    ///
    /// # Safety
    ///
    /// Nothing reads or writes `to` until the GPU has done the copy, and `matrix`'s memory stays
    /// until then.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unlocked`] when `to` is not page-locked for the GPUs, [`GpuError::Driver`] when
    /// the GPU cannot queue the copy.
    ///
    /// # Panics
    ///
    /// When `to` holds other than `matrix`'s count of bytes.
    pub unsafe fn copy_back(&self, matrix: &GpuMatrix, to: &[u8]) -> Result<(), GpuError> {
        assert_eq!(
            to.len(),
            matrix.at.len(),
            "the bytes of the matrix copied back"
        );
        // The driver writes locked memory itself, past the host's read-only view of the weights.
        if !self.is_locked(to) {
            return Err(GpuError::Unlocked);
        }
        self.copies.join(&self.stream)?;
        let (memory, _read) = matrix.memory.device_ptr(&self.copies);
        let from = memory + matrix.at.start as u64;
        timed_on(
            &self.copy_timing,
            &self.copies,
            c"download",
            to.len(),
            || {
                let at = to.as_ptr().cast_mut().cast();
                let stream = self.copies.cu_stream();
                // SAFETY: `to` is locked memory of its length, which the caller leaves alone meanwhile.
                Ok(unsafe { sys::cuMemcpyDtoHAsync_v2(at, from, to.len(), stream) }.result()?)
            },
        )
    }

    /// Stops cudarc syncing the queues of work and copies, and keeps the buffers freed meanwhile
    /// for the next allocations of their size, until the guard drops.
    ///
    /// # Safety
    ///
    /// While the guard lives, work reads a copy only once a [`Marker`] after it is reached, and the
    /// queue of copies writes only by [`Gpu::copy_over`].
    ///
    /// # Panics
    ///
    /// When another guard lives.
    #[must_use]
    pub unsafe fn untracked(&self) -> Untracked<'_> {
        let context = self.stream.context();
        assert!(context.is_event_tracking(), "one untracked guard at a time");
        // SAFETY: the caller syncs the queues meanwhile.
        unsafe { context.disable_event_tracking() };
        self.spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .open();
        Untracked(self)
    }

    /// Whether cudarc syncs the queues of work and copies, as it does outside [`Gpu::untracked`].
    #[must_use]
    pub fn tracks(&self) -> bool {
        self.stream.context().is_event_tracking()
    }

    /// Frees the memory kept from untracked passes, for a pass of many tokens to use.
    pub fn free_spare(&self) {
        self.spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free_all();
    }

    /// Makes the work queued next wait for the copies queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the wait.
    pub fn wait_for_copies(&self) -> Result<(), GpuError> {
        Ok(self.stream.join(&self.copies)?)
    }

    /// A marker after the copies queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub fn mark_copies(&self) -> Result<Marker, GpuError> {
        Ok(Marker(self.copies.record_event(STAGED)?))
    }

    /// `matrix`'s rows and columns as the kernels take them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unsupported`] when no kernel reads the matrix's type, [`GpuError::TooLarge`]
    /// when its sizes exceed the kernels' integers.
    fn shape(&self, matrix: &Matrix) -> Result<(i32, i32), GpuError> {
        let kind = matrix.kind();
        if !self.multiplies(kind) {
            return Err(GpuError::Unsupported(kind));
        }
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        Ok((
            i32::try_from(rows).map_err(|_| too_large())?,
            i32::try_from(cols).map_err(|_| too_large())?,
        ))
    }

    /// Copies `matrix` into GPU memory, its rows in the blocks they are stored in.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub fn matrix(&self, matrix: &Matrix) -> Result<GpuMatrix, GpuError> {
        let mut copy = self.reserve(matrix)?;
        self.staged(matrix.bytes(), &mut copy)?;
        Ok(copy)
    }

    /// Page-locks `bytes` for every GPU, so that each copies straight from them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the driver cannot lock them.
    pub fn lock(&self, bytes: &mut [u8]) -> Result<Locked, GpuError> {
        let context = Arc::clone(self.stream.context());
        context.bind_to_thread()?;
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE;
        // SAFETY: `bytes` is writable memory of the process, of the length the slice gives.
        unsafe { sys::cuMemHostRegister_v2(bytes.as_mut_ptr().cast(), bytes.len(), flags) }
            .result()?;
        Ok(Locked {
            context,
            at: bytes.as_ptr().addr(),
        })
    }

    /// Whether `bytes`, from their first to their last, lie in memory page-locked for the GPUs.
    #[must_use]
    pub fn is_locked(&self, bytes: &[u8]) -> bool {
        if self.stream.context().bind_to_thread().is_err() {
            return false;
        }
        let locked = |byte: &u8| {
            let mut flags = 0;
            let at = ptr::from_ref(byte).cast_mut().cast();
            // SAFETY: the driver only looks the address up.
            unsafe { sys::cuMemHostGetFlags(&raw mut flags, at) }
                .result()
                .is_ok()
        };
        [bytes.first(), bytes.last()]
            .into_iter()
            .all(|end| end.is_some_and(locked))
    }

    /// `len` bytes of zeroed page-locked host memory, which every GPU copies from directly.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot lock that much memory.
    pub fn pinned(&self, len: usize) -> Result<Pinned, GpuError> {
        let context = self.stream.context();
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        // SAFETY: the bytes are zeroed before anything reads them.
        let mut pinned = unsafe { context.alloc_pinned_with_flags::<u8>(len, flags) }?;
        // SAFETY: the allocation holds `len` bytes.
        unsafe { pinned.as_mut_ptr()?.write_bytes(0, len) };
        Ok(Pinned(pinned))
    }

    /// Queues a copy of `part` into `copy`, from its byte `at` on, through its place in its memory,
    /// which other matrices may share.
    ///
    /// # Safety
    ///
    /// `part` stays as it is until [`Gpu::synchronize`] returns: the GPU copies pinned memory
    /// after this returns.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy cannot be queued.
    ///
    /// # Panics
    ///
    /// When `part` reaches past the end of `copy`.
    pub unsafe fn copy_part(
        &self,
        part: &[u8],
        copy: &mut GpuMatrix,
        at: usize,
    ) -> Result<(), GpuError> {
        assert!(at + part.len() <= copy.at.len(), "a part within its matrix");
        let (memory, _read) = copy.memory.device_ptr(&self.stream);
        let to = memory + (copy.at.start + at) as u64;
        self.timed(c"upload", part.len(), || {
            let stream = self.stream.cu_stream();
            // SAFETY: the matrix's place holds the part from `to` on, which no work reads meanwhile.
            Ok(unsafe { result::memcpy_htod_async(to, part, stream) }?)
        })
    }

    /// The architecture of the GPU's kernels.
    #[cfg(test)]
    pub(crate) fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// What the GPU runs for every operation.
    pub(crate) fn backend(&self) -> &'static dyn Backend {
        self.architecture.backend()
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<CudaFunction, GpuError> {
        Ok(self.kernels.function(entry)?)
    }

    /// [`Gpu::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(
        &self,
        entry: Entry,
        bytes: u32,
    ) -> Result<CudaFunction, GpuError> {
        let function = self.function(entry)?;
        function.set_attribute(
            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes.cast_signed(),
        )?;
        Ok(function)
    }

    /// A launch of `function` on the GPU's stream, its arguments still to be added.
    pub(crate) fn launcher<'a>(&'a self, function: &'a CudaFunction) -> LaunchArgs<'a> {
        self.stream.launch_builder(function)
    }

    /// Waits until the GPU has done the work queued on it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the work fails.
    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.stream.synchronize()?;
        Ok(self.copies.synchronize()?)
    }

    /// Waits for the work queued on each of this GPU's streams.
    fn wait_for_streams(&self) -> Result<(), GpuError> {
        self.synchronize()?;
        Ok(self.capture.allocating.synchronize()?)
    }

    /// Copies `bytes` into `copy` a stage at a time: the workers of the global pool copy into one
    /// stage while the GPU copies the stage before.
    fn staged(&self, bytes: &[u8], copy: &mut GpuMatrix) -> Result<(), GpuError> {
        assert_eq!(copy.at.len(), bytes.len(), "a copy of the matrix's bytes");
        let mut whole = copy.bytes_mut();
        let mut staging = self.staging.lock().unwrap_or_else(PoisonError::into_inner);
        for (at, part) in (0..).step_by(STAGE).zip(bytes.chunks(STAGE)) {
            let stage = &mut staging.next(self.stream.context())?[..part.len()];
            let pieces = stage.par_chunks_mut(PIECE).zip(part.par_chunks(PIECE));
            pieces.for_each(|(stage, part)| stage.copy_from_slice(part));
            let mut to = whole.slice_mut(at..at + part.len());
            self.timed(c"upload", part.len(), || {
                Ok(self.stream.memcpy_htod(&*stage, &mut to)?)
            })?;
            staging.copying(self.stream.record_event(STAGED)?);
        }
        Ok(())
    }

    /// Copies `values` into memory allocated for them on the GPU, timing only the copy.
    fn copied<T: DeviceRepr>(&self, values: &[T]) -> Result<Buffer<T>, GpuError> {
        let bytes = size_of_val(values);
        let kept = (self.spare.lock().unwrap_or_else(PoisonError::into_inner))
            .take_ahead(&self.stream, Bytes(bytes));
        // SAFETY: the copy below writes every value before any work can read one.
        let mut copy = unsafe { self.alloc_or(kept, &self.stream, values.len()) }?;
        if let Some(held) = self.capturing().as_mut() {
            // SAFETY: device values are plain bytes, read as the GPU reads them.
            let bytes = unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
            held.upload(copy.device_ptr_mut(&self.stream).0, bytes);
            return Ok(copy);
        }
        // A larger upload would wait behind every copy queued on the copy engine.
        let piece = if bytes <= INLINE_UPLOADS {
            (INLINE_PIECE / size_of::<T>()).max(1)
        } else {
            values.len().max(1)
        };
        self.timed(c"upload", bytes, || {
            for (n, part) in values.chunks(piece).enumerate() {
                let mut to = copy.slice_mut(n * piece..n * piece + part.len());
                self.stream.memcpy_htod(part, &mut to)?;
            }
            Ok(())
        })?;
        Ok(copy)
    }

    /// Queues `work`, which moves `bytes` bytes, timed on the GPU while a tracer wants it.
    pub(crate) fn timed<R>(
        &self,
        name: &'static CStr,
        bytes: usize,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        timed_on(&self.timing, &self.stream, name, bytes, work)
    }

    /// Reports to the tracer the timed work the streams have done.
    pub(crate) fn report(&self) -> Result<(), GpuError> {
        for (stream, timing) in [&self.timing, &self.copy_timing].into_iter().enumerate() {
            let spans = timing
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .spans()?;
            for span in spans {
                let Span {
                    name,
                    bytes,
                    start,
                    end,
                } = span;
                probes::gpu_span(self.ordinal, stream, name, start, end, bytes);
            }
        }
        Ok(())
    }
}

/// Runs `alloc`, again after `wait` and then after `hand_back` while the GPU is full: frees still
/// queued leave a pool's free memory in pieces, joined by waiting for them or by handing it back.
fn retrying<T>(
    mut alloc: impl FnMut() -> Result<T, DriverError>,
    wait: impl FnOnce() -> Result<(), GpuError>,
    hand_back: impl FnOnce() -> Result<(), GpuError>,
) -> Result<T, GpuError> {
    let full = |got: &Result<T, DriverError>| {
        matches!(
            got,
            Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY))
        )
    };
    let mut got = alloc();
    if full(&got) {
        wait()?;
        got = alloc();
    }
    if full(&got) {
        hand_back()?;
        got = alloc();
    }
    Ok(got?)
}

/// A pool of GPU memory of its own, so buffers that outlast passes leave the large stretches of the
/// passes' pool whole.
struct Pool(sys::CUmemoryPool);

// SAFETY: the driver takes a pool's handle from any thread.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool on the device `ordinal` that hands freed memory back at each wait.
    fn new(ordinal: usize) -> Result<Self, DriverError> {
        // SAFETY: zeroed properties are a pool without export handles, given its kind and place.
        let mut properties: sys::CUmemPoolProps = unsafe { mem::zeroed() };
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.__bindgen_anon_1.id =
            i32::try_from(ordinal).expect("ordinals fit in int");
        let mut pool = ptr::null_mut();
        // SAFETY: the driver writes the new pool's handle to `pool`.
        unsafe { sys::cuMemPoolCreate(&raw mut pool, &raw const properties) }.result()?;
        Ok(Self(pool))
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: the driver releases the pool once the buffers still taken from it are freed.
        let _ = unsafe { sys::cuMemPoolDestroy(self.0) }.result();
    }
}

/// The first stream of `context`, a context that holds no buffers yet.
fn first_stream(context: &Arc<CudaContext>) -> Result<Arc<CudaStream>, DriverError> {
    // cudarc waits on the whole device at a context's first stream, breaking other GPUs' captures.
    // SAFETY: the context holds no buffers yet, so every buffer it makes is tracked.
    unsafe { context.disable_event_tracking() };
    let stream = context.new_stream();
    // SAFETY: as above.
    unsafe { context.enable_event_tracking() };
    stream
}

/// Makes the pool of `context`'s device keep freed memory for later buffers instead of handing it
/// back at each wait.
fn keep_freed_memory(context: &CudaContext) -> Result<(), DriverError> {
    let mut pool = std::ptr::null_mut();
    // SAFETY: the driver writes the device's pool to `pool`.
    unsafe { sys::cuDeviceGetDefaultMemPool(&raw mut pool, context.cu_device()) }.result()?;
    let mut keep = u64::MAX;
    // SAFETY: the threshold is a 64-bit value.
    unsafe {
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut keep).cast(),
        )
    }
    .result()
}

/// Queues `work` on `stream`, which moves `bytes` bytes, timed in `timing` while a tracer wants it.
fn timed_on<R>(
    timing: &Mutex<Timing>,
    stream: &Arc<CudaStream>,
    name: &'static CStr,
    bytes: usize,
    work: impl FnOnce() -> Result<R, GpuError>,
) -> Result<R, GpuError> {
    if !probes::gpu_timing() {
        return work();
    }
    let mut timing = timing.lock().unwrap_or_else(PoisonError::into_inner);
    timing.time(stream, name, bytes, work)
}

/// Copies the tables the IQ kernels decode with into `matrix`'s globals.
fn upload_grids(matrix: &Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
    let grids: [(&str, Vec<u8>); 10] = [
        ("ksigns_iq2xs", grids::KSIGNS_IQ2XS.to_vec()),
        ("iq2xxs_grid", le_bytes(&grids::IQ2XXS_GRID)),
        ("iq2xs_grid", le_bytes(&grids::IQ2XS_GRID)),
        ("iq1s_grid", le_bytes(&grids::IQ1S_GRID)),
        (
            "iq3xxs_grid",
            grids::IQ3XXS_GRID
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        ),
        (
            "iq3s_grid",
            (grids::IQ3S_GRID.iter())
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ),
        ("iq2s_grid", le_bytes(&grids::IQ2S_GRID)),
        ("iq2xxs_ranks", ranks(&grids::IQ2XXS_GRID)),
        ("iq2xs_ranks", ranks(&grids::IQ2XS_GRID)),
        ("iq1s_ranks", ranks(&grids::IQ1S_GRID)),
    ];
    for (name, bytes) in grids {
        let mut global = matrix.get_global(name, stream)?;
        stream.memcpy_htod(&bytes, &mut global)?;
    }
    Ok(())
}

/// `words` as the GPU reads them: each one's bytes, least significant first.
fn le_bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The entries of `grid`, eight of three ascending values each, as two bits a value: its rank.
fn ranks(grid: &[u64]) -> Vec<u8> {
    let values = || {
        grid.iter()
            .flat_map(|entry| entry.to_le_bytes())
            .map(u8::cast_signed)
    };
    let least = values().min();
    let most = values().max();
    let rank = |value: u8| match Some(value.cast_signed()) {
        value if value == least => 0,
        value if value == most => 2,
        _ => 1,
    };
    let entry = |entry: &u64| {
        let values = entry.to_le_bytes().into_iter().enumerate();
        values.fold(0_u16, |ranks, (i, value)| ranks | rank(value) << (2 * i))
    };
    grid.iter().flat_map(|e| entry(e).to_le_bytes()).collect()
}

/// An amount of memory, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Bytes(pub usize);

impl Bytes {
    /// `count` mebibytes.
    #[must_use]
    pub const fn mib(count: usize) -> Self {
        Self(count << 20)
    }

    /// `count` gibibytes.
    #[must_use]
    pub const fn gib(count: usize) -> Self {
        Self(count << 30)
    }
}

/// A GPU's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub free: Bytes,
    pub total: Bytes,
}

/// Events that record the time the GPU reaches them.
const TIMED: Option<CUevent_flags> = Some(CUevent_flags::CU_EVENT_DEFAULT);

/// The GPU's timed work not yet reported, and an event the host's clock was read at; a report that
/// takes all the work starts a new anchor, so the times between it and its work stay short.
#[derive(Default)]
struct Timing {
    anchor: Option<(CudaEvent, u64)>,
    queued: Vec<Timed>,
}

/// A piece of work between two events on the stream.
struct Timed {
    name: &'static CStr,
    bytes: usize,
    start: CudaEvent,
    end: CudaEvent,
}

/// Work the GPU did, from `start` to `end` in nanoseconds of the host's monotonic clock.
#[derive(Debug)]
struct Span {
    name: &'static CStr,
    bytes: usize,
    start: u64,
    end: u64,
}

impl Timing {
    /// Queues `work`, which moves `bytes` bytes, on `stream` between two events.
    fn time<R>(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &'static CStr,
        bytes: usize,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if self.anchor.is_none() {
            let anchor = stream.record_event(TIMED)?;
            anchor.synchronize()?;
            self.anchor = Some((anchor, monotonic_ns()));
        }
        let start = stream.record_event(TIMED)?;
        let result = work()?;
        let end = stream.record_event(TIMED)?;
        self.queued.push(Timed {
            name,
            bytes,
            start,
            end,
        });
        Ok(result)
    }

    /// The timed work the stream has done since the last spans, on the host's clock; the work
    /// still to do waits for a later report, so the host never waits for the stream.
    fn spans(&mut self) -> Result<Vec<Span>, GpuError> {
        let Self { anchor, queued } = self;
        let Some((event, at)) = anchor else {
            return Ok(Vec::new());
        };
        let mut done = 0;
        // The stream does its work in order, so the work done is a prefix of the queue.
        while let Some(work) = queued.get(done)
            && work.end.try_is_complete()?
        {
            done += 1;
        }
        let host = |reached: &CudaEvent| -> Result<u64, GpuError> {
            Ok(*at + nanoseconds(event.elapsed_ms(reached)?))
        };
        let spans = (queued.drain(..done))
            .map(|work| {
                Ok(Span {
                    name: work.name,
                    bytes: work.bytes,
                    start: host(&work.start)?,
                    end: host(&work.end)?,
                })
            })
            .collect::<Result<_, GpuError>>()?;
        if queued.is_empty() {
            *anchor = None;
        }
        Ok(spans)
    }
}

/// The host's monotonic clock in nanoseconds, the clock bpftrace's `nsecs` reads.
fn monotonic_ns() -> u64 {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid timespec for the call to fill.
    let failed = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut now) };
    assert_eq!(failed, 0, "the monotonic clock is always there");
    now.tv_sec.unsigned_abs() * 1_000_000_000 + now.tv_nsec.unsigned_abs()
}

/// `ms` milliseconds, a time between two events, in whole nanoseconds.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "events are recorded after their anchor, and well within u64 of it"
)]
fn nanoseconds(ms: f32) -> u64 {
    (f64::from(ms) * 1e6).round() as u64
}

/// A matrix in GPU memory.
pub struct GpuMatrix {
    kind: GgmlType,
    rows: i32,
    cols: i32,
    /// GPU memory that holds its bytes, maybe beside other matrices'.
    memory: Arc<CudaSlice<u8>>,
    /// Where its bytes lie in `memory`.
    at: Range<usize>,
    /// The parts the products of several tokens split its columns into, a block each.
    column_parts: u32,
}

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gpu")
            .field("ordinal", &self.ordinal)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for GpuMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuMatrix")
            .field("kind", &self.kind)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish_non_exhaustive()
    }
}

impl GpuMatrix {
    /// Lets the products of several tokens split its columns into parts, summed after, where its
    /// rows alone leave too few blocks to keep the GPU busy. The parts hang on its shape alone, so
    /// a token's products are the same in any batch.
    pub(crate) fn split_columns(&mut self) {
        let row_tiles = self.rows.unsigned_abs().div_ceil(INT8_ROWS);
        let steps = self.cols.unsigned_abs() / 128;
        self.column_parts = SPLIT_BLOCKS
            .div_ceil(row_tiles)
            .min(steps / SPLIT_STEPS)
            .max(1);
    }

    /// Its first `rows` rows, a matrix in its memory.
    ///
    /// # Panics
    ///
    /// When it has fewer.
    #[must_use]
    pub fn first_rows(&self, rows: usize) -> Self {
        assert!(rows <= self.rows(), "rows it has");
        let bytes = self.at.len() / self.rows() * rows;
        Self {
            kind: self.kind,
            rows: i32::try_from(rows).expect("fewer rows than it has"),
            cols: self.cols,
            memory: Arc::clone(&self.memory),
            at: self.at.start..self.at.start + bytes,
            column_parts: 1,
        }
    }

    /// Its bytes on the GPU.
    pub(crate) fn bytes(&self) -> CudaView<'_, u8> {
        self.memory.slice(self.at.clone())
    }

    /// Its bytes on the GPU, to fill in.
    ///
    /// # Panics
    ///
    /// When it shares its memory with other matrices.
    fn bytes_mut(&mut self) -> CudaViewMut<'_, u8> {
        let at = self.at.clone();
        Arc::get_mut(&mut self.memory)
            .expect("a matrix filled in holds its memory alone")
            .slice_mut(at)
    }

    /// How many outputs a token gets.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows.unsigned_abs() as usize
    }

    /// How many inputs a token gives.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols.unsigned_abs() as usize
    }

    /// The type its rows are stored in.
    #[must_use]
    pub fn kind(&self) -> GgmlType {
        self.kind
    }

    /// Whether it multiplies `tokens` tokens on `gpu` in f16, reading tokens given in f16 as
    /// they are.
    #[must_use]
    pub fn takes_halves(&self, gpu: &Gpu, tokens: usize) -> bool {
        (gpu.decode_half_for(self.kind, tokens, self.cols())).is_some()
    }

    /// Queues on `gpu` the products of each token of `x` with every row, into `out` a token's
    /// outputs after another's.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when the tokens exceed the kernels' integers, [`GpuError::Driver`]
    /// when the GPU cannot start the kernel.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` does not hold one output per row and token.
    /// When `gpu` has no kernel for the matrix's type.
    /// When `x` is in f16 alone and the matrix multiplies its tokens in another type.
    pub fn apply<'t>(
        &self,
        gpu: &Gpu,
        x: impl Into<Tokens<'t>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let x = x.into();
        let (rows, cols) = (self.rows(), self.cols());
        assert!(x.len().is_multiple_of(cols), "tokens of {cols}");
        let tokens = x.len() / cols;
        assert_eq!(out.len(), tokens * rows, "{tokens} outputs");
        if let Some(decode) = gpu.decode_half_for(self.kind, tokens, cols) {
            return self.apply_in_half(gpu, decode, x, out, tokens);
        }
        if let Some(kernels) = gpu.int8_for(self.kind, tokens, cols) {
            return self.apply_in_int8(gpu, kernels, x, out, tokens);
        }
        let x = x.floats().expect("tokens in f32 for products outside f16");
        let tiled = gpu.tiled_kernel(self.kind, rows, cols, tokens, self.at.start);
        let tokens = i32::try_from(tokens).map_err(|_| GpuError::TooLarge { rows, cols })?;
        let (kernel, config) = if let Some(kernel) = tiled {
            let config = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(TILE_ROWS)
                        .try_into()
                        .expect("row tiles fit in u32"),
                    tokens.unsigned_abs().div_ceil(TILE_TOKENS),
                    1,
                ),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            (kernel, config)
        } else {
            let kernel = gpu
                .matrix_kernel(self.kind)
                .expect("every GPU loads the same kernels");
            let row_blocks = self.rows.unsigned_abs().div_ceil(ROWS_PER_BLOCK);
            // Few rows leave the GPU idle, so blocks share the tokens until the GPU is full: a
            // token each where a warp's group of tokens fits a block a token.
            let (tokens_in, room) = (tokens.unsigned_abs(), gpu.resident_blocks / row_blocks);
            let groups = tokens_in.div_ceil(TOKENS_PER_WARP);
            let token_blocks = if tokens_in <= TOKENS_PER_WARP && room >= tokens_in {
                tokens_in.max(1)
            } else {
                room.clamp(1, groups.max(1))
            };
            let config = LaunchConfig {
                grid_dim: (row_blocks, token_blocks, 1),
                block_dim: (ROWS_PER_BLOCK * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            (kernel, config)
        };
        let bytes = self.bytes();
        let mut launch = gpu.stream.launch_builder(&kernel.function);
        launch
            .arg(&bytes)
            .arg(x)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols)
            .arg(&tokens);
        gpu.timed(kernel.name, self.at.len(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
            // `bytes`, `tokens` tokens of `cols` floats from `x`, and writes `tokens` × `rows`
            // floats to `out`, which are the sizes of the buffers given.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Queues on `gpu` the decoding of the matrix to f16 rows with `decode`, and their products
    /// on the tensor cores with `x`'s tokens in f16, converted first where given in f32 alone,
    /// into `out` a token's outputs after another's.
    fn apply_in_half(
        &self,
        gpu: &Gpu,
        decode: &Kernel,
        x: Tokens,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        let converted = match x {
            Tokens::Floats(floats) | Tokens::Rounded(floats, _) => {
                Some(gpu.halved(&floats.slice(..), floats.len())?)
            }
            Tokens::Halves(_) | Tokens::Both(..) => None,
        };
        let half = (converted.as_deref().or(x.halves())).expect("tokens in f16 or converted");
        // SAFETY: the decoding writes every value before the product reads them.
        let mut weights = unsafe { gpu.unwritten::<f16>(rows * cols) }?;
        // A thread decodes 64 values.
        let blocks = (rows * cols / 64).div_ceil(HALF_THREADS as usize);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).map_err(|_| too_large())?, 1, 1),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = self.bytes();
        let mut launch = gpu.stream.launch_builder(&decode.function);
        launch
            .arg(&bytes)
            .arg(&mut weights)
            .arg(&self.rows)
            .arg(&self.cols);
        gpu.timed(decode.name, self.at.len(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
            // `bytes` and writes them as f16 to `weights`, which holds them all.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        let gemm = gpu
            .half_gemm
            .as_ref()
            .expect("a product beside each decoder");
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let tiles =
            self.rows.unsigned_abs().div_ceil(HALF_GEMM_TILE) * count.div_ceil(HALF_GEMM_TILE);
        let config = LaunchConfig {
            grid_dim: (tiles, 1, 1),
            block_dim: (HALF_GEMM_THREADS, 1, 1),
            shared_mem_bytes: HALF_GEMM_SHARED,
        };
        let tokens = i32::try_from(tokens).map_err(|_| too_large())?;
        let mut launch = gpu.stream.launch_builder(gemm);
        launch
            .arg(&weights)
            .arg(half)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols)
            .arg(&tokens);
        gpu.timed(HALF_GEMM, rows * cols * size_of::<f16>(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` f16 from `weights`, `tokens` rows of
            // `cols` f16 from `half`, and writes `tokens` × `rows` floats to `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Queues on `gpu` the products of up to [`FEW_TOKENS`] tokens' int8 rows in `rounded` with
    /// every row, into `out` a token's outputs after another's.
    fn few_in_int8(
        &self,
        gpu: &Gpu,
        kernels: &Int8Kernels,
        rounded: &CudaSlice<u8>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GpuError> {
        if gpu.spreads_alone(self, tokens) {
            let (spans, out) = ((&[(0, tokens)][..], 1), &mut out.slice_mut(..));
            return gpu.spread_products(Sums::Single, &[self], spans, |t| t, rounded, out);
        }
        let block_rows = single_int8_rows(self.kind);
        let ((name, function), blocks) = if tokens == 1 {
            let blocks = single_blocks(self.kind, self.rows(), self.cols());
            (&kernels.single, blocks)
        } else {
            (&kernels.few, self.rows.unsigned_abs().div_ceil(block_rows))
        };
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block_rows * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = self.bytes();
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = gpu.stream.launch_builder(function);
        launch
            .arg(&bytes)
            .arg(rounded)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols);
        if tokens != 1 {
            launch.arg(&count);
        }
        gpu.timed(name, self.at.len(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
            // `bytes`, `tokens` int8 rows from `rounded`, and writes `tokens` × `rows` floats to
            // `out`, which are the sizes of the buffers given.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Queues on `gpu` the rounding of `x`'s tokens to int8, unless given so, and their products
    /// on the tensor cores with every row, into `out` a token's outputs after another's.
    fn apply_in_int8(
        &self,
        gpu: &Gpu,
        kernels: &Int8Kernels,
        x: Tokens,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let rows_of_x = x.int8_rows(gpu, cols)?;
        let rounded = &*rows_of_x;
        if tokens <= FEW_TOKENS {
            return self.few_in_int8(gpu, kernels, rounded, out, tokens);
        }
        let bytes = self.bytes();
        let tiles = (kernels.tiles.as_ref()).expect("tile kernels for several tokens");
        let (tile, (name, function)) = if count <= INT8_NARROW {
            (INT8_NARROW, &tiles.narrow)
        } else {
            (INT8_WIDE, &tiles.wide)
        };
        let all_steps = self.cols.unsigned_abs() / 128;
        let steps = all_steps.div_ceil(self.column_parts);
        let parts = all_steps.div_ceil(steps);
        let config = LaunchConfig {
            grid_dim: (
                self.rows.unsigned_abs().div_ceil(INT8_ROWS),
                count.div_ceil(tile),
                parts,
            ),
            block_dim: (INT8_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: each part's blocks write all of its products before the sum reads them.
        let mut split = (parts > 1)
            .then(|| unsafe { gpu.unwritten::<f32>(parts as usize * out.len()) })
            .transpose()?;
        let tokens = i32::try_from(tokens).map_err(|_| too_large())?;
        let steps = steps.cast_signed();
        let mut launch = gpu.stream.launch_builder(function);
        launch.arg(&bytes).arg(rounded);
        match split.as_mut() {
            Some(split) => launch.arg(&mut **split),
            None => launch.arg(&mut *out),
        };
        launch
            .arg(&self.rows)
            .arg(&self.cols)
            .arg(&tokens)
            .arg(&steps);
        gpu.timed(name, self.at.len(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
            // `bytes`, `tokens` int8 rows from `rounded`, and writes `tokens` × `rows` floats to
            // `out` or to each part of `split`, which are the sizes of the buffers given.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        match split {
            Some(split) => gpu.sum_parts(&split, out, parts),
            None => Ok(()),
        }
    }
}
