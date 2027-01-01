//! A GPU: its device, the stream its work is queued on in order, and the kernels of `kernels/`.

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

mod allowance;
#[cfg(feature = "warps")]
pub(crate) mod basics;
mod bulk;
mod choices;
mod clocks;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
mod experts_few;
mod formed;
mod fp8;
mod graph;
mod handles;
mod heads;
#[cfg(feature = "amd")]
pub(crate) mod hip;
pub(crate) mod holds;
mod launches;
pub(crate) mod links;
#[cfg(feature = "arc")]
pub mod opencl;
mod own_work;
mod pci;
pub(crate) mod per_gpu;
mod picked;
mod reads;
mod rounded;
mod settings;
mod slots;
mod spare;
mod spread;
mod stacked;
mod stq;
#[cfg(feature = "warps")]
mod tables;
mod tiles;
mod values;
mod worked;

use allowance::Allowance;
pub(crate) use choices::Begun;
use choices::Choices;
pub use choices::{Changed, Choice, ChoiceFor, Ranked, TimedChoice, Way, Written};
pub use clocks::{
    Celsius, Connected, During, HeldBy, Limits, Megahertz, Reason, Share, Watch, Watts,
};
#[cfg(feature = "cuda")]
pub use cuda::Capability;
pub use formed::Formed;
pub(crate) use formed::Forms;
use fp8::{Fp8Rows, LongRows, whole};
pub use graph::Graph;
pub(crate) use graph::{Beside, ForkPoint, Running};
pub use handles::{Access, LaunchConfig, Queue, Slice, View, ViewMut};
pub(crate) use handles::{Arg, Event, Function, Launch, on_api};
use handles::{Dependent, Host, Pages, Waits};
pub(crate) use heads::FloatHeads;
pub use launches::Launched;
use own_work::OwnWork;
use picked::{Packing, Picked, PickedBy, PickedReads};
use reads::Reads;
pub(crate) use rounded::{EachRounding, Roundings};
pub use settings::{At, Case, Fixed, Held, HeldError, Setting, TimedOn, Trials, Value};
pub use slots::Slot;
pub(crate) use stacked::Stacked;
pub(crate) use stq::{Picked as PickedInStq, stq_product_bytes};
pub use tiles::{Soonest, TileCount, TileShape, Tiled};
pub use values::{DeviceRepr, ValidAsZeroBits};
pub use worked::{Streams, Worked};

#[cfg(test)]
pub(crate) use fixture::{
    Each, Own, architecture, capturing_in_turn, each_architecture, full, full_after, gpu_of,
    in_turn, opened, opened_for_models, own_ada, own_blackwell, own_of_each_architecture,
    own_that_capture, own_with_stand_ins, several_of_each_architecture, spreading, spreads_all,
};
#[cfg(all(test, feature = "cuda"))]
pub(crate) use fixture::{cuda_in_turn, own_of_each_cuda_architecture};

#[cfg(feature = "resized-kernels")]
pub use crate::backend::Sizes;
#[cfg(feature = "cuda")]
use crate::backend::{Ada, Ampere, Blackwell, Turing};
use crate::backend::{
    Backend, BulkRows, Common, Counts, Few, Floats, Fp8, GROUPED_TOKENS, Grouped, Holding, InOrder,
    Int8, Levels, Many, Product, ROW_FORMS, RowForm, RowShare, SpreadPicked, Stq, TILE_TOKENS,
    TileForm, TileSums, Warps,
};
#[cfg(feature = "arc")]
use crate::backend::{OpenCl, Xe2};
#[cfg(feature = "amd")]
use crate::backend::{Rdna3, Rdna4};
use crate::host;
use crate::kernels::{Entry, Kernel, Loader};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::probes;
use crate::quant::stq::Code;
use crate::quant::{Rounding, TURNED, WeightType};
use crate::threads::crew;
use crate::tokens::TokenCount;
use half::f16;
#[cfg(feature = "arc")]
use opencl::cards::{self, Card};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::CStr;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::num::{IntErrorKind, NonZeroU32, ParseIntError};
use std::ops::{Deref, DerefMut, Range};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;
use std::{fmt, ptr, slice};

use experts_few::ExpertsFewKernels;
use spare::{Freed, Kept};
use spread::Sums;
use tiles::Tiles;
use worked::Timings;

/// The architectures the kernels are chosen for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Architecture {
    /// Compute capability 7.5.
    #[cfg(feature = "cuda")]
    Turing,
    /// Compute capability 8.6 on, and 9.0 on as PTX: asynchronous copies, and int8 tiles of
    /// 16 × 8 × 32 on the tensor cores.
    #[cfg(feature = "cuda")]
    Ampere,
    /// Compute capability 8.9.
    #[cfg(feature = "cuda")]
    Ada,
    /// Compute capability 12.
    #[cfg(feature = "cuda")]
    Blackwell,
    /// AMD's RX 7000 cards: int8 and f16 tiles of 16 × 16 × 16 by `WMMA`.
    #[cfg(feature = "amd")]
    Rdna3,
    /// AMD's RX 9000 cards: RDNA 3's tiles, and FP8 in them.
    #[cfg(feature = "amd")]
    Rdna4,
    /// OpenCL C with warps of 32: Intel's subgroups of 32, or NVIDIA's warps through PTX.
    #[cfg(feature = "arc")]
    OpenCl,
    /// Intel's Xe2: its matrix engine on subgroups of 16, as its OpenCL reports them.
    #[cfg(feature = "arc")]
    Xe2,
}

impl Architecture {
    /// What its GPUs run for every operation, with the kernels written for them alone where `own` leaves these on.
    fn backend(self, own: OwnKernels) -> &'static dyn Backend {
        #[cfg(not(feature = "warps"))]
        let _ = own;
        match self {
            #[cfg(feature = "cuda")]
            Self::Turing => &Turing,
            #[cfg(feature = "cuda")]
            Self::Ampere => &Ampere,
            #[cfg(feature = "cuda")]
            Self::Ada if own.ada => &Ada { own: true },
            #[cfg(feature = "cuda")]
            Self::Ada => &Ada { own: false },
            #[cfg(feature = "cuda")]
            Self::Blackwell if own.blackwell => &Blackwell { own: true },
            #[cfg(feature = "cuda")]
            Self::Blackwell => &Blackwell { own: false },
            #[cfg(feature = "amd")]
            Self::Rdna3 => &Rdna3,
            #[cfg(feature = "amd")]
            Self::Rdna4 if own.rdna4 => &Rdna4 { own: true },
            #[cfg(feature = "amd")]
            Self::Rdna4 => &Rdna4 { own: false },
            #[cfg(feature = "arc")]
            Self::OpenCl => &OpenCl,
            #[cfg(feature = "arc")]
            Self::Xe2 => &Xe2,
        }
    }

    /// The option that turns off the kernels written for its GPUs alone, if there are some.
    fn opt_out(self) -> Option<&'static str> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Ada => Some("--no-ada"),
            #[cfg(feature = "cuda")]
            Self::Blackwell => Some("--no-blackwell"),
            #[cfg(feature = "amd")]
            Self::Rdna4 => Some("--no-rdna4"),
            _ => None,
        }
    }

    /// Why its GPUs with the kernels that `own` leaves on never round products to FP8, if so.
    fn without_fp8(self, own: OwnKernels) -> Option<&'static str> {
        let rounds = |own| self.backend(own).fp8().is_some();
        match (rounds(own), rounds(OwnKernels::default())) {
            (true, _) => None,
            (false, true) => Some("only the kernels that are turned off for it multiply in FP8"),
            (false, false) => Some("yas has no products in FP8 for its architecture"),
        }
    }
}

/// Whether the cards of each architecture run the kernels written for it alone, or those that they share with the
/// cards before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct OwnKernels {
    pub ada: bool,
    pub blackwell: bool,
    pub rdna4: bool,
}

impl Default for OwnKernels {
    fn default() -> Self {
        Self {
            ada: true,
            blackwell: true,
            rdna4: true,
        }
    }
}

/// The backends whose own kernels multiply in FP8.
const IN_FP8: &[&dyn Backend] = &[
    #[cfg(feature = "cuda")]
    &Ada { own: true },
    #[cfg(feature = "cuda")]
    &Blackwell { own: true },
    #[cfg(feature = "amd")]
    &Rdna4 { own: true },
];

/// Whether the kernels written for Ada, Blackwell or RDNA 4 cards multiply long passes with matrices of `kind` in FP8,
/// where they [may](Gpu::with_fp8_products).
pub(crate) fn multiplies_in_fp8(kind: WeightType) -> bool {
    IN_FP8.iter().any(|backend| {
        let decoded = matches!(backend.product(kind).many(), Many::Decoded { .. });
        decoded && backend.fp8().is_some()
    })
}

/// Whether those kernels multiply experts' matrices of `kind` together in FP8, where they
/// [may](Gpu::with_fp8_products).
pub(crate) fn multiplies_experts_in_fp8(kind: WeightType) -> bool {
    let experts = |backend: &&dyn Backend| backend.fp8()?.experts;
    (IN_FP8.iter().filter_map(experts)).any(|experts| experts.of(kind).is_some())
}

/// Threads in a block of the tiled kernels.
const TILE_THREADS: u32 = 256;

/// Rows of the matrix a block of the tiled kernels multiplies.
const TILE_ROWS: usize = 64;

/// Columns the tiled kernels take a step, in 16-byte loads of the matrix and the tokens.
pub(crate) const TILE_COLS: usize = 32;

/// Bytes a matrix's start aligns to for the tiled kernels' loads.
const TILE_ALIGN: usize = 16;

/// Threads in a block of the [`InOrder`] kernels.
const IN_ORDER_THREADS: u32 = 256;

/// Tokens and rows a block of the [`InOrder`] kernels multiplies, in narrow tiles and in wide ones.
const IN_ORDER_TILES: [(usize, usize); 2] = [(16, 128), (32, 64)];

/// Products of a row with a token that a multiprocessor makes, a warp a row, in the time a block of the
/// [`InOrder`] kernels takes for a tile, full or not.
const IN_ORDER_FROM: usize = 768;

/// Most tokens the few-token int8 kernels multiply, the kernels' `FEW_TOKENS`.
pub(crate) const FEW_TOKENS: usize = 8;

/// Tokens a block of the [`Grouped::Whole`] kernels multiplies, the kernels' `WHOLE_TOKENS`: two
/// blocks to a multiprocessor hide each other's decoding.
const WHOLE_TOKENS: usize = 64;

/// Rows, and tokens, in a block of `half_gemm`.
const HALF_GEMM_TILE: u32 = 128;

/// Most matrices a launch of `half_gemm` multiplies, the kernel's `HALF_MATRICES`.
pub(crate) const HALF_MATRICES: usize = 4;

/// Threads in a block of `half_gemm`, two blocks to a multiprocessor.
const HALF_GEMM_THREADS: u32 = 128;

/// Threads in a block of the kernels converting tokens and matrices to f16.
const HALF_THREADS: u32 = 256;

/// The blocks of a cluster: the most that every GPU with clusters runs.
pub(crate) const CLUSTER: u32 = 8;

/// The runs of matrices of one type in `matrices`.
fn runs<'m, 'a>(matrices: &'m [&'a GpuMatrix]) -> impl Iterator<Item = &'m [&'a GpuMatrix]> {
    matrices.chunk_by(|a, b| a.kind == b.kind)
}

/// Blocks that `kernel`, a single-token int8 kernel, takes for `rows` rows of `cols` columns.
// TODO: time few blocks of several rounds: DeepSeek's `out_b` 52.8 us for 57.7, `q_b` 1.4 more alone, 4.3 less beside others (A40).
fn single_blocks(kernel: &Kernel, rows: usize, cols: usize) -> u32 {
    let rows = u32::try_from(rows).expect("rows fit in u32");
    rows.div_ceil(single_block_rows(kernel, cols))
}

/// Rows of `cols` columns that a block of `kernel`, a single-token int8 kernel, takes: each of its
/// warps `32 / single_lanes`.
fn single_block_rows(kernel: &Kernel, cols: usize) -> u32 {
    kernel.threads / 32 * u32::try_from(32 / single_lanes(cols)).expect("at most 32 rows")
}

/// Lanes a row of `cols` columns takes in the single-token int8 kernels, as `single_lanes` in
/// `kernels/levels.cuh` gives them.
// TODO: time two rows a warp where its last step idles: 0.05 ms a token less for DeepSeek's Q8_0 downs (A40, calculated).
fn single_lanes(cols: usize) -> usize {
    (cols / 64).next_power_of_two().min(32)
}

/// Whether the single-token int8 kernels leave lanes idle in the last step of a row of `cols` columns.
fn idles(cols: usize) -> bool {
    !(cols / 64).is_multiple_of(single_lanes(cols))
}

/// Threads a row of `cols` columns takes where a kernel packs rows: at least two, with as many steps of 64 columns to
/// each where the steps are even, at least four where the row has them, or four threads to 256 and 512 columns, timed
/// at 512.
fn packed_lanes(cols: usize) -> usize {
    let steps = cols / 64;
    let alike = 1 << steps.trailing_zeros();
    let least = if steps.is_power_of_two() { 4 } else { 2 };
    let most = (steps / 4).clamp(least, 32);
    alike.min(1 << most.ilog2()).max(2)
}

/// Whether matrices of `cols` columns, of which `tokens` tokens pick `picked` bytes, are better read once for
/// their picks, as they are `from` so many bytes past the first token's: only up to 2048 columns, where a
/// warp takes a row in one step; timed at 512 and 2048.
fn reads_once(from: Bytes, cols: usize, tokens: usize, picked: Bytes) -> bool {
    cols <= 64 * 32 && Bytes(picked.0 - picked.0 / tokens) >= from
}

/// Most matrices a launch of the grouped single-token int8 kernels takes, the kernels'
/// `MOST_MATRICES`.
const MOST_MATRICES: usize = 8;

/// Whether one launch of [`Gpu::one_row_int8_products`] takes so many `matrices` and `tokens`.
pub(crate) fn one_row_takes(matrices: usize, tokens: usize) -> bool {
    (1..=FEW_TOKENS).contains(&tokens) && matrices <= MOST_MATRICES
}

/// Tokens a block of the narrow int8 kernels multiplies.
// TODO: `TokenCount` for this and `INT8_WIDE`, as `INT8_WIDER` has, and for what counts in them.
const INT8_NARROW: u32 = 32;

/// Tokens a block of the wide int8 kernels multiplies.
const INT8_WIDE: u32 = 128;

/// Tokens a block of the int8 kernels multiplies where it has a multiprocessor alone.
const INT8_WIDER: TokenCount = TokenCount(256);

/// Rows of the matrix a block of the int8 kernels multiplies.
const INT8_ROWS: u32 = 128;

/// Threads in a block of the int8 kernels, and of the kernel rounding tokens for them.
const INT8_THREADS: u32 = 256;

/// Values of a token that a thread of the rounding kernels takes.
const ROUNDED_AT_ONCE: usize = 4;

/// Blocks of the int8 kernels of several tokens that a multiprocessor runs at once, their launch
/// bounds'.
// TODO: Turing's 64 KB of shared memory hold one block of 41 KB: take the count from the GPU.
const INT8_BLOCKS: u32 = 2;

/// The most parts of a split matrix that take launches in turn: each launch after the first reads
/// its outputs back, which with more parts costs more than the kernel that adds them.
const IN_TURN_PARTS: u32 = 4;

/// Launches in turn may run one more round of blocks for each this many of a launch of all parts:
/// what sparing the sum of the parts is worth.
const IN_TURN_ROUNDS: u32 = 6;

/// Token tiles whose blocks pass over a matrix's row tiles together in a launch of the int8 kernels
/// of several tokens: those blocks share a tile of the matrix while their tokens stay in the cache.
const INT8_TOKEN_GROUP: NonZeroU32 = NonZeroU32::new(8).unwrap();

/// The fewest steps of 128 columns a part of a split matrix takes.
const SPLIT_STEPS: u32 = 4;

/// Values of a token that share an int8 scale.
pub(crate) const INT8_GROUP: usize = 32;

/// Bytes of a matrix the host stages for the GPU at a time.
const STAGE: usize = 64 << 20;

/// Events the host waits on asleep.
const STAGED: Waits = Waits::Asleep;

/// Events the host waits on awake, as soon as the GPU reaches them.
const LANDED: Waits = Waits::Awake;

/// The least page-locked memory a queued download locks, so that small downloads share it.
const LANDING: usize = 4 << 10;

/// Rows a block of a matrix kernel computes, a warp each.
const ROWS_PER_BLOCK: u32 = 8;

/// The same of half a block, the warps of [`Way::HalfBlocks`] and [`Way::StepsAheadInHalfBlocks`].
const ROWS_PER_HALF_BLOCK: u32 = ROWS_PER_BLOCK / 2;

/// The most tokens whose float rows may go in half blocks, which gained at 1 and 2 on an A40 and at 4 on a 2080 Ti.
// TODO: time 5 to 8 tokens on a 2080 Ti: 6 took 75 us a pass of Mistral 5 Nano more on an A40.
const TOKENS_OF_HALF_BLOCKS: TokenCount = TokenCount(4);

/// Tokens a warp of a matrix kernel multiplies at once, the kernels' `TOKENS` and `FLOAT_TOKENS`.
const TOKENS_PER_WARP: u32 = 8;

/// Blocks of a matrix kernel a multiprocessor runs at once, as the kernels' launch bounds allow.
const BLOCKS_PER_MULTIPROCESSOR: u32 = 4;

/// Why the GPU could not do its work.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[cfg(feature = "cuda")]
    #[error("CUDA failed: {0}")]
    Driver(#[from] cuda::DriverError),
    #[cfg(feature = "amd")]
    #[error("HIP failed: {0}")]
    Hip(#[from] hip::HipError),
    #[error("there is no GPU")]
    NoDevice,
    #[error(
        "this build of yas leaves out what runs {maker}'s GPUs: build it with the feature `{feature}`"
    )]
    LeftOut {
        maker: &'static str,
        feature: &'static str,
    },
    #[cfg(feature = "cuda")]
    #[error(
        "yas has no kernels for a GPU of compute capability {0}: it runs on 7.5, 8.6 to 8.9, and 9.0 on"
    )]
    Capability(Capability),
    #[cfg(feature = "amd")]
    #[error(
        "this yas has no kernels for an AMD GPU of target {0}: it runs on RDNA 3 (gfx1100 to gfx1102) and RDNA 4 \
         (gfx1200 and gfx1201), as far as it was built for them"
    )]
    Target(String),
    #[error("a matrix of {rows} × {cols} is too large for the GPU's kernels")]
    TooLarge { rows: usize, cols: usize },
    #[error("host memory the GPU copies into is not page-locked for it")]
    Unlocked,
    #[error("the GPU has no kernel for {0}")]
    Shape(String),
    #[cfg(feature = "arc")]
    #[error(transparent)]
    OpenCl(#[from] opencl::ClError),
    #[cfg(feature = "arc")]
    #[error("yas has no kernels for the OpenCL device {0}: it runs on Intel's GPUs")]
    Device(String),
    #[error("{0} runs on NVIDIA's and AMD's GPUs")]
    NotOnOpenCl(&'static str),
    #[error("host memory the GPU copies into cannot take the copy's writes: {0}")]
    HostWrites(std::io::Error),
    #[error("cannot read an expert from the model's files: {0}")]
    Disk(std::io::Error),
    #[error("the GPU held back blocks of a kernel that its others waited for, so the pass failed")]
    GaveUp,
}

impl GpuError {
    /// Whether the GPU had no memory left for an allocation.
    pub(crate) fn is_full(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Driver(error) => cuda::is_full(*error),
            #[cfg(feature = "amd")]
            Self::Hip(error) => hip::is_full(*error),
            #[cfg(feature = "arc")]
            Self::OpenCl(error) => error.is_full(),
            _ => false,
        }
    }

    /// [`GpuError::Shape`] of `sizes`, unless a kernel `takes` them.
    pub(crate) fn unless(takes: bool, sizes: impl fmt::Display) -> Result<(), Self> {
        (takes.then_some(())).ok_or_else(|| Self::Shape(sizes.to_string()))
    }
}

/// Says in the log which `parts` of a model run in general kernels, as no tuned one fits them.
pub(crate) fn tell_general(parts: impl IntoIterator<Item = String>) {
    let parts: BTreeSet<String> = parts.into_iter().collect();
    if !parts.is_empty() {
        let parts = Vec::from_iter(parts).join(", ");
        tracing::info!("general kernels run what no tuned one fits: {parts}");
    }
}

/// The number yas gives a GPU of the machine: CUDA's GPUs first, as CUDA numbers them, then the
/// OpenCL devices CUDA does not run, as OpenCL lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Ordinal(pub usize);

impl FromStr for Ordinal {
    type Err = ParseIntError;

    fn from_str(number: &str) -> Result<Self, ParseIntError> {
        number.parse().map(Self)
    }
}

impl fmt::Display for Ordinal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A GPU, with a stream and the kernels loaded onto it.
pub struct Gpu {
    ordinal: Ordinal,
    stream: Queue,
    timing: Timings,
    /// A stream that copies host matrices while `stream` works; work that reads a copy waits for it.
    copies: Queue,
    copy_timing: Timings,
    staging: Mutex<Staging>,
    filled: Mutex<Filled>,
    /// The page-locked memory of the uploads on `copies`, and of [`Gpu::filling`].
    copies_filled: Mutex<Filled>,
    /// Page-locked memory that queued downloads copy into, kept for later ones.
    landings: Mutex<Vec<Landing>>,
    /// Memory freed in untracked passes, for the next to take.
    spare: Arc<Mutex<Spare>>,
    /// The API that runs the GPU.
    api: Api,
    /// What multiplies matrices of each type, at its place in [`WeightType::ALL`].
    products: Vec<Product<Kernel>>,
    /// What adds a few tokens' products with a matrix of each type to their streams, by the place of [`Choice::FirstChunk`]'s
    /// way among its ways, each loaded with its first launch.
    streams: Vec<[OnceLock<Kernel>; 3]>,
    /// [`Backend::in_bulk`] of each type, at its place in [`WeightType::ALL`].
    bulk: Vec<Option<BulkRows<Kernel>>>,
    /// What multiplies a prompt's experts with a few tokens each.
    experts_few: ExpertsFewKernels,
    /// What prepares tokens for matrices in STQ and EXL3 and finishes their sums, loaded with the first of them.
    stq: OnceLock<Stq<Function>>,
    /// [`Backend::tile_sums`] of STQ, and of EXL3, loaded with the first matrix in each.
    stq_sums: OnceLock<TileSums<Kernel>>,
    exl3_sums: OnceLock<TileSums<Kernel>>,
    common: Common<Function>,
    /// The architecture of the kernels loaded.
    architecture: Architecture,
    /// Which kernels written for one architecture alone it may run.
    own: OwnKernels,
    /// What it runs for every operation.
    backend: &'static dyn Backend,
    /// [`Backend::counts`].
    counts: Counts,
    kernels: Loader,
    /// Bytes of shared memory of a multiprocessor, all of which a block may take.
    spread_shared: usize,
    /// Blocks of a matrix kernel the whole GPU runs at once.
    resident_blocks: u32,
    /// The GPU's multiprocessors.
    multiprocessors: u32,
    /// Whether it runs blocks in clusters.
    clusters: bool,
    /// What is known of the launches that several kernels can do.
    choices: Mutex<Choices>,
    /// How long it works in a pass, where that is timed.
    own_work: OwnWork,
    /// What is known of the forms of its kernels' tiles.
    tiles: Mutex<Tiles>,
    /// Whether launches of floats that would take tiles may multiply in f16, their products slightly different.
    f16_products: bool,
    /// Whether matrices and tokens may be rounded to FP8 where they would multiply in f16.
    fp8_products: bool,
    /// [`Backend::fp8`], loaded with the first such product.
    fp8: OnceLock<Option<Fp8<Kernel>>>,
    /// The cap on what yas uses of its memory, where one is set.
    allowance: Option<Allowance>,
    capture: graph::Capture,
}

/// A kind of GPU with what it runs, on which times of its kernels hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub name: String,
    pub driver: String,
    /// The mark of the kernels that multiply matrices.
    pub build: String,
}

/// The API that runs a GPU, with what only it has.
enum Api {
    #[cfg(feature = "cuda")]
    Cuda(cuda::Device),
    #[cfg(feature = "amd")]
    Hip(hip::Device),
    #[cfg(feature = "arc")]
    OpenCl(Card),
}

/// A GPU as its API opens it, before its kernels are loaded.
struct Opened {
    api: Api,
    stream: Queue,
    copies: Queue,
    /// A queue that allocates the memory captured work uses.
    allocating: Queue,
    kernels: Loader,
    architecture: Architecture,
    /// Bytes of shared memory a block may take.
    shared: u32,
    multiprocessors: u32,
    /// Whether it runs blocks in clusters.
    clusters: bool,
}

/// The memory of a GPU, and its architecture where yas has kernels for it.
type Described = (usize, Option<Architecture>);

/// How yas finds the GPUs of an API, which numbers them from 0.
struct Finder {
    count: fn() -> Result<usize, GpuError>,
    listed: fn() -> Result<Vec<Described>, GpuError>,
    open: fn(usize) -> Result<Opened, GpuError>,
    /// Whether the GPU is a card that the tests run with an architecture yas runs it with nowhere
    /// else: NVIDIA's through OpenCL, as Blackwell or as AMD's, Intel's of Xe2 with the portable kernels.
    #[cfg(test)]
    stands_in: fn(usize) -> Result<bool, GpuError>,
}

/// Each API the build has, in the order yas numbers their GPUs.
const FINDERS: &[Finder] = &[
    #[cfg(feature = "cuda")]
    cuda::FINDER,
    #[cfg(any(all(test, feature = "cuda"), feature = "resized-kernels"))]
    cuda::BLACKWELL_STAND_INS,
    #[cfg(feature = "amd")]
    hip::FINDER,
    #[cfg(feature = "arc")]
    cards::FINDER,
];

/// The API that runs the GPU `ordinal`, and the GPU's number there.
fn finder_of(ordinal: Ordinal) -> Result<(&'static Finder, usize), GpuError> {
    let mut at = ordinal.0;
    for finder in FINDERS {
        let count = (finder.count)()?;
        if at < count {
            return Ok((finder, at));
        }
        at -= count;
    }
    Err(pci::no_device())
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

/// Where each span of [`Gpu::lay_within`] starts, a multiple of the alignment CUDA allocates at.
pub(crate) const SPAN_ALIGN: usize = 256;

/// GPU memory that [`Gpu::lay_within`] lays matrices out in, taken again for later ones once the
/// matrices copied into it are dropped.
#[derive(Debug, Default)]
pub struct CopyMemory(Option<Arc<Slice<u8>>>);

impl CopyMemory {
    /// `bytes` of memory on `gpu`, or the most one allocation may hold; none when `bytes` is 0.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn new(gpu: &Gpu, bytes: usize) -> Result<Self, GpuError> {
        Self::whole(gpu, bytes.min(gpu.largest_allocation().0))
    }

    /// `bytes` of memory on `gpu` in one allocation, none when `bytes` is 0.
    fn whole(gpu: &Gpu, bytes: usize) -> Result<Self, GpuError> {
        // SAFETY: a copy writes the bytes its matrices read before any work reads them.
        let memory = (bytes > 0).then(|| unsafe { gpu.copies.alloc::<u8>(bytes) });
        Ok(Self(memory.transpose()?.map(Arc::new)))
    }

    /// `bytes` of the memory the passes leave unused on `gpu`, or the most one allocation may hold,
    /// for passes to take again once this and the matrices copied into it are dropped and
    /// [`Gpu::synchronize`] waited for the work that used them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn lent(gpu: &Gpu, bytes: Bytes) -> Result<Self, GpuError> {
        // Memory whose frees are still queued comes in pieces, too small for the copies.
        gpu.free_spare();
        gpu.wait_for_streams()?;
        retrying(|| Self::new(gpu, bytes.0), || Ok(()), || gpu.hand_back())
    }

    /// How many bytes it holds.
    #[must_use]
    pub fn size(&self) -> Bytes {
        Bytes(self.0.as_ref().map_or(0, |memory| memory.len()))
    }
}

/// Matrices laid out in a [`CopyMemory`], whose copies [`Gpu::queue_piece`] queues bit by bit.
#[derive(Debug, Default)]
pub struct Arriving {
    /// The host memory still to copy, and where in the GPU's each span goes.
    spans: VecDeque<(*const [u8], usize)>,
    /// Each matrix's type, rows and columns, and where it lies.
    matrices: Vec<((Kind, i32, i32), Range<usize>)>,
}

impl Arriving {
    /// Whether every copy is queued.
    #[must_use]
    pub fn is_queued(&self) -> bool {
        self.spans.is_empty()
    }

    /// The matrices in `memory`, for work that waits for their copies.
    ///
    /// # Panics
    ///
    /// When copies are still to be queued, or `memory` holds nothing.
    #[must_use]
    pub fn matrices(self, memory: &CopyMemory) -> Vec<GpuMatrix> {
        assert!(self.is_queued(), "every copy queued");
        let matrix = |((kind, rows, cols), at)| GpuMatrix {
            kind,
            rows,
            cols,
            memory: Arc::clone(memory.0.as_ref().expect("the copies' memory")),
            at,
            column_parts: 1,
        };
        self.matrices.into_iter().map(matrix).collect()
    }
}

/// Keeps the API from syncing a GPU's queues, which costs events on each use of a slice, and keeps
/// the buffers freed meanwhile for the next allocations of their size, until dropped; dropped, it
/// waits for the work queued meanwhile.
pub struct Untracked<'g>(&'g Gpu);

impl Drop for Untracked<'_> {
    fn drop(&mut self) {
        // Done, the work's reads need no events for the copies and frees queued after.
        self.0.stream.step_back();
        self.0.stream.rejoin().ok();
        self.0.stream.synchronize().ok();
        self.0
            .spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
        // SAFETY: the slices made meanwhile are on the work's queue alone.
        unsafe { self.0.set_tracking(true) };
    }
}

/// Has the API sync a GPU's queues, or not, as it did before, once dropped.
struct TrackedAsBefore<'g>(&'g Gpu, bool);

impl Drop for TrackedAsBefore<'_> {
    fn drop(&mut self) {
        // SAFETY: the slices made meanwhile are on the work's queue alone.
        unsafe { self.0.set_tracking(self.1) };
    }
}

/// Values in GPU memory; dropped, freed, or kept for the next allocation of their size while an
/// untracked pass runs.
pub struct Buffer<T> {
    slice: ManuallyDrop<Slice<T>>,
    spare: Arc<Mutex<Spare>>,
    /// The memory it lies in, where that grows in place.
    pages: Option<Box<Pages>>,
}

impl<T> Deref for Buffer<T> {
    type Target = Slice<T>;

    fn deref(&self) -> &Slice<T> {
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
        Self::of((*self.slice).clone(), &self.spare)
    }
}

impl<T> Buffer<T> {
    /// The memory it takes.
    #[must_use]
    pub fn takes(&self) -> Bytes {
        if let Some(pages) = &self.pages {
            return Bytes(pages.held());
        }
        Bytes(self.slice.num_bytes())
    }

    /// `slice`, whose memory `spare` may keep once the buffer is dropped.
    fn of(slice: Slice<T>, spare: &Arc<Mutex<Spare>>) -> Self {
        #[cfg(test)]
        (spare.lock().unwrap_or_else(PoisonError::into_inner).tally).add(slice.num_bytes());
        Self {
            slice: ManuallyDrop::new(slice),
            spare: Arc::clone(spare),
            pages: None,
        }
    }

    /// Makes the buffer memory of `stream`, which waits for what wrote it: freed there, it holds up
    /// no work of the queue it came from.
    fn hand_to(&mut self, stream: &Queue) {
        let len = self.slice.len();
        // SAFETY: the slice is replaced below.
        let slice = unsafe { ManuallyDrop::take(&mut self.slice) };
        // SAFETY: the memory is `len` values, and the work of `stream` waits for their writing.
        let slice = unsafe { stream.upgrade(slice.leak(), len) };
        self.slice = ManuallyDrop::new(slice);
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut Slice<T> {
        &mut self.slice
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: dropped, the buffer uses its slice no more.
        let slice = unsafe { ManuallyDrop::take(&mut self.slice) };
        let mut spare = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        #[cfg(test)]
        spare.tally.take(slice.num_bytes());
        if self.pages.is_some() {
            slice.leak();
            return;
        }
        let freed = spare.keep(slice);
        drop(spare);
        drop(freed);
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b Buffer<T> {
    fn push(self, launch: &mut Launch<'a>) {
        (&*self.slice).push(launch);
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b mut Buffer<T> {
    fn push(self, launch: &mut Launch<'a>) {
        (&mut *self.slice).push(launch);
    }
}

/// Null where there is no memory.
impl<'a, 'b: 'a, T> Arg<'a> for Option<&'b mut Buffer<T>> {
    fn push(self, launch: &mut Launch<'a>) {
        match self {
            Some(buffer) => buffer.push(launch),
            None => (&0_u64).push(launch),
        }
    }
}

/// Null where there is no memory.
impl<'a, 'b: 'a, T> Arg<'a> for Option<&'b Slice<T>> {
    fn push(self, launch: &mut Launch<'a>) {
        match self {
            Some(slice) => slice.push(launch),
            None => (&0_u64).push(launch),
        }
    }
}

/// Memory of the work's queue freed during untracked passes, for the allocations of the next.
struct Spare {
    stream: Queue,
    /// Whether an untracked pass runs.
    open: bool,
    kept: Kept,
    #[cfg(test)]
    tally: fixture::Tally,
}

impl Spare {
    fn new(stream: Queue) -> Self {
        Self {
            stream,
            open: false,
            kept: Kept::default(),
            #[cfg(test)]
            tally: fixture::Tally::default(),
        }
    }

    /// Starts a pass, freeing what the two passes before went without.
    fn open(&mut self) {
        let unused = self.kept.turn();
        self.free(unused);
        self.open = true;
    }

    fn close(&mut self) {
        self.open = false;
    }

    /// Memory of `bytes` of `stream` freed earlier, while a pass runs.
    fn take(&mut self, stream: &Queue, bytes: Bytes) -> Option<u64> {
        let taken = (self.open && stream.is(&self.stream)).then(|| self.kept.take(bytes));
        taken.flatten()
    }

    /// [`Spare::take`], of memory the work captured has not used, which its uploads write first.
    fn take_ahead(&mut self, stream: &Queue, bytes: Bytes) -> Option<u64> {
        let taken = (self.open && stream.is(&self.stream)).then(|| self.kept.take_ahead(bytes));
        taken.flatten()
    }

    /// Keeps `slice`'s memory while a pass runs; else gives `slice` back, to be freed.
    fn keep<T>(&mut self, slice: Slice<T>) -> Option<Slice<T>> {
        if !self.open || !slice.queue().is(&self.stream) {
            return Some(slice);
        }
        let bytes = Bytes(slice.len() * size_of::<T>());
        self.kept.keep(bytes, slice.leak());
        None
    }

    /// Frees all the memory kept.
    fn free_all(&mut self) {
        for kept in self.kept.drain() {
            self.free(kept);
        }
    }

    fn free(&self, kept: Freed) {
        for (Bytes(bytes), memory) in kept {
            for at in memory {
                // SAFETY: `at` is `bytes` of the stream's memory, which no work queued after uses.
                drop(unsafe { self.stream.upgrade::<u8>(at, bytes) });
            }
        }
    }
}

impl Drop for Spare {
    fn drop(&mut self) {
        self.kept.end();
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

impl Lane {
    /// How many pieces of what is queued on a lane run at once.
    pub(crate) const AT_ONCE: usize = 1;
}

/// A point in one of a GPU's queues, which it reaches once what was queued before is done.
#[derive(Debug)]
pub struct Marker(Event);

impl Marker {
    /// Whether the GPU is past it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell.
    pub fn reached(&self) -> Result<bool, GpuError> {
        self.0.is_complete()
    }

    /// Waits, asleep, until the GPU is past it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the work before it fails.
    pub fn wait(&self) -> Result<(), GpuError> {
        self.0.synchronize()
    }
}

/// A point in the queue of a GPU's work, which records when the GPU reaches it.
#[derive(Debug)]
pub(crate) struct Reached(Event);

impl Reached {
    /// The work queued from here to `end`.
    pub(crate) fn until(self, end: Self) -> TimedWork {
        TimedWork {
            start: self.0,
            end: end.0,
        }
    }

    /// Waits until the GPU reaches it.
    #[cfg(feature = "glados-program")]
    pub(crate) fn wait(&self) -> Result<(), GpuError> {
        self.0.synchronize()
    }

    /// The seconds from it, which is reached, to `other`, once that is; below zero where it came before.
    #[cfg(feature = "glados-program")]
    pub(crate) fn seconds_to(&self, other: &Self) -> Result<Option<f64>, GpuError> {
        if !other.0.is_complete()? {
            return Ok(None);
        }
        Ok(Some(f64::from(self.0.elapsed_ms(&other.0)?) / 1e3))
    }
}

/// Work queued on a GPU between two events that record when it reaches them.
#[derive(Debug)]
pub(crate) struct TimedWork {
    start: Event,
    end: Event,
}

impl TimedWork {
    /// How long the GPU was at it, once it is done.
    pub(crate) fn took(&self) -> Result<Option<Duration>, GpuError> {
        if !self.end.is_complete()? {
            return Ok(None);
        }
        let took = nanoseconds(self.start.elapsed_ms(&self.end)?);
        Ok(Some(Duration::from_nanos(took)))
    }
}

/// Two buffers of pinned host memory: the host fills one while the GPU copies out of the other.
#[derive(Default)]
struct Staging {
    buffers: Vec<Host<u8>>,
    /// When the GPU is done copying out of each buffer.
    copied: [Option<Event>; 2],
    next: usize,
}

impl Staging {
    /// The next buffer to fill, once the GPU is done copying out of it.
    fn next(&mut self, queue: &Queue) -> Result<&mut [u8], GpuError> {
        if let Some(copied) = self.copied[self.next].take() {
            copied.synchronize()?;
        }
        if self.buffers.len() == self.next {
            // SAFETY: a stage's bytes are written before the GPU copies them.
            self.buffers.push(unsafe { queue.staged(STAGE) }?);
        }
        self.buffers[self.next].as_mut_slice()
    }

    /// Hands the buffer [`Staging::next`] gave to the GPU until it reaches `copied`.
    fn copying(&mut self, copied: Event) {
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

/// Page-locked memory of uploads, kept for the next, and when the GPU is done copying out of it.
#[derive(Default)]
struct Filled {
    memory: Option<Host<f32>>,
    copied: Option<Event>,
}

impl Filled {
    /// The first `len` values of the memory, which `queue`'s GPU no longer copies from.
    fn values(&mut self, queue: &Queue, len: usize) -> Result<&mut [f32], GpuError> {
        let memory = self.taken(queue, len)?;
        Ok(&mut self.memory.insert(memory).as_mut_slice()?[..len])
    }

    /// Memory for `len` values that `queue`'s GPU is done copying from: that kept, or if smaller, new.
    fn taken(&mut self, queue: &Queue, len: usize) -> Result<Host<f32>, GpuError> {
        if let Some(copied) = self.copied.take() {
            copied.synchronize()?;
        }
        match self.memory.take().filter(|memory| memory.len() >= len) {
            Some(memory) => Ok(memory),
            // Cached, as what fills them may read what it writes.
            // SAFETY: the values are written before the GPU copies them.
            None => unsafe { queue.pinned(len.max(1)) },
        }
    }
}

impl Drop for Filled {
    /// Waits for the copy out of the memory before it is freed.
    fn drop(&mut self) {
        if let Some(copied) = &self.copied {
            copied.synchronize().ok();
        }
    }
}

/// Values that the host writes while the GPU is at other work, for [`Filling::sent`] to send there.
pub(crate) struct Filling<'g> {
    gpu: &'g Gpu,
    len: usize,
    memory: FillingIn,
}

/// The memory of a [`Filling`]: page-locked where the values are more than [`INLINE_FILLED`] bytes.
enum FillingIn {
    Few(Vec<f32>),
    Locked(Host<f32>),
}

impl Filling<'_> {
    /// The values, which hold anything until they are written.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the driver cannot hand them out.
    pub(crate) fn values(&mut self) -> Result<&mut [f32], GpuError> {
        match &mut self.memory {
            FillingIn::Few(values) => Ok(values),
            FillingIn::Locked(memory) => Ok(&mut memory.as_mut_slice()?[..self.len]),
        }
    }

    /// Copies the values into GPU memory for the work queued next, ahead of later copies of matrices.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub(crate) fn sent(self) -> Result<Buffer<f32>, GpuError> {
        let Self { gpu, len, memory } = self;
        let memory = match memory {
            FillingIn::Few(values) => return gpu.upload(&values),
            FillingIn::Locked(memory) => memory,
        };
        let mut filled = (gpu.copies_filled.lock()).unwrap_or_else(PoisonError::into_inner);
        // Another upload may have locked memory of its own meanwhile, which goes once it is copied.
        if let Some(copied) = filled.copied.take() {
            copied.synchronize()?;
        }
        let values = &filled.memory.insert(memory).as_slice()?[..len];
        let (copy, copied) = gpu.copied_ahead(values)?;
        filled.copied = Some(copied);
        drop(filled);
        gpu.for_work(copy)
    }
}

/// Page-locked memory that values land in on their way to the host.
struct Landing {
    memory: Host<u8>,
    /// Reached once a GPU has copied the values there or from there.
    taken: Option<Event>,
}

impl Landing {
    /// Whether no GPU copies from the memory any more.
    fn is_free(&self) -> bool {
        (self.taken.as_ref()).is_none_or(|taken| taken.is_complete().unwrap_or(false))
    }
}

impl fmt::Debug for Landing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Landing").finish_non_exhaustive()
    }
}

impl Drop for Landing {
    /// Waits for the copy into or out of the memory before it is freed.
    fn drop(&mut self) {
        if let Some(taken) = &self.taken {
            taken.synchronize().ok();
        }
    }
}

/// What tells the host that values are there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToldBy {
    /// An event after them.
    Itself,
    /// In a capture the end of its graph, for values read after it: each event within takes the launch 3.3 us (A40).
    Graph,
}

/// Values on their way to the host, copied behind the work queued before them while the work
/// queued after runs on.
pub struct Download<'g, T> {
    gpu: &'g Gpu,
    /// Handed back to the GPU's landings when the download drops.
    landing: ManuallyDrop<Landing>,
    len: usize,
    done: Arc<Event>,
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
        let bytes = &self.landing.memory.as_slice()?[..self.len * size_of::<T>()];
        // SAFETY: the copy wrote `len` values there, and page-locked memory starts at a page.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), self.len) })
    }

    /// Whether their copy is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell.
    pub fn landed(&self) -> Result<bool, GpuError> {
        self.done.is_complete()
    }

    /// The values, once their copy is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy fails.
    pub fn values(self) -> Result<Vec<T>, GpuError> {
        self.done.synchronize()?;
        let bytes = &self.landing.memory.as_slice()?[..self.len * size_of::<T>()];
        let mut values: Vec<T> = Vec::with_capacity(self.len);
        // SAFETY: the copy wrote the values' bytes as the GPU holds them, read as the API's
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
        let landing = unsafe { ManuallyDrop::take(&mut self.landing) };
        if self.done.synchronize().is_ok() {
            (self.gpu.landings.lock())
                .unwrap_or_else(PoisonError::into_inner)
                .push(landing);
        }
    }
}

/// Page-locked host memory, which every GPU copies from directly.
pub struct Pinned(Host<u8>);

impl Pinned {
    /// The memory's bytes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot hand them out.
    pub fn bytes(&mut self) -> Result<&mut [u8], GpuError> {
        self.0.as_mut_slice()
    }
}

/// Host memory the process owns, page-locked for every GPU until this drops, which must come
/// before the memory goes; for OpenCL's copies, any memory of the process.
pub struct Locked {
    /// What keeps it locked, where a driver does.
    registered: Option<Box<dyn Send + Sync>>,
}

impl Locked {
    /// All of `parts` as one.
    #[cfg(feature = "share-weights")]
    pub(crate) fn all(parts: Vec<Self>) -> Self {
        let pins = parts.iter().any(Self::pins);
        Self {
            registered: pins.then(|| Box::new(parts) as Box<dyn Send + Sync>),
        }
    }

    /// Whether a GPU's driver keeps the memory in place, which the process otherwise locks itself.
    #[must_use]
    pub fn pins(&self) -> bool {
        self.registered.is_some()
    }
}

/// The matrices of a [`MatrixTable`] that tokens pick, as many each, none of them twice for a token.
#[derive(Clone, Copy)]
pub(crate) struct TokenPicks<'a> {
    /// A token's picks after another's.
    pub(crate) ids: &'a Slice<u32>,
    pub(crate) tokens: usize,
    /// How many picks in turn read the same int8 row.
    pub(crate) per_row: usize,
    /// Whether the picks' next products wait for these, as an expert's downs do for its ups.
    pub(crate) awaited: bool,
    /// Whether each token picks all of the table's matrices in their order, as heads do.
    pub(crate) in_order: bool,
}

/// A kernel that multiplies the picked matrices of one type, in blocks of rows of one pick each.
struct PickedLaunch<'a> {
    kernel: &'a Kernel,
    /// The blocks a pick takes, or a matrix where `for_all`.
    blocks: u32,
    /// Whether blocks take their matrix's rows for all of its picks.
    for_all: bool,
    /// What the kernel takes after the arguments of all of them.
    last: Option<i32>,
    /// Bytes of shared memory a block takes at its launch.
    shared: u32,
    /// How many picks of one matrix share a read of it.
    sharing: usize,
}

/// Matrices of one shape that the GPU multiplies a single token with in int8, by their addresses on the
/// GPU, for a kernel of each type to pick among there, or matrices of one shape in STQ or in EXL3.
pub(crate) struct MatrixTable {
    /// The types that kernels of their own multiply, none for matrices in STQ or EXL3.
    kinds: Vec<OfKind>,
    /// Its matrices of the [`MIXED`] types, where it has several of those.
    mixed: Option<MixedTable>,
    /// Its matrices where they are in STQ or EXL3.
    stq: Option<stq::Listed>,
    rows: i32,
    cols: i32,
    /// The memory each place points into, held as long as its matrix is in the table; none for a gap.
    held: Vec<Option<Arc<Slice<u8>>>>,
    /// The places whose matrices were let go of, with no other there yet.
    open: BTreeSet<usize>,
}

/// The matrices of a [`MatrixTable`] that are of one type.
struct OfKind {
    kind: WeightType,
    /// Bytes of each matrix.
    bytes: usize,
    /// The address of each place's matrix, 0 where it is of another type or none, and the same where the
    /// kernel reads them.
    addresses: Vec<u64>,
    on_gpu: Buffer<u64>,
}

impl OfKind {
    /// Bytes of all its matrices.
    fn all_bytes(&self) -> usize {
        self.at_places().sum()
    }

    /// The bytes of its matrix at each place, 0 where that is of another type or none.
    fn at_places(&self) -> impl Iterator<Item = usize> {
        (self.addresses.iter()).map(|&at| if at == 0 { 0 } else { self.bytes })
    }
}

/// The matrices of a [`MatrixTable`] that are of the [`MIXED`] types, which one launch multiplies.
struct MixedTable {
    /// Bytes of each matrix of each type, none for a type it lacks.
    bytes: [Option<usize>; MIXED.len()],
    matrices: Vec<MixedMatrix>,
    /// The same where the kernels read them.
    on_gpu: Buffer<MixedMatrix>,
}

impl MixedTable {
    /// The types it has, with the bytes of a matrix of each.
    fn types(&self) -> impl Iterator<Item = (WeightType, usize)> {
        (MIXED.into_iter().zip(self.bytes)).filter_map(|(kind, bytes)| Some((kind, bytes?)))
    }

    /// Whether matrices of `kind` are among them.
    fn has(&self, kind: WeightType) -> bool {
        self.types().any(|(of, _)| of == kind)
    }

    /// The bytes of its matrix at each place, 0 where that is of another type or none.
    fn at_places(&self) -> impl Iterator<Item = usize> {
        (self.matrices.iter())
            .map(|matrix| matrix.place().and_then(|at| self.bytes[at]).unwrap_or(0))
    }
}

/// The matrix of a place as the kernels of the [`MIXED`] types read it: its address with its type's place among those
/// in the low two bits, or 0 where it is of another type or none.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MixedMatrix(u64);

// SAFETY: a number, for which every bit pattern is a value.
unsafe impl DeviceRepr for MixedMatrix {}

impl MixedMatrix {
    /// Of the matrix of `kind` at `address`.
    fn new(kind: WeightType, address: u64) -> Self {
        assert!(
            address.is_multiple_of(MATRIX_ALIGN as u64),
            "a matrix at a multiple of {MATRIX_ALIGN}"
        );
        let place = MIXED.iter().position(|&mixed| mixed == kind);
        Self(place.map_or(0, |place| address | place as u64))
    }

    /// The place of its type in [`MIXED`].
    fn place(self) -> Option<usize> {
        let place = usize::try_from(self.0 % MATRIX_ALIGN as u64).expect("a place in `MIXED`");
        (self.0 != 0).then_some(place)
    }
}

impl MatrixTable {
    /// The types there are, with the bytes of a matrix of each, none for matrices in STQ or EXL3.
    fn types(&self) -> impl Iterator<Item = (WeightType, usize)> {
        let own = self.kinds.iter().map(|of| (of.kind, of.bytes));
        own.chain(self.mixed.iter().flat_map(MixedTable::types))
    }

    /// The roundings of tokens to int8 that its matrices take.
    pub(crate) fn roundings(&self) -> Roundings {
        Roundings::among(self.types().map(|(kind, _)| kind.rounding()))
    }

    /// Rows of each matrix.
    pub(crate) fn rows(&self) -> usize {
        self.rows.unsigned_abs() as usize
    }

    /// Columns of each matrix.
    pub(crate) fn cols(&self) -> usize {
        self.cols.unsigned_abs() as usize
    }

    /// Whether its matrices are in STQ or EXL3, for [`Gpu::picked_stq_products`].
    pub(crate) fn is_in_stq(&self) -> bool {
        self.stq.is_some()
    }

    /// The bytes of the matrices of all places.
    pub(crate) fn all_bytes(&self) -> usize {
        let in_stq = (self.stq.as_ref()).map_or(0, |stq| stq.all_bytes(self.rows(), self.cols()));
        let own = self.kinds.iter().map(OfKind::all_bytes);
        let mixed = self.mixed.iter().flat_map(MixedTable::at_places);
        own.chain(mixed).sum::<usize>() + in_stq
    }

    /// Whether `matrix` is of the table's shape and one of its types, or in STQ or EXL3 as the others.
    pub(crate) fn takes(&self, matrix: &GpuMatrix) -> bool {
        let kind = match matrix.kind {
            Kind::Rows(kind) => self.types().any(|(of, _)| of == kind),
            Kind::Stq(code) => (self.stq.as_ref()).is_some_and(|stq| stq.code().is_like(code)),
        };
        (matrix.rows, matrix.cols) == (self.rows, self.cols) && kind
    }

    /// How many matrices each of its `runs` equal runs has, for the picks of a few tokens to name in each.
    ///
    /// # Panics
    ///
    /// When `picks` is empty or not as many for each of at most [`FEW_TOKENS`] tokens, or the table lacks a matrix
    /// let go of or is not `runs` equal runs.
    fn run_for(&self, picks: &TokenPicks, runs: usize) -> usize {
        let count = picks.ids.len();
        assert!(
            (1..=FEW_TOKENS).contains(&picks.tokens) && count.is_multiple_of(picks.tokens),
            "as many picks for each of a few tokens"
        );
        assert!(count > 0 && picks.per_row > 0, "some picks");
        assert!(self.is_whole(), "a matrix in every place");
        let matrices = self.len();
        assert!(
            !picks.in_order || count == picks.tokens * matrices,
            "every matrix for each token"
        );
        assert!(
            runs > 0 && matrices.is_multiple_of(runs),
            "{runs} equal runs of {matrices} matrices"
        );
        matrices / runs
    }

    /// Lets go of the matrix at `place` and of its memory: no kernel picks from the table until
    /// [`Gpu::mend_table`] put another there.
    pub(crate) fn let_go(&mut self, place: usize) {
        self.held[place] = None;
        self.open.insert(place);
    }

    /// How many places there are.
    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// The places whose matrices were let go of.
    pub(crate) fn open(&self) -> impl Iterator<Item = usize> {
        self.open.iter().copied()
    }

    /// Whether every place has its matrix, or is known to have none.
    pub(crate) fn is_whole(&self) -> bool {
        self.open.is_empty()
    }
}

impl fmt::Debug for MatrixTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatrixTable")
            .field(
                "kinds",
                &self.types().map(|(kind, _)| kind).collect::<Vec<_>>(),
            )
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

/// The types that Strata's files mix in a layer's experts, in the order that [`MixedMatrix`] numbers them.
const MIXED: [WeightType; 3] = [WeightType::S2_E8P, WeightType::S3_K, WeightType::MXFP4];

/// Threads in a block of the mixed picked kernels.
const MIXED_THREADS: u32 = 128;

/// Bytes of shared memory a block of theirs copies `S2_E8P`'s grid into, the kernels' `SharedNibbles::BYTES`.
const NIBBLES: u32 = 256 * 4;

/// The kernels' `MixedPicks`: addresses of a [`MixedTable`]'s matrices and of the int8 rows, 0 for none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MixedPicks {
    table: u64,
    rotated: u64,
    plain: u64,
}

// SAFETY: addresses, which the kernel takes by value.
unsafe impl DeviceRepr for MixedPicks {}

/// The matrices of a launch that read the same token rows, as the kernels' `OneRow`: each one's
/// address, output, rows and first block, or first row where the rows spread.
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

/// Where a launch of `half_gemm` writes the products of each of its matrices, as the kernel's
/// `HalfOuts`: its output, its first row among those of them all, and its rows.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HalfOuts {
    out: [u64; HALF_MATRICES],
    first: [i32; HALF_MATRICES],
    rows: [i32; HALF_MATRICES],
}

// SAFETY: addresses and counts, which the kernel takes by value.
unsafe impl DeviceRepr for HalfOuts {}

/// The form of the tokens' rows that matrices multiplied together read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// Rounded to int8 as each matrix takes them, for launches over all matrices of a type.
    Int8(Roundings),
    /// Rounded to f16, for launches over all matrices of a type.
    Half,
    /// Rounded to FP8, for launches over all matrices of a type.
    Fp8,
    /// As they are, for each matrix to multiply alone.
    Floats,
}

/// Tokens' rows in one of the [`Form`]s.
pub(crate) enum TokenRows<'a> {
    Int8(EachRounding<Int8Rows<'a>>),
    Half(Buffer<f16>),
    Fp8(Fp8Rows),
    Floats(Buffer<f32>),
}

/// Tokens' int8 rows as [`Gpu::rounded_to_int8`] gives them: those given with the tokens, or
/// rounded here.
pub(crate) enum Int8Rows<'a> {
    Given(&'a Slice<u8>),
    Own(Buffer<u8>),
}

impl Deref for Int8Rows<'_> {
    type Target = Slice<u8>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Given(rows) => rows,
            Self::Own(rows) => rows,
        }
    }
}

/// A chunk's tokens as a product takes them: in f32, in f16 as the f16 products read them, in f32
/// with their int8 rows as [`Gpu::rounded_to_int8`] gives them, or [`Gpu::rounded`] by
/// [`Rounding::Rotated`], or in the forms that what reads them takes.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    Floats(&'a Slice<f32>),
    /// In f32, for products in f32 with float matrices however many tokens there are.
    Full(&'a Slice<f32>),
    Halves(&'a Slice<f16>),
    Rounded(&'a Slice<f32>, &'a Slice<u8>),
    Rotated(&'a Slice<f32>, &'a Slice<u8>),
    Formed(&'a Formed),
}

impl<'a> Tokens<'a> {
    /// How many values the tokens hold.
    #[must_use]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Floats(floats)
            | Self::Full(floats)
            | Self::Rounded(floats, _)
            | Self::Rotated(floats, _) => floats.len(),
            Self::Halves(halves) => halves.len(),
            Self::Formed(formed) => formed.len(),
        }
    }

    /// The tokens in f32, where given.
    #[must_use]
    pub fn floats(self) -> Option<&'a Slice<f32>> {
        match self {
            Self::Floats(floats)
            | Self::Full(floats)
            | Self::Rounded(floats, _)
            | Self::Rotated(floats, _) => Some(floats),
            Self::Halves(_) => None,
            Self::Formed(formed) => formed.floats.as_deref(),
        }
    }

    /// The tokens' int8 rows by `rounding`, `cols` values each: rounded on `gpu` where not given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the tokens are given neither so nor in f32.
    pub(crate) fn int8_rows(
        self,
        gpu: &Gpu,
        cols: usize,
        rounding: Rounding,
    ) -> Result<Int8Rows<'a>, GpuError> {
        let given = match (self, rounding) {
            (Self::Rounded(_, rows), Rounding::Plain)
            | (Self::Rotated(_, rows), Rounding::Rotated) => Some(rows),
            (Self::Formed(formed), _) => formed.int8.find(rounding).map(|rows| &**rows),
            _ => None,
        };
        Ok(if let Some(rows) = given {
            Int8Rows::Given(rows)
        } else {
            let floats = self.floats().expect("tokens in f32 to round");
            Int8Rows::Own(gpu.rounded(rounding, floats, cols)?)
        })
    }

    /// The tokens of `floats` with their int8 rows `rows` by `rounding`.
    pub(crate) const fn with_rows(
        floats: &'a Slice<f32>,
        rows: &'a Slice<u8>,
        rounding: Rounding,
    ) -> Self {
        match rounding {
            Rounding::Plain => Self::Rounded(floats, rows),
            Rounding::Rotated => Self::Rotated(floats, rows),
        }
    }

    /// The tokens in f16, where given.
    #[must_use]
    pub fn halves(self) -> Option<&'a Slice<f16>> {
        match self {
            Self::Halves(halves) => Some(halves),
            Self::Formed(formed) => formed.halves.as_deref(),
            Self::Floats(_) | Self::Full(_) | Self::Rounded(..) | Self::Rotated(..) => None,
        }
    }
}

impl<'a> From<&'a Slice<f32>> for Tokens<'a> {
    fn from(floats: &'a Slice<f32>) -> Self {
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
    /// Rows in f32, with their int8 rows where given.
    pub(crate) fn new(floats: Buffer<f32>, rounded: Option<Buffer<u8>>) -> Self {
        Self { floats, rounded }
    }

    #[must_use]
    pub fn floats(&self) -> &Slice<f32> {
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

/// A kernel of the int8 tiles of several tokens, and what a block of it takes: tokens, threads and
/// shared memory.
#[derive(Clone, Copy)]
struct Int8Tile<'a> {
    kernel: &'a Kernel,
    tokens: TokenCount,
    threads: u32,
    shared: Bytes,
    /// Blocks that a multiprocessor runs at once.
    at_once: u32,
}

impl<'a> Int8Tile<'a> {
    /// A tile of `tokens` tokens of `kernel`, which declares its shared memory itself.
    const fn of(kernel: &'a Kernel, tokens: u32) -> Self {
        Self {
            kernel,
            tokens: TokenCount(tokens),
            threads: INT8_THREADS,
            shared: Bytes(0),
            at_once: INT8_BLOCKS,
        }
    }
}

/// A type's grouped kernels as [`Gpu::grouped_with`] launches them: the wide one for spans of more
/// than [`INT8_NARROW`] tokens, in tiles of `wide` tokens, the narrow one for the others, and what
/// a block of either takes: rows of the matrix, threads and, of each, shared memory.
struct GroupedKernels<'a> {
    kernels: [&'a Kernel; 2],
    wide: usize,
    rows: u32,
    threads: u32,
    shared: [u32; 2],
}

impl<'a> GroupedKernels<'a> {
    /// The wide and the narrow kernel in tiles of [`INT8_WIDE`] and [`INT8_NARROW`] tokens.
    const fn tiles(kernels: [&'a Kernel; 2]) -> Self {
        Self {
            kernels,
            wide: INT8_WIDE as usize,
            rows: INT8_ROWS,
            threads: INT8_THREADS,
            shared: [0; 2],
        }
    }
}

/// The kernel of `kernels` whose tiles `tokens` tokens fill better, and the blocks that multiply them with
/// `rows` rows.
fn in_order_launch(
    kernels: &InOrder<Kernel>,
    rows: usize,
    tokens: usize,
) -> (&Kernel, LaunchConfig) {
    let [narrow, wide] = IN_ORDER_TILES;
    let (kernel, (tile_tokens, tile_rows)) = if tokens <= narrow.0 {
        (&kernels.narrow, narrow)
    } else {
        (&kernels.wide, wide)
    };
    let blocks = |all: usize, tile| u32::try_from(all.div_ceil(tile)).expect("tiles fit in u32");
    let config = LaunchConfig {
        grid_dim: (blocks(rows, tile_rows), blocks(tokens, tile_tokens), 1),
        block_dim: (IN_ORDER_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    (kernel, config)
}

/// The int8 rows that experts' products become where their activation is the squared `ReLU`, as
/// [`crate::rows::Activated::Int8`] has them.
pub(crate) struct SquaredRows<'r> {
    pub(crate) limit: f32,
    /// The weight of each row, and its rounding where the matrices that read the rows take several.
    pub(crate) weights: &'r View<'r, f32>,
    pub(crate) taken: Option<&'r View<'r, u32>>,
    pub(crate) rows: &'r mut EachRounding<Buffer<u8>>,
}

/// Where [`Gpu::grouped_with`] writes the products of its spans.
enum ProductsTo<'o> {
    /// As they are, into the same rows of this.
    Floats(&'o mut Slice<f32>),
    /// So too, of tokens in FP8 that are times these scales.
    FloatsOfFp8(&'o mut Slice<f32>, &'o Slice<u32>),
    /// Activated, into the same rows of this, by kernels of [`crate::backend::Int8::grouped_squared`].
    Squared(SquaredRows<'o>),
}

/// `levels` loaded by `loader`, the kernels that spread for blocks of up to `spread` bytes of shared
/// memory.
fn load_levels(levels: &Levels, loader: &Loader, spread: u32) -> Result<Levels<Kernel>, GpuError> {
    let load = |entry| loader.kernel(entry);
    let sharing = |entry, bytes| loader.kernel_sharing(entry, bytes);
    Ok(Levels {
        int8: levels.int8.load(load)?,
        in_order: levels.in_order.map(|tiles| tiles.load(load)).transpose()?,
        many: levels.many.load(load, sharing)?,
        grouped: match levels.grouped {
            Grouped::Whole { kernel, shared } => Grouped::Whole {
                kernel: sharing(kernel, shared)?,
                shared,
            },
            Grouped::Halves {
                narrow,
                wide,
                few,
                tables,
            } => Grouped::Halves {
                narrow: load(narrow)?,
                wide: load(wide)?,
                few: sharing(few, spread)?,
                tables,
            },
            Grouped::Tiles => Grouped::Tiles,
        },
        few: match levels.few {
            Few::Rows {
                rows,
                by_8_bytes,
                picked,
                picked_narrow,
                picked_rounds,
                tables,
            } => Few::Rows {
                rows: rows.load(|entry| sharing(entry, spread))?,
                by_8_bytes: by_8_bytes
                    .map(|rows| rows.load(|entry| sharing(entry, spread)))
                    .transpose()?,
                picked: SpreadPicked {
                    few: sharing(picked.few, spread)?,
                    single: sharing(picked.single, spread)?,
                },
                picked_narrow: SpreadPicked {
                    few: sharing(picked_narrow.few, spread)?,
                    single: sharing(picked_narrow.single, spread)?,
                },
                picked_rounds: load(picked_rounds)?,
                tables,
            },
            Few::Row(rows) => Few::Row(rows.load(|entry| sharing(entry, spread))?),
            Few::RowAndTiles { rows, tiles } => Few::RowAndTiles {
                rows: rows.load(|entry| sharing(entry, spread))?,
                tiles: sharing(tiles, spread)?,
            },
            Few::Apart => Few::Apart,
        },
    })
}

/// Whether the GPU `ordinal` [stands in](Finder::stands_in) for another.
#[cfg(test)]
fn stands_in(ordinal: Ordinal) -> Result<bool, GpuError> {
    let (finder, at) = finder_of(ordinal)?;
    (finder.stands_in)(at)
}

/// Each GPU of the machine as yas numbers them, with its memory and architecture where yas has
/// kernels for it.
fn listed() -> Result<Vec<(Ordinal, usize, Option<Architecture>)>, GpuError> {
    let mut gpus = Vec::new();
    for finder in FINDERS {
        gpus.extend((finder.listed)()?);
    }
    let numbered = (gpus.into_iter().enumerate())
        .map(|(ordinal, (memory, architecture))| (Ordinal(ordinal), memory, architecture));
    Ok(numbered.collect())
}

impl Gpu {
    /// The GPU yas numbers `ordinal`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] or [`GpuError::OpenCl`] when the API cannot open the GPU or load the
    /// kernels onto it, [`GpuError::Capability`] or [`GpuError::Device`] when no kernels run on
    /// it, [`GpuError::NoDevice`] when the machine has no such GPU, [`GpuError::LeftOut`] when a
    /// feature the build leaves out may run it.
    pub fn new(ordinal: Ordinal) -> Result<Self, GpuError> {
        Self::running(ordinal, OwnKernels::default(), &[])
    }

    /// The GPU yas numbers `ordinal`, with the kernels written for its architecture alone where `own` leaves these on, and
    /// the settings `held` at other values than its own.
    ///
    /// # Errors
    ///
    /// As [`Gpu::new`].
    pub fn running(ordinal: Ordinal, own: OwnKernels, held: &[Held]) -> Result<Self, GpuError> {
        let (finder, at) = finder_of(ordinal)?;
        let opened = (finder.open)(at)?;
        let mut backend = opened.architecture.backend(own);
        if !held.is_empty() {
            // One for each time that a GPU is opened with some, which a program does once.
            backend = Box::leak(Box::new(Holding::new(backend, held)));
        }
        Self::of(ordinal, opened, own, backend)
    }

    /// The GPU yas numbers `ordinal`, with the kernels of the build with `sizes` in the place of its own, for a program
    /// that times them.
    ///
    /// # Errors
    ///
    /// As [`Gpu::new`].
    #[cfg(feature = "resized-kernels")]
    pub fn resized(ordinal: Ordinal, sizes: Sizes) -> Result<Self, GpuError> {
        let (finder, at) = finder_of(ordinal)?;
        let mut opened = (finder.open)(at)?;
        opened.kernels = opened.kernels.with_sizes(sizes);
        let own = OwnKernels::default();
        let of = Holding::new(opened.architecture.backend(own), &[]).with_sizes(sizes);
        Self::of(ordinal, opened, own, Box::leak(Box::new(of)))
    }

    /// The GPU `opened`, which yas numbers `ordinal`, with the kernels of `backend`, those that `own` leaves on.
    fn of(
        ordinal: Ordinal,
        opened: Opened,
        own: OwnKernels,
        backend: &'static dyn Backend,
    ) -> Result<Self, GpuError> {
        let Opened {
            api,
            stream,
            copies,
            allocating,
            kernels,
            architecture,
            shared,
            multiprocessors,
            clusters,
        } = opened;
        let products = (WeightType::ALL.iter())
            .map(|&kind| {
                Ok(match backend.product(kind) {
                    Product::Floats(floats) => Product::Floats(floats.load(
                        |entry| kernels.kernel(entry),
                        |entry, bytes| kernels.kernel_sharing(entry, bytes),
                    )?),
                    Product::Levels(levels) => {
                        Product::Levels(Box::new(load_levels(&levels, &kernels, shared)?))
                    }
                })
            })
            .collect::<Result<_, GpuError>>()?;
        let bulk = (WeightType::ALL.iter())
            .map(|&kind| {
                (backend.in_bulk(kind))
                    .map(|rows| rows.load(|entry| kernels.kernel_sharing(entry, shared)))
                    .transpose()
            })
            .collect::<Result<_, GpuError>>()?;
        let experts_few = ExpertsFewKernels::load(backend, &kernels, shared)?;
        let common = (backend.common()).load(|entry| kernels.function(entry))?;
        // The modules loaded so far are those of the matrix kernels, which read the grids.
        #[cfg(feature = "warps")]
        kernels.upload_grids(&stream)?;
        stream.fork_all(backend.forks_all_aside());
        Ok(Self {
            ordinal,
            spare: Arc::new(Mutex::new(Spare::new(stream.clone()))),
            stream,
            timing: Timings::default(),
            copies,
            copy_timing: Timings::default(),
            staging: Mutex::default(),
            filled: Mutex::default(),
            copies_filled: Mutex::default(),
            landings: Mutex::default(),
            api,
            products,
            streams: (WeightType::ALL.iter().map(|_| Default::default())).collect(),
            bulk,
            experts_few,
            stq: OnceLock::new(),
            stq_sums: OnceLock::new(),
            exl3_sums: OnceLock::new(),
            common,
            architecture,
            own,
            backend,
            counts: backend.counts(),
            kernels,
            spread_shared: shared as usize,
            resident_blocks: multiprocessors * BLOCKS_PER_MULTIPROCESSOR,
            multiprocessors,
            clusters,
            choices: Mutex::default(),
            own_work: OwnWork::default(),
            tiles: Mutex::default(),
            f16_products: false,
            fp8_products: false,
            fp8: OnceLock::new(),
            allowance: None,
            capture: graph::Capture::new(allocating),
        })
    }

    /// The GPU, of whose memory yas uses all but `unused`, whatever other programs use.
    // TODO: measure what CUDA or HIP takes for yas beside its buffers where nothing tells.
    #[must_use]
    pub fn using_all_but(mut self, unused: Bytes) -> Self {
        if self.own().is_none() {
            let silent = on_api!(Api = &self.api =>
                Cuda(_) { "NVIDIA's management library does not tell what CUDA" }
                Hip(_) { "Linux does not tell what HIP" }
                OpenCl(_) { "nothing tells what OpenCL" }
            );
            tracing::warn!(
                "--free-vram counts yas's buffers alone on GPU {}: {silent} takes for yas beside them",
                self.ordinal
            );
        }
        self.allowance = Some(Allowance::all_but(unused));
        self
    }

    /// The memory of the GPU that yas uses in all, where something tells.
    #[must_use]
    pub fn own(&self) -> Option<Bytes> {
        on_api!(Api = &self.api =>
            Cuda(device) { device.managed()?.taken() }
            OpenCl(card) { Some(Bytes(card.held())) }
        )
    }

    /// The GPU, whose passes may, if `allowed`, multiply f16 and BF16 matrices in f16 from the count of tokens at
    /// which that outruns the tiles in f32, and sum the products of those in STQ and EXL3 in f16 where that is timed
    /// sooner: the products then differ slightly.
    #[must_use]
    pub fn with_f16_products(mut self, allowed: bool) -> Self {
        self.f16_products = allowed;
        self
    }

    /// The GPU, whose passes may, if `allowed`, round matrices and tokens to FP8 where they would multiply in f16 and it
    /// [has the kernels](Gpu::without_fp8): the products then differ.
    #[must_use]
    pub fn with_fp8_products(mut self, allowed: bool) -> Self {
        self.fp8_products = allowed;
        self
    }

    /// Why it never rounds products to FP8, if so.
    #[must_use]
    pub fn without_fp8(&self) -> Option<&'static str> {
        self.architecture.without_fp8(self.own)
    }

    /// The option that turns off the kernels written for its architecture alone, if there are some.
    #[must_use]
    pub fn opt_out(&self) -> Option<&'static str> {
        self.architecture.opt_out()
    }

    /// The tiled kernel for `tokens` tokens of a matrix of `kind` with `rows` rows of `cols`
    /// values, which starts `start` bytes into its memory, and the tokens of its tiles.
    fn tiled_kernel(
        &self,
        kind: WeightType,
        rows: usize,
        cols: usize,
        tokens: usize,
        start: usize,
    ) -> Option<(&Kernel, u32)> {
        let multiprocessors = self.multiprocessors as usize;
        // Fewer tiles than multiprocessors take as long as one for each.
        let tiles = tiles_of(TILE_TOKENS[0], rows, tokens);
        let many = rows * tokens >= self.counts.tiled_from * tiles.max(multiprocessors);
        let fits = cols.is_multiple_of(TILE_COLS) && start.is_multiple_of(TILE_ALIGN);
        let floats = (many && fits).then(|| self.floats_of(kind)).flatten()?;
        let at = tile_for(rows, tokens, multiprocessors * self.counts.float_tiles);
        Some((&floats.tiled[at], TILE_TOKENS[at]))
    }

    /// The kernel that multiplies `tokens` tokens in f32 with `rows` rows of `kind` in tiles, to the bits of
    /// [`Gpu::matrix_kernel`], and its launch, where it outruns that one.
    fn in_order_kernel(
        &self,
        kind: WeightType,
        rows: usize,
        tokens: usize,
    ) -> Option<(&Kernel, LaunchConfig)> {
        let tiles = self.levels_of(kind)?.in_order.as_ref()?;
        let (kernel, config) = in_order_launch(tiles, rows, tokens);
        // Fewer tiles than multiprocessors take as long as one for each.
        let (across, along, _) = config.grid_dim;
        let blocks = (across * along).max(self.multiprocessors) as usize;
        let many = tokens > FEW_TOKENS && rows * tokens >= IN_ORDER_FROM * blocks;
        many.then_some((kernel, config))
    }

    /// The even-share row kernel for `kind`'s floats: up to a warp's tokens, or less work than the first form takes.
    fn few_kernel(&self, kind: WeightType, rows: usize, tokens: usize) -> Option<&Kernel> {
        let floats = self.floats_of(kind)?;
        let forms = floats.warp_rows.as_ref();
        let little = forms.is_some_and(|forms| rows * tokens < forms.from[0]);
        (tokens <= TOKENS_PER_WARP as usize || little).then_some(&floats.few)
    }

    /// The place in [`ROW_FORMS`] of the form for `tokens` tokens of a matrix of `kind` with `rows` rows, where one of
    /// several rows a warp outran the others.
    fn warp_rows_at(&self, kind: WeightType, rows: usize, tokens: usize) -> Option<usize> {
        let warp_rows = self.floats_of(kind)?.warp_rows.as_ref()?;
        row_form_for(warp_rows.from, warp_rows.tokens, rows, tokens)
    }

    /// How matrices of `kind` multiply many tokens.
    fn many_of(&self, kind: WeightType) -> &Many<Kernel> {
        self.products[kind as usize].many()
    }

    /// Whether products may round to FP8, and the GPU has kernels for it.
    fn takes_fp8(&self) -> bool {
        self.fp8_products && self.backend().fp8().is_some()
    }

    /// The way in whole blocks that suits the products of `tokens` tokens in f32 with `rows` rows of `kind` by their count.
    fn counted_rows(&self, kind: WeightType, rows: usize, tokens: usize) -> Way {
        if self.in_order_kernel(kind, rows, tokens).is_some() {
            Way::TilesInOrder
        } else if let Some(at) = self.warp_rows_at(kind, rows, tokens) {
            FORM_WAYS[at]
        } else if self.few_kernel(kind, rows, tokens).is_some() {
            Way::FewTokensAWarp
        } else {
            Way::WarpARow
        }
    }

    /// The way, of those that `runs` takes, that `tokens` tokens in f32 multiply with `rows` rows of `kind` in rows until the
    /// ways are timed.
    fn begun_rows(
        &self,
        kind: WeightType,
        rows: usize,
        tokens: usize,
        runs: impl Fn(Way) -> bool,
    ) -> Way {
        let counted = self.counted_rows(kind, rows, tokens);
        if tokens > 1 || counted != Way::FewTokensAWarp {
            return counted;
        }
        let begins = self.backend().one_token_rows();
        let way = match (begins.ahead, begins.half_blocks) {
            (true, true) => Way::StepsAheadInHalfBlocks,
            (true, false) => Way::StepsAhead,
            (false, true) => Way::HalfBlocks,
            (false, false) => counted,
        };
        if runs(way) { way } else { counted }
    }

    /// The kernel and launch that multiply `tokens` tokens in f32 with `rows` rows of `kind` in `way`, where there is one.
    fn rows_in_way(
        &self,
        way: Way,
        kind: WeightType,
        rows: usize,
        tokens: usize,
    ) -> Option<(&Kernel, LaunchConfig)> {
        let few = TokenCount::of(tokens) <= TOKENS_OF_HALF_BLOCKS;
        let whole = match way {
            Way::HalfBlocks if few => self.counted_rows(kind, rows, tokens),
            Way::HalfBlocks => return None,
            Way::StepsAheadInHalfBlocks => Way::StepsAhead,
            way => return self.rows_in_blocks(way, Warps(ROWS_PER_BLOCK), kind, rows, tokens),
        };
        let halves = !matches!(whole, Way::WarpARow | Way::TilesInOrder);
        let half = Warps(ROWS_PER_HALF_BLOCK);
        let launch = halves.then(|| self.rows_in_blocks(whole, half, kind, rows, tokens));
        // The rows of one block are the same work in half of one.
        launch?.filter(|(_, config)| config.grid_dim.0 > 1)
    }

    /// [`Gpu::rows_in_way`] for a `way` of whole blocks, in blocks of `warps` where they are of the row kernels.
    fn rows_in_blocks(
        &self,
        way: Way,
        warps: Warps,
        kind: WeightType,
        rows: usize,
        tokens: usize,
    ) -> Option<(&Kernel, LaunchConfig)> {
        let (rows_in, tokens_in) = (u32::try_from(rows).ok()?, u32::try_from(tokens).ok()?);
        let (multiprocessors, share) = (self.multiprocessors, self.backend().row_share());
        let launch = |kernel, rows_per_warp, token_blocks| {
            let row_blocks = rows_in.div_ceil(warps.0 * rows_per_warp);
            let config = LaunchConfig {
                grid_dim: (row_blocks, token_blocks, 1),
                block_dim: (warps.threads(), 1, 1),
                shared_mem_bytes: 0,
            };
            (kernel, config)
        };
        let row_blocks = rows_in.div_ceil(ROWS_PER_BLOCK);
        if let Some(at) = FORM_WAYS.iter().position(|of| *of == way) {
            let (kernels, form) = (self.floats_of(kind)?.warp_rows.as_ref()?, ROW_FORMS[at]);
            let row_blocks = rows_in.div_ceil(ROWS_PER_BLOCK * form.rows);
            let blocks = form_blocks(form, row_blocks, tokens_in, multiprocessors);
            return Some(launch(&kernels.kernels[at], form.rows, blocks));
        }
        // TODO: count only the multiprocessors a spread launch beside leaves free, once `launch_spread` tells.
        let shared = |share| token_blocks(row_blocks, tokens_in, multiprocessors, share);
        let few = |share| {
            let kernel = &self.floats_of(kind)?.few;
            Some(launch(kernel, 1, shared(share)))
        };
        let alone = RowShare {
            alone: BLOCKS_PER_MULTIPROCESSOR,
            ..share
        };
        let four = RowShare {
            alone: 0,
            tokens: 4,
        };
        match way {
            Way::FewTokensAWarp => few(share),
            Way::ATokenABlock if shared(alone) != shared(share) => few(alone),
            Way::FourTokensABlock if ![alone, share].map(shared).contains(&shared(four)) => {
                few(four)
            }
            // TODO: offer it to 2 tokens of a block each too: a layer of Qwen4-35B 0.7 us less on a 2080 Ti, the same on an A40.
            Way::StepsAhead if tokens == 1 => {
                self.few_kernel(kind, rows, tokens)?;
                Some(launch(self.floats_of(kind)?.ahead.as_ref()?, 1, tokens_in))
            }
            Way::WarpARow => {
                let blocks = group_blocks(row_blocks, tokens_in, self.resident_blocks);
                Some(launch(self.matrix_kernel(kind), 1, blocks))
            }
            Way::TilesInOrder => {
                let tiles = self.levels_of(kind)?.in_order.as_ref()?;
                Some(in_order_launch(tiles, rows, tokens))
            }
            _ => None,
        }
    }

    /// The kernel that multiplies any tokens, in f32, with matrices of `kind`.
    fn matrix_kernel(&self, kind: WeightType) -> &Kernel {
        match &self.products[kind as usize] {
            Product::Floats(floats) => &floats.rows,
            Product::Levels(levels) => {
                (levels.int8.floats.as_ref()).expect("rows of a width the int8 kernels take")
            }
        }
    }

    /// What multiplies matrices of `kind`, where they hold floats.
    fn floats_of(&self, kind: WeightType) -> Option<&Floats<Kernel>> {
        match &self.products[kind as usize] {
            Product::Floats(floats) => Some(floats),
            Product::Levels(_) => None,
        }
    }

    /// What multiplies matrices of `kind`, where they hold int8 levels.
    fn levels_of(&self, kind: WeightType) -> Option<&Levels<Kernel>> {
        match &self.products[kind as usize] {
            Product::Floats(_) => None,
            Product::Levels(levels) => Some(levels),
        }
    }

    /// The GPU's multiprocessors, each running at least one block at a time.
    pub(crate) fn multiprocessors(&self) -> u32 {
        self.multiprocessors
    }

    /// Blocks of `shared` bytes of shared memory each that the GPU's multiprocessors hold at once: one each for a
    /// kernel that declares its memory itself and gives 0.
    pub(crate) fn blocks_sharing(&self, shared: u32) -> usize {
        self.multiprocessors as usize * self.spread_shared.checked_div(shared as usize).unwrap_or(1)
    }

    /// Blocks of `threads` threads of `function` the GPU runs at once, at most one a
    /// multiprocessor: on CUDA and HIP one each, as a cooperative launch checks; on Intel's OpenCL as many
    /// as it counts for the kernel's registers and local memory.
    pub(crate) fn blocks_at_once(&self, function: &Function, threads: u32) -> u32 {
        (self.stream.resident_groups(function, threads)).map_or(self.multiprocessors, |groups| {
            groups.min(self.multiprocessors)
        })
    }

    /// Whether the GPU may hold back blocks of a cooperative launch until others end: OpenCL counts
    /// what runs at once and promises nothing, and HIP does on cards without queues for such launches, where CUDA
    /// refuses a launch it cannot run at once.
    pub(crate) fn holds_back_blocks(&self) -> bool {
        on_api!(Api = &self.api =>
            Cuda(_) { false }
            Hip(device) { !device.cooperates() }
            OpenCl(_) { true }
        )
    }

    /// Whether [`Gpu::grouped_products`] takes `matrix`.
    pub(crate) fn groups(&self, matrix: &GpuMatrix) -> bool {
        self.int8_of(matrix).is_some()
    }

    /// The int8 kernels that take `matrix`.
    fn int8_of(&self, matrix: &GpuMatrix) -> Option<&Int8<Kernel>> {
        self.int8_for(matrix.kind()?, matrix.cols())
    }

    /// The int8 kernels for matrices of `kind` with `cols` columns, which they take 128 a step.
    fn int8_for(&self, kind: WeightType, cols: usize) -> Option<&Int8<Kernel>> {
        let levels = self.levels_of(kind).filter(|_| cols.is_multiple_of(128));
        levels.map(|levels| &levels.int8)
    }

    /// The kernels of [`Gpu::int8_for`] for a token to a few, which take 64 columns a step, an odd number of steps where
    /// the rows then start at whole words.
    // TODO: take such rows of MXFP4 and Q2_0, whose decoders read words from where a row starts.
    fn few_int8_for(&self, kind: WeightType, cols: usize) -> Option<&Int8<Kernel>> {
        let layout = kind.format().layout();
        let words = cols.is_multiple_of(64)
            && (cols / layout.block * layout.bytes).is_multiple_of(size_of::<u32>());
        let levels = (self.levels_of(kind)).filter(|_| cols.is_multiple_of(128) || words);
        levels.map(|levels| &levels.int8)
    }

    /// Names the products of `matrix` where it holds int8 levels and neither the int8 kernels nor the
    /// [`InOrder`] ones take its width.
    pub(crate) fn general_products(&self, matrix: &GpuMatrix) -> Option<String> {
        let (kind, cols) = (matrix.kind()?, matrix.cols());
        let general =
            self.levels_of(kind)?.in_order.is_none() && self.int8_for(kind, cols).is_none();
        general.then(|| format!("products of {kind:?} rows {cols} wide"))
    }

    /// Whether the GPU multiplies tokens with a matrix of `kind` with `cols` columns in int8.
    #[cfg(test)]
    pub(crate) fn multiplies_in_int8(&self, kind: WeightType, cols: usize) -> bool {
        self.int8_for(kind, cols).is_some()
    }

    /// The blocks, and the threads of each, of a launch that multiplies a single token with the rows
    /// of `matrix` as its type's single-token int8 kernel does.
    ///
    /// # Panics
    ///
    /// When the GPU does not multiply `matrix` in int8.
    pub(crate) fn single_launch(&self, matrix: &GpuMatrix) -> (u32, u32) {
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let kernels = self.int8_of(matrix).expect("an int8 matrix");
        (
            single_blocks(&kernels.single, rows, cols),
            kernels.single.threads,
        )
    }

    /// Each `cols`-wide token of `x` as an int8 row: its values, then a scale and a sum of each
    /// group of them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn rounded_to_int8(
        &self,
        x: &Slice<f32>,
        cols: usize,
    ) -> Result<Buffer<u8>, GpuError> {
        self.rounded(Rounding::Plain, x, cols)
    }

    /// [`Gpu::rounded_to_int8`] by `rounding`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn rounded(
        &self,
        rounding: Rounding,
        x: &Slice<f32>,
        cols: usize,
    ) -> Result<Buffer<u8>, GpuError> {
        let tokens = x.len() / cols;
        // SAFETY: the rounding below writes every byte before anything reads them.
        let mut rounded = unsafe { self.unwritten::<u8>(tokens * int8_row_bytes(cols)) }?;
        self.round_to_int8(rounding, &x.slice(..), cols, &mut rounded.slice_mut(..))?;
        Ok(rounded)
    }

    /// Rounds the tokens of `x`, each `cols` floats, by `rounding` into their int8 rows at the start
    /// of `rounded`, as [`Gpu::rounded_to_int8`] gives them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn round_to_int8(
        &self,
        rounding: Rounding,
        x: &View<f32>,
        cols: usize,
        rounded: &mut ViewMut<u8>,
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
        let threads = u32::try_from(cols / ROUNDED_AT_ONCE).map_err(|_| too_large())?;
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let config = LaunchConfig {
            grid_dim: (count, threads.div_ceil(INT8_THREADS), 1),
            block_dim: (INT8_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let cols = i32::try_from(cols).map_err(|_| too_large())?;
        let (kernel, name) = match rounding {
            Rounding::Plain => (&self.common.round_to_int8, c"round_to_int8"),
            Rounding::Rotated => (&self.common.round_to_int8_rotated, c"round_to_int8_rotated"),
        };
        let mut launch = self.launcher(kernel);
        launch.arg(rounded).arg(x).arg(&cols);
        self.timed(name, x.len() * size_of::<f32>(), || {
            // SAFETY: the kernel reads `tokens` tokens of `cols` floats from `x` and writes each
            // token's int8 row to `rounded`, which holds `tokens` of them.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Sums the `parts` parts of `split`, each as long as `out`, into `out`, in order.
    fn sum_parts(
        &self,
        split: &Slice<f32>,
        out: &mut Slice<f32>,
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
        let mut launch = self.launcher(&self.common.sum_parts);
        launch.arg(split).arg(&mut *out).arg(&count).arg(&parts);
        self.timed(c"sum_parts", split.len() * size_of::<f32>(), || {
            // SAFETY: a thread reads one float of each part of `split` and writes one of `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The form of the wide tiles of those of `matrices`, all of one shape, that are of `kind`, each of which
    /// multiplies its span of `spans`.
    fn form_of_many(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        kind: WeightType,
    ) -> TileForm {
        let wide = (matrices.iter().zip(spans)).filter(|(matrix, (_, tokens))| {
            matrix.kind() == Some(kind) && *tokens > INT8_NARROW as usize
        });
        let tiles: usize = wide
            .map(|(_, (_, tokens))| tokens.div_ceil(INT8_WIDE as usize))
            .sum();
        let shape = (matrices.iter().find(|matrix| matrix.kind() == Some(kind)))
            .and_then(|matrix| TileShape::of(Launched::Together, matrix));
        match (shape, u32::try_from(tiles)) {
            (Some(shape), Ok(tiles @ 1..)) => self.tile_form(shape, TileCount(tiles)),
            _ => TileForm::Words,
        }
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of the int8 rows in
    /// `rounded`, or of the rows of it that `listed` names, into the same rows of `out`: a launch
    /// for each type of them and width of tile.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::groups`] refuses a matrix.
    pub(crate) fn grouped_products(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        rounded: &EachRounding<impl Deref<Target = Slice<u8>>>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            matrices.iter().all(|matrix| self.groups(matrix)),
            "matrices with grouped kernels"
        );
        let rows = |kind: WeightType| -> &Slice<u8> { rounded.get(kind.rounding()) };
        let sums = Sums::Grouped;
        self.for_few_tokens(sums, matrices, spans, |ways, all| {
            let (matrices, spans) = self.multiply_in_blocks(sums, ways, all, &rows, listed, out)?;
            // A tile takes as long for one token as for a whole tile of them.
            let (matrices, spans) =
                self.spread_few(sums, (&matrices, &spans), &rows, listed, out)?;
            let out = ProductsTo::Floats(out);
            self.grouped_with(&matrices, &spans, &rows, listed, out, |kind| {
                let levels = self
                    .levels_of(kind)
                    .expect("an int8 kernel for each expert");
                match &levels.grouped {
                    Grouped::Whole { kernel, shared } => GroupedKernels {
                        kernels: [kernel; 2],
                        wide: WHOLE_TOKENS,
                        rows: INT8_ROWS,
                        threads: INT8_THREADS,
                        shared: [*shared; 2],
                    },
                    Grouped::Halves { .. } | Grouped::Tiles => {
                        let int8 = &levels.int8;
                        let form = self.form_of_many(&matrices, &spans, kind);
                        GroupedKernels::tiles([int8.grouped_wide.in_form(form), &int8.grouped])
                    }
                }
            })
        })
    }

    /// Whether [`Gpu::grouped_squared_products`] takes `matrix` and a span of `tokens` tokens.
    pub(crate) fn squares(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        let sooner = |levels: &Levels<Kernel>| {
            let from = levels
                .int8
                .grouped_squared
                .as_ref()
                .map(|squared| squared.from);
            matches!(levels.grouped, Grouped::Tiles)
                && from.is_some_and(|from| TokenCount::of(tokens) >= from)
        };
        tokens > INT8_NARROW as usize
            && matrix.rows().is_multiple_of(INT8_ROWS as usize)
            && self.groups(matrix)
            && matrix
                .kind()
                .and_then(|kind| self.levels_of(kind))
                .is_some_and(sooner)
    }

    /// As [`Gpu::grouped_products`] for those of `matrices` that [`Gpu::squares`] takes, their products
    /// activated in the same launches; gives the other matrices with their spans.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `squared` does not hold the rows of the spans.
    pub(crate) fn grouped_squared_products<'m>(
        &self,
        matrices: &[&'m GpuMatrix],
        spans: &[(usize, usize)],
        rounded: &EachRounding<impl Deref<Target = Slice<u8>>>,
        listed: Option<&[u32]>,
        squared: SquaredRows,
    ) -> Result<spread::Spans<'m>, GpuError> {
        type Both<'m> = (spread::Spans<'m>, spread::Spans<'m>);
        let all = matrices.iter().copied().zip(spans.iter().copied());
        let ((matrices, spans), others): Both = {
            let (wide, others): (Vec<_>, Vec<_>) =
                all.partition(|&(matrix, (_, tokens))| self.squares(matrix, tokens));
            (wide.into_iter().unzip(), others.into_iter().unzip())
        };
        let Some(first) = matrices.first() else {
            return Ok(others);
        };
        let held = squared.weights.len();
        let bytes = held * int8_row_bytes(first.rows());
        assert!(
            spans.iter().all(|(first, tokens)| first + tokens <= held)
                && squared.taken.is_none_or(|taken| taken.len() == held),
            "a weight and a rounding for each row"
        );
        for rows in squared.rows.both_mut().into_iter().flatten() {
            assert!(rows.len() >= bytes, "the int8 rows");
        }
        let rows = |kind: WeightType| -> &Slice<u8> { rounded.get(kind.rounding()) };
        let to = ProductsTo::Squared(squared);
        // TODO: time these in pieces of 16 tokens too: S3_K ups of a read of 128 tokens take 16% less so on an A40, not activated.
        self.grouped_with(&matrices, &spans, &rows, listed, to, |kind| {
            let kernels = (self.levels_of(kind))
                .and_then(|levels| levels.int8.grouped_squared.as_ref())
                .expect("checked above");
            // TODO: time the forms of these tiles by themselves between answers, as `Gpu::tile_form` does the others'.
            let form = self.form_of_many(&matrices, &spans, kind);
            GroupedKernels::tiles([kernels.tiles.in_form(form); 2])
        })?;
        Ok(others)
    }

    /// Whether [`Gpu::few_grouped_products`] takes `matrix` and spans of `tokens` tokens.
    pub(crate) fn takes_few(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        tokens <= FEW_TOKENS && self.groups(matrix)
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
        rounded: &EachRounding<impl Deref<Target = Slice<u8>>>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            (matrices.iter().zip(spans)).all(|(m, &(_, tokens))| self.takes_few(m, tokens)),
            "int8 matrices that read a few tokens each"
        );
        let rows = |kind: WeightType| -> &Slice<u8> { rounded.get(kind.rounding()) };
        let tokens = spans.iter().map(|&(_, tokens)| tokens).sum();
        if matrices
            .iter()
            .all(|m| self.spreads(Sums::Single, m, tokens))
        {
            let row = |token: usize| listed.map_or(token, |listed| listed[token] as usize);
            let out = &mut out.slice_mut(..);
            return self.spread_products(Sums::Single, matrices, (spans, 1), row, &rows, out);
        }
        let cols = matrices.first().map_or(0, |matrix| matrix.cols());
        let out = ProductsTo::Floats(out);
        self.grouped_with(matrices, spans, &rows, listed, out, |kind| {
            let kernel = &self.int8_for(kind, cols).expect("checked above").spans_few;
            GroupedKernels {
                kernels: [kernel; 2],
                wide: FEW_TOKENS,
                rows: single_block_rows(kernel, cols),
                threads: kernel.threads,
                shared: [0; 2],
            }
        })
    }

    /// Whether [`Gpu::few_int8_products`] takes `matrices` and `tokens` tokens: those that
    /// [`Gpu::multiplies_singles`] takes, for more than one token up to [`FEW_TOKENS`] in one launch
    /// of a type.
    pub(crate) fn multiplies_few(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        let at_once = || {
            let one = matrices.len() <= MOST_MATRICES && runs(matrices).count() == 1;
            one || (matrices.iter()).all(|m| self.spreads(Sums::Single, m, tokens))
        };
        (1..=FEW_TOKENS).contains(&tokens)
            && self.multiplies_singles(matrices)
            && (tokens == 1 || at_once())
    }

    /// Whether [`Gpu::single_int8_products`] takes `matrices`: of one shape, that the GPU multiplies
    /// in int8.
    pub(crate) fn multiplies_singles(&self, matrices: &[&GpuMatrix]) -> bool {
        matrices.first().is_some_and(|first| {
            let of = |m: &GpuMatrix| (m.rows, m.cols);
            let alike = |m: &&GpuMatrix| of(m) == of(first);
            matrices.iter().all(|m| alike(m) && self.groups(m))
        })
    }

    /// Whether [`Gpu::matrix_table`] takes `matrices`: of one shape, that the GPU multiplies a few tokens with in int8,
    /// or ones in STQ or in EXL3.
    pub(crate) fn picks_among(&self, matrices: &[&GpuMatrix]) -> bool {
        let in_int8 = |m: &&GpuMatrix| {
            let kernels = m.kind().and_then(|kind| self.few_int8_for(kind, m.cols()));
            kernels.is_some()
        };
        matrices.first().is_some_and(|first| {
            let shaped = |m: &&GpuMatrix| (m.rows, m.cols) == (first.rows, first.cols);
            // TODO: a table for each, where a layer has some in STQ and some in EXL3.
            let in_tiles = |m: &&GpuMatrix| match (m.kind, first.kind) {
                (Kind::Stq(code), Kind::Stq(firsts)) => code.is_like(firsts),
                _ => false,
            };
            matrices.iter().all(shaped)
                && (matrices.iter().all(in_int8) || matrices.iter().all(in_tiles))
        })
    }

    /// Multiplies each of `matrices` with an int8 row of `rounded`, `stride` bytes after the row of
    /// the matrix before, into its rows of `out`, a matrix's after another's: in the fewest launches
    /// their types and number allow.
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
        rounded: &EachRounding<impl Deref<Target = Slice<u8>>>,
        stride: usize,
        out: &mut ViewMut<f32>,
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
    /// When [`Gpu::multiplies_few`] refuses `matrices`, or as [`Gpu::single_int8_products`].
    pub(crate) fn few_int8_products(
        &self,
        matrices: &[&GpuMatrix],
        rounded: &EachRounding<impl Deref<Target = Slice<u8>>>,
        stride: usize,
        tokens: usize,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            self.multiplies_few(matrices, tokens),
            "int8 matrices of one type and shape, and a few tokens"
        );
        let (count, rows, cols) = (matrices.len(), matrices[0].rows(), matrices[0].cols());
        let row_bytes = int8_row_bytes(cols);
        let rows_for = |kind: WeightType| -> &Slice<u8> {
            let rounded: &Slice<u8> = rounded.get(kind.rounding());
            assert!(
                rounded.len() >= (tokens * count - 1) * stride + row_bytes,
                "an int8 row for each matrix and token"
            );
            rounded
        };
        assert_eq!(
            out.len(),
            tokens * count * rows,
            "the matrices' rows for each token"
        );
        if stride.is_multiple_of(row_bytes) && self.few_spread(matrices, tokens) {
            let spans: Vec<(usize, usize)> = (0..count).map(|m| (m, tokens)).collect();
            let (spans, row) = ((&spans[..], count), |product| product * stride / row_bytes);
            return self.spread_products(Sums::Single, matrices, spans, row, &rows_for, out);
        }
        let mut at = 0;
        for some in runs(matrices).flat_map(|run| run.chunks(MOST_MATRICES)) {
            let rounded = rows_for(some[0].row_type()).slice(at * stride..);
            let its = at * tokens * rows..(at + some.len()) * tokens * rows;
            self.alike_int8_products(some, &rounded, stride, tokens, &mut out.slice_mut(its))?;
            at += some.len();
        }
        Ok(())
    }

    /// Whether `matrices` spread over the GPU for `tokens` tokens: each by [`Gpu::spreads`], or of
    /// types that alternate, which take fewer launches so.
    fn few_spread(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        let of = |kind| matrices.iter().any(|m| m.kind == Kind::Rows(kind));
        let kinds = WeightType::ALL.iter().filter(|&&kind| of(kind)).count();
        (matrices.iter()).all(|m| self.spreads(Sums::Single, m, tokens))
            || runs(matrices).count() > kinds
                && (matrices.iter()).all(|m| self.takes_spread(Sums::Single, m))
    }

    /// [`Gpu::few_int8_products`] of up to [`MOST_MATRICES`] matrices of one type: one launch.
    fn alike_int8_products(
        &self,
        matrices: &[&GpuMatrix],
        rounded: &View<u8>,
        stride: usize,
        tokens: usize,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let first = matrices[0];
        let (rows, cols) = (first.rows(), first.cols());
        let mut addresses = Matrices {
            at: [0; MOST_MATRICES],
        };
        let mut read = Reads::new(&self.stream);
        for (matrix, at) in matrices.iter().zip(&mut addresses.at) {
            *at = read.address(matrix);
        }
        let kernels = self.int8_of(first).expect("checked above");
        let kernel = if tokens == 1 {
            &kernels.grouped_single
        } else {
            &kernels.grouped_few
        };
        let config = LaunchConfig {
            grid_dim: (
                single_blocks(kernel, rows, cols),
                u32::try_from(matrices.len()).expect("at most MOST_MATRICES"),
                1,
            ),
            block_dim: (kernel.threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let stride = i32::try_from(stride).expect("a row's bytes fit in i32");
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = self.launcher(&kernel.function);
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
        self.timed(kernel.name, bytes, || {
            // SAFETY: each block reads its matrix, `rows` rows of `cols` values of their type, and
            // each token's int8 row of `rounded` for it, and writes its rows of that matrix's
            // products for each token in `out`, which holds `rows` floats a matrix and token.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(read);
        Ok(())
    }

    /// Whether [`Gpu::grouped_float_products`] takes `matrices` and `tokens` tokens: up to
    /// [`MOST_MATRICES`] of one shape and one type that has kernels for it, and up to [`FEW_TOKENS`].
    pub(crate) fn multiplies_grouped_floats(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        (self.grouped_floats_kernel(Way::StepsAhead, matrices, tokens)).is_some()
    }

    /// The kernel that multiplies `matrices`, each with its own columns of `tokens` tokens, in `way`, and the warps of its
    /// blocks, if one does.
    fn grouped_floats_kernel(
        &self,
        way: Way,
        matrices: &[&GpuMatrix],
        tokens: usize,
    ) -> Option<(&Kernel, Warps)> {
        let first = matrices.first()?;
        let of = |m: &GpuMatrix| (m.kind, m.rows, m.cols);
        let takes = matrices.len() <= MOST_MATRICES
            && tokens > 0
            && matrices.iter().all(|m| of(m) == of(first));
        let at = GROUPED_TOKENS.iter().position(|&most| tokens <= most)?;
        let floats = self.floats_of(first.kind()?)?;
        let whole = Warps(ROWS_PER_BLOCK);
        let (kernels, warps) = match way {
            Way::StepsAhead => (floats.grouped.as_ref()?, whole),
            Way::LongStepsAhead => (floats.grouped_long.as_ref()?, whole),
            // TODO: time the longer steps in half blocks too.
            Way::StepsAheadInHalfBlocks => {
                let half = Warps(ROWS_PER_HALF_BLOCK);
                // The rows of one block are the same work in half of one.
                let several = matrices.len() * first.rows() > half.0 as usize;
                let few = TokenCount::of(tokens) <= TOKENS_OF_HALF_BLOCKS;
                (several && few).then_some((floats.grouped.as_ref()?, half))?
            }
            _ => return None,
        };
        takes.then_some((&kernels[at], warps))
    }

    /// Multiplies each of `matrices` with its columns of the tokens of `x`, a token's for each matrix after
    /// another's, into its rows of `out`, which lie alike: one launch, with the floats each gives alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Gpu::multiplies_grouped_floats`] refuses `matrices`, or `x` or `out` does not hold whole tokens.
    // TODO: have yas time the longer steps for several matrices too: DeepSeek's 8 of 1,024 rows fill an A40.
    pub(crate) fn grouped_float_products(
        &self,
        matrices: &[&GpuMatrix],
        x: &Slice<f32>,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        self.grouped_floats_in_way(Way::StepsAhead, matrices, x, out)
    }

    /// [`Gpu::grouped_float_products`] in `way`, which a kernel takes `matrices` and the tokens in.
    fn grouped_floats_in_way(
        &self,
        way: Way,
        matrices: &[&GpuMatrix],
        x: &Slice<f32>,
        out: &mut ViewMut<f32>,
    ) -> Result<(), GpuError> {
        let (count, first) = (matrices.len(), matrices[0]);
        let tokens = x.len() / (count * first.cols());
        let (kernel, warps) = (self.grouped_floats_kernel(way, matrices, tokens))
            .expect("a few tokens and matrices of one shape, in floats");
        assert_eq!(x.len(), tokens * count * first.cols(), "whole tokens");
        assert_eq!(
            out.len(),
            tokens * count * first.rows(),
            "the matrices' rows for each token"
        );
        let mut addresses = Matrices {
            at: [0; MOST_MATRICES],
        };
        let mut read = Reads::new(&self.stream);
        for (matrix, at) in matrices.iter().zip(&mut addresses.at) {
            *at = read.address(matrix);
        }
        let rows = u32::try_from(count * first.rows()).expect("a launch's rows fit in u32");
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(warps.0), 1, 1),
            block_dim: (warps.threads(), 1, 1),
            shared_mem_bytes: 0,
        };
        let [count, tokens] =
            [count, tokens].map(|n| i32::try_from(n).expect("a few tokens and matrices"));
        let mut launch = self.launcher(&kernel.function);
        launch.arg(&addresses).arg(x).arg(out);
        launch.arg(&first.rows).arg(&first.cols);
        launch.arg(&count).arg(&tokens);
        let bytes = matrices.iter().map(|m| m.at.len()).sum();
        self.timed(kernel.name, bytes, || {
            // SAFETY: a warp reads a row of its matrix, `cols` floats of each token of `x` for that matrix, and
            // writes the row's float for each token in `out`, which holds `rows` floats a matrix and token.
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
        one_row_takes(matrices.len(), tokens)
            && self.groups(first)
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
        rounded: &Slice<u8>,
        tokens: usize,
        outs: &mut [&mut Slice<f32>],
    ) -> Result<(), GpuError> {
        let few = self.few_together(matrices, tokens);
        let runs = |way| few.runs(way);
        self.choose(few.choice, tokens, few.begun, runs, |way| {
            self.one_row_products_by(way, matrices, rounded, tokens, outs)
        })
    }

    /// [`Gpu::one_row_int8_products`] in `way`.
    fn one_row_products_by(
        &self,
        way: Way,
        matrices: &[&GpuMatrix],
        rounded: &Slice<u8>,
        tokens: usize,
        outs: &mut [&mut Slice<f32>],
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
        let kernels = self.int8_of(first).expect("checked above");
        let spread = (self.one_row_spread(matrices, tokens)).filter(|_| way == Way::Spread);
        let bulk = self.in_bulk(matrices).filter(|_| way == Way::InBulk);
        let a_block_each = if tokens == 1 {
            &kernels.one_row
        } else {
            &kernels.one_row_few
        };
        // The blocks before each matrix, or where the rows spread, the rows, or in bulk the tiles.
        let mut each = 0;
        let mut read = Reads::new(&self.stream);
        let mut held = Vec::with_capacity(matrices.len());
        for (m, (matrix, out)) in matrices.iter().zip(outs.iter_mut()).enumerate() {
            assert_eq!(out.len(), tokens * matrix.rows(), "the matrix's products");
            let (at, written) = out.device_ptr_mut(&self.stream);
            table.at[m] = read.address(matrix);
            table.out[m] = at;
            table.rows[m] = matrix.rows;
            table.first[m] = i32::try_from(each).expect("blocks and rows fit in i32");
            each += match (spread, bulk) {
                (Some(_), _) => matrix.rows.unsigned_abs(),
                (_, Some((_, tiles))) => tiles.over(matrix.rows()),
                _ => single_blocks(a_block_each, matrix.rows(), cols),
            };
            held.push(written);
        }
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let all = i32::try_from(each).expect("blocks and rows fit in i32");
        let lanes = bulk.map(|(_, tiles)| tiles.lanes.cast_signed());
        let bytes = matrices.iter().map(|m| m.at.len()).sum();
        let run = |kernel: &Kernel, config| {
            let mut launch = self.launcher(&kernel.function);
            launch.arg(&table).arg(rounded).arg(&first.cols);
            if tokens > 1 || spread.is_some() || bulk.is_some() {
                launch.arg(&count);
            }
            if spread.is_some() || bulk.is_some() {
                launch.arg(&all);
            }
            if let Some(lanes) = &lanes {
                launch.arg(lanes);
            }
            self.timed(kernel.name, bytes, || {
                // SAFETY: the blocks read each matrix, `rows` rows of `cols` values of their type, and
                // the tokens' int8 rows of `rounded`, and write each row of a matrix's output for
                // each token, which holds the matrix's rows a token.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
        };
        match (spread, bulk) {
            (Some((kernels, shared)), _) => {
                let of = (each as usize, shared);
                self.in_one_row_blocks(first, of, tokens, |way, config| {
                    run(&kernels.same_in(way).one_row, config)
                })?;
            }
            (_, Some((kernels, tiles))) => run(
                &kernels.one_row,
                LaunchConfig {
                    grid_dim: (each.min(self.bulk_blocks(tiles)), 1, 1),
                    block_dim: (tiles.threads, 1, 1),
                    shared_mem_bytes: tiles.shared,
                },
            )?,
            _ => run(
                a_block_each,
                LaunchConfig {
                    grid_dim: (each, 1, 1),
                    block_dim: (a_block_each.threads, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?,
        }
        drop((read, held));
        Ok(())
    }

    /// The table of `matrices`, of one shape that the GPU multiplies a single token with in int8, for
    /// [`Gpu::picked_int8_products`] to pick among on the GPU, or in STQ or EXL3, for [`Gpu::picked_stq_products`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the table.
    ///
    /// # Panics
    ///
    /// When every one of `matrices` is none, or they are not of such types and one shape.
    pub(crate) fn matrix_table(
        &self,
        matrices: &[Option<&GpuMatrix>],
    ) -> Result<MatrixTable, GpuError> {
        let there: Vec<&GpuMatrix> = matrices.iter().copied().flatten().collect();
        let first = *there.first().expect("a matrix for the table");
        assert!(self.picks_among(&there), "matrices of one shape to pick");
        let stq = match first.kind {
            Kind::Stq(code) => Some(stq::Listed::of(self, code, matrices.len())?),
            Kind::Rows(_) => None,
        };
        let of_kind = |kind| there.iter().find(|matrix| matrix.kind() == Some(kind));
        let bytes = MIXED.map(|kind| Some(of_kind(kind)?.at.len()));
        let mixed = (bytes.iter().flatten().count() > 1)
            .then(|| {
                Ok::<_, GpuError>(MixedTable {
                    bytes,
                    matrices: vec![MixedMatrix::default(); matrices.len()],
                    // SAFETY: the table is mended in every place before a kernel picks from it.
                    on_gpu: unsafe { self.unwritten(matrices.len()) }?,
                })
            })
            .transpose()?;
        let mut kinds: Vec<OfKind> = Vec::new();
        for (matrix, kind) in there.iter().filter_map(|m| Some((m, m.kind()?))) {
            let together = mixed.is_some() && MIXED.contains(&kind);
            if !together && kinds.iter().all(|of| of.kind != kind) {
                kinds.push(OfKind {
                    kind,
                    bytes: matrix.at.len(),
                    addresses: vec![0; matrices.len()],
                    // SAFETY: as above.
                    on_gpu: unsafe { self.unwritten(matrices.len()) }?,
                });
            }
        }
        kinds.sort_by_key(|of| of.bytes);
        let mut table = MatrixTable {
            kinds,
            mixed,
            stq,
            rows: first.rows,
            cols: first.cols,
            held: vec![None; matrices.len()],
            open: (0..matrices.len()).collect(),
        };
        self.mend_table(&mut table, |place| matrices[place])?;
        Ok(table)
    }

    /// Puts the matrix that `matrix` gives for a place of `table` there, for each place whose own was
    /// let go of.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take the addresses.
    ///
    /// # Panics
    ///
    /// When a matrix is not one that `table` takes.
    pub(crate) fn mend_table<'m>(
        &self,
        table: &mut MatrixTable,
        matrix: impl Fn(usize) -> Option<&'m GpuMatrix>,
    ) -> Result<(), GpuError> {
        let mut read = Reads::new(&self.stream);
        for &place in &table.open {
            let matrix = matrix(place);
            table.held[place] = matrix.map(|matrix| Arc::clone(&matrix.memory));
            assert!(
                matrix.is_none_or(|matrix| table.takes(matrix)),
                "a matrix of the table's shape and types"
            );
            if let Some(stq) = &mut table.stq {
                stq.put(self, place, matrix);
                continue;
            }
            let at = matrix.map(|matrix| (matrix.row_type(), read.address(matrix)));
            for of in &mut table.kinds {
                let own = at.filter(|&(kind, _)| kind == of.kind);
                of.addresses[place] = own.map_or(0, |(_, address)| address);
            }
            if let Some(mixed) = &mut table.mixed {
                mixed.matrices[place] = at.map_or_else(MixedMatrix::default, |(kind, address)| {
                    MixedMatrix::new(kind, address)
                });
            }
        }
        drop(read);
        // Small enough to pass the copies of experts that are queued.
        for of in &mut table.kinds {
            self.upload_into(&of.addresses, &mut of.on_gpu.slice_mut(..))?;
        }
        if let Some(mixed) = &mut table.mixed {
            self.upload_into(&mixed.matrices, &mut mixed.on_gpu.slice_mut(..))?;
        }
        if let Some(stq) = &mut table.stq {
            stq.send(self)?;
        }
        table.open.clear();
        Ok(())
    }

    /// Multiplies the matrix of `table` that each of `picks` names with the pick's int8 row of
    /// `rounded`, `stride` bytes after the row before, into its rows of `out`, a pick's after
    /// another's: one launch for the [`MIXED`] types, one for each other type. The picks name matrices in each of `runs`
    /// equal runs of `table` in turn, a run's products after the run's before; the rows of a pick that names none stay
    /// as they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `picks` is empty or not as many for each of at most [`FEW_TOKENS`] tokens, `table` lacks a
    /// matrix let go of or is not `runs` equal runs, `rounded` does not hold the picks' rows, or `out`
    /// does not hold their products.
    pub(crate) fn picked_int8_products(
        &self,
        table: &MatrixTable,
        picks: TokenPicks,
        rows: (&EachRounding<impl Deref<Target = Slice<u8>>>, usize),
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let from = self.backend().read_once_from();
        let once = |picked| reads_once(from, table.cols(), picks.tokens, picked);
        self.picked_products(table, picks, rows, runs, once, out)
    }

    /// [`Gpu::picked_int8_products`], reading a matrix once for several of its picks where [`Picked::by`] packs
    /// rows or `once` tells so of the bytes picked of a type.
    fn picked_products(
        &self,
        table: &MatrixTable,
        picks: TokenPicks,
        (rounded, stride): (&EachRounding<impl Deref<Target = Slice<u8>>>, usize),
        runs: usize,
        once: impl Fn(Bytes) -> bool,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let TokenPicks {
            tokens,
            per_row,
            awaited,
            in_order,
            ..
        } = picks;
        let count = picks.ids.len();
        let span = table.run_for(&picks, runs);
        let (rows, cols) = (table.rows.unsigned_abs(), table.cols());
        assert_eq!(out.len(), runs * count * rows as usize, "the picks' rows");
        let picked = Picked {
            rows: rows as usize,
            cols,
            count,
            runs,
            tokens,
            per_row,
            awaited,
            in_order,
            aside: (self.is_aside()).then_some(self.multiprocessors * self.counts.blocks_beside),
        };
        let of_all = |n: usize| u32::try_from(n).expect("fits in u32");
        let (a_token, runs_of) = (of_all(count / tokens), of_all(runs));
        // TODO: a kernel for whole tables of the mixed types, for heads in several of them.
        if let Some(mixed) = &table.mixed {
            let choice = Choice::MixedPicks {
                rows,
                columns: table.cols.unsigned_abs(),
                picks: a_token,
                runs: runs_of,
            };
            let runs_in = |way| picked.mixed_lanes(way).is_some();
            self.choose(choice, tokens, picked.begun_mixed(), runs_in, |way| {
                let lanes = picked.mixed_lanes(way).expect("a way it runs in");
                self.picked_mixed((table, mixed), picks, lanes, (rounded, stride), runs, out)
            })?;
        }
        for of in &table.kinds {
            let rounded: &Slice<u8> = rounded.get(of.kind.rounding());
            assert!(
                rounded.len() >= (count - 1) / per_row * stride + int8_row_bytes(cols),
                "an int8 row for each pick"
            );
            let spreads = (stride == int8_row_bytes(cols))
                .then(|| self.spreads_picked(of.kind))
                .flatten();
            let bytes = count * of.all_bytes() / span;
            let kind = picked::Kind {
                tokens: self.backend().picked_tokens(of.kind),
                tables: spreads.map(|spreads| spreads.tables),
                by_16_bytes: (self.few_int8_for(of.kind, cols))
                    .and_then(|int8| int8.picked_by_16_bytes.as_ref())
                    .map(|by| by.begins),
                bulk_row: (self.bulk[of.kind as usize].as_ref())
                    .and_then(|_| of.bytes.checked_div(table.rows()))
                    .map(|bytes| (bytes, self.counts.bulk)),
            };
            let room = self.spread_shared;
            let begun = match picked.begun(kind, room) {
                // Packed rows also share a read among up to four picks of their matrix.
                Way::WarpARow if once(Bytes(bytes)) => picked.packed(kind),
                way => way,
            };
            let choice = Choice::PickedRows {
                kind: Kind::Rows(of.kind),
                rows,
                columns: table.cols.unsigned_abs(),
                picks: a_token,
                runs: runs_of,
                awaited,
            };
            let runs_in = |way| picked.in_way(way, kind, room).is_some();
            self.choose(choice, tokens, begun, runs_in, |way| {
                let by = (picked.in_way(way, kind, room)).expect("a way it runs in");
                self.launch_picked_by(by, (table, of), picks, (rounded, stride), runs, out)
            })?;
        }
        Ok(())
    }

    /// Queues the products of the picks of one type `of` a table, as [`Gpu::picked_int8_products`] orders them, by the
    /// kernel that `by` names.
    fn launch_picked_by(
        &self,
        by: PickedBy,
        (table, of): (&MatrixTable, &OfKind),
        picks: TokenPicks,
        (rounded, stride): (&Slice<u8>, usize),
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (table.rows.unsigned_abs(), table.cols());
        let kernels = (self.few_int8_for(of.kind, cols)).expect("checked by the table");
        let sharing = by.sharing();
        let launch = match by {
            PickedBy::Spread {
                single,
                narrow,
                shared,
            } => {
                let spreads =
                    (self.spreads_picked(of.kind)).expect("a type with kernels that spread");
                let kernels = if narrow { spreads.narrow } else { spreads.wide };
                let kernel = if single {
                    &kernels.single
                } else {
                    &kernels.few
                };
                return self.spread_picked(
                    (kernel, shared),
                    (table, of),
                    picks,
                    rounded,
                    runs,
                    out,
                );
            }
            PickedBy::Packed { kernel, lanes } => {
                let lanes = u32::try_from(lanes).expect("at most 32 lanes");
                let kernel = match kernel {
                    Packing::One => &kernels.picked_packed_single,
                    Packing::Several => &kernels.picked_packed,
                    Packing::By16Bytes => {
                        let by = kernels.picked_by_16_bytes.as_ref();
                        &by.expect("a type with the kernel by 16 bytes").kernel
                    }
                };
                PickedLaunch {
                    kernel,
                    blocks: rows.div_ceil(kernel.threads / lanes),
                    for_all: false,
                    last: Some(lanes.cast_signed()),
                    shared: 0,
                    sharing,
                }
            }
            PickedBy::WholeTable => {
                let lanes = u32::try_from(single_lanes(cols)).expect("at most 32 lanes");
                let kernel = &kernels.whole_table;
                PickedLaunch {
                    kernel,
                    blocks: rows.div_ceil(kernel.threads / lanes),
                    for_all: true,
                    last: Some(lanes.cast_signed()),
                    shared: 0,
                    sharing,
                }
            }
            PickedBy::Rows => PickedLaunch {
                kernel: &kernels.picked,
                blocks: single_blocks(&kernels.picked, rows as usize, cols),
                for_all: false,
                last: None,
                shared: 0,
                sharing,
            },
            PickedBy::Bulk(tiles) => {
                let bulk = self.bulk[of.kind as usize].as_ref();
                let all = u32::try_from(runs * picks.ids.len()).expect("picks fit in u32");
                let each = (self.bulk_blocks(tiles) / all).max(1);
                PickedLaunch {
                    kernel: &bulk.expect("a type with kernels in bulk").picked,
                    blocks: tiles.over(rows as usize).min(each),
                    for_all: false,
                    last: Some(tiles.lanes.cast_signed()),
                    shared: tiles.shared,
                    sharing,
                }
            }
            PickedBy::Rounds(rounds) => self
                .picked_in_rounds(of.kind, (rows as usize, cols), rounds)
                .expect("a type with the kernel of several rounds"),
        };
        self.launch_picked(launch, (table, of), picks, (rounded, stride), runs, out)
    }

    /// [`Gpu::picked_int8_products`] of the [`MIXED`] types, in one launch with `lanes` threads to a row.
    fn picked_mixed(
        &self,
        (table, mixed): (&MatrixTable, &MixedTable),
        picks: TokenPicks,
        lanes: usize,
        (rounded, stride): (&EachRounding<impl Deref<Target = Slice<u8>>>, usize),
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let (function, name) = if picks.tokens == 1 {
            (&self.common.int8_picked_mixed_1, c"int8_picked_mixed_1")
        } else {
            (&self.common.int8_picked_mixed_8, c"int8_picked_mixed_8")
        };
        let count = picks.ids.len();
        let (at, read) = mixed.on_gpu.device_ptr(&self.stream);
        let mut from = MixedPicks {
            table: at,
            ..MixedPicks::default()
        };
        let mut held = vec![read];
        for rounding in mixed.types().map(|(kind, _)| kind.rounding()) {
            let rows: &Slice<u8> = rounded.get(rounding);
            assert!(
                rows.len() >= (count - 1) / picks.per_row * stride + int8_row_bytes(table.cols()),
                "an int8 row for each pick"
            );
            let (x, read) = rows.device_ptr(&self.stream);
            match rounding {
                Rounding::Plain => from.plain = x,
                Rounding::Rotated => from.rotated = x,
            }
            held.push(read);
        }
        let [lanes_arg, row_bytes, per_row, count_arg, span] =
            [lanes, stride, picks.per_row, count, table.len() / runs]
                .map(|n| i32::try_from(n).expect("fits in i32"));
        let [blocks, matrices] = [
            (table.rows() * lanes).div_ceil(MIXED_THREADS as usize),
            runs * count,
        ]
        .map(|n| u32::try_from(n).expect("blocks fit in u32"));
        let config = LaunchConfig {
            grid_dim: (blocks, matrices, 1),
            block_dim: (MIXED_THREADS, 1, 1),
            shared_mem_bytes: if mixed.has(WeightType::S2_E8P) {
                NIBBLES
            } else {
                0
            },
        };
        // TODO: multiply a layer's downs in the launch of its gates: 0.10 ms a pass less for one token on an A40.
        let mut launch = self.launcher(function);
        launch
            .arg(&from)
            .arg(picks.ids)
            .arg(out)
            .arg(&table.rows)
            .arg(&table.cols)
            .arg(&row_bytes)
            .arg(&per_row)
            .arg(&count_arg)
            .arg(&span)
            .arg(&lanes_arg);
        let reads = || PickedReads {
            places: mixed.at_places().collect(),
            runs,
            sharing: picked::SHARING,
        };
        self.timed_picks(name, picks.ids, reads, || {
            // SAFETY: each block reads the matrix its pick names in its run, held by the table, `rows`
            // rows of `cols` values of the type its number names, or none where that is of a type not
            // mixed, and the int8 rows of its rounding of the picks it takes, and writes the `rows` floats
            // of `out` of each of them, which no other block of any launch takes.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(held);
        Ok(())
    }

    /// The kernel whose blocks take `rounds` rounds of `rows` rows of `cols` columns, where `kind` has it.
    fn picked_in_rounds(
        &self,
        kind: WeightType,
        (rows, cols): (usize, usize),
        rounds: u32,
    ) -> Option<PickedLaunch<'_>> {
        let Few::Rows {
            picked_rounds: kernel,
            ..
        } = &self.levels_of(kind)?.few
        else {
            return None;
        };
        Some(PickedLaunch {
            kernel,
            blocks: single_blocks(kernel, rows, cols).div_ceil(rounds),
            for_all: false,
            last: Some(rounds.cast_signed()),
            shared: 0,
            sharing: PickedBy::Rounds(rounds).sharing(),
        })
    }

    /// Multiplies the matrices `of` a type of `table` that `picks` name in each of its `runs` runs
    /// with the kernel given, as [`Gpu::picked_int8_products`], which checks the picks.
    fn launch_picked(
        &self,
        PickedLaunch {
            kernel,
            blocks,
            for_all,
            last,
            shared,
            sharing,
        }: PickedLaunch<'_>,
        (table, of): (&MatrixTable, &OfKind),
        picks: TokenPicks,
        (rounded, stride): (&Slice<u8>, usize),
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let count = picks.ids.len();
        let over = runs * count / if for_all { picks.tokens } else { 1 };
        let config = LaunchConfig {
            grid_dim: (blocks, u32::try_from(over).expect("picks fit in u32"), 1),
            block_dim: (kernel.threads, 1, 1),
            shared_mem_bytes: shared,
        };
        let [row_bytes, per_row, count_arg, span] =
            [stride, picks.per_row, count, table.len() / runs]
                .map(|n| i32::try_from(n).expect("fits in i32"));
        let mut launch = self.launcher(&kernel.function);
        launch
            .arg(&*of.on_gpu)
            .arg(picks.ids)
            .arg(rounded)
            .arg(out)
            .arg(&table.rows)
            .arg(&table.cols)
            .arg(&row_bytes)
            .arg(&per_row)
            .arg(&count_arg)
            .arg(&span);
        if let Some(last) = &last {
            launch.arg(last);
        }
        let reads = || PickedReads {
            places: of.at_places().collect(),
            runs,
            sharing,
        };
        self.timed_picks(kernel.name, picks.ids, reads, || {
            // SAFETY: each block reads the matrix its pick names in its run, held by the table, `rows`
            // rows of `cols` values of the kernel's type, or none where that is of another, and the
            // int8 rows of `rounded` of the picks it takes, and writes the `rows` floats of `out` of
            // each of them, which no other block of any launch takes.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Whether [`Gpu::grouped_half_products`] takes matrices of `kind`, and then outruns
    /// [`Gpu::grouped_products`] on them.
    pub(crate) fn halves(&self, kind: WeightType) -> bool {
        let grouped = self.levels_of(kind).map(|levels| &levels.grouped);
        matches!(grouped, Some(Grouped::Halves { .. }))
    }

    /// The form of the tokens that `matrices` multiply together in, in a pass of `tokens`: FP8 where the GPU may round to
    /// it and has kernels for all of them, f16 where that outruns int8 for all of them, int8 where all have grouped
    /// kernels, else floats, which every matrix takes.
    pub(crate) fn form(&self, matrices: &[&GpuMatrix], tokens: usize) -> Form {
        let halves = |matrix: &&GpuMatrix| matrix.kind().is_some_and(|kind| self.halves(kind));
        let in_fp8 = |matrix: &&GpuMatrix| {
            let takes = |kind| self.groups_in_fp8(kind, matrix.cols(), tokens);
            matrix.kind().is_some_and(takes)
        };
        if matrices.iter().all(in_fp8) {
            Form::Fp8
        } else if matrices.iter().all(halves) {
            Form::Half
        } else if matrices.iter().all(|matrix| self.groups(matrix)) {
            Form::Int8(Roundings::taken_by(matrices.iter().copied()))
        } else {
            Form::Floats
        }
    }

    /// The forms in which experts' matrices of `kind` with `cols` columns read their picks of
    /// `tokens` tokens, by the form [`Gpu::form`] gives several of them.
    pub(crate) fn grouped_reads(&self, kind: WeightType, cols: usize, tokens: usize) -> Forms {
        let from_halves = || self.halves(kind) || self.groups_in_fp8(kind, cols, tokens);
        if tokens > FEW_TOKENS && from_halves() {
            Forms::HALVES
        } else if self.int8_for(kind, cols).is_some() {
            Forms::int8(kind.rounding())
        } else {
            Forms::FLOATS
        }
    }

    /// The tokens of `x`, each `cols` values, in `form`, in a buffer for `capacity` tokens that
    /// those of `x` start.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn token_rows(
        &self,
        x: &View<f32>,
        cols: usize,
        capacity: usize,
        form: Form,
    ) -> Result<TokenRows<'static>, GpuError> {
        Ok(match form {
            Form::Half => TokenRows::Half(self.halved(x, capacity * cols)?),
            Form::Fp8 => {
                let halves = self.halved(x, x.len())?;
                TokenRows::Fp8(self.rows_in_fp8(&halves.slice(..), cols, capacity)?)
            }
            Form::Int8(roundings) => TokenRows::Int8(roundings.each(|rounding| {
                // SAFETY: the rounding writes the rows of `x`'s tokens; only those are read.
                let mut rows = unsafe { self.unwritten::<u8>(capacity * int8_row_bytes(cols)) }?;
                self.round_to_int8(rounding, x, cols, &mut rows.slice_mut(..))?;
                Ok::<_, GpuError>(Int8Rows::Own(rows))
            })?),
            Form::Floats => {
                // SAFETY: the copy writes the rows of `x`'s tokens; only those are read.
                let mut rows = unsafe { self.unwritten::<f32>(capacity * cols) }?;
                let mut tokens = rows.slice_mut(..x.len());
                self.stream.copy(x, &mut tokens)?;
                TokenRows::Floats(rows)
            }
        })
    }

    /// Multiplies each of `matrices`, all of one shape, with its span of the rows of `x`, or of
    /// the rows of it that `listed` names, into the same rows of `out`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the form of `x` is neither floats nor the one [`Gpu::form`] gives.
    pub(crate) fn grouped(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &TokenRows,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        match x {
            TokenRows::Int8(rounded) => {
                self.grouped_products(matrices, spans, rounded, listed, out)
            }
            TokenRows::Half(half) => self.grouped_half_products(matrices, spans, half, listed, out),
            TokenRows::Fp8(rows) => self.grouped_fp8_products(matrices, spans, rows, listed, out),
            TokenRows::Floats(floats) => self.each_product(matrices, spans, floats, listed, out),
        }
    }

    /// [`Gpu::grouped`] over the tokens' floats: those in STQ and EXL3 together, each other matrix in the launches it
    /// takes alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn each_product(
        &self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &Slice<f32>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let all = matrices.iter().copied().zip(spans.iter().copied());
        let (in_stq, others): (Vec<_>, Vec<_>) = all.partition(|(matrix, _)| matrix.is_in_stq());
        if !in_stq.is_empty() {
            self.stq_products(&in_stq, x, listed, out)?;
        }
        if others.is_empty() {
            return Ok(());
        }
        let end = spans.iter().map(|&(first, tokens)| first + tokens).max();
        let in_order: Vec<u32>;
        let listed = if let Some(listed) = listed {
            listed
        } else {
            in_order = (0..u32::try_from(end.unwrap_or(0)).expect("tokens fit in u32")).collect();
            &in_order
        };
        let listed = self.upload(listed)?;
        for (matrix, (first, tokens)) in others {
            if tokens == 0 {
                continue;
            }
            let (rows, cols) = (matrix.rows(), matrix.cols());
            // SAFETY: the copy writes every row before the product reads them.
            let mut inputs = unsafe { self.unwritten::<f32>(tokens * cols) }?;
            let its = listed.slice(first..first + tokens);
            self.gather(&x.slice(..), &its, cols, &mut inputs.slice_mut(..))?;
            // SAFETY: the product writes every float before the copy reads them.
            let mut products = unsafe { self.unwritten::<f32>(tokens * rows) }?;
            matrix.apply(self, &*inputs, &mut products)?;
            let mut out = out.slice_mut(first * rows..(first + tokens) * rows);
            self.stream.copy(&products.slice(..), &mut out)?;
        }
        Ok(())
    }

    /// Queues the products of `tokens` tokens with matrices of `cols` columns on the tensor cores by
    /// `multiply` with its shared memory, into each matrix's of `outs` a token's after another's. The
    /// matrices' rows lie one after another, each one's from a whole tile of rows on.
    fn rows_products(
        &self,
        (multiply, shared): (&Kernel, u32),
        rows: &LongRows,
        outs: &mut [ViewMut<f32>],
        [cols, tokens]: [usize; 2],
    ) -> Result<(), GpuError> {
        assert!(outs.len() <= HALF_MATRICES, "matrices the kernel takes");
        let tile = HALF_GEMM_TILE as usize;
        let mut of = HalfOuts {
            out: [0; HALF_MATRICES],
            first: [i32::MAX; HALF_MATRICES],
            rows: [0; HALF_MATRICES],
        };
        let mut held = Vec::with_capacity(outs.len());
        let mut all: usize = 0;
        for (m, out) in outs.iter_mut().enumerate() {
            let (first, rows) = (all.next_multiple_of(tile), out.len() / tokens);
            assert_eq!(out.len(), tokens * rows, "{tokens} outputs");
            all = first + rows;
            let too_large = |_| GpuError::TooLarge { rows: all, cols };
            let (at, written) = out.device_ptr_mut(&self.stream);
            of.out[m] = at;
            of.first[m] = i32::try_from(first).map_err(too_large)?;
            of.rows[m] = i32::try_from(rows).map_err(too_large)?;
            held.push(written);
        }
        let values = [all * cols, tokens * cols];
        assert_eq!(rows.values(), values, "a value a weight, and a token's");
        let too_large = |_| GpuError::TooLarge { rows: all, cols };
        let blocks = all.div_ceil(tile) * tokens.div_ceil(tile);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).map_err(too_large)?, 1, 1),
            block_dim: (HALF_GEMM_THREADS, 1, 1),
            shared_mem_bytes: shared,
        };
        let n = |n: usize| i32::try_from(n).map_err(too_large);
        let sizes = [n(all)?, n(cols)?, n(tokens)?];
        let mut launch = self.launcher(&multiply.function);
        let bytes = match rows {
            LongRows::Halves { weights, x } => {
                launch.arg(*weights).arg(*x);
                weights.num_bytes()
            }
            LongRows::Fp8 { weights, x } => {
                launch.arg(&weights.codes).arg(&weights.scales);
                launch.arg(&x.codes).arg(&x.scales);
                weights.codes.num_bytes()
            }
        };
        launch.arg(&of);
        for size in &sizes {
            launch.arg(size);
        }
        self.timed(multiply.name, bytes, || {
            // SAFETY: the kernel reads the matrices' rows of `cols` values and `tokens` rows of tokens,
            // which `rows` holds, and writes each matrix's products of the tokens to its output, which
            // holds them.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(held);
        Ok(())
    }

    /// Each value of `x` as an f16, at the start of a buffer of `len`.
    pub(crate) fn halved(&self, x: &View<f32>, len: usize) -> Result<Buffer<f16>, GpuError> {
        // SAFETY: the conversion writes the values of `x`; only those are read.
        let mut half = unsafe { self.unwritten::<f16>(len) }?;
        self.halve(x, &mut half.slice_mut(..))?;
        Ok(half)
    }

    /// Whether `matrix` multiplies `tokens` tokens from their plain int8 rows.
    pub(crate) fn takes_int8(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        (matrix.kind()).is_some_and(|kind| self.reads_int8(kind, matrix.cols(), tokens))
    }

    /// Whether a matrix of `kind` with `cols` columns multiplies `tokens` tokens from their plain
    /// int8 rows.
    pub(crate) fn reads_int8(&self, kind: WeightType, cols: usize, tokens: usize) -> bool {
        self.rounding_of(kind, cols, tokens) == Some(Rounding::Plain)
    }

    /// The rounding of the int8 rows that a matrix of `kind` with `cols` columns multiplies `tokens`
    /// tokens from, where it does so.
    pub(crate) fn rounding_of(
        &self,
        kind: WeightType,
        cols: usize,
        tokens: usize,
    ) -> Option<Rounding> {
        let int8 = self.decode_half_for(kind, tokens, cols).is_none()
            && self.int8_for(kind, cols).is_some();
        int8.then(|| kind.rounding())
    }

    /// The kernels that decode matrices of `kind` with `cols` columns to f16 for `tokens` tokens and
    /// then multiply them, and the second's shared memory, where that outruns the tiles.
    fn decode_half_for(
        &self,
        kind: WeightType,
        tokens: usize,
        cols: usize,
    ) -> Option<(&Kernel, &Kernel, u32)> {
        self.products[kind as usize]
            .many()
            .in_half(kind, tokens, cols)
    }

    /// [`Gpu::decode_half_for`] of a launch that would take tiles, from fewer tokens on where the GPU may.
    fn decode_half_at(
        &self,
        kind: WeightType,
        tokens: usize,
        cols: usize,
    ) -> Option<(&Kernel, &Kernel, u32)> {
        let many = self.products[kind as usize].many();
        many.in_half_over_tiles(kind, tokens, cols, self.f16_products)
    }

    /// The kernel of `kind` in tiles of [`INT8_WIDER`] tokens, where the GPU has one.
    fn wider_of(&self, kind: WeightType) -> Option<Int8Tile<'_>> {
        match &self.levels_of(kind)?.many {
            Many::Wider { kernel, shared, .. } => Some(Int8Tile {
                kernel,
                tokens: INT8_WIDER,
                threads: kernel.threads,
                shared: *shared,
                at_once: 1,
            }),
            Many::Decoded { .. } | Many::Tiles => None,
        }
    }

    /// The tile of `kernels`, those of `kind`, that a launch of `count` tokens takes, in `form` where it has
    /// more tokens than a tile of [`INT8_NARROW`].
    // TODO: time two narrow tiles against a wide one for 33 to 64 tokens, as `Gpu::time_tiles` does the wide forms.
    fn int8_tile<'a>(
        &'a self,
        kernels: &'a Int8<Kernel>,
        kind: WeightType,
        form: TileForm,
        count: u32,
    ) -> Int8Tile<'a> {
        if count <= INT8_NARROW {
            return Int8Tile::of(&kernels.narrow, INT8_NARROW);
        }
        let wider = (form == TileForm::Wider).then(|| self.wider_of(kind));
        let wide = || Int8Tile::of(kernels.wide.in_form(form), INT8_WIDE);
        wider.flatten().unwrap_or_else(wide)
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
    pub(crate) fn halve(&self, x: &View<f32>, half: &mut ViewMut<f16>) -> Result<(), GpuError> {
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
        let mut launch = self.launcher(&self.common.to_half);
        launch.arg(half).arg(x).arg(&len);
        self.timed(c"to_half", len * size_of::<f32>(), || {
            // SAFETY: the kernel reads `len` floats from `x` and writes `len` f16 to `half`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Copies the rows of `from`, each `width` values, that `rows` names to the start of `to`, in
    /// the list's order.
    ///
    /// # Panics
    ///
    /// When `to` does not hold them.
    fn gather<T: DeviceRepr>(
        &self,
        from: &View<T>,
        rows: &View<u32>,
        width: usize,
        to: &mut ViewMut<T>,
    ) -> Result<(), GpuError> {
        assert!(to.len() >= rows.len() * width, "room for the rows");
        let width = width * size_of::<T>();
        let len = rows.len() * width;
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(len.div_ceil(HALF_THREADS as usize)).expect("blocks fit in u32"),
                1,
                1,
            ),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let [count, width] = [rows.len(), width].map(|n| i32::try_from(n).expect("fits in i32"));
        let mut launch = self.launcher(&self.common.gather_row_bytes);
        launch.arg(from).arg(rows).arg(to).arg(&count).arg(&width);
        self.timed(c"gather_row_bytes", len, || {
            // SAFETY: a thread copies a byte of a listed row of `from` into `to`, which holds a
            // row a name.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// A matrix of the rows of `matrix` that `rows` names, in the list's order, and of `room` rows
    /// of zeros after them, in memory of its own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    ///
    /// # Panics
    ///
    /// When it would have no row, the list names one `matrix` does not have, or `matrix` is in STQ or EXL3.
    pub fn gathered_rows(
        &self,
        matrix: &GpuMatrix,
        rows: &[u32],
        room: usize,
    ) -> Result<GpuMatrix, GpuError> {
        let held = matrix.rows();
        let count = rows.len() + room;
        assert!(count > 0, "a row");
        assert!(rows.iter().all(|&row| (row as usize) < held), "rows it has");
        let (kind, width) = (matrix.row_type(), matrix.at.len() / held);
        let len = count * width;
        let mut to = self.stream.alloc_zeros::<u8>(len)?;
        if !rows.is_empty() {
            let listed = self.upload(rows)?;
            let into = &mut to.slice_mut(..rows.len() * width);
            self.gather(&matrix.bytes(), &listed.slice(..), width, into)?;
        }
        let rows = i32::try_from(count).map_err(|_| GpuError::TooLarge {
            rows: count,
            cols: matrix.cols(),
        })?;
        Ok(GpuMatrix {
            kind: Kind::Rows(kind),
            rows,
            cols: matrix.cols,
            at: 0..len,
            memory: Arc::new(to),
            column_parts: 1,
        })
    }

    /// A matrix of the runs of [`TURNED`] rows of `matrix`, which is in STQ or EXL3, that start at the rows `starts`
    /// names, in the list's order and in memory of its own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    ///
    /// # Panics
    ///
    /// When it would have no row, the list names a run that `matrix` does not have, or `matrix` is in another format.
    pub fn gathered_runs(&self, matrix: &GpuMatrix, starts: &[u32]) -> Result<GpuMatrix, GpuError> {
        let Kind::Stq(code) = matrix.kind else {
            panic!("a matrix in STQ or EXL3");
        };
        let (held, cols) = (matrix.rows(), matrix.cols());
        let run = u32::try_from(TURNED).expect("a run fits in u32");
        let has = |start: &u32| start.is_multiple_of(run) && (*start as usize) < held;
        assert!(!starts.is_empty() && starts.iter().all(has), "runs it has");
        let rows = starts.len() * TURNED;
        let too_large = |_| GpuError::TooLarge { rows, cols };
        let runs: Vec<u32> = starts.iter().map(|start| start / run).collect();
        let listed = self.upload(&runs)?;
        let [held_tiles, _] = code.matrix_bytes([held, cols]);
        let [tiles, scales] = code.matrix_bytes([rows, cols]);
        let of_cols = cols * size_of::<f16>();
        let from = matrix.bytes();
        let mut to = self.stream.alloc_zeros::<u8>(tiles + scales)?;
        for (its, into, width) in [
            (0..held_tiles, 0..tiles, tiles / starts.len()),
            (
                held_tiles + of_cols..from.len(),
                tiles + of_cols..tiles + scales,
                TURNED * size_of::<f16>(),
            ),
        ] {
            let into = &mut to.slice_mut(into);
            self.gather(&from.slice(its), &listed.slice(..), width, into)?;
        }
        let columns = from.slice(held_tiles..held_tiles + of_cols);
        self.copy_into(&columns, &mut to.slice_mut(tiles..tiles + of_cols))?;
        Ok(GpuMatrix {
            kind: matrix.kind,
            rows: i32::try_from(rows).map_err(too_large)?,
            cols: matrix.cols,
            at: 0..tiles + scales,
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
        x: &Slice<f16>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let sums = Sums::Halves;
        self.for_few_tokens(sums, matrices, spans, |ways, all| {
            let (matrices, spans) =
                self.multiply_in_blocks(sums, ways, all, &|_| x, listed, out)?;
            let (matrices, spans) =
                self.spread_few(sums, (&matrices, &spans), &|_| x, listed, out)?;
            let out = ProductsTo::Floats(out);
            self.grouped_with(&matrices, &spans, &|_| x, listed, out, |kind| {
                let grouped = self.levels_of(kind).map(|levels| &levels.grouped);
                let Some(Grouped::Halves { narrow, wide, .. }) = grouped else {
                    panic!("an f16 kernel for each expert");
                };
                GroupedKernels::tiles([wide, narrow])
            })
        })
    }

    /// Launches `kernels(kind)` for each type of `matrices` over their spans of the tokens' rows that
    /// `x` gives for the type.
    fn grouped_with<'a, 'x, T: DeviceRepr + 'x>(
        &'a self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &impl Fn(WeightType) -> &'x Slice<T>,
        listed: Option<&[u32]>,
        mut to: ProductsTo,
        kernels: impl Fn(WeightType) -> GroupedKernels<'a>,
    ) -> Result<(), GpuError> {
        // The kernels read row `i` of `x` for token `i` without a list.
        let unlisted = 0_u64;
        let Some(first) = matrices.first() else {
            return Ok(());
        };
        // TODO: copy a long pass's list beside the work, which it holds up 45 us at 7,172 tokens on an A40.
        let listed = listed.map(|listed| self.upload(listed)).transpose()?;
        let (rows, cols) = (first.rows, first.cols);
        let mut kinds: Vec<WeightType> = Vec::new();
        for matrix in matrices {
            if !kinds.contains(&matrix.row_type()) {
                kinds.push(matrix.row_type());
            }
        }
        for kind in kinds {
            let GroupedKernels {
                kernels: [wide, narrow],
                wide: wide_tokens,
                rows: block_rows,
                threads,
                shared: [of_wide, of_narrow],
            } = kernels(kind);
            let mut pointers = Vec::new();
            let mut read = Reads::new(&self.stream);
            let (mut tiles, mut wide_tiles): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
            for (matrix, &(first_token, count)) in matrices.iter().zip(spans) {
                if matrix.row_type() != kind || count == 0 {
                    continue;
                }
                assert_eq!(
                    (matrix.rows, matrix.cols),
                    (rows, cols),
                    "matrices of one shape"
                );
                let index = i32::try_from(pointers.len()).expect("matrices fit in i32");
                pointers.push(read.address(matrix));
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
            // One launch of a kernel's long tiles and the others leaves no multiprocessor waiting between them.
            if wide.name == narrow.name {
                wide_tiles.append(&mut tiles);
            }
            let pointers = self.upload(&pointers)?;
            let launches = [(wide_tiles, wide, of_wide), (tiles, narrow, of_narrow)];
            for (tiles, Kernel { name, function, .. }, shared_mem_bytes) in launches {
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
                let mut launch = self.launcher(function);
                launch.arg(&pointers).arg(&tiles).arg(x(kind));
                match &listed {
                    Some(listed) => launch.arg(&**listed),
                    None => launch.arg(&unlisted),
                };
                match &mut to {
                    ProductsTo::Floats(out) => {
                        launch.arg(&mut **out).arg(&rows).arg(&cols);
                    }
                    ProductsTo::FloatsOfFp8(out, scales) => {
                        launch.arg(&mut **out).arg(&rows).arg(&cols).arg(*scales);
                    }
                    ProductsTo::Squared(squared) => {
                        launch.arg(&rows).arg(&cols);
                        launch.arg(squared.weights).arg(&squared.limit);
                        let [plain, rotated] = squared.rows.both_mut();
                        launch.arg(plain).arg(rotated);
                        match squared.taken {
                            Some(taken) => launch.arg(taken),
                            None => launch.arg(&unlisted),
                        };
                    }
                }
                self.timed(name, 0, || {
                    // SAFETY: each tile reads its matrix, `rows` rows of `cols` values, and its tokens'
                    // rows of `x`, which `listed` names within it, and writes those tokens' `rows`
                    // outputs, or the int8 rows of them, to `to`.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })?;
            }
            drop(read);
        }
        Ok(())
    }

    /// The memory of the GPU that yas can still take: what is free, up to its [cap](Self::using_all_but).
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn free(&self) -> Result<Bytes, GpuError> {
        let memory = self.memory()?;
        Ok(match &self.allowance {
            Some(allowance) => allowance.free(memory, self.held()?, || self.own()),
            None => memory.free,
        })
    }

    /// The memory that yas would use beyond its [cap](Self::using_all_but) with `more` in new buffers.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn over(&self, more: Bytes) -> Result<Bytes, GpuError> {
        Ok(match &self.allowance {
            Some(allowance) => allowance.over(self.memory()?, self.held()?, more, || self.own()),
            None => Bytes(0),
        })
    }

    /// Hands back the memory that the pools hold unused where yas would else use more than its [cap](Self::using_all_but)
    /// with `more` in new buffers, as a full GPU has it do. A capture goes on as it is: its stream cannot be waited for.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell, or work queued on the GPU before failed.
    pub fn stay_within(&self, more: Bytes) -> Result<(), GpuError> {
        if self.allowance.is_none() || self.is_capturing() {
            return Ok(());
        }
        let over = self.over(more)?;
        let unused = on_api!(Api = &self.api => Cuda(device) { device.unused()? } OpenCl(_) { 0 });
        if over > Bytes(0) && over.0 <= unused {
            self.hand_back()?;
        }
        Ok(())
    }

    /// The memory that yas's buffers hold, with what is kept unused for later ones.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn held(&self) -> Result<Bytes, GpuError> {
        Ok(Bytes(on_api!(Api = &self.api =>
            Cuda(device) { device.held()? }
            OpenCl(card) { card.held() }
        )))
    }

    /// The most bytes one allocation may hold, which CUDA bounds by the free memory alone.
    #[must_use]
    pub fn largest_allocation(&self) -> Bytes {
        Bytes(on_api!(Api = &self.api =>
            Cuda(_) { usize::MAX }
            OpenCl(card) { card.largest_allocation() }
        ))
    }

    /// The memory that new buffers can take: what is free on the GPU, and what its pools or heap
    /// hold unused.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn available(&self) -> Result<Bytes, GpuError> {
        let held = on_api!(Api = &self.api =>
            Cuda(device) { device.unused()? }
            OpenCl(card) { card.unused() }
        );
        Ok(Bytes(self.free()?.0 + held))
    }

    /// How much of `needs` is more than new buffers can take; a GPU is not asked where nothing is
    /// needed.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn lacks(&self, needs: Bytes) -> Result<Bytes, GpuError> {
        if needs == Bytes(0) {
            return Ok(needs);
        }
        Ok(Bytes(needs.0.saturating_sub(self.available()?.0)))
    }

    /// The GPU's memory: what is still free, and all there is. A thread in a CUDA context stays in
    /// it, as its work on another GPU counts on.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn memory(&self) -> Result<Memory, GpuError> {
        let (free, total) = on_api!(Api = &self.api =>
            Cuda(device) { device.memory()? }
            OpenCl(card) { card.memory() }
        );
        Ok(Memory {
            free: Bytes(free),
            total: Bytes(total),
        })
    }

    /// The number yas gives the GPU.
    #[must_use]
    pub fn ordinal(&self) -> Ordinal {
        self.ordinal
    }

    /// The GPU's name, as its API gives it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn name(&self) -> Result<String, GpuError> {
        on_api!(Api = &self.api => Cuda(device) { Ok(device.name()?) } OpenCl(card) { Ok(card.name()) })
    }

    /// What tells whether times taken on a GPU hold on this one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn identity(&self) -> Result<Identity, GpuError> {
        let driver = on_api!(Api = &self.api =>
            Cuda(_) { cuda::driver()? }
            Hip(_) { hip::driver()? }
            OpenCl(card) { card.driver() }
        );
        Ok(Identity {
            name: self.name()?,
            driver,
            build: tiles::build_of(self.backend()),
        })
    }

    /// What tells of the GPU's clocks and power, where something does.
    fn teller(&self) -> Option<clocks::Teller> {
        on_api!(Api = &self.api =>
            Cuda(device) { device.managed().map(clocks::Teller::Nvml) }
            Hip(device) { device.managed().map(clocks::Teller::Sysfs) }
            // TODO: ask Intel's GPUs through Level Zero's Sysman, once there is a card to test it on.
            OpenCl(_card) { None }
        )
    }

    /// How the GPU is connected, and what else runs on it.
    #[must_use]
    pub fn connected(&self) -> Connected {
        self.teller().map_or_default(|teller| teller.connected())
    }

    /// How many GPUs the machine has.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] or [`GpuError::OpenCl`] when an API cannot list them.
    pub fn count() -> Result<usize, GpuError> {
        Ok(listed()?.len())
    }

    /// The ordinals of the GPUs that yas has kernels for, or of all where it has them for none, whose opening tells why.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] or [`GpuError::LeftOut`] without a GPU, [`GpuError::Driver`] or
    /// [`GpuError::OpenCl`] when an API cannot list them.
    pub fn usable() -> Result<Vec<Ordinal>, GpuError> {
        let (usable, others): (Vec<_>, Vec<_>) =
            (listed()?.into_iter()).partition(|(.., architecture)| architecture.is_some());
        let gpus = if usable.is_empty() { others } else { usable };
        if gpus.is_empty() {
            return Err(pci::no_device());
        }
        Ok(gpus.into_iter().map(|(ordinal, ..)| ordinal).collect())
    }

    /// The ordinal of the roomiest GPU of each architecture the machine has, for the tests to run
    /// each architecture's module: an API's after another's, the roomiest of each API first.
    #[cfg(test)]
    pub(crate) fn roomiest_of_each_architecture() -> Result<Vec<Ordinal>, GpuError> {
        let mut ordinals = (0..).map(Ordinal);
        let mut all = Vec::new();
        for finder in FINDERS {
            let mut roomiest: Vec<(Architecture, usize, Ordinal)> = Vec::new();
            for ((memory, architecture), ordinal) in
                (finder.listed)()?.into_iter().zip(&mut ordinals)
            {
                let Some(architecture) = architecture else {
                    continue;
                };
                match roomiest.iter_mut().find(|(of, ..)| *of == architecture) {
                    Some(most) if memory <= most.1 => {}
                    Some(most) => *most = (architecture, memory, ordinal),
                    None => roomiest.push((architecture, memory, ordinal)),
                }
            }
            roomiest.sort_by_key(|&(_, memory, _)| std::cmp::Reverse(memory));
            all.extend(roomiest.into_iter().map(|(.., ordinal)| ordinal));
        }
        Ok(all)
    }

    /// Copies `values` into GPU memory, once the work queued before is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload<T: DeviceRepr>(&self, values: &[T]) -> Result<Buffer<T>, GpuError> {
        self.copied(values)
    }

    /// Locks memory for uploads of up to `work` values by [`Gpu::upload_filled`] and of up to
    /// `copies` by [`Gpu::copy_filled`] or [`Gpu::filling`], which lock their own only for more.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the memory cannot be locked.
    pub fn lock_uploads(&self, work: usize, copies: usize) -> Result<(), GpuError> {
        for (filled, len) in [(&self.filled, work), (&self.copies_filled, copies)] {
            if len * size_of::<f32>() > INLINE_FILLED {
                let mut filled = filled.lock().unwrap_or_else(PoisonError::into_inner);
                filled.values(&self.stream, len)?;
            }
        }
        Ok(())
    }

    /// Copies the `len` values `fill` writes into GPU memory, once the work queued before is done:
    /// `fill` writes them into page-locked memory, which the GPU copies from at full speed; values
    /// of up to [`INLINE_FILLED`] bytes go over in pieces, past the copy engine's queue, and a
    /// capture's graph holds all of them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload_filled(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        if len * size_of::<f32>() <= INLINE_FILLED || self.is_capturing() {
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
        if !self.synced() {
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

    /// Memory for `len` values that the host writes while the GPU works, page-locked unless they are few.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the memory cannot be locked.
    pub(crate) fn filling(&self, len: usize) -> Result<Filling<'_>, GpuError> {
        let memory = if len * size_of::<f32>() <= INLINE_FILLED {
            FillingIn::Few(vec![0.0; len])
        } else {
            let mut filled = (self.copies_filled.lock()).unwrap_or_else(PoisonError::into_inner);
            FillingIn::Locked(filled.taken(&self.stream, len)?)
        };
        let gpu = self;
        Ok(Filling { gpu, len, memory })
    }

    /// Copies the values of any GPU's `download`, once landed, for the work queued next, from where they lie.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the download fails, or the GPU cannot hold or take the values.
    pub(crate) fn take_in(&self, mut download: Download<f32>) -> Result<Buffer<f32>, GpuError> {
        let values = download.read()?;
        if size_of_val(values) <= INLINE_FILLED {
            return self.upload_filled(values.len(), |to| to.copy_from_slice(values));
        }
        let (copy, taken) = self.copied_ahead(values)?;
        download.landing.taken = Some(taken);
        self.for_work(copy)
    }

    /// Copies `values`, unchanged until the event, beside the work where it waits for copies, else in turn.
    fn copied_ahead(&self, values: &[f32]) -> Result<(Buffer<f32>, Event), GpuError> {
        let (stream, timing) = if self.synced() {
            (&self.copies, &self.copy_timing)
        } else {
            (&self.stream, &self.timing)
        };
        self.copied_on(stream, timing, values)
    }

    /// Whether work waits for the copies it reads by itself, which it would otherwise outrun.
    fn synced(&self) -> bool {
        on_api!(Api = &self.api =>
            Cuda(device) { device.syncs() }
            Hip(device) { device.tracks() }
            OpenCl(card) { card.tracks() }
        )
    }

    /// `copy` for the work queued next, which waits for it where it is among the copies.
    fn for_work(&self, mut copy: Buffer<f32>) -> Result<Buffer<f32>, GpuError> {
        if copy.queue().is(&self.copies) {
            self.wait_for_copies()?;
            copy.hand_to(&self.stream);
        }
        Ok(copy)
    }

    /// The `len` values `fill` writes into the page-locked memory of `filled`, copied into memory
    /// of `stream` on it, timed in `timing`.
    fn filled_on(
        &self,
        stream: &Queue,
        timing: &Timings,
        filled: &Mutex<Filled>,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        let mut filled = filled.lock().unwrap_or_else(PoisonError::into_inner);
        let values = filled.values(&self.stream, len)?;
        fill(values);
        let (copy, done) = self.copied_on(stream, timing, values)?;
        filled.copied = Some(done);
        Ok(copy)
    }

    /// Copies `values` into memory of `stream` on it, timed in `timing`; they stay as they are until
    /// the event is reached.
    fn copied_on(
        &self,
        stream: &Queue,
        timing: &Timings,
        values: &[f32],
    ) -> Result<(Buffer<f32>, Event), GpuError> {
        // SAFETY: the copy below writes every value before any work can read one.
        let mut copy = unsafe { self.alloc_on(stream, values.len()) }?;
        timed_on(timing, stream, c"upload", size_of_val(values), || {
            stream.upload(values, &mut copy.slice_mut(..))
        })?;
        Ok((copy, stream.record(STAGED)?))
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
        to: &mut Slice<T>,
        at: usize,
    ) -> Result<(), GpuError> {
        self.upload_into(values, &mut to.slice_mut(at..at + values.len()))
    }

    /// Copies `values` into `to`, which holds as many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy fails.
    pub fn upload_into<T: DeviceRepr>(
        &self,
        values: &[T],
        to: &mut ViewMut<T>,
    ) -> Result<(), GpuError> {
        self.timed(c"upload", size_of_val(values), || {
            self.stream.upload(values, to)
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
        stream: &Queue,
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
        kept: Option<u64>,
        stream: &Queue,
        len: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let slice = match kept {
            // SAFETY: the memory is `len` values of the stream's, after the work that used it.
            Some(at) => unsafe { stream.upgrade(at, len) },
            None if self.is_capturing() || self.stream.is_aside() => {
                let memory = self.memory_apart::<T>(len)?;
                // SAFETY: the memory is `len` values, allocated before any work queued after.
                unsafe { stream.upgrade(memory, len) }
            }
            // SAFETY: the caller writes each value before reading it.
            None => retrying(
                || unsafe { stream.alloc(len) },
                || stream.synchronize(),
                || self.hand_back(),
            )?,
        };
        Ok(self.buffer(slice))
    }

    /// Memory for `len` values that work of any stream may use at once; outside a capture a full GPU waits and retries.
    fn memory_apart<T: DeviceRepr>(&self, len: usize) -> Result<u64, GpuError> {
        let allocating = &self.capture.allocating;
        // SAFETY: the memory is given as an address, whose values its taker writes before reading them.
        let alloc = || unsafe { allocating.alloc::<T>(len) };
        let slice = if self.is_capturing() {
            // TODO: have a pass whose capture meets a full GPU queued directly, as the stream of a running capture
            // cannot be waited for.
            alloc()?
        } else {
            retrying(alloc, || self.stream.synchronize(), || self.hand_back())?
        };
        allocating.synchronize()?;
        Ok(slice.leak())
    }

    /// `slice` as a buffer of this GPU.
    fn buffer<T>(&self, slice: Slice<T>) -> Buffer<T> {
        Buffer::of(slice, &self.spare)
    }

    /// `memory` with every bit set.
    #[cfg(test)]
    fn all_ones<T>(&self, mut memory: Buffer<T>) -> Result<Buffer<T>, GpuError> {
        let bytes = memory.num_bytes();
        {
            let (at, _written) = memory.device_ptr_mut(&self.stream);
            // SAFETY: the bytes lie within the allocation.
            unsafe { self.stream.fill_raw(at, 0xFF, bytes) }?;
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
            self.stream.zero(&mut zeros.slice_mut(..))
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
        self.stay_within(Bytes(bytes))?;
        let at = retrying(
            || self.lasting_memory(bytes),
            || self.stream.synchronize(),
            || self.hand_back(),
        )?;
        // SAFETY: `at` holds `len` values of the stream's, which the zeroing writes before any read.
        let mut zeros = unsafe { self.stream.upgrade::<T>(at, len) };
        self.timed(c"zero", bytes, || {
            self.stream.zero(&mut zeros.slice_mut(..))
        })?;
        Ok(self.buffer(zeros))
    }

    /// `len` zeros as [`Gpu::lasting_zeros`] gives them, for up to `most` once the buffer has to [`Gpu::grow`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn growing_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
        most: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let aside = most.max(len) * size_of::<T>();
        let pages = on_api!(Api = &self.api =>
            Cuda(device) { Some(device.pages(aside)?.into()) }
            Hip(device) { device.pages(aside)?.map(Pages::from) }
            OpenCl(_) { let _ = aside; None }
        );
        let Some(pages): Option<Pages> = pages else {
            return self.lasting_zeros(len);
        };
        // SAFETY: no values lie at the address, which stays set aside for the buffer.
        let slice = unsafe { self.stream.upgrade::<T>(pages.at(), 0) };
        let mut buffer = self.buffer(slice);
        buffer.pages = Some(Box::new(pages));
        self.grow(&mut buffer, len)?;
        Ok(buffer)
    }

    /// Has `buffer`, made by [`Gpu::growing_zeros`], hold `len` values, those beyond what it holds zeros: where it
    /// lies on a GPU whose driver has such memory, else in other memory beside it. A full GPU waits as in
    /// [`Gpu::lasting_zeros`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them; the buffer is then as before.
    pub fn grow<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        buffer: &mut Buffer<T>,
        len: usize,
    ) -> Result<(), GpuError> {
        let held = buffer.len();
        if len <= held {
            return Ok(());
        }
        if let Some(pages) = &mut buffer.pages
            && len * size_of::<T>() <= pages.aside()
        {
            let more = (len * size_of::<T>()).saturating_sub(pages.held());
            if more > 0 {
                self.stay_within(Bytes(more))?;
            }
            retrying(
                || pages.grow(len * size_of::<T>()),
                || self.stream.synchronize(),
                || self.hand_back(),
            )?;
            // SAFETY: the pages hold `len` values, those after the first `held` written below before any read.
            let grown = unsafe { self.stream.upgrade::<T>(pages.at(), len) };
            std::mem::replace(&mut *buffer.slice, grown).leak();
            #[cfg(test)]
            (self
                .spare
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .tally)
                .add((len - held) * size_of::<T>());
            return self.timed(c"zero", (len - held) * size_of::<T>(), || {
                self.stream.zero(&mut buffer.slice.slice_mut(held..))
            });
        }
        let mut grown = self.lasting_zeros(len)?;
        self.copy_into(&buffer.slice(..), &mut grown.slice_mut(..held))?;
        *buffer = grown;
        Ok(())
    }

    /// The bytes that memory which grows in place comes in, on a GPU that has such.
    #[must_use]
    pub fn page(&self) -> Option<Bytes> {
        on_api!(Api = &self.api =>
            Cuda(device) { Some(device.page()) }
            Hip(device) { device.page() }
            OpenCl(_) { None }
        )
    }

    /// `bytes` of GPU memory from the pool of buffers that outlast passes.
    fn lasting_memory(&self, bytes: usize) -> Result<u64, GpuError> {
        let apart = self.is_capturing() || self.stream.is_aside();
        let stream = if apart {
            &self.capture.allocating
        } else {
            &self.stream
        };
        let at = on_api!(Api = &self.api =>
            Cuda(device) { device.lasting_memory(stream.cuda(), bytes)? }
            Hip(device) { device.lasting_memory(stream.hip(), bytes)? }
            OpenCl(card) { card.alloc(bytes)? }
        );
        if apart {
            stream.synchronize()?;
        }
        Ok(at)
    }

    /// Hands the memory the passes' pool holds unused back to the GPU, once all its streams' work,
    /// frees included, is done.
    pub(crate) fn hand_back(&self) -> Result<(), GpuError> {
        self.free_spare();
        self.wait_for_streams()?;
        on_api!(Api = &self.api => Cuda(device) { device.trim_passes()? } OpenCl(_) {});
        Ok(())
    }

    /// Copies `from` to the start of `to`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn copy_into<T>(&self, from: &View<T>, to: &mut ViewMut<T>) -> Result<(), GpuError> {
        let bytes = from.len() * size_of::<T>();
        self.timed(c"copy", bytes, || self.stream.copy(from, to))
    }

    /// The values of `values` from `from` on, in a buffer of their own.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn suffix<T: DeviceRepr>(
        &self,
        values: &Slice<T>,
        from: usize,
    ) -> Result<Buffer<T>, GpuError> {
        let values = values.slice(from..);
        // SAFETY: the copy writes every value.
        let mut copy = unsafe { self.alloc_on(&self.stream, values.len()) }?;
        let bytes = values.len() * size_of::<T>();
        self.timed(c"copy", bytes, || {
            self.stream.copy(&values, &mut copy.slice_mut(..))
        })?;
        Ok(copy)
    }

    /// Waits for the work queued so far, then copies `values` out of GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    pub fn download<T: DeviceRepr>(&self, values: &Slice<T>) -> Result<Vec<T>, GpuError> {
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
        values: &Slice<T>,
        len: usize,
    ) -> Result<Vec<T>, GpuError> {
        self.download_view(&values.slice(..len))
    }

    /// [`Gpu::download`] of a view.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    pub fn download_view<T: DeviceRepr>(&self, values: &View<T>) -> Result<Vec<T>, GpuError> {
        let mut copy = host::room_for(values.len());
        self.download_onto(values, &mut copy)?;
        Ok(copy)
    }

    /// Waits for the work queued so far, then copies `values` out of GPU memory to the end of `to`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or any work queued before it fails.
    ///
    /// # Panics
    ///
    /// When `to` has no room for them.
    pub fn download_onto<T: DeviceRepr>(
        &self,
        values: &View<T>,
        to: &mut Vec<T>,
    ) -> Result<(), GpuError> {
        let bytes = values.num_bytes();
        self.timed(c"download", bytes, || self.stream.download_onto(values, to))?;
        self.report()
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
        values: &Slice<T>,
    ) -> Result<Download<'_, T>, GpuError> {
        let bytes = values.len() * size_of::<T>();
        let mut landing = self.landing(bytes)?;
        let to = &mut landing.memory.as_mut_slice()?[..bytes];
        self.timed(c"download", bytes, || {
            let (from, _read) = values.device_ptr(&self.stream);
            // SAFETY: `to` holds the values' bytes; the copy lands after this returns, as the
            // memory is page-locked, and the download holds it until the GPU reaches `done`.
            unsafe { self.stream.download_raw(to, from) }
        })?;
        Ok(Download {
            gpu: self,
            landing: ManuallyDrop::new(landing),
            len: values.len(),
            done: self.landed(ToldBy::Itself)?,
            values: PhantomData,
        })
    }

    /// `len` values that the work `write` queues puts in host memory itself, from the address it is
    /// given on; the host waits for what `told` says, while the work queued after runs on.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot lock memory for the values, and `write`'s own
    /// errors.
    pub(crate) fn queue_written<T: DeviceRepr>(
        &self,
        len: usize,
        told: ToldBy,
        write: impl FnOnce(u64) -> Result<(), GpuError>,
    ) -> Result<Download<'_, T>, GpuError> {
        let bytes = len * size_of::<T>();
        let mut landing = self.landing(bytes)?;
        let memory = &mut landing.memory;
        if self.stream.shares_host() {
            // Kernels reach page-locked memory at its address on the host.
            write(memory.as_mut_ptr()?.expose_provenance() as u64)?;
        } else {
            // SAFETY: `write` queues the work that writes the values, which the copy waits for.
            let mut written = unsafe { self.unwritten::<u8>(bytes) }?;
            let (at, writing) = written.device_ptr_mut(&self.stream);
            write(at)?;
            drop(writing);
            let to = &mut memory.as_mut_slice()?[..bytes];
            let (from, _read) = written.device_ptr(&self.stream);
            // SAFETY: as in `queue_download`.
            unsafe { self.stream.download_raw(to, from) }?;
        }
        Ok(Download {
            gpu: self,
            landing: ManuallyDrop::new(landing),
            len,
            done: self.landed(told)?,
            values: PhantomData,
        })
    }

    /// An event the GPU reaches after the work queued so far; in a capture, one of the graph's as `told` says, which
    /// each launch records.
    fn landed(&self, told: ToldBy) -> Result<Arc<Event>, GpuError> {
        let mut capturing = self.capturing();
        let Some(held) = capturing.as_mut() else {
            return Ok(Arc::new(self.stream.record(LANDED)?));
        };
        if told == ToldBy::Graph {
            return Ok(held.end());
        }
        let event = held.event(&self.stream)?;
        self.stream.record_captured(&event)?;
        Ok(event)
    }

    /// Locks memory for `count` queued downloads at once of up to `bytes` bytes each, which lock
    /// their own only where they are more or of more.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the memory cannot be locked.
    pub fn lock_downloads(&self, count: usize, bytes: Bytes) -> Result<(), GpuError> {
        let locked = (0..count).map(|_| self.lock_landing(bytes.0));
        let locked = locked.collect::<Result<Vec<_>, _>>()?;
        let mut landings = self.landings.lock().unwrap_or_else(PoisonError::into_inner);
        landings.extend(locked);
        Ok(())
    }

    /// Page-locked memory for `bytes` bytes: the smallest of earlier downloads' that holds them, so
    /// that larger ones find theirs, or locked anew.
    fn landing(&self, bytes: usize) -> Result<Landing, GpuError> {
        let mut landings = self.landings.lock().unwrap_or_else(PoisonError::into_inner);
        let fit = (landings.iter().enumerate())
            .filter(|(_, landing)| landing.memory.len() >= bytes && landing.is_free())
            .min_by_key(|(_, landing)| landing.memory.len());
        if let Some((at, _)) = fit {
            let mut landing = landings.swap_remove(at);
            landing.taken = None;
            return Ok(landing);
        }
        drop(landings);
        self.lock_landing(bytes)
    }

    /// Memory for `bytes` bytes of a download, locked anew.
    fn lock_landing(&self, bytes: usize) -> Result<Landing, GpuError> {
        // SAFETY: a download's copy writes its bytes before the host reads them.
        let memory = unsafe { self.stream.pinned(bytes.max(LANDING)) }?;
        Ok(Landing {
            memory,
            taken: None,
        })
    }

    /// GPU memory for `matrix`, zeroed until its bytes are copied in.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when the matrix's sizes exceed the kernels' integers,
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn reserve(&self, matrix: &Matrix) -> Result<GpuMatrix, GpuError> {
        let (kind, rows, cols) = self.shape(matrix)?;
        let len = matrix.size().0;
        Ok(GpuMatrix {
            kind,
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
        let (kind, rows, cols) = self.shape(matrix)?;
        let len = matrix.size().0;
        // SAFETY: the copy queued next writes every byte before any later work reads them.
        let mut bytes = retrying(
            || unsafe { self.copies.alloc::<u8>(len) },
            || self.synchronize(),
            || self.hand_back(),
        )?;
        timed_on(&self.copy_timing, &self.copies, c"upload", len, || {
            (self.copies).upload(matrix.placed_bytes(), &mut bytes.slice_mut(..))
        })?;
        Ok(GpuMatrix {
            kind,
            rows,
            cols,
            memory: Arc::new(bytes),
            at: 0..len,
            column_parts: 1,
        })
    }

    /// Lays `matrices`, each of which lies within one of `spans`, out in `memory` for copies of the
    /// spans, one after another, which [`Gpu::queue_piece`] queues.
    ///
    /// # Safety
    ///
    /// `spans` stay as they are until the GPU has done the copies: from page-locked memory the GPU
    /// copies after they are queued.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    ///
    /// # Panics
    ///
    /// When a matrix's bytes lie outside every span.
    pub unsafe fn lay_within(
        &self,
        spans: &[&[u8]],
        matrices: &[Matrix],
        memory: &mut CopyMemory,
    ) -> Result<Arriving, GpuError> {
        let mut starts = Vec::with_capacity(spans.len());
        let mut end = 0_usize;
        for span in spans {
            starts.push(end.next_multiple_of(SPAN_ALIGN));
            end = starts.last().expect("a start for each span") + span.len();
        }
        let place = |matrix: &Matrix| {
            let bytes = matrix.placed_bytes().as_ptr_range();
            let (span, start) = (spans.iter().zip(&starts))
                .find(|(span, _)| span.as_ptr_range().contains(&bytes.start))
                .expect("a matrix within a span");
            let offset = bytes.start.addr() - span.as_ptr().addr();
            assert!(
                offset + matrix.size().0 <= span.len(),
                "a matrix within its span"
            );
            assert!(
                offset.is_multiple_of(MATRIX_ALIGN),
                "a matrix aligned within its span"
            );
            start + offset..start + offset + matrix.size().0
        };
        let laid = |matrix: &Matrix| Ok((self.shape(matrix)?, place(matrix)));
        let matrices = (matrices.iter().map(laid)).collect::<Result<_, GpuError>>()?;
        let fits = (memory.0.as_mut().and_then(Arc::get_mut)).is_some_and(|m| m.len() >= end);
        if !fits {
            // Let go of it first, so that memory held by nothing else goes back to the pool.
            memory.0 = None;
            // TODO: tell the experts' loan where this allocation fails, as `CopyMemory::slots` panics on a memory without bytes.
            // SAFETY: the copies write every byte the matrices read.
            memory.0 = Some(Arc::new(unsafe { self.copies.alloc::<u8>(end.max(1)) }?));
        }
        let spans = spans.iter().map(|&span| ptr::from_ref(span)).zip(starts);
        Ok(Arriving {
            spans: spans.collect(),
            matrices,
        })
    }

    /// Queues the copies of the next `most` bytes of `arriving`, or of those left, into `memory`,
    /// where they are laid out, on the stream of copies; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue them.
    ///
    /// # Panics
    ///
    /// When `memory` is not the one they are laid out in.
    pub fn queue_piece(
        &self,
        arriving: &mut Arriving,
        memory: &mut CopyMemory,
        most: Bytes,
    ) -> Result<Bytes, GpuError> {
        let (mut pieces, mut room) = (Vec::new(), most.0);
        while let Some((span, start)) = arriving.spans.pop_front() {
            let take = room.min(span.len());
            // SAFETY: the span stays as it is until the GPU has done its copy, as
            // [`Gpu::lay_within`] demands.
            let (piece, rest) = unsafe { &*span }.split_at(take);
            pieces.push((piece, start));
            room -= take;
            if !rest.is_empty() {
                arriving.spans.push_front((rest, start + take));
                break;
            }
        }
        let bytes = most.0 - room;
        let whole =
            (memory.0.as_mut().and_then(Arc::get_mut)).expect("memory the copies hold alone");
        timed_on(&self.copy_timing, &self.copies, c"upload", bytes, || {
            for (piece, start) in pieces {
                let mut to = whole.slice_mut(start..start + piece.len());
                self.copies.upload(piece, &mut to)?;
            }
            Ok(())
        })?;
        Ok(Bytes(bytes))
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
    /// [`GpuError::Unlocked`] when `to` is not page-locked for the GPUs, [`GpuError::HostWrites`]
    /// when its pages cannot take an OpenCL driver's writes, [`GpuError::Driver`] when the GPU
    /// cannot queue the copy.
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
        #[cfg(feature = "share-weights")]
        crate::shared::changes(to);
        // OpenCL's drivers write the bytes from host threads of their own, as the process.
        if self.copies.writes_as_process() {
            host::make_writable(to).map_err(GpuError::HostWrites)?;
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
                let to = ptr::slice_from_raw_parts_mut(to.as_ptr().cast_mut(), to.len());
                // SAFETY: `to` is locked memory of its length, which the caller leaves alone meanwhile.
                unsafe { self.copies.download_raw(to, from) }
            },
        )
    }

    /// Stops the API syncing the queues of work and copies, and keeps the buffers freed meanwhile
    /// for the next allocations of their size, until the guard drops.
    ///
    /// # Safety
    ///
    /// While the guard lives, work reads a copy only once a [`Marker`] after it is reached, and the
    /// queue of copies writes only by [`Slot::fill`].
    ///
    /// # Panics
    ///
    /// When another guard lives.
    #[must_use]
    pub unsafe fn untracked(&self) -> Untracked<'_> {
        assert!(self.tracks(), "one untracked guard at a time");
        // SAFETY: the caller syncs the queues meanwhile.
        unsafe { self.set_tracking(false) };
        self.spare
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .open();
        Untracked(self)
    }

    /// What `work` gives, which queues on the work's queue alone: its uses of slices record no events
    /// for other queues to wait by.
    ///
    /// # Safety
    ///
    /// No other queue uses the memory that `work` uses or makes, and no other thread this GPU meanwhile.
    pub(crate) unsafe fn unshared<R>(&self, work: impl FnOnce(&Queue) -> R) -> R {
        let _before = TrackedAsBefore(self, self.tracks());
        // SAFETY: the work's queue runs in order, and the caller lets no other use the memory.
        unsafe { self.set_tracking(false) };
        work(&self.stream)
    }

    /// Whether the API syncs the queues of work and copies, as it does outside [`Gpu::untracked`].
    #[must_use]
    pub fn tracks(&self) -> bool {
        on_api!(Api(device) = &self.api => device.tracks())
    }

    /// Makes the API sync the queues' uses of each other's memory, or not.
    ///
    /// # Safety
    ///
    /// Untracked, the caller syncs the queues; tracked, the memory made meanwhile is on one queue.
    unsafe fn set_tracking(&self, tracking: bool) {
        on_api!(Api = &self.api =>
            // SAFETY: as the caller ensures.
            Cuda(device) { unsafe { device.set_tracking(tracking) } }
            OpenCl(card) { card.set_tracking(tracking) }
        );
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
        self.stream.join(&self.copies)
    }

    /// Makes the copies queued next wait for the work queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the wait.
    pub(crate) fn copies_wait_for_work(&self) -> Result<(), GpuError> {
        self.copies.join(&self.stream)
    }

    /// Makes the copies queued next wait for the work queued before `marker`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the wait.
    pub(crate) fn copies_wait_for(&self, marker: &Marker) -> Result<(), GpuError> {
        self.copies.wait(&marker.0)
    }

    /// Makes the work queued next wait until the GPU is past `marker`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the wait.
    pub(crate) fn work_waits_for(&self, marker: &Marker) -> Result<(), GpuError> {
        self.stream.wait(&marker.0)
    }

    /// A marker after the copies queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub fn mark_copies(&self) -> Result<Marker, GpuError> {
        Ok(Marker(self.copies.record(STAGED)?))
    }

    /// The point after the work queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub(crate) fn reached(&self) -> Result<Reached, GpuError> {
        self.wait_aside()?;
        Ok(Reached(self.stream.record(TIMED)?))
    }

    /// The point after the copies queued so far.
    #[cfg(feature = "glados-program")]
    pub(crate) fn reached_copies(&self) -> Result<Reached, GpuError> {
        Ok(Reached(self.copies.record(TIMED)?))
    }

    /// Runs `queue`, with what it queues on `lane` timed from when the GPU is done with what was
    /// queued there before.
    pub(crate) fn time<R>(
        &self,
        lane: Lane,
        queue: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, TimedWork), GpuError> {
        let stream = match lane {
            Lane::Work => &self.stream,
            Lane::Copies => &self.copies,
        };
        let start = stream.record(TIMED)?;
        let queued = queue()?;
        let end = stream.record(TIMED)?;
        Ok((queued, TimedWork { start, end }))
    }

    /// `matrix`'s format, rows and columns as the kernels take them, which are loaded by then.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel takes its format, [`GpuError::TooLarge`] when its sizes exceed
    /// the kernels' integers, [`GpuError::Driver`] when the GPU cannot load the kernels.
    fn shape(&self, matrix: &Matrix) -> Result<(Kind, i32, i32), GpuError> {
        let (format, rows, cols) = (matrix.kind(), matrix.rows(), matrix.cols());
        let no_kernel = || GpuError::Shape(format!("matrices in {format}"));
        let too_large = || GpuError::TooLarge { rows, cols };
        let kind = if let Some(code) = format.code() {
            self.stq_kernels()?;
            self.tile_sums(code)?;
            Kind::Stq(code)
        } else {
            Kind::Rows(WeightType::of(format).ok_or_else(no_kernel)?)
        };
        Ok((
            kind,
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
        self.staged(&matrix.blocks(), &mut copy)?;
        Ok(copy)
    }

    /// Page-locks `bytes` for every GPU, so that each copies straight from them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the driver cannot lock them.
    pub fn lock(&self, bytes: &mut [u8]) -> Result<Locked, GpuError> {
        on_api!(Api = &self.api =>
            Cuda(device) {
                let registered = device.lock(bytes)?;
                Ok(Locked { registered: Some(Box::new(registered)) })
            }
            OpenCl(_) { Ok(Card::lock(bytes)) }
        )
    }

    /// Whether `bytes`, from their first to their last, lie in memory page-locked for the GPUs.
    #[must_use]
    pub fn is_locked(&self, bytes: &[u8]) -> bool {
        on_api!(Api = &self.api =>
            Cuda(device) { device.is_locked(bytes) }
            Hip(_) { hip::Device::is_locked(bytes) }
            OpenCl(_) { Card::is_locked(bytes) }
        )
    }

    /// `len` bytes of zeroed page-locked host memory, which every GPU copies from directly.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot lock that much memory.
    pub fn pinned(&self, len: usize) -> Result<Pinned, GpuError> {
        // SAFETY: the bytes are zeroed before anything reads them.
        let mut pinned = unsafe { self.stream.pinned::<u8>(len) }?;
        // SAFETY: the allocation holds `len` bytes.
        unsafe { pinned.as_mut_ptr()?.write_bytes(0, len) };
        Ok(Pinned(pinned))
    }

    /// Queues a copy of `part` into `copy`, from its byte `at` on, through its place in its memory,
    /// which other matrices may share.
    ///
    /// # Safety
    ///
    /// `part` stays as it is until the GPU is past a [`Marker`] queued after it, or
    /// [`Gpu::synchronize`] returns: the GPU copies pinned memory after this returns.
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
        self.stream.bind()?;
        let (memory, _read) = copy.memory.device_ptr(&self.stream);
        let to = memory + (copy.at.start + at) as u64;
        self.timed(c"upload", part.len(), || {
            // SAFETY: the matrix's place holds the part from `to` on, which no work reads meanwhile.
            unsafe { self.stream.upload_raw(to, part) }
        })
    }

    /// The architecture of the GPU's kernels.
    pub(crate) fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// What the GPU runs for every operation.
    pub(crate) fn backend(&self) -> &'static dyn Backend {
        self.backend
    }

    /// The counts at which its launches change their kernel or their blocks.
    pub(crate) fn counts(&self) -> Counts {
        self.counts
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        self.kernels.function(entry)
    }

    /// [`Gpu::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(&self, entry: Entry, bytes: u32) -> Result<Function, GpuError> {
        self.kernels.function_sharing(entry, bytes)
    }

    /// The queue of its work, which launches go on.
    pub(crate) fn queue(&self) -> &Queue {
        &self.stream
    }

    /// A launch of `function` on the GPU's stream, its arguments still to be added.
    pub(crate) fn launcher<'a>(&'a self, function: &'a Function) -> Launch<'a> {
        Launch::on(&self.stream, function)
    }

    /// The blocks of a cluster for work that `blocks` would share, [`CLUSTER`] at most: one on a GPU without clusters, such
    /// as a card of the tests that stands in for another.
    pub(crate) fn cluster(&self, blocks: u32) -> u32 {
        if self.clusters {
            blocks.min(CLUSTER)
        } else {
            1
        }
    }

    /// Whether the clusters of [`CLUSTER`] blocks that take each of `count` tokens all run at once.
    pub(crate) fn runs_clusters(&self, count: usize) -> bool {
        count * CLUSTER as usize <= self.multiprocessors as usize
    }

    /// As [`Gpu::launcher`], in clusters of `blocks` along x, as many as [`Gpu::cluster`] gives, of a kernel that waits
    /// itself for the kernels queued before it, as a dependent of them where [`Gpu::starts_dependents`].
    pub(crate) fn clustered_launcher<'a>(
        &'a self,
        function: &'a Function,
        blocks: u32,
    ) -> Launch<'a> {
        if blocks > 1 && self.starts_dependents() {
            Launch::clustered_beside(&self.stream, function, blocks)
        } else {
            self.clustered_behind(function, blocks)
        }
    }

    /// As [`Gpu::clustered_launcher`], of any kernel, behind all the work queued before it.
    pub(crate) fn clustered_behind<'a>(
        &'a self,
        function: &'a Function,
        blocks: u32,
    ) -> Launch<'a> {
        if blocks == 1 {
            self.launcher(function)
        } else {
            Launch::clustered_on(&self.stream, function, blocks)
        }
    }

    /// Whether a kernel that waits itself for those queued before it starts while they run: where
    /// its kernels let it, the caller alone orders the queues' memory and no kernels are timed.
    pub(crate) fn starts_dependents(&self) -> bool {
        self.backend().starts_dependents() && !self.tracks() && !self.times_work()
    }

    /// As [`Gpu::launcher`], of a kernel that waits itself for the kernels queued before it, as a
    /// dependent of them where [`Gpu::starts_dependents`].
    pub(crate) fn dependent_launcher<'a>(&'a self, function: &'a Function) -> Dependent<'a> {
        // TODO: launch the other rows of kernels as dependents, a token's dense products first.
        if self.starts_dependents() {
            Dependent::on(&self.stream, function)
        } else {
            self.launcher(function).into()
        }
    }

    /// A marker after the work queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub fn mark(&self) -> Result<Marker, GpuError> {
        self.wait_aside()?;
        Ok(Marker(self.stream.record(STAGED)?))
    }

    /// Waits until the GPU has done the work queued on it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the work fails.
    pub fn synchronize(&self) -> Result<(), GpuError> {
        self.stream.synchronize()?;
        self.copies.synchronize()
    }

    /// Waits for the work queued on each of this GPU's streams.
    fn wait_for_streams(&self) -> Result<(), GpuError> {
        self.synchronize()?;
        self.capture.allocating.synchronize()
    }

    /// Copies `bytes` into `copy` a stage at a time: the crew copies into one stage while the GPU
    /// copies the stage before.
    fn staged(&self, bytes: &[u8], copy: &mut GpuMatrix) -> Result<(), GpuError> {
        assert_eq!(copy.at.len(), bytes.len(), "a copy of the matrix's bytes");
        let mut whole = copy.bytes_mut();
        let mut staging = self.staging.lock().unwrap_or_else(PoisonError::into_inner);
        for (at, part) in (0..).step_by(STAGE).zip(bytes.chunks(STAGE)) {
            let stage = &mut staging.next(&self.stream)?[..part.len()];
            crew().copy([(&mut *stage, part)]);
            let mut to = whole.slice_mut(at..at + part.len());
            self.timed(c"upload", part.len(), || {
                self.stream.upload(&*stage, &mut to)
            })?;
            staging.copying(self.stream.record(STAGED)?);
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
                self.stream.upload(part, &mut to)?;
            }
            Ok(())
        })?;
        Ok(copy)
    }

    /// Queues `work`, which moves `bytes` bytes, timed on the GPU while that is wanted.
    pub(crate) fn timed<R>(
        &self,
        name: &'static CStr,
        bytes: usize,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        timed_on(&self.timing, &self.stream, name, bytes, work)
    }

    /// As [`Gpu::timed`], of a kernel that reads what `reads` tells of the matrices that `picks` name.
    fn timed_picks(
        &self,
        name: &'static CStr,
        picks: &Slice<u32>,
        reads: impl FnOnce() -> PickedReads,
        work: impl FnOnce() -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        if !self.times_work() {
            return work();
        }
        let bytes = picks.num_bytes();
        let mut landing = self.landing(bytes)?;
        let to = &mut landing.memory.as_mut_slice()?[..bytes];
        // A copy among the work would hold up the start of the kernel; this queue idles while nothing is captured.
        let beside = &self.capture.allocating;
        beside.join(&self.stream)?;
        let (from, read) = picks.device_ptr(beside);
        // SAFETY: `to` holds the picks' bytes, and the landing holds it until the GPU reaches `taken`; the work queued
        // after the kernel waits for the copy, so the picks stay as they are.
        unsafe { beside.download_raw(to, from) }?;
        landing.taken = Some(beside.record(LANDED)?);
        drop(read);
        let moved = Moved::Picked {
            picks: landing,
            count: picks.len(),
            reads: reads(),
        };
        let mut timing = (self.timing.timing.lock()).unwrap_or_else(PoisonError::into_inner);
        let done = timing.time(&self.stream, name, moved, work);
        self.stream.join(beside)?;
        done
    }

    /// Whether the work queued now is timed piece by piece, one after the other.
    pub(crate) fn times_work(&self) -> bool {
        self.timing.on()
    }

    /// Has the work queued from now on timed for [`Gpu::take_worked`], or no more. Meanwhile kernels start one after
    /// the other, and none out of a captured graph.
    pub fn time_work(&self, wanted: bool) {
        for timings in [&self.timing, &self.copy_timing] {
            timings.want(wanted);
        }
    }

    /// Waits for the work queued, and gives what was timed of it since the last call.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the work fails.
    pub fn take_worked(&self) -> Result<Streams, GpuError> {
        self.synchronize()?;
        self.report()?;
        let take = |timings: &Timings| {
            let mut sums = (timings.sums.lock()).unwrap_or_else(PoisonError::into_inner);
            sums.take()
        };
        Ok(Streams {
            work: take(&self.timing),
            copies: take(&self.copy_timing),
        })
    }

    /// Reports the timed work the streams have done, to the tracer and to who takes it.
    pub(crate) fn report(&self) -> Result<(), GpuError> {
        for (stream, timings) in [&self.timing, &self.copy_timing].into_iter().enumerate() {
            let spans = (timings.timing.lock())
                .unwrap_or_else(PoisonError::into_inner)
                .spans()?;
            let wanted = timings.wanted();
            for span in spans {
                let Span {
                    name,
                    moved,
                    start,
                    end,
                } = span;
                let bytes = self.moved(moved)?;
                probes::gpu_span(self.ordinal.0, stream, name, start, end, bytes);
                if wanted {
                    let mut sums = (timings.sums.lock()).unwrap_or_else(PoisonError::into_inner);
                    sums.add(name, bytes, Duration::from_nanos(end - start));
                }
            }
        }
        Ok(())
    }

    /// The bytes that work the GPU has done moved.
    fn moved(&self, moved: Moved) -> Result<usize, GpuError> {
        Ok(match moved {
            Moved::Bytes(bytes) => bytes,
            Moved::Picked {
                picks,
                count,
                reads,
            } => {
                if let Some(landed) = &picks.taken {
                    landed.synchronize()?;
                }
                let (ids, _) = picks.memory.as_slice()?.as_chunks::<{ size_of::<u32>() }>();
                let bytes = reads.bytes(ids[..count].iter().map(|&id| u32::from_ne_bytes(id)));
                (self.landings.lock())
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(picks);
                bytes
            }
        })
    }
}

/// Runs `alloc`, again after `wait` and then after `hand_back` while the GPU is full: frees still
/// queued leave a pool's free memory in pieces, joined by waiting for them or by handing it back.
// TODO: allocate a card's memory once and manage it here, so that no pass waits for it.
fn retrying<T>(
    mut alloc: impl FnMut() -> Result<T, GpuError>,
    wait: impl FnOnce() -> Result<(), GpuError>,
    hand_back: impl FnOnce() -> Result<(), GpuError>,
) -> Result<T, GpuError> {
    #[cfg(test)]
    fixture::fill()?;
    let full = |got: &Result<T, GpuError>| matches!(got, Err(error) if error.is_full());
    let mut got = alloc();
    if full(&got) {
        wait()?;
        got = alloc();
    }
    if full(&got) {
        hand_back()?;
        got = alloc();
    }
    got
}

/// Queues `work` on `stream`, which moves `bytes` bytes, timed in `timings` while that is wanted.
fn timed_on<R>(
    timings: &Timings,
    stream: &Queue,
    name: &'static CStr,
    bytes: usize,
    work: impl FnOnce() -> Result<R, GpuError>,
) -> Result<R, GpuError> {
    if !timings.on() {
        return work();
    }
    let mut timing = (timings.timing.lock()).unwrap_or_else(PoisonError::into_inner);
    timing.time(stream, name, Moved::Bytes(bytes), work)
}

/// An amount of memory, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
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

/// The units of memory by their names, those of powers of ten and of two.
const UNITS: [(&str, u64); 9] = [
    ("B", 1),
    ("KB", 1_000),
    ("MB", 1_000_000),
    ("GB", 1_000_000_000),
    ("TB", 1_000_000_000_000),
    ("KiB", 1 << 10),
    ("MiB", 1 << 20),
    ("GiB", 1 << 30),
    ("TiB", 1 << 40),
];

/// Why a text is no amount of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BytesError {
    #[error("no amount of memory, such as 500MB, 10GB or 10GiB")]
    Amount,
    #[error("the unit is missing, as in 500MB, 10GB or 10GiB")]
    Unit,
    #[error("more memory than can be addressed")]
    Large,
}

impl FromStr for Bytes {
    type Err = BytesError;

    /// Reads a number and its unit, in upper or lower case, such as `10GB` or `1.5GiB`; 0 needs none.
    fn from_str(text: &str) -> Result<Self, BytesError> {
        let ends = |c: char| !c.is_ascii_digit() && c != '.';
        let (count, unit) = text.split_at(text.find(ends).unwrap_or(text.len()));
        let (whole, part) = count.split_once('.').unwrap_or((count, "0"));
        let number = |digits: &str| match digits.parse::<u64>() {
            Ok(number) => Ok(u128::from(number)),
            Err(err) if *err.kind() == IntErrorKind::PosOverflow => Err(BytesError::Large),
            Err(_) => Err(BytesError::Amount),
        };
        let (whole, tail) = (number(whole)?, number(part)?);
        let unit = match unit.trim() {
            "" if whole == 0 && tail == 0 => return Ok(Self(0)),
            "" => return Err(BytesError::Unit),
            named => (UNITS.iter()).find(|(name, _)| name.eq_ignore_ascii_case(named)),
        };
        let unit = u128::from(unit.ok_or(BytesError::Amount)?.1);
        let parts = u32::try_from(part.len()).ok();
        let parts = parts.and_then(|digits| 10_u128.checked_pow(digits));
        let bytes = whole * unit + tail * unit / parts.ok_or(BytesError::Amount)?;
        usize::try_from(bytes)
            .map(Self)
            .map_err(|_| BytesError::Large)
    }
}

/// A GPU's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub free: Bytes,
    pub total: Bytes,
}

/// Events that record the time the GPU reaches them.
const TIMED: Waits = Waits::Timed;

/// The GPU's timed work not yet reported, and an event the host's clock was read at; a report that
/// takes all the work starts a new anchor, so the times between it and its work stay short.
#[derive(Default)]
struct Timing {
    anchor: Option<(Event, u64)>,
    queued: Vec<Timed>,
}

/// What a piece of work moves.
#[derive(Debug)]
enum Moved {
    Bytes(usize),
    /// What `reads` tells for the first `count` ids in `picks`, which land beside the work.
    Picked {
        picks: Landing,
        count: usize,
        reads: PickedReads,
    },
}

/// A piece of work between two events on the stream.
struct Timed {
    name: &'static CStr,
    moved: Moved,
    start: Event,
    end: Event,
}

/// Work the GPU did, from `start` to `end` in nanoseconds of the host's monotonic clock.
#[derive(Debug)]
struct Span {
    name: &'static CStr,
    moved: Moved,
    start: u64,
    end: u64,
}

impl Timing {
    /// Queues `work`, which moves what `moved` tells, on `stream` between two events.
    fn time<R>(
        &mut self,
        stream: &Queue,
        name: &'static CStr,
        moved: Moved,
        work: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if self.anchor.is_none() {
            let anchor = stream.record(TIMED)?;
            anchor.synchronize()?;
            self.anchor = Some((anchor, monotonic_ns()));
        }
        let start = stream.record(TIMED)?;
        let result = work()?;
        let end = stream.record(TIMED)?;
        self.queued.push(Timed {
            name,
            moved,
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
            && work.end.is_complete()?
        {
            done += 1;
        }
        let host = |reached: &Event| -> Result<u64, GpuError> {
            Ok(*at + nanoseconds(event.elapsed_ms(reached)?))
        };
        let spans = (queued.drain(..done))
            .map(|work| {
                Ok(Span {
                    name: work.name,
                    moved: work.moved,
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

/// How a matrix in GPU memory holds its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Kind {
    /// In STQ or EXL3: its tiles, then the scales of its columns and of its rows.
    Stq(Code),
    /// Row after row, each of blocks of one type.
    Rows(WeightType),
}

/// A matrix in GPU memory.
pub struct GpuMatrix {
    kind: Kind,
    rows: i32,
    cols: i32,
    /// GPU memory that holds its bytes, maybe beside other matrices'.
    memory: Arc<Slice<u8>>,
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

/// Index in [`ROW_FORMS`] of the last form whose work in `from` a launch has, where it has that form's `least` tokens.
fn row_form_for(
    from: [usize; ROW_FORMS.len()],
    least: [usize; ROW_FORMS.len()],
    rows: usize,
    tokens: usize,
) -> Option<usize> {
    let form = from.iter().rposition(|&work| rows * tokens >= work)?;
    (tokens >= least[form]).then_some(form)
}

/// Blocks sharing the tokens of a launch of `form`: as few groups of a warp's tokens each as the resident blocks allow.
fn form_blocks(form: RowForm, row_blocks: u32, tokens: u32, multiprocessors: u32) -> u32 {
    let room = (multiprocessors * form.resident / row_blocks).max(1);
    let groups = tokens.div_ceil(form.tokens).max(1);
    groups.div_ceil(groups.div_ceil(room))
}

/// The tiles of `each` tokens that `rows` rows and `tokens` tokens take.
fn tiles_of(each: u32, rows: usize, tokens: usize) -> usize {
    rows.div_ceil(TILE_ROWS) * tokens.div_ceil(each as usize)
}

/// Index in [`TILE_TOKENS`] of the smallest tile whose tiles number at most `most`, else of the largest.
// TODO: time the tiles' sizes on Ada, Blackwell and OpenCL cards: this is timed on an A40 and a 2080 Ti.
// TODO: have yas time them: a router's 256 tokens by 64 180 us for 188 on a 2080 Ti, `down`'s 192 187 for 146 on an A40.
fn tile_for(rows: usize, tokens: usize, most: usize) -> usize {
    (TILE_TOKENS.iter())
        .rposition(|&each| tiles_of(each, rows, tokens) <= most)
        .unwrap_or(0)
}

/// Blocks sharing a row launch's tokens: one each where `resident` blocks hold them all, else a warp's tokens or more.
fn group_blocks(row_blocks: u32, tokens: u32, resident: u32) -> u32 {
    let room = resident / row_blocks;
    if room >= tokens {
        tokens.max(1)
    } else {
        room.clamp(1, tokens.div_ceil(TOKENS_PER_WARP).max(1))
    }
}

/// Blocks for a few-token float launch: a token each within `share.alone` a multiprocessor, else `share.tokens` each.
fn token_blocks(row_blocks: u32, tokens: u32, multiprocessors: u32, share: RowShare) -> u32 {
    let room = |blocks: u32| (multiprocessors * blocks / row_blocks).max(1);
    let single = tokens.min(room(share.alone));
    let shared = tokens
        .div_ceil(share.tokens)
        .min(room(BLOCKS_PER_MULTIPROCESSOR));
    // The kernel's `token_share`: an even share, a multiple of a warp's tokens where it exceeds them.
    let each = tokens.div_ceil(single.max(shared).max(1));
    let each = if each > TOKENS_PER_WARP {
        each.next_multiple_of(TOKENS_PER_WARP)
    } else {
        each.max(1)
    };
    tokens.div_ceil(each).max(1)
}

/// The way of each of [`ROW_FORMS`].
const FORM_WAYS: [Way; ROW_FORMS.len()] = [
    Way::TwoRowsTwoTokens,
    Way::TwoRowsFourTokens,
    Way::FourRowsEightTokens,
];

/// The ways of a matrix's products that options allow beside tiles, or beside f16.
struct LongWays {
    begun: Way,
    tiles: bool,
    fp8: bool,
}

impl LongWays {
    fn runs(&self, way: Way) -> bool {
        match way {
            Way::Tiles => self.tiles,
            Way::DecodedToF16 => true,
            Way::DecodedToFp8 => self.fp8,
            _ => false,
        }
    }
}

/// The tiles of tokens that a group of `way` has.
const fn tile_group(way: Way) -> Option<NonZeroU32> {
    match way {
        Way::GroupsOf2 => NonZeroU32::new(2),
        Way::GroupsOf8 => Some(INT8_TOKEN_GROUP),
        Way::GroupsOf32 => NonZeroU32::new(32),
        _ => None,
    }
}

/// How the parts of a matrix split by its columns add up; either way gives the same floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parts {
    /// All in one launch, each in blocks of its own, and a kernel adds them after.
    Apart,
    /// Each in a launch of its own, whose blocks add it to the parts before it.
    InTurn,
}

/// How the `parts` of a split matrix add up fastest, `blocks` blocks each on a GPU that runs
/// `at_once` of them: in turn where a part fills the GPU and its launches' last rounds leave
/// little of it idle, as that spares the kernel that adds them.
fn parts_order(parts: u32, blocks: u32, at_once: u32) -> Parts {
    let apart = (parts * blocks).div_ceil(at_once);
    let in_turn = parts * blocks.div_ceil(at_once);
    let pays = (in_turn - apart) * IN_TURN_ROUNDS <= apart;
    if parts <= IN_TURN_PARTS && blocks >= at_once && pays {
        Parts::InTurn
    } else {
        Parts::Apart
    }
}

/// The parts that [`GpuMatrix::split_columns`] splits `cols` columns of `rows` rows into, to fill `blocks` blocks. They
/// hang on the shape alone, so a token's products are the same in any batch.
fn column_parts(blocks: u32, rows: u32, cols: u32) -> u32 {
    let row_tiles = rows.div_ceil(INT8_ROWS);
    let steps = cols / 128;
    blocks.div_ceil(row_tiles).min(steps / SPLIT_STEPS).max(1)
}

/// The most GPU memory beside its input and output that a token's product takes with a matrix of
/// `rows` by `cols` whose columns may be split: its input in f16, or the products of each part.
pub(crate) fn product_bytes(rows: usize, cols: usize) -> usize {
    let size = |count: usize| u32::try_from(count).expect("a matrix's sides fit in u32");
    let parts = match column_parts(Counts::default().split_blocks, size(rows), size(cols)) {
        1 => 0,
        parts => parts as usize * rows * size_of::<f32>(),
    };
    parts.max(cols * size_of::<f16>())
}

impl GpuMatrix {
    /// Lets the products of several tokens split its columns into parts, summed after, where its
    /// rows alone leave too few blocks to keep the GPU busy.
    pub(crate) fn split_columns(&mut self, gpu: &Gpu) {
        let blocks = gpu.counts.split_blocks;
        self.column_parts =
            column_parts(blocks, self.rows.unsigned_abs(), self.cols.unsigned_abs());
    }

    /// Its first `rows` rows, a matrix in its memory; none in STQ or EXL3, whose rows lie together.
    ///
    /// # Panics
    ///
    /// When it has fewer.
    #[must_use]
    pub fn first_rows(&self, rows: usize) -> Option<Self> {
        assert!(rows <= self.rows(), "rows it has");
        let bytes = self.at.len() / self.rows() * rows;
        Some(Self {
            kind: Kind::Rows(self.kind()?),
            rows: i32::try_from(rows).expect("fewer rows than it has"),
            cols: self.cols,
            memory: Arc::clone(&self.memory),
            at: self.at.start..self.at.start + bytes,
            column_parts: 1,
        })
    }

    /// The bytes of its last `rows` rows on the GPU, to fill in.
    ///
    /// # Panics
    ///
    /// When it has fewer, or shares its memory with other matrices.
    pub(crate) fn last_rows_mut(&mut self, rows: usize) -> ViewMut<'_, u8> {
        assert!(rows <= self.rows(), "rows it has");
        let last = self.at.end - self.at.len() / self.rows() * rows..self.at.end;
        Arc::get_mut(&mut self.memory)
            .expect("a matrix filled in holds its memory alone")
            .slice_mut(last)
    }

    /// Its bytes on the GPU.
    pub(crate) fn bytes(&self) -> View<'_, u8> {
        self.memory.slice(self.at.clone())
    }

    /// Its bytes on the GPU, to fill in.
    ///
    /// # Panics
    ///
    /// When it shares its memory with other matrices.
    fn bytes_mut(&mut self) -> ViewMut<'_, u8> {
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

    /// The type its rows are stored in, where it holds them one after another.
    #[must_use]
    pub fn kind(&self) -> Option<WeightType> {
        match self.kind {
            Kind::Rows(kind) => Some(kind),
            Kind::Stq(_) => None,
        }
    }

    /// The type its rows are stored in.
    ///
    /// # Panics
    ///
    /// When it is in STQ or EXL3, whose rows lie together.
    fn row_type(&self) -> WeightType {
        self.kind().expect("a matrix of rows of their own")
    }

    /// The format of its values.
    pub(crate) fn format(&self) -> NumberFormat {
        match self.kind {
            Kind::Rows(kind) => kind.format(),
            Kind::Stq(code) => code.into(),
        }
    }

    /// Whether it is in STQ or EXL3.
    pub(crate) fn is_in_stq(&self) -> bool {
        matches!(self.kind, Kind::Stq(_))
    }

    /// Whether `gpu` multiplies it as floats.
    pub(crate) fn holds_floats(&self, gpu: &Gpu) -> bool {
        self.kind()
            .is_some_and(|kind| gpu.floats_of(kind).is_some())
    }

    /// How tokens are rounded to int8 for it, where its type has a rounding.
    #[must_use]
    pub fn rounding(&self) -> Option<Rounding> {
        self.kind().map(WeightType::rounding)
    }

    /// Whether it multiplies `tokens` tokens on `gpu` in f16, reading tokens given in f16 as
    /// they are.
    #[must_use]
    pub fn takes_halves(&self, gpu: &Gpu, tokens: usize) -> bool {
        let kernels = |kind| gpu.decode_half_for(kind, tokens, self.cols());
        self.kind().and_then(kernels).is_some()
    }

    /// Whether [`GpuMatrix::apply`] multiplies `tokens` tokens on `gpu` in f16 until yas timed the ways: as
    /// [`GpuMatrix::takes_halves`], and where the GPU may, fewer tokens that would take tiles.
    pub(crate) fn multiplies_in_half(&self, gpu: &Gpu, tokens: usize) -> bool {
        (self.long_ways(gpu, tokens)).is_some_and(|ways| ways.begun != Way::Tiles)
    }

    /// Whether `tokens` tokens' products leave the tiles on `gpu` where that is quicker, as options allow it.
    pub(crate) fn may_leave_tiles(&self, gpu: &Gpu, tokens: usize) -> bool {
        (self.long_ways(gpu, tokens)).is_some_and(|ways| ways.tiles)
    }

    /// The forms in which [`GpuMatrix::apply`] reads `tokens` tokens on `gpu`.
    pub(crate) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        let Some(kind) = self.kind() else {
            return Forms::FLOATS;
        };
        // TODO: ask for f16 where `multiplies_in_half` leaves the tiles: `apply` converts the tokens, 1 to 48 us (A40).
        if gpu.decode_half_for(kind, tokens, self.cols()).is_some() {
            Forms::HALVES
        } else if gpu.int8_for(kind, self.cols()).is_some() {
            Forms::int8(kind.rounding())
        } else {
            Forms::FLOATS
        }
    }

    /// Whether `gpu` multiplies `tokens` tokens in f32 with it in tiles, whose sums add up in an order of
    /// their own.
    pub(crate) fn takes_tiles(&self, gpu: &Gpu, tokens: usize) -> bool {
        let start = self.at.start;
        self.kind().is_some_and(|kind| {
            gpu.tiled_kernel(kind, self.rows(), self.cols(), tokens, start)
                .is_some()
        })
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
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let x = x.into();
        let (rows, cols) = (self.rows(), self.cols());
        assert!(x.len().is_multiple_of(cols), "tokens of {cols}");
        let tokens = x.len() / cols;
        assert_eq!(out.len(), tokens * rows, "{tokens} outputs");
        let Some(kind) = self.kind() else {
            let x = x
                .floats()
                .expect("tokens in f32 for a matrix in STQ or EXL3");
            return gpu.stq_products(&[(self, (0, tokens))], x, None, out);
        };
        let in_full = matches!(x, Tokens::Full(_)) && self.holds_floats(gpu);
        if !in_full && let Some(ways) = self.long_ways(gpu, tokens) {
            let runs = |way| ways.runs(way);
            let choice = Self::long_products(Launched::Alone, &[self]);
            return gpu.choose(choice, tokens, ways.begun, runs, |way| match way {
                Way::Tiles => self.apply_in_f32(gpu, x, out),
                way => self.apply_in_half(gpu, x, way, out),
            });
        }
        if let Some(kernels) = gpu.int8_for(kind, cols) {
            return self.apply_in_int8(gpu, kernels, x, out, tokens);
        }
        self.apply_in_f32(gpu, x, out)
    }

    /// [`GpuMatrix::apply`] in f32: in tiles, or by the kernels whose products are those of one row after another.
    fn apply_in_f32(&self, gpu: &Gpu, x: Tokens, out: &mut Slice<f32>) -> Result<(), GpuError> {
        let (kind, rows, cols) = (self.row_type(), self.rows(), self.cols());
        let x = x.floats().expect("tokens in f32 for products outside f16");
        let tokens = x.len() / cols;
        let count = i32::try_from(tokens).map_err(|_| GpuError::TooLarge { rows, cols })?;
        if let Some((kernel, each)) = gpu.tiled_kernel(kind, rows, cols, tokens, self.at.start) {
            let config = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(TILE_ROWS)
                        .try_into()
                        .expect("row tiles fit in u32"),
                    count.unsigned_abs().div_ceil(each),
                    1,
                ),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            return self.multiply_floats(gpu, (kernel, config), x, out, count);
        }
        let choice = Choice::FloatRows {
            kind: self.kind,
            rows: self.rows.unsigned_abs(),
            columns: self.cols.unsigned_abs(),
        };
        // The kernels for groups of matrices load several steps of a row before their sums.
        let grouped = |way| (gpu.grouped_floats_kernel(way, &[self], tokens)).is_some();
        let runs = |way| grouped(way) || gpu.rows_in_way(way, kind, rows, tokens).is_some();
        let begun = gpu.begun_rows(kind, rows, tokens, runs);
        gpu.choose(choice, tokens, begun, runs, |way| {
            if grouped(way) {
                return gpu.grouped_floats_in_way(way, &[self], x, &mut out.slice_mut(..));
            }
            let launch = gpu.rows_in_way(way, kind, rows, tokens);
            let launch = launch.expect("a way it runs in");
            self.multiply_floats(gpu, launch, x, out, count)
        })
    }

    /// The choice of how many tokens multiply with `matrices`, all of one width: one or the rows of all as of one, or
    /// several that leave the tiles together.
    pub(crate) fn long_products(launched: Launched, matrices: &[&Self]) -> Choice {
        Choice::LongProducts {
            launched,
            kind: matrices[0].kind,
            rows: matrices
                .iter()
                .map(|matrix| matrix.rows.unsigned_abs())
                .sum(),
            columns: matrices[0].cols.unsigned_abs(),
        }
    }

    /// The ways of products of `tokens` tokens in f16, or in tiles where options allow others; none where they are
    /// not multiplied so.
    fn long_ways(&self, gpu: &Gpu, tokens: usize) -> Option<LongWays> {
        let (kind, cols) = (self.kind()?, self.cols());
        let halves = self.takes_halves(gpu, tokens);
        let tiles = !halves && self.takes_tiles(gpu, tokens);
        let allowed = tiles && gpu.f16_products && gpu.many_of(kind).decodes_tiled(cols);
        if !halves && !allowed {
            return None;
        }
        let fp8 = gpu.takes_fp8();
        let decoded = if fp8 {
            Way::DecodedToFp8
        } else {
            Way::DecodedToF16
        };
        let begun = if halves || gpu.decode_half_at(kind, tokens, cols).is_some() {
            decoded
        } else {
            Way::Tiles
        };
        Some(LongWays { begun, tiles, fp8 })
    }

    /// Queues on `gpu` the products of the `tokens` tokens in f32 of `x` in the blocks of `config`, by a `kernel`
    /// that takes them with a matrix of the type.
    fn multiply_floats(
        &self,
        gpu: &Gpu,
        (kernel, config): (&Kernel, LaunchConfig),
        x: &Slice<f32>,
        out: &mut Slice<f32>,
        tokens: i32,
    ) -> Result<(), GpuError> {
        let bytes = self.bytes();
        let mut launch = gpu.launcher(&kernel.function);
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

    /// Queues on `gpu` the products of the matrix in f16 on the tensor cores with `x`'s tokens in f16,
    /// converted first where given in f32 alone, into `out` a token's outputs after another's.
    fn apply_in_half(
        &self,
        gpu: &Gpu,
        x: Tokens,
        way: Way,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let converted;
        let half = if let Some(halves) = x.halves() {
            halves
        } else {
            let floats = x.floats().expect("tokens in f16 or f32");
            converted = gpu.halved(&floats.slice(..), floats.len())?;
            &converted
        };
        let fp8 = gpu.fp8()?.filter(|_| way == Way::DecodedToFp8);
        Self::products_by(gpu, fp8, &[self], half, &mut [out])
    }

    /// The products in f16 of the tokens `x` with each of `matrices` into its own of `outs`, a token's
    /// after another's: one launch, so that `x` is read once.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work, [`GpuError::TooLarge`] when the tokens
    /// exceed the kernels' integers.
    ///
    /// # Panics
    ///
    /// When there is no matrix or more than [`HALF_MATRICES`], or one multiplies as many tokens in
    /// another type or is of another width.
    pub(crate) fn products_in_half(
        gpu: &Gpu,
        matrices: &[&Self],
        x: &Slice<f16>,
        outs: &mut [&mut Slice<f32>],
    ) -> Result<(), GpuError> {
        assert_eq!(matrices.len(), outs.len(), "an output for each matrix");
        let (kind, cols) = (matrices[0].row_type(), matrices[0].cols());
        assert!(matrices.iter().all(|m| m.cols() == cols), "one width");
        let tokens = x.len() / cols;
        let weights = Self::decoded(gpu, matrices, HALF_GEMM_TILE as usize)?;
        let (_, multiply, shared) =
            (gpu.many_of(kind).decoding(kind, cols)).expect("a matrix that multiplies in f16");
        let rows = LongRows::Halves {
            weights: &weights,
            x,
        };
        gpu.rows_products((multiply, shared), &rows, &mut whole(outs), [cols, tokens])
    }

    /// The rows of `matrices` in f16: each matrix's from a multiple of `tile` rows on, after those of the one before.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When no kernel decodes a matrix.
    pub(crate) fn decoded(
        gpu: &Gpu,
        matrices: &[&Self],
        tile: usize,
    ) -> Result<Buffer<f16>, GpuError> {
        let end = |from: usize, matrix: &&Self| from.next_multiple_of(tile) + matrix.rows();
        let rows = matrices.iter().fold(0, end);
        let cols = matrices.first().map_or(0, |matrix| matrix.cols());
        // SAFETY: the decodings write every value that a product reads.
        let mut weights = unsafe { gpu.unwritten::<f16>(rows * cols) }?;
        let mut done = 0;
        for matrix in matrices {
            let kind = matrix.row_type();
            let (decode, ..) = (gpu.many_of(kind).decoding(kind, matrix.cols()))
                .expect("a matrix that multiplies in f16");
            let to = end(done, matrix);
            let at = (to - matrix.rows()) * cols..to * cols;
            matrix.decode_in_half(gpu, decode, &mut weights.slice_mut(at))?;
            done = to;
        }
        Ok(weights)
    }

    /// Queues on `gpu` the decoding of the matrix with `decode` to f16 rows in `weights`.
    fn decode_in_half(
        &self,
        gpu: &Gpu,
        decode: &Kernel,
        weights: &mut ViewMut<f16>,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        assert_eq!(weights.len(), rows * cols, "an f16 a weight");
        // A thread decodes 64 values.
        let blocks = (rows * cols / 64).div_ceil(HALF_THREADS as usize);
        let blocks = u32::try_from(blocks).map_err(|_| GpuError::TooLarge { rows, cols })?;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (HALF_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = self.bytes();
        let mut launch = gpu.launcher(&decode.function);
        launch
            .arg(&bytes)
            .arg(weights)
            .arg(&self.rows)
            .arg(&self.cols);
        gpu.timed(decode.name, self.at.len(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
            // `bytes` and writes them as f16 to `weights`, which holds them all.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Queues on `gpu` the products of every row with the int8 rows in `rounded` of as many tokens as
    /// given beside them, up to [`FEW_TOKENS`], into `out` a token's outputs after another's, in `way`.
    fn few_in_int8(
        &self,
        gpu: &Gpu,
        kernels: &Int8<Kernel>,
        (rounded, tokens): (&Slice<u8>, usize),
        way: Way,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        if way == Way::Spread {
            let (spans, out) = ((&[(0, tokens)][..], 1), &mut out.slice_mut(..));
            return gpu.spread_products(Sums::Single, &[self], spans, |t| t, &|_| rounded, out);
        }
        if way == Way::InBulk {
            return gpu.one_row_products_by(way, &[self], rounded, tokens, &mut [out]);
        }
        let (kernel, blocks) = if tokens == 1 {
            let kernel = &kernels.single;
            (kernel, single_blocks(kernel, self.rows(), self.cols()))
        } else {
            let kernel = &kernels.few;
            (
                kernel,
                self.rows.unsigned_abs().div_ceil(kernel.threads / 32),
            )
        };
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (kernel.threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = self.bytes();
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = gpu.launcher(&kernel.function);
        launch
            .arg(&bytes)
            .arg(rounded)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols);
        if tokens != 1 {
            launch.arg(&count);
        }
        gpu.timed(kernel.name, self.at.len(), || {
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
        kernels: &Int8<Kernel>,
        x: Tokens,
        out: &mut Slice<f32>,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let rows_of_x = x.int8_rows(gpu, cols, self.row_type().rounding())?;
        let rounded = &*rows_of_x;
        // TODO: race two rounds of 8 for 9 to 16 tokens: 16 of Q8_0, 2048 x 2048, 23 us for 31, Q4_K 20 for 19 (A40).
        if tokens <= FEW_TOKENS {
            let few = gpu.few_alone(self, tokens);
            let runs = |way| few.runs(way);
            return gpu.choose(few.choice, tokens, few.begun, runs, |way| {
                self.few_in_int8(gpu, kernels, (rounded, tokens), way, out)
            });
        }
        let form = match TileShape::of(Launched::Alone, self) {
            Some(shape) if count > INT8_NARROW => gpu.tile_form(shape, TileCount::holding(count)),
            _ => TileForm::Words,
        };
        let (kind, rows, columns) = (
            self.kind,
            self.rows.unsigned_abs(),
            self.cols.unsigned_abs(),
        );
        let tile = gpu.int8_tile(kernels, self.row_type(), form, count);
        let order = Choice::PartsOrder {
            kind,
            rows,
            columns,
            parts: self.column_parts,
        };
        let groups = Choice::TileGroups {
            kind,
            rows,
            columns,
        };
        let begun = match self.parts_order(gpu, &tile, count) {
            Parts::Apart => Way::PartsApart,
            Parts::InTurn => Way::PartsInTurn,
        };
        let token_tiles = count.div_ceil(tile.tokens.0);
        // Groups of all tiles are one way, however many more they would hold.
        let in_groups = |way| {
            let fewest = if way == Way::GroupsOf2 {
                way
            } else {
                Way::GroupsOf8
            };
            tile_group(fewest).is_some_and(|group| group.get() < token_tiles)
        };
        let in_order = |_| self.column_parts > 1;
        gpu.choose(order, tokens, begun, in_order, |order| {
            let parts = match order {
                Way::PartsInTurn => Parts::InTurn,
                _ => Parts::Apart,
            };
            gpu.choose(groups, tokens, Way::GroupsOf8, in_groups, |way| {
                let group = tile_group(way).expect("a way of groups");
                self.tiled_with(gpu, tile, (rounded, tokens), parts, group, out)
            })
        })
    }

    /// The order in which its parts add up over `tokens` tokens in tiles like `tile` until both are timed.
    fn parts_order(&self, gpu: &Gpu, tile: &Int8Tile, tokens: u32) -> Parts {
        let blocks = self.rows.unsigned_abs().div_ceil(INT8_ROWS) * tokens.div_ceil(tile.tokens.0);
        parts_order(
            self.column_parts,
            blocks,
            tile.at_once * gpu.multiprocessors(),
        )
    }

    /// Queues on `gpu` the products of every row with the int8 rows in `rounded` of as many tokens as given
    /// beside them, in tiles of `form` where they are more than a tile of [`INT8_NARROW`], as
    /// [`GpuMatrix::tiled_with`] in the quicker order of the parts.
    fn in_tiles(
        &self,
        gpu: &Gpu,
        kernels: &Int8<Kernel>,
        form: TileForm,
        (rounded, tokens): (&Slice<u8>, usize),
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        let count = u32::try_from(tokens).map_err(|_| GpuError::TooLarge { rows, cols })?;
        let tile = gpu.int8_tile(kernels, self.row_type(), form, count);
        let parts = self.parts_order(gpu, &tile, count);
        self.tiled_with(gpu, tile, (rounded, tokens), parts, INT8_TOKEN_GROUP, out)
    }

    /// Queues on `gpu` the products of every row with the int8 rows in `rounded` of as many tokens
    /// as given beside them, in the tiles of `tile`, into `out` a token's outputs after another's.
    /// The parts of a matrix split by its columns add up as `parts` says, and the blocks take the
    /// token tiles in groups of `group`.
    fn tiled_with(
        &self,
        gpu: &Gpu,
        tile: Int8Tile,
        (rounded, tokens): (&Slice<u8>, usize),
        parts: Parts,
        group: NonZeroU32,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (self.rows(), self.cols());
        let too_large = || GpuError::TooLarge { rows, cols };
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let bytes = self.bytes();
        let Kernel { name, function, .. } = tile.kernel;
        let all_steps = self.cols.unsigned_abs() / 128;
        let steps = all_steps.div_ceil(self.column_parts);
        let all_parts = all_steps.div_ceil(steps);
        // The launches, and the parts that take blocks of their own in each.
        let (launches, apart) = match parts {
            Parts::InTurn => (all_parts, 1),
            Parts::Apart => (1, all_parts),
        };
        let config = LaunchConfig {
            grid_dim: (
                self.rows.unsigned_abs().div_ceil(INT8_ROWS),
                count.div_ceil(tile.tokens.0),
                apart,
            ),
            block_dim: (tile.threads, 1, 1),
            shared_mem_bytes: u32::try_from(tile.shared.0)
                .expect("a block's shared memory fits in u32"),
        };
        // SAFETY: each part's blocks write all of its products before the sum reads them.
        let mut split = (apart > 1)
            .then(|| unsafe { gpu.unwritten::<f32>(apart as usize * out.len()) })
            .transpose()?;
        let tokens = i32::try_from(tokens).map_err(|_| too_large())?;
        let (steps, sum) = (steps.cast_signed(), i32::from(launches > 1));
        let group = group.get().cast_signed();
        for part in 0..launches.cast_signed() {
            let mut launch = gpu.launcher(function);
            launch.arg(&bytes).arg(rounded);
            match split.as_mut() {
                Some(split) => launch.arg(&mut **split),
                None => launch.arg(&mut *out),
            };
            launch
                .arg(&self.rows)
                .arg(&self.cols)
                .arg(&tokens)
                .arg(&steps)
                .arg(&part)
                .arg(&sum)
                .arg(&group);
            gpu.timed(name, self.at.len(), || {
                // SAFETY: the kernel reads `rows` rows of `cols` values of the matrix's type from
                // `bytes`, `tokens` int8 rows from `rounded`, and writes `tokens` × `rows` floats
                // to `out` or to each part of `split`, which are the sizes of the buffers given; a
                // launch in turn reads the floats that the launches before it wrote to `out`.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        match split {
            Some(split) => gpu.sum_parts(&split, out, apart),
            None => Ok(()),
        }
    }
}
