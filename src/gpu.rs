//! A GPU: its device, the stream its work is queued on in order, and the kernels of `kernels/`.

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

mod alone;
mod graph;
mod handles;
pub mod opencl;
mod slots;
mod spread;
mod values;

use alone::Alone;
pub use graph::Graph;
pub use handles::{Access, LaunchConfig, Queue, Slice, View, ViewMut};
pub(crate) use handles::{Arg, Event, Function, Launch};
use handles::{Host, Waits};
pub use slots::Slot;
pub use values::{DeviceRepr, ValidAsZeroBits};

#[cfg(test)]
pub(crate) use fixture::{
    Each, Own, architecture, cuda_in_turn, each_architecture, gpu_of, in_turn, opened,
    opened_for_models, own_of_each_architecture, own_of_each_cuda_architecture, own_with_stand_ins,
    several_of_each_architecture, spreading, spreads_all,
};

use crate::backend::{
    Ada, Ampere, Backend, Blackwell, Common, Few, Floats, Grouped, Int8, Levels, Many, OpenCl,
    Product, Turing, Xe2,
};
use crate::host;
use crate::kernels::{Entry, Kernel, Loader};
use crate::matrix::Matrix;
use crate::probes;
use crate::quant::{WeightType, grids};
use crate::threads::crew;
use cudarc::driver::sys::{self, CUdevice_attribute};
use cudarc::driver::{CudaContext, CudaModule, CudaStream, DriverError, result};
use half::f16;
use opencl as cl;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::CStr;
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop};
use std::num::ParseIntError;
use std::ops::{Deref, DerefMut, Range};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;
use std::{fmt, ptr, slice};

use spread::Sums;

/// A GPU's compute capability: the version of its instruction set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    major: i32,
    minor: i32,
}

impl Capability {
    /// The compute capability of `device`.
    fn of(device: sys::CUdevice) -> Result<Self, DriverError> {
        // SAFETY: CUDA gave out the handle `device`.
        let version = |part| unsafe { result::device::get_attribute(device, part) };
        Ok(Self {
            major: version(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            minor: version(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        })
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// The architectures the kernels are chosen for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Architecture {
    /// Compute capability 7.5.
    Turing,
    /// Compute capability 8.6 on, and 9.0 on as PTX: asynchronous copies, and int8 tiles of
    /// 16 × 8 × 32 on the tensor cores.
    Ampere,
    /// Compute capability 8.9.
    Ada,
    /// Compute capability 12.
    Blackwell,
    /// OpenCL C with warps of 32: Intel's subgroups of 32, or NVIDIA's warps through PTX.
    OpenCl,
    /// Intel's Xe2: its matrix engine on subgroups of 16, as its OpenCL reports them.
    Xe2,
}

impl Architecture {
    /// The architecture whose kernels a GPU of `capability` runs.
    ///
    /// # Errors
    ///
    /// [`GpuError::Capability`] when neither machine code nor PTX of the kernels runs there.
    fn of(capability: Capability) -> Result<Self, GpuError> {
        match (capability.major, capability.minor) {
            (7, 5) => Ok(Self::Turing),
            (8, 9) => Ok(Self::Ada),
            (12, _) => Ok(Self::Blackwell),
            (8, 6..=8) | (9.., _) => Ok(Self::Ampere),
            _ => Err(GpuError::Capability(capability)),
        }
    }

    /// The architecture whose kernels the OpenCL device `device` runs, by what it reports: Xe2's
    /// where it has Intel's matrix engine with subgroups of 16, else the portable ones.
    ///
    /// # Errors
    ///
    /// [`GpuError::Device`] when it has no subgroups of 32.
    fn of_opencl(device: &cl::Device) -> Result<Self, GpuError> {
        if !device.has("cl_intel_subgroups") || !device.subgroup_sizes.contains(&32) {
            return Err(GpuError::Device(device.name.clone()));
        }
        let xe2 = device.has("cl_intel_subgroup_matrix_multiply_accumulate")
            && device.subgroup_sizes.contains(&16);
        Ok(if xe2 { Self::Xe2 } else { Self::OpenCl })
    }

    /// What its GPUs run for every operation.
    fn backend(self) -> &'static dyn Backend {
        match self {
            Self::Turing => &Turing,
            Self::Ampere => &Ampere,
            Self::Ada => &Ada,
            Self::Blackwell => &Blackwell,
            Self::OpenCl => &OpenCl,
            Self::Xe2 => &Xe2,
        }
    }

    /// The compiler's options for the kernels on the device of `context`: the newest OpenCL C
    /// the device takes, and on Intel's the large register file for the kernels that need it.
    fn opencl_options(context: &cl::Context) -> String {
        let device = context.device();
        let version = if device.takes_opencl_c_2() {
            "CL3.0"
        } else {
            "CL1.2"
        };
        let options = format!("-cl-std={version} -cl-fp32-correctly-rounded-divide-sqrt");
        if !device.has("cl_intel_subgroups") {
            return options;
        }
        // Kernels that would spill take twice the registers, at half the threads; the rest keep
        // the threads.
        let large = format!("{options} -cl-intel-enable-auto-large-GRF-mode");
        match cl::Program::build(context, "__kernel void probe(void) {}", &large) {
            Ok(_) => large,
            Err(error) => {
                tracing::warn!(%error, "the device's compiler keeps the small register file");
                options
            }
        }
    }
}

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

/// Most tokens the few-token int8 kernels multiply, the kernels' `FEW_TOKENS`.
const FEW_TOKENS: usize = 8;

/// Bytes of shared memory a block of the [`Grouped::Whole`] kernels takes, the kernels'
/// `WHOLE_SHARED`: its ring of stages and its tables of levels.
const WHOLE_SHARED: u32 = 48 * 1024;

/// Tokens a block of the [`Grouped::Whole`] kernels multiplies, the kernels' `WHOLE_TOKENS`: two
/// blocks to a multiprocessor hide each other's decoding.
const WHOLE_TOKENS: usize = 64;

/// Rows, and tokens, in a block of `half_gemm`.
const HALF_GEMM_TILE: u32 = 128;

/// Bytes of `half_gemm`'s ring of three steps' tiles of tokens and rows, 32 f16 columns a step.
const HALF_GEMM_SHARED: u32 = 3 * 2 * HALF_GEMM_TILE * 32 * 2;

/// Threads in a block of `half_gemm`, two blocks to a multiprocessor.
const HALF_GEMM_THREADS: u32 = 128;

/// Threads in a block of the kernels converting tokens and matrices to f16.
const HALF_THREADS: u32 = 256;

/// The runs of matrices of one type in `matrices`.
fn runs<'m, 'a>(matrices: &'m [&'a GpuMatrix]) -> impl Iterator<Item = &'m [&'a GpuMatrix]> {
    matrices.chunk_by(|a, b| a.kind == b.kind)
}

/// Blocks that `kernel`, a single-token int8 kernel, takes for `rows` rows of `cols` columns.
fn single_blocks(kernel: &Kernel, rows: usize, cols: usize) -> u32 {
    let rows = u32::try_from(rows).expect("rows fit in u32");
    rows.div_ceil(single_block_rows(kernel, cols))
}

/// Rows of `cols` columns that a block of `kernel`, a single-token int8 kernel, takes: each of its
/// warps `32 / single_lanes`, as `single_lanes` in `kernels/levels.cuh` gives them.
fn single_block_rows(kernel: &Kernel, cols: usize) -> u32 {
    let steps = cols / 64;
    let lanes = if steps < 32 && steps.is_power_of_two() {
        steps
    } else {
        32
    };
    kernel.threads / 32 * u32::try_from(32 / lanes).expect("at most 32 rows")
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

/// Events the host waits on asleep.
const STAGED: Waits = Waits::Asleep;

/// Events the host waits on awake, as soon as the GPU reaches them.
const LANDED: Waits = Waits::Awake;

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
    #[error(
        "yas has no kernels for a GPU of compute capability {0}: it runs on 7.5, 8.6 to 8.9, and 9.0 on"
    )]
    Capability(Capability),
    #[error("a matrix of {rows} × {cols} is too large for the GPU's kernels")]
    TooLarge { rows: usize, cols: usize },
    #[error("host memory the GPU copies into is not page-locked for it")]
    Unlocked,
    #[error("the GPU has no kernel for {0}")]
    Shape(String),
    #[error(transparent)]
    OpenCl(#[from] cl::ClError),
    #[error("yas has no kernels for the OpenCL device {0}: it runs on Intel's GPUs")]
    Device(String),
    #[error("{0} runs on GPUs that CUDA runs")]
    CudaOnly(&'static str),
    #[error("host memory the GPU copies into cannot take the copy's writes: {0}")]
    HostWrites(std::io::Error),
}

impl GpuError {
    /// Whether the GPU had no memory left for an allocation.
    fn is_full(&self) -> bool {
        match self {
            Self::Driver(DriverError(code)) => *code == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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
    timing: Mutex<Timing>,
    /// A stream that copies host matrices while `stream` works; work that reads a copy waits for it.
    copies: Queue,
    copy_timing: Mutex<Timing>,
    staging: Mutex<Staging>,
    filled: Mutex<Filled>,
    /// The page-locked memory of the uploads on `copies`.
    copies_filled: Mutex<Filled>,
    /// Page-locked memory that queued downloads copy into, kept for later ones.
    landings: Mutex<Vec<Landing>>,
    /// Memory freed in untracked passes, for the next to take.
    spare: Arc<Mutex<Spare>>,
    /// The API that runs the GPU.
    api: Api,
    /// What multiplies matrices of each type, at its place in [`WeightType::ALL`].
    products: Vec<Product<Kernel>>,
    common: Common<Function>,
    /// The architecture of the kernels loaded.
    architecture: Architecture,
    kernels: Loader,
    /// Bytes of shared memory a block of the [`Few`] kernels may take.
    spread_shared: usize,
    /// Blocks of a matrix kernel the whole GPU runs at once.
    resident_blocks: u32,
    /// The GPU's multiprocessors.
    multiprocessors: u32,
    /// Which way matrices alone multiply a few tokens the sooner.
    alone: Mutex<Alone>,
    capture: graph::Capture,
}

/// The API that runs a GPU, with what only it has.
enum Api {
    Cuda {
        context: Arc<CudaContext>,
        /// The memory of buffers that outlast passes.
        lasting: Pool,
        /// Holds the memory the passes leave unused while it is lent to copies.
        lent: Pool,
    },
    OpenCl {
        context: Arc<cl::Context>,
        /// Whether its queues wait for each other's work on the memory they share.
        tracking: Arc<cl::Tracking>,
    },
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
        let memory = match (&gpu.api, gpu.copies.cuda()) {
            (Api::Cuda { lent, .. }, Some(stream)) => {
                let mut at = 0;
                let queue = stream.cu_stream();
                // SAFETY: the driver writes the memory's address to `at`, for work queued on
                // the stream.
                unsafe { sys::cuMemAllocFromPoolAsync(&raw mut at, bytes.0, lent.0, queue) }
                    .result()?;
                // SAFETY: the memory is the stream's, and a copy writes what its matrices read.
                unsafe { gpu.copies.upgrade(at, bytes.0) }
            }
            // SAFETY: a copy writes what its matrices read of the memory.
            _ => unsafe { gpu.copies.alloc::<u8>(bytes.0) }?,
        };
        Ok(Self(Some(Arc::new(memory))))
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
    matrices: Vec<(WeightType, (i32, i32), Range<usize>)>,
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
        let matrix = |(kind, (rows, cols), at)| GpuMatrix {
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
        unsafe { self.0.set_tracking(true) };
    }
}

/// Values in GPU memory; dropped, freed, or kept for the next allocation of their size while an
/// untracked pass runs.
pub struct Buffer<T> {
    slice: ManuallyDrop<Slice<T>>,
    spare: Arc<Mutex<Spare>>,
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
    /// `slice`, whose memory `spare` may keep once the buffer is dropped.
    fn of(slice: Slice<T>, spare: &Arc<Mutex<Spare>>) -> Self {
        #[cfg(test)]
        (spare.lock().unwrap_or_else(PoisonError::into_inner).tally).add(slice.num_bytes());
        Self {
            slice: ManuallyDrop::new(slice),
            spare: Arc::clone(spare),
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

/// Memory of the work's queue freed during untracked passes, by size, for the allocations of the
/// next.
struct Spare {
    stream: Queue,
    /// Whether an untracked pass runs.
    open: bool,
    /// Freed in the running pass.
    now: Freed,
    /// Freed in the pass before, for the running pass to take.
    before: Freed,
    /// Freed while work is captured, for the captured work alone until its launch.
    held: Option<Freed>,
    /// Freed while work runs beside other work, for the work queued after both.
    aside: Vec<Freed>,
    #[cfg(test)]
    tally: fixture::Tally,
}

/// GPU memory freed, by size.
type Freed = BTreeMap<Bytes, Vec<u64>>;

/// Adds `freed` to the memory `kept`.
fn add(kept: &mut Freed, freed: Freed) {
    for (bytes, mut memory) in freed {
        kept.entry(bytes).or_default().append(&mut memory);
    }
}

/// Memory of `bytes` taken from `kept`.
fn pop(kept: &mut Freed, bytes: Bytes) -> Option<u64> {
    kept.get_mut(&bytes)?.pop()
}

impl Spare {
    fn new(stream: Queue) -> Self {
        Self {
            stream,
            open: false,
            now: BTreeMap::new(),
            before: BTreeMap::new(),
            held: None,
            aside: Vec::new(),
            #[cfg(test)]
            tally: fixture::Tally::default(),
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
    fn take(&mut self, stream: &Queue, bytes: Bytes) -> Option<u64> {
        if self.open
            && stream.is(&self.stream)
            && let Some(at) = self.held.as_mut().and_then(|held| pop(held, bytes))
        {
            return Some(at);
        }
        self.take_ahead(stream, bytes)
    }

    /// [`Spare::take`], of memory the work captured has not used, which its uploads write first.
    fn take_ahead(&mut self, stream: &Queue, bytes: Bytes) -> Option<u64> {
        if !self.open || !stream.is(&self.stream) {
            return None;
        }
        pop(&mut self.now, bytes).or_else(|| pop(&mut self.before, bytes))
    }

    /// Keeps `slice`'s memory while a pass runs; else gives `slice` back, to be freed.
    fn keep<T>(&mut self, slice: Slice<T>) -> Option<Slice<T>> {
        if !self.open || !slice.queue().is(&self.stream) {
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

    fn free(&self, kept: Freed) {
        for (Bytes(bytes), memory) in kept {
            for at in memory {
                // SAFETY: `at` is `bytes` of the stream's memory, which no work queued after uses.
                drop(unsafe { self.stream.upgrade::<u8>(at, bytes) });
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

/// Page-locked memory that [`Gpu::upload_filled`] fills, kept for the next upload, and when the
/// GPU is done copying out of it.
#[derive(Default)]
struct Filled {
    memory: Option<Host<f32>>,
    copied: Option<Event>,
}

impl Filled {
    /// The first `len` values of the memory, which `queue`'s GPU no longer copies from: that kept,
    /// or where it holds fewer, locked anew.
    fn values(&mut self, queue: &Queue, len: usize) -> Result<&mut [f32], GpuError> {
        if let Some(copied) = self.copied.take() {
            copied.synchronize()?;
        }
        let memory = match self.memory.take().filter(|memory| memory.len() >= len) {
            Some(memory) => memory,
            // Cached, as what fills them may read what it writes.
            // SAFETY: the values are written before the GPU copies them.
            None => unsafe { queue.pinned(len.max(1)) }?,
        };
        Ok(&mut self.memory.insert(memory).as_mut_slice()?[..len])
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

/// Page-locked memory that values land in on their way to the host.
struct Landing {
    memory: Host<u8>,
    /// Reached once a GPU has copied the values from there.
    taken: Option<Event>,
}

impl Landing {
    /// Whether no GPU copies from the memory any more.
    fn is_free(&self) -> bool {
        (self.taken.as_ref()).is_none_or(|taken| taken.is_complete().unwrap_or(false))
    }
}

impl Drop for Landing {
    /// Waits for the copy out of the memory before it is freed.
    fn drop(&mut self) {
        if let Some(taken) = &self.taken {
            taken.synchronize().ok();
        }
    }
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
    registered: Option<Registered>,
}

impl Locked {
    /// Whether a GPU's driver keeps the memory in place, which the process otherwise locks itself.
    #[must_use]
    pub fn pins(&self) -> bool {
        self.registered.is_some()
    }
}

/// Host memory CUDA registered, page-locked until this drops.
struct Registered {
    context: Arc<CudaContext>,
    at: usize,
}

impl Drop for Registered {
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

/// Matrices of one type and shape that the GPU multiplies a single token with in int8, by their
/// addresses on the GPU, for a kernel to pick among there.
pub(crate) struct MatrixTable {
    addresses: Buffer<u64>,
    kind: WeightType,
    rows: i32,
    cols: i32,
    /// Bytes of each matrix.
    bytes: usize,
    /// The memory the addresses point into, held as long as the table.
    _held: Vec<Arc<Slice<u8>>>,
    _gap: Option<Arc<Buffer<u8>>>,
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
            .field("matrices", &self.addresses.len())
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

/// The form of the tokens' rows that matrices multiplied together read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// Rounded to int8, for launches over all matrices of a type.
    Int8,
    /// Rounded to f16, for launches over all matrices of a type.
    Half,
    /// As they are, for each matrix to multiply alone.
    Floats,
}

/// Tokens' rows in one of the [`Form`]s.
pub(crate) enum TokenRows<'a> {
    Int8(Int8Rows<'a>),
    Half(Buffer<f16>),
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

/// A chunk's tokens as a product takes them: in f32, in f16 as the f16 products read them, in
/// both, or in f32 with their int8 rows as [`Gpu::rounded_to_int8`] gives them.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    Floats(&'a Slice<f32>),
    Halves(&'a Slice<f16>),
    Both(&'a Slice<f32>, &'a Slice<f16>),
    Rounded(&'a Slice<f32>, &'a Slice<u8>),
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
    pub fn floats(self) -> Option<&'a Slice<f32>> {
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
    pub fn halves(self) -> Option<&'a Slice<f16>> {
        match self {
            Self::Halves(halves) | Self::Both(_, halves) => Some(halves),
            Self::Floats(_) | Self::Rounded(..) => None,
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

/// A type's grouped kernels as [`Gpu::grouped_with`] launches them: the wide one for spans of more
/// than [`INT8_NARROW`] tokens, in tiles of `wide` tokens, the narrow one for the others, and what
/// a block of either takes: rows of the matrix, threads and shared memory.
struct GroupedKernels<'a> {
    kernels: [&'a Kernel; 2],
    wide: usize,
    rows: u32,
    threads: u32,
    shared: u32,
}

impl<'a> GroupedKernels<'a> {
    /// The wide and the narrow kernel in tiles of [`INT8_WIDE`] and [`INT8_NARROW`] tokens.
    const fn tiles(kernels: [&'a Kernel; 2]) -> Self {
        Self {
            kernels,
            wide: INT8_WIDE as usize,
            rows: INT8_ROWS,
            threads: INT8_THREADS,
            shared: 0,
        }
    }
}

/// `levels` loaded by `loader`, their [`Few`] kernels for blocks of up to `spread` bytes of shared
/// memory.
fn load_levels(levels: &Levels, loader: &Loader, spread: u32) -> Result<Levels<Kernel>, GpuError> {
    let load = |entry| loader.kernel(entry);
    let sharing = |entry, bytes| loader.kernel_sharing(entry, bytes);
    Ok(Levels {
        int8: levels.int8.load(load)?,
        many: match levels.many {
            Many::Decoded {
                decode,
                multiply,
                from,
            } => Many::Decoded {
                decode: load(decode)?,
                multiply: sharing(multiply, HALF_GEMM_SHARED)?,
                from,
            },
            Many::Tiles => Many::Tiles,
        },
        grouped: match levels.grouped {
            Grouped::Whole(whole) => Grouped::Whole(sharing(whole, WHOLE_SHARED)?),
            Grouped::Halves { narrow, wide } => Grouped::Halves {
                narrow: load(narrow)?,
                wide: load(wide)?,
            },
            Grouped::Tiles => Grouped::Tiles,
        },
        few: match levels.few {
            Few::Rows {
                two,
                eight,
                whole,
                tables,
            } => Few::Rows {
                two: sharing(two, spread)?,
                eight: sharing(eight, spread)?,
                whole: sharing(whole, spread)?,
                tables,
            },
            Few::Row(row) => Few::Row(sharing(row, spread)?),
            Few::Apart => Few::Apart,
        },
    })
}

/// How many GPUs CUDA runs: none where its driver is missing.
fn cuda_count() -> Result<usize, GpuError> {
    // SAFETY: the check only looks for the driver's library.
    if !unsafe { sys::is_culib_present() } {
        return Ok(0);
    }
    match result::init() {
        Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) => return Ok(0),
        done => done?,
    }
    Ok((0..result::device::get_count()?).count())
}

/// The devices yas runs through OpenCL, each with the architecture of its kernels where it has
/// one: those CUDA does not run. In tests a device of Xe2 counts once for each OpenCL architecture,
/// so both kernel variants are tested; so does NVIDIA's with [`OPENCL_ON_NVIDIA`] set, Xe2's matrix
/// engine on half warps, as its driver crashes in one of about twelve runs of all the tests.
fn opencl_devices() -> Result<Vec<(cl::Device, Option<Architecture>)>, GpuError> {
    let nvidia = cfg!(test) && std::env::var_os(OPENCL_ON_NVIDIA).is_some();
    if !nvidia && !has_other_cards() {
        return Ok(Vec::new());
    }
    let devices = match cl::devices() {
        Err(cl::ClError::Missing(_)) => return Ok(Vec::new()),
        devices => devices?,
    };
    let both = [Some(Architecture::OpenCl), Some(Architecture::Xe2)];
    Ok((devices.into_iter())
        .flat_map(|device| {
            let architectures = match (device.is_nvidia(), Architecture::of_opencl(&device)) {
                (true, _) if nvidia => both.to_vec(),
                // Its memory is the host's, where the CPU runs what lies there itself.
                _ if device.integrated => Vec::new(),
                (true, _) => Vec::new(),
                (false, Ok(Architecture::Xe2)) if cfg!(test) => both.to_vec(),
                (false, architecture) => vec![architecture.ok()],
            };
            (architectures.into_iter()).map(move |architecture| (device.clone(), architecture))
        })
        .collect())
}

/// The variable that has the tests run NVIDIA's cards through OpenCL too.
const OPENCL_ON_NVIDIA: &str = "YAS_TEST_OPENCL_ON_NVIDIA";

/// Whether the machine has a graphics card of another maker than NVIDIA, whose cards CUDA runs:
/// starting OpenCL takes NVIDIA's driver about a fifth of a second.
fn has_other_cards() -> bool {
    static OTHER: OnceLock<bool> = OnceLock::new();
    *OTHER.get_or_init(|| {
        let Ok(devices) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return true;
        };
        devices.flatten().any(|device| {
            let read = |name| std::fs::read_to_string(device.path().join(name)).unwrap_or_default();
            read("class").starts_with("0x03") && read("vendor").trim() != "0x10de"
        })
    })
}

/// Whether the GPU `ordinal` is a card that the tests run with an architecture yas runs it with
/// nowhere else: NVIDIA's through OpenCL, Intel's of Xe2 with the portable kernels.
#[cfg(test)]
fn stands_in(ordinal: Ordinal) -> Result<bool, GpuError> {
    let Some(at) = ordinal.0.checked_sub(cuda_count()?) else {
        return Ok(false);
    };
    let devices = opencl_devices()?;
    let (device, architecture) = devices.get(at).ok_or(GpuError::NoDevice)?;
    Ok(device.is_nvidia() || Architecture::of_opencl(device).ok() != *architecture)
}

/// Each GPU of the machine as yas numbers them, with its memory and architecture where yas has
/// kernels for it.
fn listed() -> Result<Vec<(Ordinal, usize, Option<Architecture>)>, GpuError> {
    let cuda = cuda_count()?;
    let mut gpus = Vec::new();
    for ordinal in 0..cuda {
        let device = result::device::get(i32::try_from(ordinal).unwrap_or(i32::MAX))?;
        // SAFETY: `device` is a device handle CUDA just gave out.
        let memory = unsafe { result::device::total_mem(device) }?;
        let architecture = Architecture::of(Capability::of(device)?).ok();
        gpus.push((Ordinal(ordinal), memory, architecture));
    }
    for (index, (device, architecture)) in opencl_devices()?.into_iter().enumerate() {
        let memory = usize::try_from(device.memory).unwrap_or(usize::MAX);
        gpus.push((Ordinal(cuda + index), memory, architecture));
    }
    Ok(gpus)
}

impl Gpu {
    /// The GPU yas numbers `ordinal`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] or [`GpuError::OpenCl`] when the API cannot open the GPU or load the
    /// kernels onto it, [`GpuError::Capability`] or [`GpuError::Device`] when no kernels run on
    /// it, [`GpuError::NoDevice`] when the machine has no such GPU.
    pub fn new(ordinal: Ordinal) -> Result<Self, GpuError> {
        let cuda = cuda_count()?;
        if ordinal.0 < cuda {
            return Self::of_cuda(ordinal);
        }
        let devices = opencl_devices()?;
        let (device, architecture) = devices.get(ordinal.0 - cuda).ok_or(GpuError::NoDevice)?;
        let architecture = architecture.ok_or_else(|| GpuError::Device(device.name.clone()))?;
        Self::of_opencl(ordinal, device, architecture)
    }

    /// The GPU CUDA numbers `ordinal`.
    fn of_cuda(ordinal: Ordinal) -> Result<Self, GpuError> {
        let context = CudaContext::new(ordinal.0)?;
        keep_freed_memory(&context)?;
        let architecture = Architecture::of(Capability::of(context.cu_device())?)?;
        let backend = architecture.backend();
        let stream = Queue::of_cuda(first_stream(&context)?);
        let copies = Queue::of_cuda(context.new_stream()?);
        let shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?
            .unsigned_abs();
        let loader = Loader::new(Arc::clone(&context));
        let products = (WeightType::ALL.iter())
            .map(|&kind| {
                Ok(match backend.product(kind) {
                    Product::Floats(floats) => {
                        Product::Floats(floats.load(|entry| loader.kernel(entry))?)
                    }
                    Product::Levels(levels) => {
                        Product::Levels(Box::new(load_levels(&levels, &loader, shared)?))
                    }
                })
            })
            .collect::<Result<_, GpuError>>()?;
        let common = (backend.common()).load(|entry| loader.function(entry))?;
        // The modules loaded so far are those of the matrix kernels, which read the grids.
        if let Some(cuda) = stream.cuda() {
            for module in loader.modules() {
                upload_grids(&module, cuda)?;
            }
        }
        let multiprocessors =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let allocating = Queue::of_cuda(context.new_stream()?);
        Ok(Self {
            ordinal,
            spare: Arc::new(Mutex::new(Spare::new(stream.clone()))),
            stream,
            timing: Mutex::default(),
            copies,
            copy_timing: Mutex::default(),
            staging: Mutex::default(),
            filled: Mutex::default(),
            copies_filled: Mutex::default(),
            landings: Mutex::default(),
            api: Api::Cuda {
                lasting: Pool::new(ordinal)?,
                lent: Pool::new(ordinal)?,
                context,
            },
            products,
            common,
            architecture,
            kernels: loader,
            spread_shared: shared as usize,
            resident_blocks: multiprocessors.unsigned_abs() * BLOCKS_PER_MULTIPROCESSOR,
            multiprocessors: multiprocessors.unsigned_abs(),
            alone: Mutex::default(),
            capture: graph::Capture::new(allocating),
        })
    }

    /// The OpenCL device `device`, which yas numbers `ordinal`.
    fn of_opencl(
        ordinal: Ordinal,
        device: &cl::Device,
        architecture: Architecture,
    ) -> Result<Self, GpuError> {
        let backend = architecture.backend();
        let (context, tracking) = (cl::Context::of(device)?, cl::Tracking::on());
        // Each queue times its work, as the events that time it are markers in it.
        let queue = || -> Result<Queue, GpuError> {
            Ok(Queue::of_opencl(cl::Queue::new(&context, &tracking, true)?))
        };
        let (stream, copies, allocating) = (queue()?, queue()?, queue()?);
        let options = Architecture::opencl_options(&context);
        let loader = Loader::of_opencl(Arc::clone(&context), options);
        let shared = u32::try_from(device.local_memory).unwrap_or(u32::MAX);
        let products = (WeightType::ALL.iter())
            .map(|&kind| {
                Ok(match backend.product(kind) {
                    Product::Floats(floats) => {
                        Product::Floats(floats.load(|entry| loader.kernel(entry))?)
                    }
                    Product::Levels(levels) => {
                        Product::Levels(Box::new(load_levels(&levels, &loader, shared)?))
                    }
                })
            })
            .collect::<Result<_, GpuError>>()?;
        let common = (backend.common()).load(|entry| loader.function(entry))?;
        let multiprocessors = device.compute_units;
        Ok(Self {
            ordinal,
            spare: Arc::new(Mutex::new(Spare::new(stream.clone()))),
            stream,
            timing: Mutex::default(),
            copies,
            copy_timing: Mutex::default(),
            staging: Mutex::default(),
            filled: Mutex::default(),
            copies_filled: Mutex::default(),
            landings: Mutex::default(),
            api: Api::OpenCl { context, tracking },
            products,
            common,
            architecture,
            kernels: loader,
            spread_shared: shared as usize,
            resident_blocks: multiprocessors * BLOCKS_PER_MULTIPROCESSOR,
            multiprocessors,
            alone: Mutex::default(),
            capture: graph::Capture::new(allocating),
        })
    }

    /// The tiled kernel for `tokens` tokens of a matrix of `kind` with `rows` rows of `cols`
    /// values, which starts `start` bytes into its memory.
    fn tiled_kernel(
        &self,
        kind: WeightType,
        rows: usize,
        cols: usize,
        tokens: usize,
        start: usize,
    ) -> Option<&Kernel> {
        let fits = tokens >= TILED_FROM && rows >= TILE_ROWS && cols.is_multiple_of(TILE_COLS);
        (fits && start.is_multiple_of(TILE_ALIGN))
            .then(|| self.floats_of(kind).map(|floats| &floats.tiled))
            .flatten()
    }

    /// The kernel that multiplies any tokens, in f32, with matrices of `kind`.
    fn matrix_kernel(&self, kind: WeightType) -> &Kernel {
        match &self.products[kind as usize] {
            Product::Floats(floats) => &floats.rows,
            Product::Levels(levels) => &levels.int8.floats,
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

    /// Blocks of `threads` threads of `function` the GPU runs at once, at most one a
    /// multiprocessor: on CUDA one each, as a cooperative launch checks; on Intel's OpenCL as many
    /// as it counts for the kernel's registers and local memory.
    pub(crate) fn blocks_at_once(&self, function: &Function, threads: u32) -> u32 {
        (self.stream.resident_groups(function, threads)).map_or(self.multiprocessors, |groups| {
            groups.min(self.multiprocessors)
        })
    }

    /// Whether [`Gpu::grouped_products`] takes `matrix`.
    pub(crate) fn groups(&self, matrix: &GpuMatrix) -> bool {
        self.int8_for(matrix.kind, matrix.cols()).is_some()
    }

    /// The int8 kernels for matrices of `kind` with `cols` columns, which they take 128 a step.
    fn int8_for(&self, kind: WeightType, cols: usize) -> Option<&Int8<Kernel>> {
        let levels = self.levels_of(kind).filter(|_| cols.is_multiple_of(128));
        levels.map(|levels| &levels.int8)
    }

    /// Names the products of `matrix` where it holds int8 levels and the int8 kernels take other
    /// widths.
    pub(crate) fn general_products(&self, matrix: &GpuMatrix) -> Option<String> {
        let (kind, cols) = (matrix.kind, matrix.cols());
        let general = self.levels_of(kind).is_some() && self.int8_for(kind, cols).is_none();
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
        let kernels = (self.int8_for(matrix.kind, cols)).expect("an int8 matrix");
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
        let groups = u32::try_from(cols / INT8_GROUP).map_err(|_| too_large())?;
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let config = LaunchConfig {
            grid_dim: (count, groups.div_ceil(INT8_THREADS / 32), 1),
            block_dim: (INT8_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let cols = i32::try_from(cols).map_err(|_| too_large())?;
        let mut launch = self.launcher(&self.common.round_to_int8);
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
        rounded: &Slice<u8>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        assert!(
            matrices.iter().all(|matrix| self.groups(matrix)),
            "matrices with grouped kernels"
        );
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
            let levels = self
                .levels_of(kind)
                .expect("an int8 kernel for each expert");
            match &levels.grouped {
                Grouped::Whole(whole) => GroupedKernels {
                    kernels: [whole; 2],
                    wide: WHOLE_TOKENS,
                    rows: INT8_ROWS,
                    threads: INT8_THREADS,
                    shared: WHOLE_SHARED,
                },
                Grouped::Halves { .. } | Grouped::Tiles => {
                    let int8 = &levels.int8;
                    GroupedKernels::tiles([&int8.grouped_wide, &int8.grouped])
                }
            }
        })
    }

    /// Whether [`Gpu::few_grouped_products`] takes `matrix` and spans of `tokens` tokens.
    pub(crate) fn takes_few(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        tokens <= FEW_TOKENS && self.int8_for(matrix.kind, matrix.cols()).is_some()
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
        rounded: &Slice<u8>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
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
            let kernel = &self.int8_for(kind, cols).expect("checked above").spans_few;
            GroupedKernels {
                kernels: [kernel; 2],
                wide: FEW_TOKENS,
                rows: single_block_rows(kernel, cols),
                threads: kernel.threads,
                shared: 0,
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
            let alike = |m: &&GpuMatrix| (m.rows, m.cols) == (first.rows, first.cols);
            matrices.iter().all(|m| alike(m) && self.groups(m))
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
        rounded: &Slice<u8>,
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
        rounded: &Slice<u8>,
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
        assert!(
            rounded.len() >= (tokens * count - 1) * stride + row_bytes,
            "an int8 row for each matrix and token"
        );
        assert_eq!(
            out.len(),
            tokens * count * rows,
            "the matrices' rows for each token"
        );
        if stride.is_multiple_of(row_bytes) && self.few_spread(matrices, tokens) {
            let spans: Vec<(usize, usize)> = (0..count).map(|m| (m, tokens)).collect();
            let (spans, row) = ((&spans[..], count), |product| product * stride / row_bytes);
            return self.spread_products(Sums::Single, matrices, spans, row, rounded, out);
        }
        let mut at = 0;
        for some in runs(matrices).flat_map(|run| run.chunks(MOST_MATRICES)) {
            let rounded = rounded.slice(at * stride..);
            let its = at * tokens * rows..(at + some.len()) * tokens * rows;
            self.alike_int8_products(some, &rounded, stride, tokens, &mut out.slice_mut(its))?;
            at += some.len();
        }
        Ok(())
    }

    /// Whether `matrices` spread over the GPU for `tokens` tokens: each sooner so than with a warp to
    /// each row, or of types that alternate, which take fewer launches so.
    fn few_spread(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        let of = |kind| matrices.iter().any(|m| m.kind == kind);
        let kinds = WeightType::ALL.iter().filter(|&&kind| of(kind)).count();
        let spread = |m: &GpuMatrix| self.spread_for(Sums::Single, m.kind, m.rows(), m.cols());
        (matrices.iter()).all(|m| self.spreads(Sums::Single, m, tokens))
            || runs(matrices).count() > kinds && matrices.iter().all(|m| spread(m).is_some())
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
        let mut read = Vec::with_capacity(matrices.len());
        for (matrix, at) in matrices.iter().zip(&mut addresses.at) {
            let (base, sync) = matrix.memory.device_ptr(&self.stream);
            *at = base + matrix.at.start as u64;
            read.push(sync);
        }
        let kernels = (self.int8_for(first.kind, cols)).expect("checked above");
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

    /// Whether [`Gpu::one_row_int8_products`] takes `matrices` and `tokens` tokens: up to
    /// [`MOST_MATRICES`] of one type and width that the GPU multiplies a single token with in
    /// int8, and up to [`FEW_TOKENS`].
    pub(crate) fn multiplies_one_row(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        let Some(first) = matrices.first() else {
            return false;
        };
        (1..=FEW_TOKENS).contains(&tokens)
            && matrices.len() <= MOST_MATRICES
            && self.int8_for(first.kind, first.cols()).is_some()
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
        let kernels = (self.int8_for(first.kind, cols)).expect("checked above");
        let kernel = if tokens == 1 {
            &kernels.one_row
        } else {
            &kernels.one_row_few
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
            blocks += single_blocks(kernel, matrix.rows(), cols);
            held.extend([read, written]);
        }
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (kernel.threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let count = i32::try_from(tokens).expect("a few tokens fit in i32");
        let mut launch = self.launcher(&kernel.function);
        launch.arg(&table).arg(rounded).arg(&first.cols);
        if tokens > 1 {
            launch.arg(&count);
        }
        let bytes = matrices.iter().map(|m| m.at.len()).sum();
        self.timed(kernel.name, bytes, || {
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
    /// int8, for [`Gpu::picked_int8_products`] to pick among on the GPU. `gap`, zeros at least as many
    /// as a matrix's bytes, stands for each that is none: its products are zeros.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the table.
    ///
    /// # Panics
    ///
    /// When every one of `matrices` is none, they are not of one such type and shape, or `gap` is
    /// missing or short where one is none.
    pub(crate) fn matrix_table(
        &self,
        matrices: &[Option<&GpuMatrix>],
        gap: Option<&Arc<Buffer<u8>>>,
    ) -> Result<MatrixTable, GpuError> {
        let there = || matrices.iter().copied().flatten();
        let first = there().next().expect("a matrix for the table");
        let alike =
            |m: &GpuMatrix| (m.kind, m.rows, m.cols) == (first.kind, first.rows, first.cols);
        assert!(
            self.int8_for(first.kind, first.cols()).is_some() && there().all(alike),
            "int8 matrices of one type and shape"
        );
        let addresses: Vec<u64> = (matrices.iter())
            .map(|matrix| {
                if let Some(matrix) = matrix {
                    return matrix.memory.device_ptr(&self.stream).0 + matrix.at.start as u64;
                }
                let gap = gap.expect("zeros for the gaps");
                assert!(gap.len() >= first.at.len(), "zeros for a whole matrix");
                gap.device_ptr(&self.stream).0
            })
            .collect();
        Ok(MatrixTable {
            addresses: self.upload(&addresses)?,
            kind: first.kind,
            rows: first.rows,
            cols: first.cols,
            bytes: first.at.len(),
            _held: there().map(|m| Arc::clone(&m.memory)).collect(),
            _gap: gap.cloned(),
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
        picks: &Slice<u32>,
        rounded: &Slice<u8>,
        (stride, per_row): (usize, usize),
        runs: usize,
        out: &mut Slice<f32>,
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
        let kernels = (self.int8_for(table.kind, cols)).expect("checked by the table");
        let kernel = &kernels.picked;
        let config = LaunchConfig {
            grid_dim: (
                single_blocks(kernel, rows as usize, cols),
                u32::try_from(runs * count).expect("picks fit in u32"),
                1,
            ),
            block_dim: (kernel.threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let stride = i32::try_from(stride).expect("a row's bytes fit in i32");
        let [per_row, count_arg, span] =
            [per_row, count, matrices / runs].map(|n| i32::try_from(n).expect("fits in i32"));
        let mut launch = self.launcher(&kernel.function);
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
        self.timed(kernel.name, runs * count * table.bytes, || {
            // SAFETY: each block reads the matrix its pick names in its run, held by the table, `rows`
            // rows of `cols` values of their type, and its int8 row of `rounded`, and writes its
            // pick's `rows` floats of `out`.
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

    /// The form of the tokens that `matrices` multiply together in: f16 where that outruns int8
    /// for all of them, int8 where all have grouped kernels, else floats, which every matrix takes.
    pub(crate) fn form(&self, matrices: &[&GpuMatrix]) -> Form {
        if matrices.iter().all(|matrix| self.halves(matrix.kind)) {
            Form::Half
        } else if matrices.iter().all(|matrix| self.groups(matrix)) {
            Form::Int8
        } else {
            Form::Floats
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
            Form::Int8 => {
                // SAFETY: the rounding writes the rows of `x`'s tokens; only those are read.
                let mut rows = unsafe { self.unwritten::<u8>(capacity * int8_row_bytes(cols)) }?;
                self.round_to_int8(x, cols, &mut rows.slice_mut(..))?;
                TokenRows::Int8(Int8Rows::Own(rows))
            }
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
            TokenRows::Floats(floats) => self.each_product(matrices, spans, floats, listed, out),
        }
    }

    /// [`Gpu::grouped`] over the tokens' floats, each matrix in the launches it takes alone.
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
        let end = spans.iter().map(|&(first, tokens)| first + tokens).max();
        let in_order: Vec<u32>;
        let listed = if let Some(listed) = listed {
            listed
        } else {
            in_order = (0..u32::try_from(end.unwrap_or(0)).expect("tokens fit in u32")).collect();
            &in_order
        };
        let listed = self.upload(listed)?;
        for (matrix, &(first, tokens)) in matrices.iter().zip(spans) {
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

    /// Each value of `x` as an f16, at the start of a buffer of `len`.
    pub(crate) fn halved(&self, x: &View<f32>, len: usize) -> Result<Buffer<f16>, GpuError> {
        // SAFETY: the conversion writes the values of `x`; only those are read.
        let mut half = unsafe { self.unwritten::<f16>(len) }?;
        self.halve(x, &mut half.slice_mut(..))?;
        Ok(half)
    }

    /// Whether `matrix` multiplies `tokens` tokens from their int8 rows.
    pub(crate) fn takes_int8(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        self.reads_int8(matrix.kind, matrix.cols(), tokens)
    }

    /// Whether a matrix of `kind` with `cols` columns multiplies `tokens` tokens from their int8
    /// rows.
    pub(crate) fn reads_int8(&self, kind: WeightType, cols: usize, tokens: usize) -> bool {
        self.decode_half_for(kind, tokens, cols).is_none() && self.int8_for(kind, cols).is_some()
    }

    /// The kernels that decode matrices of `kind` with `cols` columns to f16 for `tokens` tokens and
    /// then multiply them, where that outruns the int8 kernels.
    fn decode_half_for(
        &self,
        kind: WeightType,
        tokens: usize,
        cols: usize,
    ) -> Option<(&Kernel, &Kernel)> {
        match &self.levels_of(kind)?.many {
            Many::Decoded {
                decode,
                multiply,
                from,
            } if tokens >= *from && cols.is_multiple_of(64) => Some((decode, multiply)),
            Many::Decoded { .. } | Many::Tiles => None,
        }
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
        let into = &mut to.slice_mut(..);
        self.gather(&matrix.bytes(), &listed.slice(..), width, into)?;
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
        x: &Slice<f16>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        self.grouped_with(matrices, spans, x, listed, out, |kind| {
            let grouped = self.levels_of(kind).map(|levels| &levels.grouped);
            let Some(Grouped::Halves { narrow, wide }) = grouped else {
                panic!("an f16 kernel for each expert");
            };
            GroupedKernels::tiles([wide, narrow])
        })
    }

    /// Launches `kernels(kind)` for each type of `matrices` over their spans of the tokens' rows in
    /// `x`.
    fn grouped_with<'a, T: DeviceRepr>(
        &'a self,
        matrices: &[&GpuMatrix],
        spans: &[(usize, usize)],
        x: &Slice<T>,
        listed: Option<&[u32]>,
        out: &mut Slice<f32>,
        kernels: impl Fn(WeightType) -> GroupedKernels<'a>,
    ) -> Result<(), GpuError> {
        // The kernels read row `i` of `x` for token `i` without a list.
        let unlisted = 0_u64;
        let Some(first) = matrices.first() else {
            return Ok(());
        };
        let listed = listed.map(|listed| self.upload(listed)).transpose()?;
        let (rows, cols) = (first.rows, first.cols);
        let mut kinds: Vec<WeightType> = Vec::new();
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
            for (tiles, Kernel { name, function, .. }) in [(wide_tiles, wide), (tiles, narrow)] {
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
        Ok(self.memory()?.free)
    }

    /// The memory that new buffers can take: what is free on the GPU, and what its pools or heap
    /// hold unused.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn available(&self) -> Result<Bytes, GpuError> {
        let held = match &self.api {
            Api::Cuda {
                context, lasting, ..
            } => pooled(passes_pool(context)?)?[1] + pooled(lasting.0)?[1],
            Api::OpenCl { context, .. } => context.unused(),
        };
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
        let context = match &self.api {
            Api::Cuda { context, .. } => context,
            Api::OpenCl { context, .. } => {
                // OpenCL tells no free memory: what the process has not taken of it is free.
                let total = usize::try_from(context.device().memory).unwrap_or(usize::MAX);
                return Ok(Memory {
                    free: Bytes(total.saturating_sub(context.allocated())),
                    total: Bytes(total),
                });
            }
        };
        let before = result::ctx::get_current()?;
        let told = context.mem_get_info();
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
        match &self.api {
            Api::Cuda { context, .. } => Ok(context.name()?),
            Api::OpenCl { context, .. } => Ok(context.device().name.clone()),
        }
    }

    /// How many GPUs the machine has.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] or [`GpuError::OpenCl`] when an API cannot list them.
    pub fn count() -> Result<usize, GpuError> {
        Ok(listed()?.len())
    }

    /// The ordinal of the GPU with the most memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] without a GPU, [`GpuError::Driver`] or [`GpuError::OpenCl`] when an
    /// API cannot list them.
    pub fn roomiest() -> Result<Ordinal, GpuError> {
        let mut roomiest: Option<(usize, Ordinal)> = None;
        for (ordinal, memory, _) in listed()? {
            if roomiest.is_none_or(|(most, _)| memory > most) {
                roomiest = Some((memory, ordinal));
            }
        }
        let (_, ordinal) = roomiest.ok_or(GpuError::NoDevice)?;
        Ok(ordinal)
    }

    /// The ordinal of the roomiest GPU of each architecture the machine has, the roomiest of all
    /// first, for the tests to run each architecture's module.
    #[cfg(test)]
    pub(crate) fn roomiest_of_each_architecture() -> Result<Vec<Ordinal>, GpuError> {
        let mut roomiest: Vec<(Architecture, usize, Ordinal)> = Vec::new();
        for (ordinal, memory, architecture) in listed()? {
            let Some(architecture) = architecture else {
                continue;
            };
            match roomiest.iter_mut().find(|(of, ..)| *of == architecture) {
                Some(most) if memory <= most.1 => {}
                Some(most) => *most = (architecture, memory, ordinal),
                None => roomiest.push((architecture, memory, ordinal)),
            }
        }
        // CUDA's architectures first, the roomiest of all ahead, then the OpenCL ones.
        let opencl =
            |architecture| matches!(architecture, Architecture::OpenCl | Architecture::Xe2);
        roomiest.sort_by_key(|&(of, memory, _)| (opencl(of), std::cmp::Reverse(memory)));
        Ok((roomiest.into_iter().map(|(.., ordinal)| ordinal)).collect())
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
    /// `copies` by [`Gpu::copy_filled`], which lock their own only where they are of more.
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

    /// [`Gpu::upload_filled`] for the work queued next, ahead of the copies of matrices queued after,
    /// which the work's queue would reach only behind them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the values.
    pub fn upload_ahead(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [f32]),
    ) -> Result<Buffer<f32>, GpuError> {
        if len * size_of::<f32>() <= INLINE_FILLED {
            return self.upload_filled(len, fill);
        }
        let copy = self.copy_filled(len, fill)?;
        self.for_work(copy)
    }

    /// Copies the values of `download`, another GPU's or this one's, into GPU memory once they
    /// landed, from where they lie, for the work queued next, as [`Gpu::upload_ahead`] does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the download fails, or the GPU cannot hold or take the values.
    pub(crate) fn take_in(&self, mut download: Download<f32>) -> Result<Buffer<f32>, GpuError> {
        let values = download.read()?;
        if size_of_val(values) <= INLINE_FILLED {
            return self.upload_filled(values.len(), |to| to.copy_from_slice(values));
        }
        let (stream, timing) = if self.synced() {
            (&self.copies, &self.copy_timing)
        } else {
            (&self.stream, &self.timing)
        };
        let (copy, taken) = self.copied_on(stream, timing, values)?;
        download.landing.taken = Some(taken);
        self.for_work(copy)
    }

    /// Whether work waits for the copies it reads by itself, which it would otherwise outrun.
    fn synced(&self) -> bool {
        match &self.api {
            Api::Cuda { context, .. } => context.is_managing_stream_synchronization(),
            Api::OpenCl { tracking, .. } => tracking.is_on(),
        }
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
        timing: &Mutex<Timing>,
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
        timing: &Mutex<Timing>,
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
            None if self.is_capturing() => {
                // SAFETY: the caller writes each value before reading it.
                let slice = unsafe { self.capture.allocating.alloc::<T>(len) }?;
                self.capture.allocating.synchronize()?;
                // SAFETY: the memory is `len` values, allocated before any work queued after.
                unsafe { stream.upgrade(slice.leak(), len) }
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

    /// `bytes` of GPU memory from the pool of buffers that outlast passes.
    fn lasting_memory(&self, bytes: usize) -> Result<u64, GpuError> {
        let mut at = 0;
        let capturing = self.is_capturing();
        let stream = if capturing {
            &self.capture.allocating
        } else {
            &self.stream
        };
        match (&self.api, stream.cuda()) {
            (Api::Cuda { lasting, .. }, Some(cuda)) => {
                let queue = cuda.cu_stream();
                // SAFETY: the driver writes the memory's address to `at`, for work queued on the
                // stream.
                unsafe { sys::cuMemAllocFromPoolAsync(&raw mut at, bytes, lasting.0, queue) }
                    .result()?;
            }
            (Api::OpenCl { context, .. }, _) => at = context.alloc(bytes)?,
            (Api::Cuda { .. }, None) => unreachable!("a CUDA GPU's queues are CUDA's"),
        }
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
        if let Api::Cuda { context, .. } = &self.api {
            let pool = passes_pool(context)?;
            // SAFETY: trimming releases only memory no buffer holds.
            unsafe { sys::cuMemPoolTrimTo(pool, 0) }.result()?;
        }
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
        if let Api::Cuda { lent, .. } = &self.api {
            // SAFETY: trimming releases only memory no copy holds.
            unsafe { sys::cuMemPoolTrimTo(lent.0, 0) }.result()?;
        }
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
        let bytes = values.num_bytes();
        let values = self.timed(c"download", bytes, || self.stream.download(values))?;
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
        values: &Slice<T>,
        rows: usize,
    ) -> Result<Vec<Vec<T>>, GpuError> {
        assert!(rows > 0 && values.len().is_multiple_of(rows), "whole rows");
        let n = values.len() / rows;
        let copied = self.timed(c"download", values.len() * size_of::<T>(), || {
            (0..rows)
                .map(|row| (self.stream).download(&values.slice(row * n..(row + 1) * n)))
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
            done: self.landed()?,
            values: PhantomData,
        })
    }

    /// An event the GPU reaches after the work queued so far; in a capture, the graph's own, which
    /// each launch records.
    fn landed(&self) -> Result<Arc<Event>, GpuError> {
        let mut capturing = self.capturing();
        let (Some(held), Some(stream)) = (capturing.as_mut(), self.stream.cuda()) else {
            return Ok(Arc::new(self.stream.record(LANDED)?));
        };
        let event = held.event(&self.stream)?;
        let external = sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as u32;
        let recorded = event.cuda().expect("an event of a CUDA GPU").cu_event();
        // SAFETY: both are live; recorded as a node of the graph, for the host to wait on.
        unsafe { sys::cuEventRecordWithFlags(recorded, stream.cu_stream(), external) }.result()?;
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
        let (rows, cols) = Self::shape(matrix)?;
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
        let (rows, cols) = Self::shape(matrix)?;
        let len = matrix.bytes().len();
        // SAFETY: the copy queued next writes every byte before any later work reads them.
        let mut bytes = retrying(
            || unsafe { self.copies.alloc::<u8>(len) },
            || self.synchronize(),
            || self.hand_back(),
        )?;
        timed_on(&self.copy_timing, &self.copies, c"upload", len, || {
            (self.copies).upload(matrix.bytes(), &mut bytes.slice_mut(..))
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
        let laid = |matrix: &Matrix| Ok((matrix.kind(), Self::shape(matrix)?, place(matrix)));
        let matrices = (matrices.iter().map(laid)).collect::<Result<_, GpuError>>()?;
        let fits = (memory.0.as_mut().and_then(Arc::get_mut)).is_some_and(|m| m.len() >= end);
        if !fits {
            // Let go of it first, so that memory held by nothing else goes back to the pool.
            memory.0 = None;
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
        // OpenCL's drivers write the bytes from host threads of their own, as the process.
        if self.copies.cuda().is_none() {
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
                let at = to.as_ptr().cast_mut();
                let Some(stream) = self.copies.cuda() else {
                    // SAFETY: as below; the queue writes the bytes through their address.
                    let to = unsafe { slice::from_raw_parts_mut(at, to.len()) };
                    // SAFETY: as below.
                    return unsafe { self.copies.download_raw(to, from) };
                };
                let queue = stream.cu_stream();
                // SAFETY: `to` is locked memory of its length, which the caller leaves alone meanwhile.
                Ok(
                    unsafe { sys::cuMemcpyDtoHAsync_v2(at.cast(), from, to.len(), queue) }
                        .result()?,
                )
            },
        )
    }

    /// Stops cudarc syncing the queues of work and copies, and keeps the buffers freed meanwhile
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

    /// Whether cudarc syncs the queues of work and copies, as it does outside [`Gpu::untracked`].
    #[must_use]
    pub fn tracks(&self) -> bool {
        match &self.api {
            Api::Cuda { context, .. } => context.is_event_tracking(),
            Api::OpenCl { tracking, .. } => tracking.is_on(),
        }
    }

    /// Makes the API sync the queues' uses of each other's memory, or not.
    ///
    /// # Safety
    ///
    /// Untracked, the caller syncs the queues; tracked, the memory made meanwhile is on one queue.
    unsafe fn set_tracking(&self, tracking: bool) {
        match &self.api {
            // SAFETY: as the caller ensures.
            Api::Cuda { context, .. } if tracking => unsafe { context.enable_event_tracking() },
            // SAFETY: as above.
            Api::Cuda { context, .. } => unsafe { context.disable_event_tracking() },
            Api::OpenCl {
                tracking: queues, ..
            } => queues.set(tracking),
        }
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

    /// A marker after the copies queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub fn mark_copies(&self) -> Result<Marker, GpuError> {
        Ok(Marker(self.copies.record(STAGED)?))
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

    /// `matrix`'s rows and columns as the kernels take them.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when its sizes exceed the kernels' integers.
    fn shape(matrix: &Matrix) -> Result<(i32, i32), GpuError> {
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
        // OpenCL's copies take any memory of the process.
        let Api::Cuda { context, .. } = &self.api else {
            return Ok(Locked { registered: None });
        };
        let context = Arc::clone(context);
        context.bind_to_thread()?;
        let flags = sys::CU_MEMHOSTREGISTER_PORTABLE;
        // SAFETY: `bytes` is writable memory of the process, of the length the slice gives.
        unsafe { sys::cuMemHostRegister_v2(bytes.as_mut_ptr().cast(), bytes.len(), flags) }
            .result()?;
        Ok(Locked {
            registered: Some(Registered {
                context,
                at: bytes.as_ptr().addr(),
            }),
        })
    }

    /// Whether `bytes`, from their first to their last, lie in memory page-locked for the GPUs.
    #[must_use]
    pub fn is_locked(&self, bytes: &[u8]) -> bool {
        if matches!(self.api, Api::OpenCl { .. }) {
            return true;
        }
        if self.stream.bind().is_err() {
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
    #[cfg(test)]
    pub(crate) fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// What the GPU runs for every operation.
    pub(crate) fn backend(&self) -> &'static dyn Backend {
        self.architecture.backend()
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        self.kernels.function(entry)
    }

    /// [`Gpu::function`] of a kernel launched with up to `bytes` of shared memory a block.
    pub(crate) fn function_sharing(&self, entry: Entry, bytes: u32) -> Result<Function, GpuError> {
        self.kernels.function_sharing(entry, bytes)
    }

    /// A launch of `function` on the GPU's stream, its arguments still to be added.
    pub(crate) fn launcher<'a>(&'a self, function: &'a Function) -> Launch<'a> {
        Launch::on(&self.stream, function)
    }

    /// A marker after the work queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue it.
    pub fn mark(&self) -> Result<Marker, GpuError> {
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
                probes::gpu_span(self.ordinal.0, stream, name, start, end, bytes);
            }
        }
        Ok(())
    }
}

/// Runs `alloc`, again after `wait` and then after `hand_back` while the GPU is full: frees still
/// queued leave a pool's free memory in pieces, joined by waiting for them or by handing it back.
fn retrying<T>(
    mut alloc: impl FnMut() -> Result<T, GpuError>,
    wait: impl FnOnce() -> Result<(), GpuError>,
    hand_back: impl FnOnce() -> Result<(), GpuError>,
) -> Result<T, GpuError> {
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

/// A pool of GPU memory of its own, so buffers that outlast passes leave the large stretches of the
/// passes' pool whole.
struct Pool(sys::CUmemoryPool);

// SAFETY: the driver takes a pool's handle from any thread.
unsafe impl Send for Pool {}
// SAFETY: as above.
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool on the device `ordinal` that hands freed memory back at each wait.
    fn new(ordinal: Ordinal) -> Result<Self, DriverError> {
        // SAFETY: zeroed properties are a pool without export handles, given its kind and place.
        let mut properties: sys::CUmemPoolProps = unsafe { mem::zeroed() };
        properties.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.__bindgen_anon_1.id =
            i32::try_from(ordinal.0).expect("ordinals fit in int");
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

/// The pool the passes' buffers come from, that of `context`'s device.
fn passes_pool(context: &CudaContext) -> Result<sys::CUmemoryPool, DriverError> {
    let mut pool = ptr::null_mut();
    // SAFETY: the driver writes the device's pool to `pool`.
    unsafe { sys::cuDeviceGetDefaultMemPool(&raw mut pool, context.cu_device()) }.result()?;
    Ok(pool)
}

/// The bytes `pool` holds of its GPU's memory, and how many of them no buffer takes.
fn pooled(pool: sys::CUmemoryPool) -> Result<[usize; 2], DriverError> {
    use sys::CUmemPool_attribute::{
        CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
    };
    let count = |attribute| {
        let mut bytes = 0_u64;
        // SAFETY: the attribute is a 64-bit value.
        unsafe { sys::cuMemPoolGetAttribute(pool, attribute, (&raw mut bytes).cast()) }.result()?;
        Ok(usize::try_from(bytes).expect("a 64-bit host"))
    };
    let reserved = count(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
    let used = count(CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
    Ok([reserved, reserved.saturating_sub(used)])
}

/// Makes the pool of `context`'s device keep freed memory for later buffers instead of handing it
/// back at each wait.
fn keep_freed_memory(context: &CudaContext) -> Result<(), DriverError> {
    let pool = passes_pool(context)?;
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
    stream: &Queue,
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
const TIMED: Waits = Waits::Timed;

/// The GPU's timed work not yet reported, and an event the host's clock was read at; a report that
/// takes all the work starts a new anchor, so the times between it and its work stay short.
#[derive(Default)]
struct Timing {
    anchor: Option<(Event, u64)>,
    queued: Vec<Timed>,
}

/// A piece of work between two events on the stream.
struct Timed {
    name: &'static CStr,
    bytes: usize,
    start: Event,
    end: Event,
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
        stream: &Queue,
        name: &'static CStr,
        bytes: usize,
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
    kind: WeightType,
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

/// The parts that [`GpuMatrix::split_columns`] splits `cols` columns of `rows` rows into. They hang
/// on the shape alone, so a token's products are the same in any batch.
fn column_parts(rows: u32, cols: u32) -> u32 {
    let row_tiles = rows.div_ceil(INT8_ROWS);
    let steps = cols / 128;
    SPLIT_BLOCKS
        .div_ceil(row_tiles)
        .min(steps / SPLIT_STEPS)
        .max(1)
}

/// The most GPU memory beside its input and output that a token's product takes with a matrix of
/// `rows` by `cols` whose columns may be split: its input in f16, or the products of each part.
pub(crate) fn product_bytes(rows: usize, cols: usize) -> usize {
    let size = |count: usize| u32::try_from(count).expect("a matrix's sides fit in u32");
    let parts = match column_parts(size(rows), size(cols)) {
        1 => 0,
        parts => parts as usize * rows * size_of::<f32>(),
    };
    parts.max(cols * size_of::<f16>())
}

impl GpuMatrix {
    /// Lets the products of several tokens split its columns into parts, summed after, where its
    /// rows alone leave too few blocks to keep the GPU busy.
    pub(crate) fn split_columns(&mut self) {
        self.column_parts = column_parts(self.rows.unsigned_abs(), self.cols.unsigned_abs());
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

    /// The type its rows are stored in.
    #[must_use]
    pub fn kind(&self) -> WeightType {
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
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let x = x.into();
        let (rows, cols) = (self.rows(), self.cols());
        assert!(x.len().is_multiple_of(cols), "tokens of {cols}");
        let tokens = x.len() / cols;
        assert_eq!(out.len(), tokens * rows, "{tokens} outputs");
        if let Some(decode) = gpu.decode_half_for(self.kind, tokens, cols) {
            return self.apply_in_half(gpu, decode, x, out, tokens);
        }
        if let Some(kernels) = gpu.int8_for(self.kind, cols) {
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
            let kernel = gpu.matrix_kernel(self.kind);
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

    /// Queues on `gpu` the decoding of the matrix to f16 rows with `decode`, and their products
    /// on the tensor cores with `x`'s tokens in f16, converted first where given in f32 alone,
    /// into `out` a token's outputs after another's.
    fn apply_in_half(
        &self,
        gpu: &Gpu,
        (decode, multiply): (&Kernel, &Kernel),
        x: Tokens,
        out: &mut Slice<f32>,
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
        let mut launch = gpu.launcher(&decode.function);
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
        let count = u32::try_from(tokens).map_err(|_| too_large())?;
        let tiles =
            self.rows.unsigned_abs().div_ceil(HALF_GEMM_TILE) * count.div_ceil(HALF_GEMM_TILE);
        let config = LaunchConfig {
            grid_dim: (tiles, 1, 1),
            block_dim: (HALF_GEMM_THREADS, 1, 1),
            shared_mem_bytes: HALF_GEMM_SHARED,
        };
        let tokens = i32::try_from(tokens).map_err(|_| too_large())?;
        let mut launch = gpu.launcher(&multiply.function);
        launch
            .arg(&weights)
            .arg(half)
            .arg(out)
            .arg(&self.rows)
            .arg(&self.cols)
            .arg(&tokens);
        gpu.timed(multiply.name, rows * cols * size_of::<f16>(), || {
            // SAFETY: the kernel reads `rows` rows of `cols` f16 from `weights`, `tokens` rows of
            // `cols` f16 from `half`, and writes `tokens` × `rows` floats to `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Queues on `gpu` the products of every row with the int8 rows in `rounded` of as many tokens as
    /// given beside them, up to [`FEW_TOKENS`], into `out` a token's outputs after another's: spread
    /// over the GPU where it `spreads`, else with a warp to each row, which gives the same floats.
    fn few_in_int8(
        &self,
        gpu: &Gpu,
        kernels: &Int8<Kernel>,
        (rounded, tokens): (&Slice<u8>, usize),
        spreads: bool,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        if spreads {
            let (spans, out) = ((&[(0, tokens)][..], 1), &mut out.slice_mut(..));
            return gpu.spread_products(Sums::Single, &[self], spans, |t| t, rounded, out);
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
        let rows_of_x = x.int8_rows(gpu, cols)?;
        let rounded = &*rows_of_x;
        if tokens <= FEW_TOKENS {
            let spreads = gpu.spreads_alone(self, tokens);
            return self.few_in_int8(gpu, kernels, (rounded, tokens), spreads, out);
        }
        let bytes = self.bytes();
        let (tile, Kernel { name, function, .. }) = if count <= INT8_NARROW {
            (INT8_NARROW, &kernels.narrow)
        } else {
            (INT8_WIDE, &kernels.wide)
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
