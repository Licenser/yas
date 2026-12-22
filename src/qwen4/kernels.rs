//! Qwen4's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::backend::{ManyReads, Qwen4, ReadShape, Reads};
use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::{
    self, Buffer, DeviceRepr, Function, Gpu, GpuError, GpuMatrix, LaunchConfig, Slice, View,
    int8_row_bytes,
};
use crate::index::IndexKernels;
use crate::products::{Written, WrittenAt};
use crate::quant::WeightType;
use crate::qwen4::config::Config;
use crate::rows::{RowKernels, THREADS, int, spread};
use half::f16;
use std::sync::atomic::{AtomicBool, Ordering};

/// The head width `attend_groups` takes.
const GROUP_DIM: usize = 256;

/// The widest head `prepare_heads` takes, and the most rows `ple_history` keeps.
const MOST_HEAD: usize = 256;
const MOST_HELD: usize = 16;

/// The warps of a block of `attend_groups`, and the queries and keys it takes at a time.
const GROUP_WARPS: usize = 4;
const GROUP_QUERIES: usize = 16 * GROUP_WARPS;
pub(crate) const GROUP_KEYS: usize = 32;

/// Rows a bit of a [`Mask`] stands for, as a byte covers a tile of [`GROUP_KEYS`] rows, and the
/// tokens whose bytes `attend_groups` reads at once.
pub(crate) const MASK_BLOCK: usize = GROUP_KEYS / 8;
const MASK_TOKENS: usize = 8;

/// The rows each token attends over, a bit for [`MASK_BLOCK`] of them: a byte a tile of
/// [`GROUP_KEYS`] rows and token, `stride` tokens a tile.
#[derive(Debug)]
pub struct Mask {
    pub(crate) bytes: Buffer<u8>,
    /// The tokens, rounded up to a multiple of [`MASK_TOKENS`].
    pub(crate) stride: usize,
}

/// The blocks of rows the tokens of a pass attend over where they see more blocks than they pick,
/// beside their unfinished ones.
#[derive(Debug)]
pub enum Picks<'a> {
    /// Each token's blocks, as bits.
    Mask(&'a Mask),
    /// A single token's blocks of `ratio` rows in key order, as many as `list` holds, gathered.
    Blocks { list: View<'a, u32>, ratio: usize },
}

/// Shared memory of a block of `attend_groups`: its queries, a tile of keys and one of values.
const GROUP_BYTES: u32 = (64 + 2 * 32) * 256 * 2;
const _: () = assert!(
    GROUP_BYTES as usize == (GROUP_QUERIES + 2 * GROUP_KEYS) * GROUP_DIM * size_of::<f16>()
);

/// Where a pass's heads lie in a buffer: a head every `stride` floats from `offset` on, `heads` of
/// those strides a token.
#[derive(Clone, Copy, Debug)]
pub struct HeadsIn {
    pub stride: usize,
    pub offset: usize,
    pub heads: usize,
}

impl HeadsIn {
    /// Heads back to back, `heads` of `dim` a token.
    #[must_use]
    pub fn packed(heads: usize, dim: usize) -> Self {
        Self {
            stride: dim,
            offset: 0,
            heads,
        }
    }
}

/// How heads are prepared for attention: normed by a weight, and their leading dimensions turned
/// by position.
#[derive(Clone, Copy, Debug)]
pub struct Prepare<'w> {
    pub norm: Option<&'w Slice<f32>>,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
}

/// The kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) rows: RowKernels<'g>,
    /// The indexer's kernels that any model runs.
    pub(crate) index: IndexKernels<'g>,
    functions: Qwen4<Function>,
    /// The attention of eight query heads to a key head, where it has a kernel of its own.
    attend_eight: Option<Function>,
    /// The reads in one launch, by their shape and the type of their up projection.
    reads: Vec<(ReadShape, WeightType, Reads<Function>)>,
    /// The reads of many tokens in f16, by how many streams a token has.
    many: Vec<ManyReads<Function>>,
    /// The persistent read's barrier count, left as the next launch reads it, a word its warming
    /// blocks may write, the routed read's count of blocks done, which its last block resets, and
    /// at [`GAVE_UP`] whether a block gave up waiting at the barrier.
    arrived: Buffer<u32>,
    /// Whether a read ran since the last [`Kernels::check_reads`] whose blocks may have given up.
    unchecked: AtomicBool,
    /// Whether blocks gave up, so that no read is persistent any more.
    gave_up: AtomicBool,
}

/// The word of [`Kernels::arrived`] that is set once a block gave up waiting: the kernel's
/// `GAVE_UP`.
const GAVE_UP: usize = 3;

/// The most copies of the streams a single token's read or write in one launch takes, and threads
/// a block of `hyper_read_up` takes: the kernels' `MOST_COPIES` and `READ_UP_THREADS`.
const MOST_COPIES: usize = 8;
const READ_UP_THREADS: usize = 512;

/// Columns of the streams a warp's step of the persistent read's down projection takes, 64 a lane:
/// the kernel's `DOWN_STEP`.
const DOWN_STEP: usize = 2048;

/// The rows of the up projection and the tokens a block of `hyper_up_mix` takes, and its threads.
const UP_MIX_ROWS: usize = 128;
const UP_MIX_THREADS: u32 = 128;

/// Most tokens [`Kernels::hyper_read_persistent`] takes in a launch: the kernels' `PERSIST_TOKENS`.
pub const PERSIST_TOKENS: usize = 8;
/// The warps of the blocks `norm_rows` sums a stream in: the kernels' `NORM_WARPS`.
const NORM_WARPS: usize = THREADS as usize / 32;

impl ReadShape {
    /// The shape of reads through `by` of `copies` streams of `dim` values.
    fn through(by: Projections, dim: usize, copies: usize) -> Self {
        Self {
            copies,
            dim,
            rank: by.up.cols(),
            apart: by.inject.is_some(),
        }
    }

    /// Warps of a block of the persistent read that work: the kernel's `persist_warps`.
    const fn warps(self) -> usize {
        self.copies * (self.rank / 64)
    }

    /// The threads of a block of the persistent read, with the warp that waits at the grid's
    /// barriers: the kernel's `persist_threads`.
    fn threads(self) -> u32 {
        u32::try_from(32 * self.warps() + 32).expect("threads fit in u32")
    }

    /// The blocks of the persistent read that wait at its barriers: enough for the `down_rows` rows
    /// of the down projection, the block's warps a step each, for the 32 columns of the mix each
    /// takes, and for each stream's warps of norm sums.
    fn blocks(self, down_rows: usize) -> usize {
        let rows = self.warps() / (self.copies * self.dim / DOWN_STEP);
        (down_rows.div_ceil(rows))
            .max(self.dim / 32)
            .max(self.copies * NORM_WARPS)
    }
}

/// The projections of a hyper-connection's read in a GPU's memory: that to the streams' injections
/// in `inject`, or else in the rows of `down` after the bottleneck's.
#[derive(Clone, Copy, Debug)]
pub struct Projections<'m> {
    pub down: &'m GpuMatrix,
    pub up: &'m GpuMatrix,
    pub inject: Option<&'m GpuMatrix>,
}

/// Tokens' hyper reads: their mixes and projections, whose values past the bottleneck are the
/// streams' injections, or those injections where a matrix of their own gives them.
pub struct HyperRead {
    pub mixed: Buffer<f32>,
    pub projected: Buffer<f32>,
    pub injected: Option<Buffer<f32>>,
}

/// A block's output, `out`, to add to each of its tokens' streams, weighted by the injections from `rank` on in
/// each token's row of `projected`.
#[derive(Clone, Copy)]
pub struct Write<'w> {
    pub out: &'w Slice<f32>,
    pub projected: &'w Slice<f32>,
    pub rank: usize,
}

/// Many tokens' hyper reads: their mixes in f32 and f16, and their projections, whose values past
/// the bottleneck are the streams' injections.
pub struct ManyRead {
    pub mixed: Buffer<f32>,
    pub halves: Buffer<f16>,
    pub projected: Buffer<f32>,
}

/// A shape the routed read has a kernel for: the read's, the router's experts and a token's picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RouteShape {
    read: ReadShape,
    experts: usize,
    used: usize,
}

/// The shape the routed read has a kernel for.
const ROUTE_SHAPE: RouteShape = RouteShape {
    read: ReadShape {
        copies: 4,
        dim: 2048,
        rank: 256,
        apart: false,
    },
    experts: 256,
    used: 8,
};

/// A token's picked experts, highest first, and the weights of their outputs.
pub struct Route {
    pub ids: Buffer<u32>,
    pub weights: Buffer<f32>,
}

/// A single token's hyper read and its route over the experts after it.
pub struct RoutedRead {
    pub read: HyperRead,
    pub route: Route,
}

/// A single token's output of a mixture of experts in its parts: its shared expert's output,
/// ungated, with the token and the weight that gate it, and its picked experts' outputs, weighted,
/// a row each.
pub struct MoeParts<'a> {
    pub shared: &'a Slice<f32>,
    pub x: &'a Slice<f32>,
    pub gate: &'a Slice<f32>,
    pub picked: &'a Slice<f32>,
}

/// `rows`, checked to hold the int8 rows of `floats` values `cols` to a token, in whole groups.
fn int8_rows(rows: &mut Slice<u8>, floats: usize, cols: usize) -> &mut Slice<u8> {
    assert!(cols.is_multiple_of(32), "whole groups of 32");
    assert_eq!(
        rows.len(),
        floats / cols * int8_row_bytes(cols),
        "a token's int8 row"
    );
    rows
}

/// A block of [`THREADS`] threads for each of `blocks`.
fn blocks(blocks: (usize, usize)) -> LaunchConfig {
    let count = |n: usize| u32::try_from(n).expect("blocks fit in u32");
    LaunchConfig {
        grid_dim: (count(blocks.0), count(blocks.1), 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl<'g> Kernels<'g> {
    /// The kernels for the sizes of `config`, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] naming sizes no kernel takes, [`GpuError::Driver`] when CUDA cannot load
    /// them.
    pub fn for_model(gpu: &'g Gpu, config: &Config) -> Result<Self, GpuError> {
        let (heads, indexer) = (&config.attention, &config.indexer);
        GpuError::unless(
            config.dim.is_multiple_of(32),
            format_args!("streams {} wide", config.dim),
        )?;
        GpuError::unless(
            heads.head_dim == GROUP_DIM,
            format_args!("attention of {heads:?}"),
        )?;
        GpuError::unless(
            indexer.head_dim.is_multiple_of(32) && indexer.head_dim <= MOST_HEAD,
            format_args!("an indexer of {indexer:?}"),
        )?;
        let held = config.ple.taps.saturating_sub(1) * config.ple.ngram;
        GpuError::unless(
            held <= MOST_HELD,
            format_args!("a convolution over {held} earlier rows"),
        )?;
        RowKernels::routes(config.moe.experts, config.moe.used)?;
        let ratio = indexer.ratio;
        let alone = (!Self::masks(ratio)).then(|| format!("attention over blocks of {ratio} rows"));
        gpu::tell_general(alone);
        Self::new(gpu)
    }

    /// The kernels, loaded onto `gpu`; each launch checks the sizes it is given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let entries = gpu.backend().qwen4();
        let mut functions = entries.load(|entry| gpu.function(entry))?;
        functions.attend_groups = gpu.function_sharing(entries.attend_groups, GROUP_BYTES)?;
        let attend_eight = (gpu.backend().attend_eight())
            .map(|entry| gpu.function_sharing(entry, GROUP_BYTES))
            .transpose()?;
        let reads = (gpu.backend().reads().iter())
            .map(|(shape, up, reads)| Ok((*shape, *up, reads.load(|entry| gpu.function(entry))?)))
            .collect::<Result<_, GpuError>>()?;
        let many = (gpu.backend().many_reads().iter()).map(|many| {
            Ok(ManyReads {
                copies: many.copies,
                norm: gpu.function(many.norm)?,
                write_norm: gpu.function(many.write_norm)?,
                up_mix: gpu.function_sharing(many.up_mix, many.shared)?,
                shared: many.shared,
            })
        });
        Ok(Self {
            gpu,
            many: many.collect::<Result<_, GpuError>>()?,
            rows: RowKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
            reads,
            functions,
            attend_eight,
            arrived: gpu.lasting_zeros(GAVE_UP + 1)?,
            unchecked: AtomicBool::new(false),
            gave_up: AtomicBool::new(false),
        })
    }

    /// Checks that the persistent reads so far ran to their end, once the host has waited for them.
    ///
    /// # Errors
    ///
    /// [`GpuError::GaveUp`] when blocks of one gave up waiting for the others; reads take the three
    /// kernels from then on. [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn check_reads(&self) -> Result<(), GpuError> {
        let ran = self.unchecked.swap(false, Ordering::Relaxed);
        if !ran || self.gpu.download(&self.arrived)?[GAVE_UP] == 0 {
            return Ok(());
        }
        self.gave_up.store(true, Ordering::Relaxed);
        Err(GpuError::GaveUp)
    }

    /// Notes a persistent read for the next [`Kernels::check_reads`].
    fn note_read(&self) {
        if self.gpu.holds_back_blocks() {
            self.unchecked.store(true, Ordering::Relaxed);
        }
    }

    /// Leaves the kernels as a persistent read does whose blocks gave up.
    #[cfg(test)]
    pub(crate) fn give_up(&mut self) {
        (self.gpu)
            .upload_at(&[1], &mut self.arrived, GAVE_UP)
            .unwrap();
        self.unchecked.store(true, Ordering::Relaxed);
    }

    /// The bottleneck of a hyper-connection's read: silu of the first `rank` values of each row of
    /// `projected` over `copies`; rows are `rank + copies` wide when they carry the injections.
    /// Its int8 rows go to `rows` where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `rows` is not the tokens' int8 rows.
    pub fn hyper_low(
        &self,
        projected: &Slice<f32>,
        stride: usize,
        rank: usize,
        copies: usize,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = projected.len() / stride;
        // SAFETY: the kernel writes every value.
        let mut low = unsafe { self.gpu.unwritten::<f32>(tokens * rank) }?;
        let sizes = [rank, stride, copies, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.functions.hyper_low);
        launch.arg(projected).arg(&mut low);
        for size in &sizes {
            launch.arg(size);
        }
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, tokens * rank, rank)),
            None => launch.arg(&null),
        };
        self.gpu.timed(c"hyper_low", 0, || {
            // SAFETY: a thread reads a value of `projected` and writes one of `low`.
            unsafe { launch.launch(spread(tokens * rank)) }?;
            Ok(())
        })?;
        Ok(low)
    }

    /// A token's `dim` values: the mean over its `copies` normed streams, each gated by the
    /// sigmoid of its gates; its int8 row goes to `rows` where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When there is not a gate for each value, or `rows` is not the tokens' int8 rows.
    pub fn hyper_mix(
        &self,
        normed: &Slice<f32>,
        gates: &Slice<f32>,
        dim: usize,
        copies: usize,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        assert_eq!(normed.len(), gates.len(), "a gate a value");
        let tokens = normed.len() / (dim * copies);
        // SAFETY: the kernel writes every value.
        let mut mixed = unsafe { self.gpu.unwritten::<f32>(tokens * dim) }?;
        let sizes = [dim, copies, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.functions.hyper_mix);
        launch.arg(normed).arg(gates).arg(&mut mixed);
        for size in &sizes {
            launch.arg(size);
        }
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, tokens * dim, dim)),
            None => launch.arg(&null),
        };
        self.gpu.timed(c"hyper_mix", 0, || {
            // SAFETY: a thread reads a value of each stream and writes one of `mixed`.
            unsafe { launch.launch(spread(tokens * dim)) }?;
            Ok(())
        })?;
        Ok(mixed)
    }

    /// Whether [`Kernels::hyper_read_up`] reads a single token through `up`, the up projection of
    /// `copies` streams of `dim` values: of a type it has a kernel for, as wide as the single-token
    /// int8 product takes, with a block's warps holding each copy's rows of 32 columns, a step of
    /// 64 columns a lane.
    #[must_use]
    pub fn reads_up(&self, up: &GpuMatrix, dim: usize, copies: usize) -> bool {
        let lanes = up.cols() / 64;
        self.read_up(up.kind()).is_some()
            && up.rows() == copies * dim
            && dim.is_multiple_of(32)
            && up.cols().is_multiple_of(128)
            && lanes.is_power_of_two()
            && copies <= MOST_COPIES
            && 32 * copies * lanes <= READ_UP_THREADS
    }

    /// The kernel that reads an up projection of `kind`, where it has one.
    fn read_up(&self, kind: WeightType) -> Option<&Function> {
        match kind {
            WeightType::Q4_K => Some(&self.functions.hyper_read_up_q4_k),
            WeightType::Q5_K => Some(&self.functions.hyper_read_up_q5_k),
            WeightType::Q6_K => Some(&self.functions.hyper_read_up_q6_k),
            WeightType::Q8_0 => Some(&self.functions.hyper_read_up_q8_0),
            WeightType::F32
            | WeightType::F16
            | WeightType::BF16
            | WeightType::IQ2_XXS
            | WeightType::IQ2_XS
            | WeightType::IQ1_M
            | WeightType::Q2_K
            | WeightType::Q3_K
            | WeightType::MXFP4
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ3_S
            | WeightType::IQ2_S
            | WeightType::IQ4_NL
            | WeightType::IQ4_XS
            | WeightType::Q4_0
            | WeightType::Q4_1
            | WeightType::Q5_0
            | WeightType::Q5_1
            | WeightType::Q2_0 => None,
        }
    }

    /// A single token's hyper read after its down projection in one launch: the bottleneck of
    /// `projected`, the gates through `up` and the mix of its `normed` streams, the bits of
    /// [`Kernels::hyper_low`], the up projection's product and [`Kernels::hyper_mix`]; the mix's
    /// int8 row goes to `rows` where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_up`] refuses `up`, `projected` is narrower than its columns, `normed`
    /// is not a token's streams, or `rows` not its int8 row.
    pub fn hyper_read_up(
        &self,
        projected: &Slice<f32>,
        up: &GpuMatrix,
        normed: &Slice<f32>,
        dim: usize,
        copies: usize,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(
            self.reads_up(up, dim, copies),
            "a shape and type a block reads"
        );
        let rank = up.cols();
        assert!(projected.len() >= rank, "the bottleneck's inputs");
        assert_eq!(normed.len(), copies * dim, "a token's streams");
        let function = self.read_up(up.kind()).expect("checked above");
        // SAFETY: the kernel writes every value.
        let mut mixed = unsafe { self.gpu.unwritten::<f32>(dim) }?;
        let weights = up.bytes();
        let sizes = [dim, copies, rank].map(int);
        let mut launch = self.gpu.launcher(function);
        launch
            .arg(projected)
            .arg(&weights)
            .arg(normed)
            .arg(&mut mixed);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, dim, dim)),
            None => launch.arg(&null),
        };
        for size in &sizes {
            launch.arg(size);
        }
        let count = |n: usize| u32::try_from(n).expect("a launch's sizes fit in u32");
        let config = LaunchConfig {
            grid_dim: (count(dim / 32), 1, 1),
            block_dim: (count(32 * copies * (rank / 64)), 1, 1),
            shared_mem_bytes: count(int8_row_bytes(rank) + 32 * copies * size_of::<f32>()),
        };
        self.gpu.timed(c"hyper_read_up", weights.len(), || {
            // SAFETY: a block reads the bottleneck's inputs, its columns' rows of `up` and their
            // normed streams, and writes its columns of `mixed` and their group of `rows`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(mixed)
    }

    /// Whether [`Kernels::hyper_read_persistent`] reads the `copies` streams of `dim` values of
    /// `tokens` tokens through `by`: projections the GPU multiplies a token with in int8, of types
    /// and a shape it has a kernel for, injections of their own in bf16, and no more blocks to wait
    /// at the barriers than the GPU runs at once, as long as none gave up waiting.
    #[must_use]
    pub fn reads_persistent(
        &self,
        by: Projections,
        dim: usize,
        copies: usize,
        tokens: usize,
    ) -> bool {
        let Projections { down, up, inject } = by;
        let (width, shape) = (copies * dim, ReadShape::through(by, dim, copies));
        let injects =
            |m: &GpuMatrix| m.kind() == WeightType::BF16 && (m.cols(), m.rows()) == (width, copies);
        !self.gave_up.load(Ordering::Relaxed)
            && down.kind() == WeightType::Q8_0
            && self.gpu.takes_int8(down, 1)
            && (down.cols(), up.rows()) == (width, width)
            && down.rows() >= shape.rank
            && inject.is_none_or(injects)
            && (self.persistent_read(up.kind(), shape, tokens))
                .is_some_and(|read| shape.blocks(down.rows()) <= self.resident(read, shape))
    }

    /// Names the reads of `copies` streams of `dim` values through `by` where
    /// [`Kernels::reads_persistent`] refuses even [`PERSIST_TOKENS`] tokens.
    pub(crate) fn general_read(
        &self,
        by: Projections,
        dim: usize,
        copies: usize,
    ) -> Option<String> {
        (!self.reads_persistent(by, dim, copies, PERSIST_TOKENS)).then(|| {
            let matrices = [Some(by.down), Some(by.up), by.inject];
            let kinds: Vec<_> = matrices.iter().flatten().map(|m| m.kind()).collect();
            let rank = by.up.cols();
            format!("reads of {copies} streams {dim} wide through {kinds:?} matrices {rank} wide")
        })
    }

    /// Whether [`Kernels::hyper_read_many`] takes streams of this shape through `by`.
    #[must_use]
    pub fn reads_many(&self, by: Projections, dim: usize, copies: usize, tokens: usize) -> bool {
        self.many_of(copies).is_some()
            && dim.is_multiple_of(UP_MIX_ROWS / copies)
            && (by.up.rows(), by.down.cols()) == (copies * dim, copies * dim)
            && ([Some(by.down), Some(by.up), by.inject]
                .into_iter()
                .flatten())
            .all(|matrix| matrix.takes_halves(self.gpu, tokens))
    }

    /// The kernels of many tokens' reads of `copies` streams.
    fn many_of(&self, copies: usize) -> Option<&ManyReads<Function>> {
        self.many.iter().find(|many| many.copies == copies)
    }

    /// Names the reads that [`Kernels::reads_many`] refuses in long prompts, where the GPU has its kernels.
    pub(crate) fn general_read_many(
        &self,
        by: Projections,
        dim: usize,
        copies: usize,
    ) -> Option<String> {
        let merges = !self.many.is_empty();
        (merges && !self.reads_many(by, dim, copies, PREFETCH_TOKENS)).then(|| {
            let matrices = [Some(by.down), Some(by.up), by.inject];
            let kinds: Vec<_> = matrices.iter().flatten().map(|m| m.kind()).collect();
            format!("long prompts' reads of {copies} streams {dim} wide through {kinds:?} matrices")
        })
    }

    /// Many tokens' hyper reads in f16, with the bits of the kernels for each step, after the `write` into the
    /// streams where given, as [`Kernels::hyper_write`] adds it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_many`] does not hold, or `weight` or the `write` is not the streams'.
    #[expect(clippy::too_many_arguments, reason = "the write, then a read's")]
    pub fn hyper_read_many(
        &self,
        streams: &mut Slice<f32>,
        write: Option<Write>,
        weight: &Slice<f32>,
        by: Projections,
        dim: usize,
        copies: usize,
        eps: f32,
    ) -> Result<ManyRead, GpuError> {
        let (gpu, width, rank) = (self.gpu, copies * dim, by.up.cols());
        let tokens = streams.len() / width;
        assert!(self.reads_many(by, dim, copies, tokens), "a read in f16");
        assert_eq!(weight.len(), width, "a weight a value of the streams");
        let (normed, factors) = self.norm_in_half(streams, write, weight, dim, copies, eps)?;
        let down: Vec<&GpuMatrix> = [Some(by.down), by.inject].into_iter().flatten().collect();
        let projected = GpuMatrix::stacked_products(gpu, &down, &normed)?;
        drop(normed);
        let low = self.hyper_low(&projected, projected.len() / tokens, rank, copies, None)?;
        let low = gpu.halved(&low.slice(..), low.len())?;
        let up = GpuMatrix::decoded(gpu, &[by.up], tokens)?;
        // SAFETY: the kernel writes every value of both.
        let (mut mixed, mut halves) =
            unsafe { (gpu.unwritten(tokens * dim)?, gpu.unwritten(tokens * dim)?) };
        let many = self.many_of(copies).expect("kernels for as many streams");
        let sizes = [dim, rank, tokens].map(int);
        let mut launch = gpu.launcher(&many.up_mix);
        launch.arg(&up).arg(&low).arg(&*streams).arg(&factors);
        launch.arg(weight).arg(&mut mixed).arg(&mut halves);
        for size in &sizes {
            launch.arg(size);
        }
        let blocks = width / UP_MIX_ROWS * tokens.div_ceil(UP_MIX_ROWS);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
            block_dim: (UP_MIX_THREADS, 1, 1),
            shared_mem_bytes: many.shared,
        };
        gpu.timed(c"hyper_up_mix", 0, || {
            // SAFETY: a block reads its rows of `up`, and its tokens' rows of `low`, their streams
            // and factors, and writes its dims of those tokens, which the buffers hold.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(ManyRead {
            mixed,
            halves,
            projected,
        })
    }

    /// The `copies` streams of each token, after the `write` into them where given, normed by their
    /// parts of `weight` in f16, and the factor of each one's norm.
    fn norm_in_half(
        &self,
        streams: &mut Slice<f32>,
        write: Option<Write>,
        weight: &Slice<f32>,
        dim: usize,
        copies: usize,
        eps: f32,
    ) -> Result<(Buffer<f16>, Buffer<f32>), GpuError> {
        let (gpu, rows) = (self.gpu, streams.len() / dim);
        // SAFETY: the kernel writes every value of both.
        let (mut normed, mut factors) =
            unsafe { (gpu.unwritten(streams.len())?, gpu.unwritten(rows)?) };
        let many = self.many_of(copies).expect("kernels for as many streams");
        let (kernel, name) = match write {
            Some(_) => (&many.write_norm, c"hyper_write_norm_half"),
            None => (&many.norm, c"hyper_norm_half"),
        };
        let mut launch = gpu.launcher(kernel);
        launch.arg(streams);
        let stride = write.map_or(0, |write| write.rank + copies);
        if let Some(Write { out, projected, .. }) = &write {
            let tokens = rows / copies;
            assert_eq!(out.len(), tokens * dim, "an output a token");
            assert_eq!(projected.len(), tokens * stride, "injections a token");
            launch.arg(*out).arg(*projected);
        }
        launch.arg(weight).arg(&mut normed).arg(&mut factors);
        let [dim, copies, stride] = [dim, copies, stride].map(int);
        let rank = int(write.map_or(0, |write| write.rank));
        launch.arg(&dim).arg(&copies);
        if write.is_some() {
            launch.arg(&stride).arg(&rank);
        }
        launch.arg(&eps);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).expect("rows fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(name, 0, || {
            // SAFETY: a block reads its stream, that copy's part of `weight`, and its token's rows of the write,
            // and writes the stream, its row of `normed` and its factor.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((normed, factors))
    }

    /// The kernels that read `shape` in one launch through an up projection of type `up`, where
    /// there are some.
    fn reads_through(&self, up: WeightType, shape: ReadShape) -> Option<&Reads<Function>> {
        let mut reads = self.reads.iter();
        let held = reads.find(|(read, kind, _)| (*read, *kind) == (shape, up));
        held.map(|(.., reads)| reads)
    }

    /// The persistent read's kernel for `shape` and `tokens` through an up projection of type
    /// `up`, where it has one.
    fn persistent_read(
        &self,
        up: WeightType,
        shape: ReadShape,
        tokens: usize,
    ) -> Option<&Function> {
        let reads = self.reads_through(up, shape)?;
        match tokens {
            1 => reads.one.as_ref(),
            2..=PERSIST_TOKENS => Some(&reads.few),
            _ => None,
        }
    }

    /// Up to [`PERSIST_TOKENS`] tokens' hyper reads in one cooperative launch, the bits of
    /// [`RowKernels::normed_rows`], the down projection's product and [`Kernels::hyper_read_up`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_persistent`] refuses the projections and tokens, `norm` is not a
    /// weight a value of `streams`, or `rows` not the mixes' int8 rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "the streams' shape, weights and outputs"
    )]
    pub fn hyper_read_persistent(
        &self,
        streams: &Slice<f32>,
        norm: &Slice<f32>,
        by: Projections,
        dim: usize,
        copies: usize,
        eps: f32,
        mut rows: Option<&mut Slice<u8>>,
    ) -> Result<HyperRead, GpuError> {
        let Projections { down, up, inject } = by;
        let (width, down_rows) = (copies * dim, down.rows());
        let shape = ReadShape::through(by, dim, copies);
        assert_eq!(norm.len(), width, "a weight a value");
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let tokens = streams.len() / width;
        assert!(
            self.reads_persistent(by, dim, copies, tokens),
            "a shape, types and tokens the blocks read"
        );
        if let Some(rows) = rows.as_deref_mut() {
            int8_rows(rows, tokens * dim, dim);
        }
        let function = (self.persistent_read(up.kind(), shape, tokens))
            .expect("a kernel for the shape reads_persistent takes");
        let blocks = shape.blocks(down_rows);
        // An injection's parts lie behind the norms' sums, one for each block's 32 columns.
        let parts = if inject.is_some() { dim / 32 } else { 0 };
        // SAFETY: the kernel writes each value before it reads it.
        let (mut mixed, mut projected, mut x_row, mut sums, mut injected) = unsafe {
            (
                self.gpu.unwritten::<f32>(tokens * dim)?,
                self.gpu.unwritten::<f32>(tokens * down_rows)?,
                self.gpu.unwritten::<u8>(tokens * int8_row_bytes(width))?,
                self.gpu
                    .unwritten::<f32>(tokens * copies * (NORM_WARPS + parts))?,
                (inject.map(|_| self.gpu.unwritten::<f32>(tokens * copies))).transpose()?,
            )
        };
        let weights = [down.bytes(), up.bytes()];
        let inject = inject.map(GpuMatrix::bytes);
        let sizes = [down_rows, blocks].map(int);
        let count = int(tokens);
        let config = self.cooperative(function, shape);
        let bytes = weights.iter().chain(&inject).map(View::len).sum();
        let mut launch = self.gpu.launcher(function);
        launch
            .arg(streams)
            .arg(norm)
            .arg(&weights[0])
            .arg(&weights[1]);
        let null: u64 = 0;
        match &inject {
            Some(inject) => launch.arg(inject),
            None => launch.arg(&null),
        };
        launch.arg(&mut projected).arg(&mut mixed);
        match rows {
            Some(rows) => launch.arg(rows),
            None => launch.arg(&null),
        };
        match &mut injected {
            Some(injected) => launch.arg(injected),
            None => launch.arg(&null),
        };
        // Each launch leaves the barrier's count ready for the next, so all launches share it.
        launch.arg(&mut x_row).arg(&mut sums).arg(&*self.arrived);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&eps).arg(&count);
        self.gpu.timed(c"hyper_read_persistent", bytes, || {
            // SAFETY: the blocks read the streams, the weights and what the blocks wrote before
            // the barrier they passed; a cooperative launch runs them all at once, as the
            // barriers need.
            unsafe { launch.launch_cooperative(config) }?;
            Ok(())
        })?;
        self.note_read();
        Ok(HyperRead {
            mixed,
            projected,
            injected,
        })
    }

    /// Whether [`Kernels::hyper_read_routed`] takes the read through `by` and a `router` of `used`
    /// picks.
    #[must_use]
    pub fn routes_in_read(
        &self,
        by: Projections,
        router: &GpuMatrix,
        dim: usize,
        copies: usize,
        used: usize,
    ) -> bool {
        let read = ReadShape::through(by, dim, copies);
        let shape = RouteShape {
            read,
            experts: router.rows(),
            used,
        };
        self.reads_persistent(by, dim, copies, 1)
            && router.cols() == dim
            && (self.routed_read(by.up.kind(), router.kind(), shape)).is_some_and(|function| {
                read.blocks(by.down.rows()) <= self.resident(function, read)
            })
    }

    /// Blocks of a persistent kernel `function` for `shape` the GPU runs at once.
    fn resident(&self, function: &Function, shape: ReadShape) -> usize {
        self.gpu.blocks_at_once(function, shape.threads()) as usize
    }

    /// The launch of a persistent kernel `function` for `shape` in as many blocks as the GPU runs at
    /// once.
    fn cooperative(&self, function: &Function, shape: ReadShape) -> LaunchConfig {
        let threads = shape.threads();
        LaunchConfig {
            grid_dim: (self.gpu.blocks_at_once(function, threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Names the route of `used` picks by `router` where [`Kernels::routes_in_read`] refuses it in
    /// a read of `copies` streams through `by` that is persistent.
    pub(crate) fn general_route(
        &self,
        by: Projections,
        router: &GpuMatrix,
        copies: usize,
        used: usize,
    ) -> Option<String> {
        let (dim, experts, kind) = (router.cols(), router.rows(), router.kind());
        let apart = self.reads_persistent(by, dim, copies, 1)
            && !self.routes_in_read(by, router, dim, copies, used);
        apart.then(|| format!("routes to {used} of {experts} experts by {kind:?}"))
    }

    /// The routed read's kernel for `shape` through an up projection of type `up` and a router of
    /// type `router`, where it has one.
    fn routed_read(
        &self,
        up: WeightType,
        router: WeightType,
        shape: RouteShape,
    ) -> Option<&Function> {
        let reads = self.reads_through(up, shape.read)?;
        (reads.routed.as_ref()?.by(router)).filter(|_| shape == ROUTE_SHAPE)
    }

    /// A token's persistent read, then the bits of its mix's product with `router` and its route.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::routes_in_read`] refuses the matrices, `norm` is not a weight a value of
    /// `streams`, `bias` not a value an expert, or `rows` not the mix's int8 row.
    #[expect(
        clippy::too_many_arguments,
        reason = "the streams, the read's and the route's weights, and the outputs"
    )]
    pub fn hyper_read_routed(
        &self,
        streams: &Slice<f32>,
        norm: &Slice<f32>,
        by: Projections,
        router: &GpuMatrix,
        bias: &Slice<f32>,
        used: usize,
        eps: f32,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<RoutedRead, GpuError> {
        let dim = router.cols();
        let copies = streams.len() / dim;
        assert!(
            self.routes_in_read(by, router, dim, copies, used),
            "a shape and type the blocks read and route"
        );
        assert_eq!(norm.len(), streams.len(), "a weight a value");
        assert_eq!(bias.len(), router.rows(), "a bias an expert");
        let Projections { down, up, .. } = by;
        let (width, down_rows) = (copies * dim, down.rows());
        let shape = RouteShape {
            read: ReadShape::through(by, dim, copies),
            experts: router.rows(),
            used,
        };
        let function = (self.routed_read(up.kind(), router.kind(), shape))
            .expect("a kernel for the shape routes_in_read takes");
        let blocks = shape.read.blocks(down_rows);
        // SAFETY: the kernel writes each value before it reads it.
        let (mut mixed, mut projected, mut x_row, mut sums, mut logits, mut ids, mut weights) = unsafe {
            (
                self.gpu.unwritten::<f32>(dim)?,
                self.gpu.unwritten::<f32>(down_rows)?,
                self.gpu.unwritten::<u8>(int8_row_bytes(width))?,
                self.gpu.unwritten::<f32>(copies * NORM_WARPS)?,
                self.gpu.unwritten::<f32>(router.rows())?,
                self.gpu.unwritten::<u32>(used)?,
                self.gpu.unwritten::<f32>(used)?,
            )
        };
        let matrices = [down.bytes(), up.bytes(), router.bytes()];
        let sizes = [down_rows, blocks].map(int);
        let mut launch = self.gpu.launcher(function);
        launch
            .arg(streams)
            .arg(norm)
            .arg(&matrices[0])
            .arg(&matrices[1]);
        launch.arg(&mut projected).arg(&mut mixed);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, dim, dim)),
            None => launch.arg(&null),
        };
        // Each launch leaves the counts ready for the next, so all launches share them.
        launch.arg(&mut x_row).arg(&mut sums).arg(&*self.arrived);
        launch
            .arg(&matrices[2])
            .arg(bias)
            .arg(&mut logits)
            .arg(&mut ids)
            .arg(&mut weights);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&eps);
        let config = self.cooperative(function, shape.read);
        let bytes = matrices.iter().map(View::len).sum();
        self.gpu.timed(c"hyper_read_routed", bytes, || {
            // SAFETY: the blocks read what the blocks wrote before the barrier or ticket they
            // passed; a cooperative launch runs them all at once, as the barriers need.
            unsafe { launch.launch_cooperative(config) }?;
            Ok(())
        })?;
        self.note_read();
        Ok(RoutedRead {
            read: HyperRead {
                mixed,
                projected,
                injected: None,
            },
            route: Route { ids, weights },
        })
    }

    /// Whether [`Kernels::hyper_write_out`] adds a single token's products with `out` to its
    /// `copies` streams: of a type it has a kernel for, which the GPU multiplies a single token
    /// with in int8.
    #[must_use]
    pub fn writes_out(&self, out: &GpuMatrix, copies: usize) -> bool {
        self.write_out(out.kind()).is_some() && self.gpu.takes_int8(out, 1) && copies <= MOST_COPIES
    }

    /// Names a single token's products with `out` added to `copies` streams where
    /// [`Kernels::writes_out`] refuses them.
    pub(crate) fn general_write(&self, out: &GpuMatrix, copies: usize) -> Option<String> {
        let kind = out.kind();
        (!self.writes_out(out, copies)).then(|| format!("writes to the streams through {kind:?}"))
    }

    /// The kernel that reads an out projection of `kind`, where it has one.
    fn write_out(&self, kind: WeightType) -> Option<&Function> {
        match kind {
            WeightType::Q4_K => Some(&self.functions.hyper_write_out_q4_k),
            WeightType::Q5_K => Some(&self.functions.hyper_write_out_q5_k),
            WeightType::Q6_K => Some(&self.functions.hyper_write_out_q6_k),
            WeightType::Q8_0 => Some(&self.functions.hyper_write_out_q8_0),
            WeightType::F32
            | WeightType::F16
            | WeightType::BF16
            | WeightType::IQ2_XXS
            | WeightType::IQ2_XS
            | WeightType::IQ1_M
            | WeightType::Q2_K
            | WeightType::Q3_K
            | WeightType::MXFP4
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ3_S
            | WeightType::IQ2_S
            | WeightType::IQ4_NL
            | WeightType::IQ4_XS
            | WeightType::Q4_0
            | WeightType::Q4_1
            | WeightType::Q5_0
            | WeightType::Q5_1
            | WeightType::Q2_0 => None,
        }
    }

    /// Adds the products of `out` with a single token's int8 row `x` to the token's `copies`
    /// streams, as [`Kernels::hyper_write`] adds a block's output with the injections from `rank`
    /// on in `projected`: the bits of the single-token product and [`Kernels::hyper_write`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::writes_out`] refuses `out`, `x` is not a token's int8 row of its columns,
    /// `streams` not the token's streams of its rows, or `projected` holds no injections.
    pub fn hyper_write_out(
        &self,
        streams: &mut Slice<f32>,
        out: &GpuMatrix,
        x: &Slice<u8>,
        projected: &Slice<f32>,
        rank: usize,
        copies: usize,
    ) -> Result<(), GpuError> {
        assert!(
            self.writes_out(out, copies),
            "a type and copies a block writes"
        );
        let (rows, cols) = (out.rows(), out.cols());
        assert_eq!(x.len(), int8_row_bytes(cols), "a token's int8 row");
        assert_eq!(streams.len(), copies * rows, "a token's streams");
        assert!(projected.len() >= rank + copies, "the injections");
        let function = self.write_out(out.kind()).expect("checked above");
        let weights = out.bytes();
        let sizes = [rows, cols, copies, rank].map(int);
        let mut launch = self.gpu.launcher(function);
        launch.arg(streams).arg(&weights).arg(x).arg(projected);
        for size in &sizes {
            launch.arg(size);
        }
        let (blocks, threads) = self.gpu.single_launch(out);
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"hyper_write_out", weights.len(), || {
            // SAFETY: a block reads its rows of `out`, the int8 row and the injections, and adds to
            // its rows of each stream.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds a block's output `out` to each of a token's `copies` streams, weighted by 2 sigmoid of
    /// the stream's injection over `copies`: the values from `rank` on of the token's row of
    /// `projected`, `rank + copies` wide.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streams` is not a stream a copy of each token.
    pub fn hyper_write(
        &self,
        streams: &mut Slice<f32>,
        out: &Slice<f32>,
        projected: &Slice<f32>,
        rank: usize,
        copies: usize,
    ) -> Result<(), GpuError> {
        let stride = rank + copies;
        let tokens = projected.len() / stride;
        let dim = out.len() / tokens;
        assert_eq!(streams.len(), tokens * copies * dim, "a stream a copy");
        let sizes = [dim, copies, stride, rank, tokens].map(int);
        let n = streams.len();
        let mut launch = self.gpu.launcher(&self.functions.hyper_write);
        launch.arg(streams).arg(out).arg(projected);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"hyper_write", 0, || {
            // SAFETY: a thread adds to one value of `streams`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Adds each token's output of a mixture of experts, given in its `parts`, to each of its
    /// `copies` streams as [`Kernels::hyper_write`] adds an output; the parts sum as
    /// [`Kernels::add_gated`] and `add_picks` sum them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the parts, the streams and `projected` are not of the same tokens.
    pub fn hyper_write_parts(
        &self,
        streams: &mut Slice<f32>,
        parts: &MoeParts,
        projected: &Slice<f32>,
        rank: usize,
        copies: usize,
    ) -> Result<(), GpuError> {
        let dim = parts.gate.len();
        let tokens = parts.x.len() / dim;
        assert!(
            tokens > 0
                && streams.len() == tokens * copies * dim
                && parts.shared.len() == tokens * dim
                && parts.x.len() == tokens * dim
                && parts.picked.len().is_multiple_of(tokens * dim)
                && projected.len() == tokens * (rank + copies),
            "each token's parts"
        );
        let count = parts.picked.len() / (tokens * dim);
        let [count, dim, copies, rank] = [count, dim, copies, rank].map(int);
        let n = streams.len() / tokens;
        let mut launch = self.gpu.launcher(&self.functions.hyper_write_parts);
        launch
            .arg(streams)
            .arg(parts.shared)
            .arg(parts.x)
            .arg(parts.gate);
        launch.arg(parts.picked).arg(&count).arg(projected);
        launch.arg(&dim).arg(&copies).arg(&rank);
        let config = LaunchConfig {
            grid_dim: (
                spread(n).grid_dim.0,
                u32::try_from(tokens).expect("tokens fit in u32"),
                1,
            ),
            ..spread(n)
        };
        self.gpu.timed(c"hyper_write_parts", 0, || {
            // SAFETY: a thread reads its token's parts and adds to one value of its streams.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The next-token layer's input rows: each token's embedding normed by `norms[0]` beside each
    /// of its streams normed by its part of `norms[1]`; their int8 rows go to `rows` where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the streams are not whole tokens of whole copies of the norms' widths, the width is
    /// not whole groups of 32, or `rows` is not the rows' int8 rows.
    pub fn next_rows(
        &self,
        embedded: &Slice<f32>,
        streams: &View<f32>,
        [enorm, hnorm]: [&Slice<f32>; 2],
        eps: f32,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        let dim = enorm.len();
        let tokens = embedded.len() / dim;
        let copies = hnorm.len() / dim;
        assert!(
            dim.is_multiple_of(32)
                && embedded.len() == tokens * dim
                && hnorm.len() == copies * dim
                && streams.len() == tokens * copies * dim,
            "whole tokens of whole streams"
        );
        // SAFETY: the kernel writes every row.
        let mut out = unsafe { self.gpu.unwritten::<f32>(2 * streams.len()) }?;
        let mut launch = self.gpu.launcher(&self.functions.next_rows);
        launch.arg(embedded).arg(streams).arg(enorm).arg(hnorm);
        launch.arg(&mut out);
        let dim_arg = int(dim);
        launch.arg(&dim_arg).arg(&eps);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, 2 * streams.len(), 2 * dim)),
            None => launch.arg(&null),
        };
        let count = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (count(copies), count(tokens), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"next_rows", 0, || {
            // SAFETY: a block reads its token's embedding and stream and writes its own row.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(out)
    }

    /// Copies `tokens` tokens' heads, `head_dim` wide and as `from` lays them out, as f16 into `to`
    /// from row `first_row` on, `heads` a row, prepared as `prepare` says for positions from `start`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most 256 values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f16>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads;
        let rows = [head_dim, first_row, start, tokens];
        self.prepare_into(function, from, layout, prepare, to, rows)
    }

    /// [`Self::prepare_heads`] into f32.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most 256 values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads_f32(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f32>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads_f32;
        let rows = [head_dim, first_row, start, tokens];
        self.prepare_into(function, from, layout, prepare, to, rows)
    }

    /// Launches `function`, a kernel of `prepare_heads_into`, with `[head_dim, first_row, start,
    /// tokens]`.
    fn prepare_into<T: DeviceRepr>(
        &self,
        function: &Function,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<T>,
        [head_dim, first_row, start, tokens]: [usize; 4],
    ) -> Result<(), GpuError> {
        assert!(
            head_dim.is_multiple_of(32) && head_dim <= MOST_HEAD,
            "whole warps"
        );
        let heads = layout.heads;
        assert!(
            to.len() >= (first_row + tokens) * heads * head_dim,
            "rows for the tokens"
        );
        let [
            stride,
            offset,
            from_heads,
            heads,
            head_dim,
            rope_dim,
            first_row,
            start,
        ] = [
            layout.stride,
            layout.offset,
            layout.heads,
            heads,
            head_dim,
            prepare.rope_dim,
            first_row,
            start,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(function);
        launch.arg(from).arg(&stride).arg(&offset).arg(&from_heads);
        // A null weight leaves the heads unnormed.
        let null: u64 = 0;
        match prepare.norm {
            Some(norm) => launch.arg(norm),
            None => launch.arg(&null),
        };
        launch
            .arg(to)
            .arg(&heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&prepare.rope_base)
            .arg(&first_row)
            .arg(&start)
            .arg(&prepare.eps);
        self.gpu.timed(c"prepare_heads", 0, || {
            // SAFETY: a warp reads one head of a token and writes its row of `to`.
            unsafe { launch.launch(blocks((tokens, 1))) }?;
            Ok(())
        })
    }

    /// The pooled index keys of the `count` blocks from `first` into their rows of `blocks`: each
    /// the mean of its `ratio` rows of `raw`, which starts with theirs, `head_dim` f16 a row,
    /// prepared as `prepare` says for the block's first position.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `raw` or `blocks` hold too few rows, or heads are not whole warps.
    #[allow(clippy::too_many_arguments)]
    pub fn pool_blocks(
        &self,
        raw: &View<f16>,
        prepare: Prepare,
        blocks: &mut Slice<f32>,
        head_dim: usize,
        ratio: usize,
        first: usize,
        count: usize,
    ) -> Result<(), GpuError> {
        assert!(head_dim.is_multiple_of(32), "whole warps");
        let end = first + count;
        assert!(raw.len() >= count * ratio * head_dim, "the blocks' rows");
        assert!(blocks.len() >= end * head_dim, "room for the blocks");
        if count == 0 {
            return Ok(());
        }
        let [head_dim, ratio, first, rope_dim] =
            [head_dim, ratio, first, prepare.rope_dim].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pool_blocks);
        launch.arg(raw);
        // A null weight leaves the keys unnormed.
        let null: u64 = 0;
        match prepare.norm {
            Some(norm) => launch.arg(norm),
            None => launch.arg(&null),
        };
        launch.arg(blocks).arg(&head_dim).arg(&ratio).arg(&first);
        launch
            .arg(&rope_dim)
            .arg(&prepare.rope_base)
            .arg(&prepare.eps);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(count).expect("blocks fit in u32"), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"pool_blocks", 0, || {
            // SAFETY: a warp reads its block's rows of `raw` and writes its row of `blocks`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Whether a [`Mask`] tells blocks of `ratio` rows apart.
    #[must_use]
    pub const fn masks(ratio: usize) -> bool {
        ratio.is_multiple_of(MASK_BLOCK)
    }

    /// The mask of `tokens` tokens from `start` over `rows` rows: each token's bits set for the
    /// blocks of `ratio` rows it picks, its `counts` picks in key order in its `k` slots of
    /// `picks`, and for those it does not see whole yet.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::masks`] refuses the ratio, or the picks do not hold `k` for each token.
    #[allow(clippy::too_many_arguments)]
    pub fn pick_mask(
        &self,
        picks: &Slice<u32>,
        counts: &Slice<i32>,
        k: usize,
        tokens: usize,
        rows: usize,
        start: usize,
        ratio: usize,
    ) -> Result<Mask, GpuError> {
        assert!(Self::masks(ratio), "whole bits a block");
        assert!(
            picks.len() >= tokens * k && counts.len() >= tokens,
            "k picks a token"
        );
        let stride = tokens.next_multiple_of(MASK_TOKENS);
        let tiles = rows.div_ceil(GROUP_KEYS);
        // SAFETY: a block writes its slot of every tile.
        let mut bytes = unsafe { self.gpu.unwritten::<u8>(tiles * stride) }?;
        let [k, stride_arg, tiles_arg, tokens, start, bits] =
            [k, stride, tiles, tokens, start, ratio / MASK_BLOCK].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pick_mask);
        launch.arg(picks).arg(counts).arg(&k).arg(&mut bytes);
        launch
            .arg(&stride_arg)
            .arg(&tiles_arg)
            .arg(&tokens)
            .arg(&start)
            .arg(&bits);
        self.gpu.timed(c"pick_mask", 0, || {
            // SAFETY: a block reads its token's picks and writes its slot of each tile.
            unsafe { launch.launch(blocks((stride, 1))) }?;
            Ok(())
        })?;
        Ok(Mask { bytes, stride })
    }

    /// Each of `tokens` tokens' queries, `heads` heads of `head_dim`, attending over the rows of
    /// `keys` and `values` up to its own, `start + token`, those of the blocks it picks where
    /// `picked` is given; its output gated by the sigmoid of its gate, laid out in `gates` as
    /// `gate_layout` says, and in f16 where `halves`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are not 256 wide or the key heads do not divide them, the rows end before the last
    /// token's, the mask is of other tokens or fewer rows, or blocks are picked for more than one
    /// token.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        queries: &View<f16>,
        keys: &Slice<f16>,
        values: &Slice<f16>,
        gates: &View<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        picked: Option<&Picks>,
        halves: bool,
    ) -> Result<Written, GpuError> {
        let tokens = queries.len() / (gate_layout.heads * head_dim);
        // Splits of the rows fill the multiprocessors where the tokens' blocks alone leave some idle.
        let queries_each = tokens * gate_layout.heads / kv_heads;
        let blocks = queries_each.div_ceil(GROUP_QUERIES) * kv_heads;
        let processors = self.gpu.multiprocessors() as usize;
        let part = (blocks < processors).then(|| {
            let splits = processors.div_ceil(blocks);
            Self::attended(tokens, start, picked)
                .0
                .div_ceil(splits)
                .next_multiple_of(GROUP_KEYS)
        });
        self.attend_split(
            (queries, [keys, values]),
            gates,
            gate_layout,
            kv_heads,
            head_dim,
            start,
            part,
            picked,
            halves,
        )
    }

    /// How many rows the last of `tokens` tokens from row `start` attends over as the kernel
    /// numbers them, its own included, and of a gathered token's blocks their count, their rows
    /// and the row its own starts at.
    fn attended(tokens: usize, start: usize, picked: Option<&Picks>) -> (usize, [usize; 3]) {
        match picked {
            Some(Picks::Blocks { list, ratio }) => {
                assert_eq!(tokens, 1, "blocks picked for a single token");
                let own = (start + 1) / ratio * ratio;
                (
                    list.len() * ratio + start + 1 - own,
                    [list.len(), *ratio, own],
                )
            }
            _ => (start + tokens, [0, 1, 0]),
        }
    }

    /// The kernel for `heads` query heads over `kv_heads` key heads.
    fn attention(&self, heads: usize, kv_heads: usize) -> &Function {
        let eight = self.attend_eight.as_ref();
        eight
            .filter(|_| heads == 8 * kv_heads)
            .unwrap_or(&self.functions.attend_groups)
    }

    /// [`Self::attend`] with the rows split in parts of `part`, merged after, or whole.
    #[allow(clippy::too_many_arguments)]
    fn attend_split(
        &self,
        (queries, [keys, values]): (&View<f16>, [&Slice<f16>; 2]),
        gates: &View<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        part: Option<usize>,
        picked: Option<&Picks>,
        halves: bool,
    ) -> Result<Written, GpuError> {
        let heads = gate_layout.heads;
        assert!(
            head_dim == GROUP_DIM && heads.is_multiple_of(kv_heads),
            "heads of 256, as many to each key head"
        );
        let tokens = queries.len() / (heads * head_dim);
        let width = kv_heads * head_dim;
        assert!(
            keys.len().min(values.len()) >= (start + tokens) * width,
            "rows up to the last token's"
        );
        let (rows, gathered) = Self::attended(tokens, start, picked);
        let (mask, blocks) = match picked {
            Some(Picks::Mask(mask)) => (Some(mask), None),
            Some(Picks::Blocks { list, .. }) => (None, Some(list)),
            None => (None, None),
        };
        // The first token's row as the kernel numbers them.
        let start = rows - tokens;
        if let Some(mask) = mask {
            let tiles = rows.div_ceil(GROUP_KEYS);
            assert!(
                mask.stride >= tokens && mask.bytes.len() >= tiles * mask.stride,
                "a byte a tile and token"
            );
        }
        let part = part.filter(|&part| part < rows);
        let splits = part.map_or(1, |part| rows.div_ceil(part));
        // SAFETY: a block writes each head of its tokens, or the merge does from the parts.
        let mut out = unsafe { Written::unwritten(self.gpu, tokens * heads * head_dim, halves) }?;
        let slots = tokens * heads * splits * (GROUP_DIM + 2);
        // SAFETY: the blocks write every slot the merge reads: those of the parts up to a token's row.
        let mut parts = (part.is_some())
            .then(|| unsafe { self.gpu.unwritten::<f32>(slots) })
            .transpose()?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (head_dim as f32).sqrt();
        let [
            stride,
            offset,
            heads_arg,
            kv,
            count,
            start,
            part,
            splits_arg,
        ] = [
            gate_layout.stride,
            gate_layout.offset,
            heads,
            kv_heads,
            tokens,
            start,
            part.unwrap_or(rows),
            splits,
        ]
        .map(int);
        let queue = out.queue();
        let (out_at, written) = out.argument(&queue);
        let mut launch = self.gpu.launcher(self.attention(heads, kv_heads));
        launch.arg(queries).arg(keys).arg(values).arg(gates);
        launch.arg(&stride).arg(&offset).arg(&out_at);
        launch.arg(&heads_arg).arg(&kv).arg(&count);
        launch.arg(&start).arg(&scale);
        // A null pointer for parts writes the output whole.
        let null: u64 = 0;
        match parts.as_mut() {
            Some(parts) => launch.arg(&mut **parts),
            None => launch.arg(&null),
        };
        launch.arg(&part);
        // A null mask attends over every row.
        let mask_stride = int(mask.map_or(0, |mask| mask.stride));
        match mask {
            Some(mask) => launch.arg(&mask.bytes),
            None => launch.arg(&null),
        };
        launch.arg(&mask_stride);
        // A null list of blocks numbers the rows as they lie.
        match blocks {
            Some(blocks) => launch.arg(blocks),
            None => launch.arg(&null),
        };
        let [block_count, block_rows, own] = gathered.map(int);
        launch.arg(&block_count).arg(&block_rows).arg(&own);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (
                dim((tokens * heads / kv_heads).div_ceil(GROUP_QUERIES)),
                dim(kv_heads),
                dim(splits),
            ),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes: GROUP_BYTES,
        };
        self.gpu.timed(c"attend_groups", 0, || {
            // SAFETY: a block reads its queries and the rows their tokens see, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = parts {
            let sizes = [stride, offset, heads_arg, splits_arg, part, start];
            self.merge_groups(&parts, gates, out_at, sizes, tokens)?;
        }
        drop(written);
        Ok(out)
    }

    /// Merges the `splits` parts of `part` rows `attend_groups` left in `parts` to `out`, gated
    /// by `gates`; `sizes` are the gates' stride and offset, the heads, the splits, the part and
    /// the start.
    fn merge_groups(
        &self,
        parts: &Slice<f32>,
        gates: &View<f32>,
        out: WrittenAt,
        sizes: [i32; 6],
        tokens: usize,
    ) -> Result<(), GpuError> {
        let [stride, offset, heads, splits, part, start] = sizes;
        let mut launch = self.gpu.launcher(&self.functions.merge_groups);
        launch
            .arg(parts)
            .arg(gates)
            .arg(&stride)
            .arg(&offset)
            .arg(&out);
        launch.arg(&heads).arg(&splits).arg(&part).arg(&start);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(tokens), heads.unsigned_abs(), 1),
            block_dim: (dim(GROUP_DIM), 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"merge_groups", 0, || {
            // SAFETY: a block reads its head's parts and gate, and writes its head.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds to `out` the shared expert's output `shared`, each token's row times the sigmoid of
    /// the token's row of `x` dotted with `weight`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the rows differ in width.
    pub fn add_gated(
        &self,
        out: &mut Slice<f32>,
        shared: &Slice<f32>,
        x: &Slice<f32>,
        weight: &Slice<f32>,
    ) -> Result<(), GpuError> {
        let dim = weight.len();
        let tokens = x.len() / dim;
        assert!(
            out.len() == shared.len() && x.len() == out.len(),
            "rows as wide"
        );
        let width = int(dim);
        let mut launch = self.gpu.launcher(&self.functions.add_gated);
        launch.arg(out).arg(shared).arg(x).arg(weight).arg(&width);
        self.gpu.timed(c"add_gated", 0, || {
            // SAFETY: a block reads and writes its token's rows.
            unsafe { launch.launch(blocks((tokens, 1))) }?;
            Ok(())
        })
    }

    /// Adds to `streams` the gated values and the silu of the causal convolution over the normed
    /// rows, `taps` of them `dilation` apart, the earliest from `history`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `history` does not hold the rows the earliest taps read.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        streams: &mut Slice<f32>,
        gated: &Slice<f32>,
        normed: &Slice<f32>,
        history: &Slice<f32>,
        weights: &Slice<f16>,
        taps: usize,
        dilation: usize,
    ) -> Result<(), GpuError> {
        let width = weights.len() / taps;
        let tokens = streams.len() / width;
        assert_eq!(
            history.len(),
            (taps - 1) * dilation * width,
            "the rows before"
        );
        let sizes = [width, taps, dilation, tokens].map(int);
        let n = streams.len();
        let mut launch = self.gpu.launcher(&self.functions.ple_conv);
        launch
            .arg(streams)
            .arg(gated)
            .arg(normed)
            .arg(history)
            .arg(weights);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"ple_conv", 0, || {
            // SAFETY: a thread reads its channel's rows and adds to one value of `streams`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Moves the last of `normed`'s rows into `history`, which keeps as many rows as it holds.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `history` holds more than 16 rows.
    pub fn ple_history(
        &self,
        history: &mut Slice<f32>,
        normed: &View<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        let held = history.len() / width;
        assert!(held <= MOST_HELD, "at most {MOST_HELD} rows held");
        let tokens = normed.len() / width;
        let sizes = [width, held, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.functions.ple_history);
        launch.arg(history).arg(normed);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"ple_history", 0, || {
            // SAFETY: a thread reads and writes its channel of `history`.
            unsafe { launch.launch(spread(width)) }?;
            Ok(())
        })
    }
}
