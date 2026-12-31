//! Qwen4's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;
mod ways;

use crate::attention::{AttentionKernels, GROUP_DIM, MOST_HEAD};
use crate::backend::{ClusterReads, ManyReads, Qwen4, ReadShape, Reads, WriteReads};
use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::{
    self, Buffer, Choice, Formed, Forms, Function, Gpu, GpuError, GpuMatrix, INT8_GROUP,
    LaunchConfig, Slice, Stacked, View, Way, Written, int8_row_bytes,
};
use crate::index::IndexKernels;
use crate::quant::{Rounding, WeightType};
use crate::qwen4::config::Config;
use crate::rows::{RowKernels, THREADS, blocks, int, spread};
use crate::tokens::TokenCount;
use half::f16;
use serde::Serialize;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use ways::Reading;
pub(crate) use ways::{ReadWith, is_at_once};

/// The most rows `ple_history` keeps.
const MOST_HELD: usize = 16;

/// The kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) rows: RowKernels<'g>,
    /// The indexer's and the attention's kernels that any model runs.
    pub(crate) index: IndexKernels<'g>,
    pub(crate) attention: AttentionKernels<'g>,
    functions: Qwen4<Function>,
    /// The reads in one launch, by their shape and the type of their up projection.
    reads: Vec<(ReadShape, WeightType, Reads<Function>)>,
    /// The same that add a write to the streams first.
    write_reads: Vec<(ReadShape, WeightType, WriteReads<Function>)>,
    /// The reads in clusters of blocks, where the GPU has them.
    cluster_reads: Vec<(ReadShape, WeightType, ClusterReads<Function>)>,
    /// The reads of many tokens in f16, by how many streams a token has.
    many: Vec<ManyReads<Function>>,
    /// The persistent read's barrier count, left as the next launch reads it, a word its warming
    /// blocks may write, the routed read's count of blocks done, which its last block resets, and
    /// at [`GAVE_UP`] whether a block gave up waiting at the barrier.
    arrived: Buffer<u32>,
    /// The blocks of a read's mix in clusters that have put their parts of its injections, zero between launches.
    injecting: Buffer<u32>,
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
/// Tokens that such a read by rows takes at a time, of the most or in twos: the kernels' `PERSIST_ROUND`.
const PERSIST_ROUND: TokenCount = TokenCount(4);
const TWO_TOKENS: TokenCount = TokenCount(2);
/// Copies that a read keeps of its projections, and an int8 one of the streams' int8 rows: the kernels'
/// `PROJECTED_COPIES` and `ROW_COPIES`.
const PROJECTED_COPIES: usize = 8;
const ROW_COPIES: usize = 2;
/// Warps of a block of the read by columns, blocks that round the columns of its down projection, copies of the
/// bottleneck's int8 rows, and the floats that send 32 rows of the projection for a token: the kernel's `COLUMN_WARPS`,
/// `COLUMN_BLOCKS` and `LOW_COPIES`, and 32 rows of each of 32 lanes.
const COLUMN_WARPS: usize = 16;
const COLUMN_BLOCKS: usize = 64;
const LOW_COPIES: usize = 4;
const LANE_SUMS: usize = 32 * 32;
/// Rows of the down projection that a cluster of a read takes: the kernels' `CLUSTER_ROWS`.
const CLUSTER_ROWS: usize = 8;
/// The warps of the blocks `norm_rows` sums a stream in: the kernels' `NORM_WARPS`.
const NORM_WARPS: usize = THREADS as usize / 32;

impl ReadShape {
    /// The shape of reads through `by` of `copies` streams of `dim` values, where the down
    /// projection holds rows of a type.
    fn through(by: Projections, dim: usize, copies: usize) -> Option<Self> {
        Some(Self {
            down: by.down.kind()?,
            copies,
            dim,
            rank: by.up.cols(),
            apart: by.inject.is_some(),
        })
    }

    /// Whether the blocks multiply floats as they are, else int8 levels.
    const fn floats(self) -> bool {
        matches!(self.down, WeightType::BF16 | WeightType::HC8)
    }

    /// Warps of a block of the persistent read that work: the kernel's `persist_warps`, or with
    /// floats `FloatRead`'s `WARPS`.
    const fn warps(self) -> usize {
        let each = if self.floats() { 4 } else { self.rank / 64 };
        self.copies * each
    }

    /// The threads of a block of the persistent read, with the warp that waits at the grid's
    /// barriers: the kernel's `persist_threads`.
    fn threads(self) -> u32 {
        u32::try_from(32 * self.warps() + 32).expect("threads fit in u32")
    }

    /// The blocks of the persistent read that wait at its barriers: enough for the `down_rows` rows
    /// of the down projection, the block's warps a step each or with floats a row a copy, for the 32
    /// columns of the mix each takes, and for each stream's warps of norm sums.
    fn blocks(self, down_rows: usize) -> usize {
        let rows = if self.floats() {
            self.copies
        } else {
            self.warps() / (self.copies * self.dim / DOWN_STEP)
        };
        (down_rows.div_ceil(rows))
            .max(self.dim / 32)
            .max(self.copies * NORM_WARPS)
    }

    /// Floats that a read of `tokens` tokens through `down_rows` rows of the down projection hands on between
    /// its steps: the norms' sums, behind them the parts of injections of their own, one for each block's 32
    /// columns, and last the copies of the projections.
    const fn sums(self, tokens: usize, down_rows: usize) -> usize {
        let parts = if self.apart { self.dim / 32 } else { 0 };
        tokens * (self.copies * (NORM_WARPS + parts) + PROJECTED_COPIES * down_rows)
    }

    /// Bytes of the streams of `tokens` tokens that a read hands on normed: their int8 rows with copies, or floats.
    const fn rows(self, tokens: usize) -> usize {
        let width = self.copies * self.dim;
        if self.floats() {
            tokens * width * size_of::<f32>()
        } else {
            ROW_COPIES * tokens * int8_row_bytes(width)
        }
    }

    /// Bytes that the blocks of a read by columns of `tokens` tokens send each other: the kernel's `ColumnRoom`, with
    /// the output that a read which `writes` one adds.
    fn column_room(self, tokens: usize, writes: bool) -> usize {
        let groups = self.rank / 32 + usize::from(!self.apart);
        let output = if writes { self.dim } else { 0 };
        let floats = tokens * (groups * LANE_SUMS + output);
        floats * size_of::<f32>() + LOW_COPIES * tokens * int8_row_bytes(self.rank)
    }
}

/// How the blocks of a persistent read share out its down projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sharing {
    /// A block multiplies all columns of its rows, with up to four tokens at a time.
    Rows,
    /// The same with two tokens at a time.
    RowsInTwos,
    /// A block multiplies its columns of half the rows, which it rounds itself.
    Columns,
}

/// A kernel that reads streams of `shape` in one launch.
#[derive(Clone, Copy, Debug)]
struct Persistent<'k> {
    function: &'k Function,
    shape: ReadShape,
    sharing: Sharing,
}

impl<'k> Persistent<'k> {
    /// The read by `function`, whose blocks share out rows.
    const fn by_rows(function: &'k Function, shape: ReadShape) -> Self {
        Self {
            function,
            shape,
            sharing: Sharing::Rows,
        }
    }

    /// The threads of a block, one of which waits at the grid's barriers.
    fn threads(self) -> u32 {
        match self.sharing {
            Sharing::Rows | Sharing::RowsInTwos => self.shape.threads(),
            Sharing::Columns => u32::try_from(32 * COLUMN_WARPS).expect("threads fit in u32"),
        }
    }

    /// The blocks that wait at the barriers with `down_rows` rows of the down projection.
    fn blocks(self, down_rows: usize) -> usize {
        match self.sharing {
            Sharing::Rows | Sharing::RowsInTwos => self.shape.blocks(down_rows),
            Sharing::Columns => COLUMN_BLOCKS.max(self.shape.dim / 32),
        }
    }

    /// Whether the kernel takes a down projection of `rows` rows: by columns the bottleneck's and the injections' alone.
    fn takes(self, rows: usize) -> bool {
        let ReadShape { rank, copies, .. } = self.shape;
        self.sharing != Sharing::Columns || rows <= rank + copies
    }

    /// The tokens it takes at a time, which kernels that multiply int8 rows are told.
    fn round(self) -> Option<TokenCount> {
        match self.sharing {
            Sharing::Rows => (!self.shape.floats()).then_some(PERSIST_ROUND),
            Sharing::RowsInTwos => Some(TWO_TOKENS),
            Sharing::Columns => None,
        }
    }

    /// Bytes of what the blocks norm, round and send each other for `tokens` tokens.
    fn room(self, tokens: usize, writes: bool) -> usize {
        match self.sharing {
            Sharing::Rows | Sharing::RowsInTwos => self.shape.rows(tokens),
            Sharing::Columns => self.shape.column_room(tokens, writes),
        }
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
pub struct Write<'w, O = &'w Slice<f32>> {
    pub out: O,
    pub projected: &'w Slice<f32>,
    pub rank: usize,
}

/// A few tokens' output of a block: summed, or a mixture of experts' in parts, which a write sums.
#[derive(Clone, Copy)]
pub enum BlockOutput<'w> {
    Summed(&'w Slice<f32>),
    Parts(MoeParts<'w>),
}

/// The streams of a read: as they are, or with the write that waits for the read, which adds it to them.
pub enum Source<'s> {
    Settled(&'s Slice<f32>),
    Writing(&'s mut Slice<f32>, Write<'s, BlockOutput<'s>>),
}

impl Source<'_> {
    /// The floats of the streams.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Settled(streams) => streams.len(),
            Self::Writing(streams, _) => streams.len(),
        }
    }
}

/// Many tokens' hyper reads: their mixes in the forms asked for, and their projections, whose values
/// past the bottleneck are the streams' injections.
pub struct ManyRead {
    pub mixed: Formed,
    pub projected: Buffer<f32>,
}

/// What a long pass reads each token's streams by.
struct LongRead<'r> {
    many: &'r ManyReads<Function>,
    /// A weight for each value of a token's streams.
    weight: &'r Slice<f32>,
    dim: usize,
    copies: usize,
    /// The values of the bottleneck.
    rank: usize,
    eps: f32,
}

impl LongRead<'_> {
    /// Room for the mixes of `tokens` tokens in at least `forms` but for int8 rows rounded rotated: in f16 alone or in
    /// f32 too.
    fn room(&self, gpu: &Gpu, tokens: usize, forms: Forms) -> Result<Formed, GpuError> {
        let written = match forms.plain() {
            _ if forms == Forms::HALVES => forms,
            true => Forms::FLOATS | Forms::HALVES | Forms::int8(Rounding::Plain),
            false => Forms::FLOATS | Forms::HALVES,
        };
        // SAFETY: the mixes write every row in each form.
        unsafe { Formed::unwritten(gpu, tokens, self.dim, written) }
    }
}

/// A shape the routed read has a kernel for: the read's, the router's experts and a token's picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RouteShape {
    read: ReadShape,
    experts: usize,
    used: usize,
}

/// The shape the routed read has kernels for, whatever type of down projection the reads have.
// TODO: one for Flash-Next: 512 experts to pick from in 80 mixing blocks of 256 threads.
const ROUTE_SHAPE: RouteShape = RouteShape {
    read: ReadShape {
        down: WeightType::Q8_0,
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

/// Tokens' hyper reads and their routes over the experts after them.
pub struct RoutedRead {
    pub read: HyperRead,
    pub route: Route,
}

/// A few tokens' output of a mixture of experts in its parts: their shared expert's output, ungated,
/// with what gates it, and their picked experts' outputs, weighted, a row each.
#[derive(Clone, Copy)]
pub struct MoeParts<'a> {
    pub shared: &'a Slice<f32>,
    pub gates: SharedGates<'a>,
    pub picked: &'a Slice<f32>,
}

/// What gates a few tokens' shared expert in a write of the experts' parts.
#[derive(Clone, Copy)]
pub enum SharedGates<'a> {
    /// A gate a token, from [`Kernels::shared_gates`].
    Made(&'a Slice<f32>),
    /// The tokens and the gate's weight, from which the write makes the gates itself.
    Of {
        x: &'a Slice<f32>,
        weight: &'a Slice<f32>,
    },
}

/// A write as the kernels take it that read the streams after it: the output or the shared expert's, the
/// gates and the picked experts' outputs of parts, and the injections; then the floats of a token's row
/// of injections, and the first of them that weighs a stream.
struct WriteArgs<'w> {
    rows: [Option<&'w Slice<f32>>; 4],
    sizes: [i32; 2],
}

impl<'w> WriteArgs<'w> {
    /// Those of `write` for the `copies` streams of `dim` values of `tokens` tokens.
    ///
    /// # Panics
    ///
    /// When the output or the injections are not of as many tokens, or the gates of parts not made.
    fn of(write: &Write<'w, BlockOutput<'w>>, tokens: usize, dim: usize, copies: usize) -> Self {
        let stride = write.rank + copies;
        assert_eq!(write.projected.len(), tokens * stride, "tokens' injections");
        let (out, gates, picked) = match write.out {
            BlockOutput::Summed(out) => (out, None, None),
            BlockOutput::Parts(parts) => {
                let SharedGates::Made(gates) = parts.gates else {
                    panic!("a read adds parts whose gates are made")
                };
                assert_eq!(gates.len(), tokens, "a gate a token");
                (parts.shared, Some(gates), Some(parts.picked))
            }
        };
        assert_eq!(out.len(), tokens * dim, "tokens' outputs");
        Self {
            rows: [Some(out), gates, picked, Some(write.projected)],
            sizes: [stride, write.rank].map(int),
        }
    }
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
        let alone = (!AttentionKernels::masks(ratio))
            .then(|| format!("attention over blocks of {ratio} rows"));
        gpu::tell_general(alone);
        Self::new(gpu)
    }

    /// The kernels, loaded onto `gpu`; each launch checks the sizes it is given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let functions = (gpu.backend().qwen4()).load(|entry| gpu.function(entry))?;
        let reads = (gpu.backend().reads().iter())
            .map(|(shape, up, reads)| {
                let load = |tokens| {
                    move |entry| match reads.shared {
                        Some(shared) => gpu.function_sharing(entry, shared(tokens)),
                        None => gpu.function(entry),
                    }
                };
                Ok((*shape, *up, reads.load(load(1), load(PERSIST_TOKENS))?))
            })
            .collect::<Result<_, GpuError>>()?;
        let write_reads = (gpu.backend().write_reads().iter())
            .map(|(shape, up, reads)| Ok((*shape, *up, reads.load(|entry| gpu.function(entry))?)))
            .collect::<Result<_, GpuError>>()?;
        let clustered = gpu.backend().clustered();
        let cluster_reads = (clustered.iter().flat_map(|kernels| kernels.stream_reads))
            .map(|(shape, up, reads)| {
                let load = |entry, shared| gpu.function_sharing(entry, shared);
                Ok((*shape, *up, reads.load(load)?))
            })
            .collect::<Result<_, GpuError>>()?;
        let many = (gpu.backend().many_reads().iter()).map(|many| {
            Ok(ManyReads {
                copies: many.copies,
                norm: many.norm.load(|entry| gpu.function(entry))?,
                write_norm: many.write_norm.load(|entry| gpu.function(entry))?,
                low: gpu.function(many.low)?,
                up_mix_half: gpu.function_sharing(many.up_mix_half, many.shared)?,
                up_mix: gpu.function_sharing(many.up_mix, many.shared)?,
                up_mix_rounded: gpu.function_sharing(many.up_mix_rounded, many.shared)?,
                rounds_with_rows: many.rounds_with_rows,
                shared: many.shared,
            })
        });
        Ok(Self {
            gpu,
            many: many.collect::<Result<_, GpuError>>()?,
            rows: RowKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
            attention: AttentionKernels::new(gpu)?,
            reads,
            write_reads,
            cluster_reads,
            functions,
            arrived: gpu.lasting_zeros(GAVE_UP + 1)?,
            injecting: gpu.lasting_zeros(1)?,
            unchecked: AtomicBool::new(false),
            gave_up: AtomicBool::new(false),
        })
    }

    /// Checks that the persistent reads so far ran to their end, once the host has waited for them.
    ///
    /// # Errors
    ///
    /// [`GpuError::GaveUp`] when blocks of one gave up waiting for the others; reads take the
    /// kernels of each step from then on. [`GpuError::Driver`] when the GPU cannot do the work.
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
        let choice = Choice::StreamMix {
            streams: int(copies).cast_unsigned(),
            columns: int(dim).cast_unsigned(),
        };
        let (tokens, both) = (normed.len() / (dim * copies), |_| true);
        (self.gpu).choose(choice, tokens, Way::StreamsAhead, both, |way| {
            self.hyper_mix_by(way, normed, gates, dim, copies, rows)
        })
    }

    /// [`Kernels::hyper_mix`] by the kernel for `way`.
    fn hyper_mix_by(
        &self,
        way: Way,
        normed: &Slice<f32>,
        gates: &Slice<f32>,
        dim: usize,
        copies: usize,
        rows: Option<&mut Slice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        assert_eq!(normed.len(), gates.len(), "a gate a value");
        let tokens = normed.len() / (dim * copies);
        let kernel = match way {
            Way::StreamsInTurn => &self.functions.hyper_mix,
            _ => &self.functions.hyper_mix_ahead,
        };
        // SAFETY: the kernel writes every value.
        let mut mixed = unsafe { self.gpu.unwritten::<f32>(tokens * dim) }?;
        let sizes = [dim, copies, tokens].map(int);
        let mut launch = self.gpu.launcher(kernel);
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
    fn read_up(&self, kind: Option<WeightType>) -> Option<&Function> {
        match kind? {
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
            | WeightType::Q2_0
            | WeightType::S8_K
            | WeightType::S6_K
            | WeightType::S3_K
            | WeightType::S2_E8P
            | WeightType::Q8_F32
            | WeightType::MXFP8
            | WeightType::HC8
            | WeightType::T4_K
            | WeightType::T5_K
            | WeightType::NVFP4 => None,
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
    /// `tokens` tokens through `by`: projections of types and a shape it has a kernel for, `down` in
    /// floats or one the GPU multiplies a token with in int8, injections of their own in bf16, and
    /// no more blocks to wait at the barriers than the GPU runs at once, as long as none gave up
    /// waiting.
    #[must_use]
    pub fn reads_persistent(
        &self,
        by: Projections,
        dim: usize,
        copies: usize,
        tokens: usize,
    ) -> bool {
        Reading::of(by, dim, copies, ReadWith::default())
            .is_some_and(|reading| self.reads_at_once(by, reading, tokens))
    }

    /// Whether the persistent kernel `read` reads streams through `by`, all its blocks at once.
    fn persists(&self, by: Projections, read: Persistent) -> bool {
        let rows = by.down.rows();
        !self.gave_up.load(Ordering::Relaxed)
            && self.multiplies(by, read.shape)
            && read.takes(rows)
            && read.blocks(rows) <= self.resident(read)
    }

    /// Whether the matrices of `by` are as large and of the types that a read of `shape` in few launches multiplies.
    fn multiplies(&self, by: Projections, shape: ReadShape) -> bool {
        let Projections { down, up, inject } = by;
        let (width, copies) = (shape.copies * shape.dim, shape.copies);
        let injects = |m: &GpuMatrix| {
            m.kind() == Some(WeightType::BF16) && (m.cols(), m.rows()) == (width, copies)
        };
        (shape.floats() || self.gpu.takes_int8(down, 1))
            && (down.cols(), up.rows()) == (width, width)
            && down.rows() >= shape.rank
            && inject.is_none_or(injects)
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
            let kinds: Vec<_> = matrices.iter().flatten().map(|m| m.format()).collect();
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
            let kinds: Vec<_> = matrices.iter().flatten().map(|m| m.format()).collect();
            format!("long prompts' reads of {copies} streams {dim} wide through {kinds:?} matrices")
        })
    }

    /// Many tokens' hyper reads in f16, with the bits of the kernels for each step, after the `write` into the
    /// streams where given, as [`Kernels::hyper_write`] adds it; the mixes at least in `forms`, but for int8 rows
    /// rounded rotated, which are made from the f32 there then is. All tokens go at once, or so many after another, as
    /// the GPU is quicker.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_many`] does not hold, or `weight` or the `write` is not the streams'.
    #[expect(clippy::too_many_arguments, reason = "the write, then a read's")]
    pub(crate) fn hyper_read_many(
        &self,
        streams: &mut Slice<f32>,
        write: Option<Write>,
        weight: &Slice<f32>,
        by: Projections,
        dim: usize,
        copies: usize,
        eps: f32,
        forms: Forms,
    ) -> Result<ManyRead, GpuError> {
        let (gpu, width, rank) = (self.gpu, copies * dim, by.up.cols());
        let tokens = streams.len() / width;
        assert!(self.reads_many(by, dim, copies, tokens), "a read in f16");
        assert_eq!(weight.len(), width, "a weight a value of the streams");
        if let Some(Write {
            out,
            projected,
            rank,
        }) = &write
        {
            assert_eq!(out.len(), tokens * dim, "an output a token");
            assert_eq!(
                projected.len(),
                tokens * (rank + copies),
                "injections a token"
            );
        }
        let read = LongRead {
            many: self.many_of(copies).expect("kernels for as many streams"),
            weight,
            dim,
            copies,
            rank,
            eps,
        };
        let choice = Choice::TokensOfARead {
            streams: int(copies).cast_unsigned(),
            columns: int(dim).cast_unsigned(),
        };
        let runs = |way: Way| way.at_once().is_none_or(|some| (some.0 as usize) < tokens);
        let begun = gpu.begin(choice, tokens, Way::AllTokens, runs)?;
        let at_once = (begun.way.at_once()).map_or(tokens, |some| some.0 as usize);

        let down: Vec<&GpuMatrix> = [Some(by.down), by.inject].into_iter().flatten().collect();
        let mut down = Stacked::new(&down);
        let rows = down.rows();
        // SAFETY: the products below write every value.
        let mut projected = unsafe { gpu.unwritten(tokens * rows) }?;
        let (mut up, mut mixed) = (None, None);
        for start in (0..tokens).step_by(at_once) {
            let of = start..tokens.min(start + at_once);
            let (normed, factors) = self.norm_in_half(&read, streams, write, &of)?;
            let out = projected.slice_mut(of.start * rows..of.end * rows);
            down.multiply(gpu, &normed, out)?;
            drop(normed);
            if of.end == tokens {
                down.let_go();
            }
            let its = projected.slice(of.start * rows..of.end * rows);
            let low = self.low_in_half(&read, &its, of.len())?;
            let up = match &up {
                Some(up) => up,
                None => &*up.insert(GpuMatrix::decoded(gpu, &[by.up], 1)?),
            };
            let mixed = match &mut mixed {
                Some(mixed) => mixed,
                None => mixed.insert(read.room(gpu, tokens, forms)?),
            };
            self.mix_in_half(&read, (up, &low), streams, &factors, (mixed, &of))?;
        }
        gpu.end(begun)?;
        let mixed = mixed.expect("a read of tokens");
        Ok(ManyRead { mixed, projected })
    }

    /// The mixes of the tokens `of` of a long `read` through `up` and their bottleneck `low`, whose streams' norms had
    /// the `factors`, into their rows of `mixed` in all its forms.
    fn mix_in_half(
        &self,
        read: &LongRead,
        (up, low): (&Slice<f16>, &Slice<f16>),
        streams: &Slice<f32>,
        factors: &Slice<f32>,
        (mixed, of): (&mut Formed, &Range<usize>),
    ) -> Result<(), GpuError> {
        let (gpu, many) = (self.gpu, read.many);
        let &LongRead {
            dim, copies, rank, ..
        } = read;
        let (tokens, width) = (of.len(), copies * dim);
        let plain = mixed.int8.find(Rounding::Plain).is_some();
        // The kernel stores 16 bytes at once, to which rows of an even count of groups are aligned.
        let rounds = |_| plain && dim.is_multiple_of(2 * INT8_GROUP);
        let begun = if many.rounds_with_rows && rounds(Way::RoundedWithRows) {
            Way::RoundedWithRows
        } else {
            Way::RoundedAfter
        };
        let choice = Choice::ReadOfMany {
            streams: int(copies).cast_unsigned(),
            columns: int(dim).cast_unsigned(),
        };
        let begun = gpu.begin(choice, tokens, begun, rounds)?;
        let values = of.start * dim..of.end * dim;
        let streams = streams.slice(of.start * width..of.end * width);
        let mut floats = (mixed.floats.as_mut()).map(|rows| rows.slice_mut(values.clone()));
        let mut halves = (mixed.halves.as_mut()).map(|rows| rows.slice_mut(values));
        let [plain, _] = mixed.int8.both_mut();
        let bytes = int8_row_bytes(dim);
        let mut rounded = plain.map(|rows| rows.slice_mut(of.start * bytes..of.end * bytes));
        let together = (begun.way == Way::RoundedWithRows).then_some(&many.up_mix_rounded);
        let mix = match together {
            Some(together) => together,
            None if floats.is_some() => &many.up_mix,
            None => &many.up_mix_half,
        };
        let sizes = [dim, rank, tokens].map(int);
        let mut launch = gpu.launcher(mix);
        launch.arg(up).arg(low).arg(&streams).arg(factors);
        launch.arg(read.weight);
        if let Some(floats) = &mut floats {
            launch.arg(floats);
        }
        launch.arg(halves.as_mut().expect("a long read's mixes in f16"));
        if together.is_some() {
            launch.arg(rounded.as_mut().expect("int8 rows to round with the mixes"));
        }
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
        drop(launch);
        if let (None, Some(rounded), Some(floats)) = (together, &mut rounded, &floats) {
            gpu.round_to_int8(Rounding::Plain, &floats.slice(..), dim, rounded)?;
        }
        gpu.end(begun)
    }

    /// The bottleneck of a long `read` of `tokens` tokens' streams, as [`Kernels::hyper_low`] makes it of `projected`,
    /// in f16.
    fn low_in_half(
        &self,
        read: &LongRead,
        projected: &View<f32>,
        tokens: usize,
    ) -> Result<Buffer<f16>, GpuError> {
        let rank = read.rank;
        assert!(rank.is_multiple_of(2), "pairs of values");
        // SAFETY: the kernel writes every value.
        let mut low = unsafe { self.gpu.unwritten::<f16>(tokens * rank) }?;
        let sizes = [rank, projected.len() / tokens, read.copies, tokens].map(int);
        let mut launch = self.gpu.launcher(&read.many.low);
        launch.arg(projected).arg(&mut low);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"hyper_low_half", 0, || {
            // SAFETY: a thread reads two values of `projected` and writes two of `low`.
            unsafe { launch.launch(spread(tokens * rank / 2)) }?;
            Ok(())
        })?;
        Ok(low)
    }

    /// The streams of the tokens `of` of a long `read`, after the `write` into them where given, normed by their
    /// parts of the weight in f16, and the factor of each one's norm.
    fn norm_in_half(
        &self,
        read: &LongRead,
        streams: &mut Slice<f32>,
        write: Option<Write>,
        of: &Range<usize>,
    ) -> Result<(Buffer<f16>, Buffer<f32>), GpuError> {
        let choice = Choice::HalfNorms {
            streams: int(read.copies).cast_unsigned(),
            columns: int(read.dim).cast_unsigned(),
            written: write.is_some(),
        };
        let both = |_| true;
        (self.gpu).choose(choice, of.len(), Way::WeightsFirst, both, |way| {
            self.norm_in_half_by(way, read, streams, write, of)
        })
    }

    /// [`Kernels::norm_in_half`] by the kernel for `way`.
    fn norm_in_half_by(
        &self,
        way: Way,
        read: &LongRead,
        streams: &mut Slice<f32>,
        write: Option<Write>,
        of: &Range<usize>,
    ) -> Result<(Buffer<f16>, Buffer<f32>), GpuError> {
        let &LongRead {
            many, dim, copies, ..
        } = read;
        let (gpu, rows, width) = (self.gpu, of.len() * copies, copies * dim);
        // SAFETY: the kernel writes every value of both.
        let (mut normed, mut factors) =
            unsafe { (gpu.unwritten(rows * dim)?, gpu.unwritten(rows)?) };
        let (kernels, name) = match write {
            Some(_) => (&many.write_norm, c"hyper_write_norm_half"),
            None => (&many.norm, c"hyper_norm_half"),
        };
        let kernel = match way {
            Way::WeightsAfter => &kernels.weights_after,
            _ => &kernels.weights_first,
        };
        let mut streams = streams.slice_mut(of.start * width..of.end * width);
        let stride = write.map_or(0, |write| write.rank + copies);
        let written = write.map(|Write { out, projected, .. }| {
            let out = out.slice(of.start * dim..of.end * dim);
            (out, projected.slice(of.start * stride..of.end * stride))
        });
        let mut launch = gpu.launcher(kernel);
        launch.arg(&mut streams);
        if let Some((out, projected)) = &written {
            launch.arg(out).arg(projected);
        }
        launch.arg(read.weight).arg(&mut normed).arg(&mut factors);
        let [dim, copies, stride] = [dim, copies, stride].map(int);
        let rank = int(write.map_or(0, |write| write.rank));
        launch.arg(&dim).arg(&copies);
        if write.is_some() {
            launch.arg(&stride).arg(&rank);
        }
        launch.arg(&read.eps);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).expect("rows fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(name, 0, || {
            // SAFETY: a block reads its stream, that copy's part of the weight, and its token's rows of the write,
            // and writes the stream, its row of `normed` and its factor.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(launch);
        Ok((normed, factors))
    }

    /// The kernels that read `shape` in one launch through an up projection of type `up`, where
    /// there are some.
    fn reads_through(&self, up: WeightType, shape: ReadShape) -> Option<&Reads<Function>> {
        let held = (self.reads.iter()).find(|(read, kind, _)| (*read, *kind) == (shape, up));
        held.map(|(.., reads)| reads)
    }

    /// The kernels that add a write to the streams of `shape` and read them in one launch, as
    /// [`Kernels::reads_through`].
    fn write_reads_through(
        &self,
        up: WeightType,
        shape: ReadShape,
    ) -> Option<&WriteReads<Function>> {
        let held = (self.write_reads.iter()).find(|(read, kind, _)| (*read, *kind) == (shape, up));
        held.map(|(.., reads)| reads)
    }

    /// Up to [`PERSIST_TOKENS`] tokens' hyper reads in one cooperative launch or in clusters, the bits of the kernels
    /// of each step, after the write that waits for the read as [`Kernels::hyper_write`] or
    /// [`Kernels::hyper_write_parts`] adds it, which goes as [`Kernels::begin_read`] began it in `way`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_persistent`] refuses the projections and tokens, or for a write no kernel adds
    /// it, `norm` is not a weight a value of `streams`, `rows` not the mixes' int8 rows, or the write not of
    /// the streams' tokens.
    #[expect(
        clippy::too_many_arguments,
        reason = "the streams' shape, weights and outputs"
    )]
    pub fn hyper_read_persistent(
        &self,
        streams: Source,
        norm: &Slice<f32>,
        by: Projections,
        dim: usize,
        copies: usize,
        eps: f32,
        rows: Option<&mut Slice<u8>>,
        way: Way,
    ) -> Result<HyperRead, GpuError> {
        let tokens = streams.len() / (copies * dim);
        let write = match &streams {
            Source::Settled(_) => None,
            Source::Writing(_, write) => Some(match write.out {
                BlockOutput::Summed(_) => Written::Summed,
                BlockOutput::Parts(parts) => Written::Parts(parts.picked.len() / (tokens * dim)),
            }),
        };
        let with = ReadWith {
            write,
            router: None,
        };
        let reading = Reading::of(by, dim, copies, with).expect("projections in rows");
        if way == Way::InCluster {
            let read = self
                .in_clusters(reading)
                .expect("kernels for the shape and types");
            return self.read_in_clusters(read, reading.shape, streams, norm, by, eps, rows);
        }
        let read = ways::sharing(way).and_then(|sharing| self.at_once(reading, tokens, sharing));
        let read = read.expect("a kernel for the shape, types and tokens");
        self.read_by(read, streams, norm, by, eps, rows)
    }

    /// [`Kernels::hyper_read_persistent`] by the kernel `read`.
    fn read_by(
        &self,
        read: Persistent,
        streams: Source,
        norm: &Slice<f32>,
        by: Projections,
        eps: f32,
        mut rows: Option<&mut Slice<u8>>,
    ) -> Result<HyperRead, GpuError> {
        assert!(self.persists(by, read), "blocks that all run at once");
        let (Projections { down, up, inject }, shape) = (by, read.shape);
        let ReadShape { copies, dim, .. } = shape;
        let (width, down_rows) = (copies * dim, down.rows());
        assert_eq!(norm.len(), width, "a weight a value");
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let tokens = streams.len() / width;
        let write = match &streams {
            Source::Settled(_) => None,
            Source::Writing(_, write) => Some(*write),
        };
        let write = write.map(|write| WriteArgs::of(&write, tokens, dim, copies));
        if let Some(rows) = rows.as_deref_mut() {
            int8_rows(rows, tokens * dim, dim);
        }
        let blocks = read.blocks(down_rows);
        // SAFETY: the kernel writes each value before it reads it.
        let (mut mixed, mut projected, mut room, mut sums, mut injected) = unsafe {
            (
                self.gpu.unwritten::<f32>(tokens * dim)?,
                self.gpu.unwritten::<f32>(tokens * down_rows)?,
                (self.gpu).unwritten::<u8>(read.room(tokens, write.is_some()))?,
                self.gpu.unwritten::<f32>(shape.sums(tokens, down_rows))?,
                (inject.map(|_| self.gpu.unwritten::<f32>(tokens * copies))).transpose()?,
            )
        };
        let weights = [down.bytes(), up.bytes()];
        let inject = inject.map(GpuMatrix::bytes);
        let sizes = [down_rows, blocks].map(int);
        let (count, round) = (int(tokens), read.round().map(|round| int(round.0 as usize)));
        let shared = (up.kind()).and_then(|up| self.reads_through(up, shape)?.shared);
        let config = self.cooperative(read, shared.map_or(0, |shared| shared(tokens)));
        let bytes = weights.iter().chain(&inject).map(View::len).sum();
        let mut launch = self.gpu.launcher(read.function);
        match streams {
            Source::Settled(streams) => launch.arg(streams),
            Source::Writing(streams, _) => launch.arg(streams),
        };
        launch.arg(norm).arg(&weights[0]).arg(&weights[1]);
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
        launch.arg(&mut room).arg(&mut sums).arg(&*self.arrived);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&eps).arg(&count);
        if let Some(round) = &round {
            launch.arg(round);
        }
        if let Some(write) = &write {
            for rows in write.rows {
                match rows {
                    Some(rows) => launch.arg(rows),
                    None => launch.arg(&null),
                };
            }
            for size in &write.sizes {
                launch.arg(size);
            }
        }
        self.gpu.timed(c"hyper_read_persistent", bytes, || {
            // SAFETY: the blocks read the streams, the write, the weights and what the blocks wrote
            // before the barrier they passed, and write the streams once all have read them; a
            // cooperative launch runs them all at once, as the barriers need.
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

    /// [`Kernels::hyper_read_persistent`] by the kernels `read` in two launches, the first with a cluster of blocks to
    /// every [`CLUSTER_ROWS`] rows of the down projection, or in floats to `copies` rows a block, and to as many tokens
    /// as the cluster has blocks.
    #[expect(
        clippy::too_many_arguments,
        reason = "the streams' shape, weights and outputs"
    )]
    fn read_in_clusters(
        &self,
        read: &ClusterReads<Function>,
        shape: ReadShape,
        streams: Source,
        norm: &Slice<f32>,
        by: Projections,
        eps: f32,
        mut rows: Option<&mut Slice<u8>>,
    ) -> Result<HyperRead, GpuError> {
        assert!(self.multiplies(by, shape), "matrices of the read's shape");
        let ReadShape { copies, dim, .. } = shape;
        let (width, down_rows) = (copies * dim, by.down.rows());
        assert_eq!(norm.len(), width, "a weight a value");
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let tokens = streams.len() / width;
        assert!((1..=PERSIST_TOKENS).contains(&tokens), "a few tokens");
        if let Some(rows) = rows.as_deref_mut() {
            int8_rows(rows, tokens * dim, dim);
        }
        let write = match &streams {
            Source::Settled(_) => None,
            Source::Writing(_, write) => Some(*write),
        };
        let write = write.map(|write| WriteArgs::of(&write, tokens, dim, copies));
        let (written, write_sizes) = write.map_or(([None; 4], [0; 2]), |w| (w.rows, w.sizes));
        // SAFETY: the kernels write each value before they read it.
        let (mut projected, mut factors, mut mixed, mut injections) = unsafe {
            // The injections, and their parts, one of each block of the mix.
            let injections = by.inject.map(|_| {
                let injected = self.gpu.unwritten::<f32>(tokens * copies)?;
                let parts = self.gpu.unwritten::<f32>(tokens * copies * (dim / 32))?;
                Ok::<_, GpuError>((injected, parts))
            });
            (
                self.gpu.unwritten::<f32>(tokens * down_rows)?,
                self.gpu.unwritten::<f32>(tokens * copies)?,
                self.gpu.unwritten::<f32>(tokens * dim)?,
                injections.transpose()?,
            )
        };
        let weights = [by.down.bytes(), by.up.bytes()];
        let inject = by.inject.map(GpuMatrix::bytes);
        let [rows_in, tokens_in] = [down_rows, tokens].map(int);
        let null: u64 = 0;
        let count = |n: usize| u32::try_from(n).expect("a launch's sizes fit in u32");

        let blocks = self.gpu.cluster(count(copies));
        let mut launch = self.gpu.clustered_launcher(&read.down, blocks);
        match &streams {
            Source::Settled(streams) => launch.arg(*streams),
            Source::Writing(streams, _) => launch.arg(&**streams),
        };
        launch.arg(norm).arg(&weights[0]);
        launch.arg(&mut projected).arg(&mut factors);
        launch.arg(&rows_in).arg(&eps).arg(&tokens_in);
        for rows in written {
            match rows {
                Some(rows) => launch.arg(rows),
                None => launch.arg(&null),
            };
        }
        for size in &write_sizes {
            launch.arg(size);
        }
        let (rows_each, threads) = if shape.floats() {
            (copies * blocks as usize, 32 * shape.warps())
        } else {
            (CLUSTER_ROWS, CLUSTER_ROWS * dim / 64)
        };
        let row_groups = count(down_rows.div_ceil(rows_each));
        let config = LaunchConfig {
            grid_dim: (blocks, row_groups, count(tokens).div_ceil(blocks)),
            block_dim: (count(threads), 1, 1),
            shared_mem_bytes: read.shared,
        };
        let bytes = weights[0].len();
        self.gpu.timed(c"hyper_down_in_cluster", bytes, || {
            // SAFETY: a cluster reads its tokens' streams and write and its rows of the matrix, and writes these rows'
            // products, and those of the first rows the tokens' factors.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;

        let mut launch = self.gpu.launcher(&read.mix);
        match streams {
            Source::Settled(streams) => launch.arg(streams),
            Source::Writing(streams, _) => launch.arg(streams),
        };
        launch.arg(norm).arg(&weights[1]);
        match &inject {
            Some(inject) => launch.arg(inject),
            None => launch.arg(&null),
        };
        launch.arg(&projected).arg(&factors).arg(&mut mixed);
        match rows {
            Some(rows) => launch.arg(rows),
            None => launch.arg(&null),
        };
        match &mut injections {
            Some((injected, parts)) => {
                launch.arg(injected).arg(parts).arg(&*self.injecting);
            }
            None => {
                launch.arg(&null).arg(&null).arg(&null);
            }
        }
        launch.arg(&rows_in).arg(&tokens_in);
        for rows in written {
            match rows {
                Some(rows) => launch.arg(rows),
                None => launch.arg(&null),
            };
        }
        for size in &write_sizes {
            launch.arg(size);
        }
        let config = LaunchConfig {
            grid_dim: (count(dim / 32), 1, 1),
            block_dim: (count(32 * shape.warps()), 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = weights[1].len() + inject.as_ref().map_or(0, View::len);
        self.gpu.timed(c"hyper_mix_few", bytes, || {
            // SAFETY: a block reads its columns' rows of the matrix and the tokens' projections and factors, and adds
            // the write to its columns of the streams, which it alone reads then, and writes those of the mixes and
            // its parts of the injections, which the last block reads once all have counted themselves.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(HyperRead {
            mixed,
            projected,
            injected: injections.map(|(injected, _)| injected),
        })
    }

    /// Whether [`Kernels::hyper_read_routed`] takes the read of `tokens` tokens through `by` and a
    /// `router` of `used` picks.
    #[must_use]
    pub fn routes_in_read(
        &self,
        by: Projections,
        router: &GpuMatrix,
        dim: usize,
        copies: usize,
        tokens: usize,
        used: usize,
    ) -> bool {
        let Some(read) = ReadShape::through(by, dim, copies) else {
            return false;
        };
        let shape = RouteShape {
            read,
            experts: router.rows(),
            used,
        };
        self.reads_persistent(by, dim, copies, tokens)
            && router.cols() == dim
            && (self.routed_read(by.up.kind(), router.kind(), tokens, shape))
                .is_some_and(|read| read.blocks(by.down.rows()) <= self.resident(read))
    }

    /// Blocks of the persistent kernel `read` the GPU runs at once.
    fn resident(&self, read: Persistent) -> usize {
        self.gpu.blocks_at_once(read.function, read.threads()) as usize
    }

    /// The launch of the persistent kernel `read` in as many blocks as the GPU runs at once, each with
    /// `shared` bytes of shared memory beside what the kernel declares.
    fn cooperative(&self, read: Persistent, shared: u32) -> LaunchConfig {
        let threads = read.threads();
        LaunchConfig {
            grid_dim: (self.gpu.blocks_at_once(read.function, threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: shared,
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
        let (dim, experts, kind) = (router.cols(), router.rows(), router.format());
        let begins = Reading::of(by, dim, copies, ReadWith::default())
            .is_some_and(|reading| self.begun_way(by, reading, 1) != Way::Apart);
        let apart = begins && !self.routes_in_read(by, router, dim, copies, 1, used);
        apart.then(|| format!("routes to {used} of {experts} experts by {kind:?}"))
    }

    /// The routed read's kernel for `tokens` tokens of `shape` through an up projection of type `up`
    /// and a router of type `router`, where it has one.
    fn routed_read(
        &self,
        up: Option<WeightType>,
        router: Option<WeightType>,
        tokens: usize,
        shape: RouteShape,
    ) -> Option<Persistent<'_>> {
        let reads = self.reads_through(up?, shape.read)?;
        (reads.routed.as_ref()?.by(router?, TokenCount::of(tokens)))
            .filter(|_| (shape.experts, shape.used) == (ROUTE_SHAPE.experts, ROUTE_SHAPE.used))
            .map(|function| Persistent::by_rows(function, shape.read))
    }

    /// Tokens' persistent read, then the bits of their mixes' products with `router` and their routes.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::routes_in_read`] refuses the matrices or the tokens, `norm` is not a weight a value
    /// of each token's `streams`, `bias` not a value an expert, or `rows` not the mixes' int8 rows.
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
        let (copies, tokens) = (norm.len() / dim, streams.len() / norm.len());
        assert!(
            self.routes_in_read(by, router, dim, copies, tokens, used),
            "a shape, type and count of tokens the blocks read and route"
        );
        assert_eq!(tokens * norm.len(), streams.len(), "a weight a value");
        assert_eq!(bias.len(), router.rows(), "a bias an expert");
        let Projections { down, up, .. } = by;
        let down_rows = down.rows();
        let shape = RouteShape {
            read: ReadShape::through(by, dim, copies).expect("a down projection in rows"),
            experts: router.rows(),
            used,
        };
        let read = (self.routed_read(up.kind(), router.kind(), tokens, shape))
            .expect("a kernel for the shape routes_in_read takes");
        let blocks = read.blocks(down_rows);
        let row_bytes = shape.read.rows(tokens);
        // SAFETY: the kernel writes each value before it reads it.
        let (mut mixed, mut projected, mut x_row, mut sums, mut logits, mut ids, mut weights) = unsafe {
            (
                self.gpu.unwritten::<f32>(tokens * dim)?,
                self.gpu.unwritten::<f32>(tokens * down_rows)?,
                self.gpu.unwritten::<u8>(row_bytes)?,
                self.gpu
                    .unwritten::<f32>(shape.read.sums(tokens, down_rows))?,
                self.gpu.unwritten::<f32>(tokens * router.rows())?,
                self.gpu.unwritten::<u32>(tokens * used)?,
                self.gpu.unwritten::<f32>(tokens * used)?,
            )
        };
        let matrices = [down.bytes(), up.bytes(), router.bytes()];
        let sizes = [down_rows, blocks].map(int);
        let count = int(tokens);
        let mut launch = self.gpu.launcher(read.function);
        launch
            .arg(streams)
            .arg(norm)
            .arg(&matrices[0])
            .arg(&matrices[1]);
        launch.arg(&mut projected).arg(&mut mixed);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, tokens * dim, dim)),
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
        if tokens > 1 {
            launch.arg(&count);
        }
        let config = self.cooperative(read, 0);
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
    // TODO: have yas time the product and its write apart too: 24.5 us for 25.2 on an RTX 2080 Ti (Q5_K, 2,560 by 6,144).
    #[must_use]
    pub fn writes_out(&self, out: &GpuMatrix, copies: usize) -> bool {
        self.write_out(out.kind()).is_some() && self.gpu.takes_int8(out, 1) && copies <= MOST_COPIES
    }

    /// Names a single token's products with `out` added to `copies` streams where
    /// [`Kernels::writes_out`] refuses them.
    pub(crate) fn general_write(&self, out: &GpuMatrix, copies: usize) -> Option<String> {
        let kind = out.format();
        (!self.writes_out(out, copies)).then(|| format!("writes to the streams through {kind:?}"))
    }

    /// The kernel that reads an out projection of `kind`, where it has one.
    fn write_out(&self, kind: Option<WeightType>) -> Option<&Function> {
        match kind? {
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
            | WeightType::Q2_0
            | WeightType::S8_K
            | WeightType::S6_K
            | WeightType::S3_K
            | WeightType::S2_E8P
            | WeightType::Q8_F32
            | WeightType::MXFP8
            | WeightType::HC8
            | WeightType::T4_K
            | WeightType::T5_K
            | WeightType::NVFP4 => None,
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

    /// Whether [`Kernels::hyper_write_few_out`] adds the products of `tokens` tokens with `out` to their
    /// `copies` streams: a few that the GPU spreads the rows of `out` for.
    // TODO: a kernel for OpenCL, which spreads no rows, and one for the types with tables.
    #[must_use]
    pub fn writes_few_out(&self, out: &GpuMatrix, tokens: usize, copies: usize) -> bool {
        tokens > 1
            && copies <= MOST_COPIES
            && self.gpu.takes_int8(out, tokens)
            && self.gpu.spreads_to_streams(out, tokens).is_some()
    }

    /// [`Kernels::hyper_write_out`] for the few tokens of the int8 rows `x`, rounded as `out` takes them,
    /// with a row of `projected` each: the bits of their products and [`Kernels::hyper_write`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::writes_few_out`] refuses `out`, or `x` and `streams` are not of the tokens of
    /// `projected`.
    pub fn hyper_write_few_out(
        &self,
        streams: &mut Slice<f32>,
        out: &GpuMatrix,
        x: &Slice<u8>,
        projected: &Slice<f32>,
        rank: usize,
        copies: usize,
    ) -> Result<(), GpuError> {
        let (rows, cols) = (out.rows(), out.cols());
        let tokens = projected.len() / (rank + copies);
        assert!(
            self.writes_few_out(out, tokens, copies),
            "a type, tokens and copies a launch writes"
        );
        assert_eq!(
            x.len(),
            tokens * int8_row_bytes(cols),
            "an int8 row a token"
        );
        assert_eq!(streams.len(), tokens * copies * rows, "a stream a copy");
        let shared = (self.gpu.spreads_to_streams(out, tokens)).expect("checked above");
        let weights = out.bytes();
        let sizes = [rows, cols, copies, rank, tokens].map(int);
        (self.gpu).in_one_row_blocks(out, (rows, shared), tokens, |way, config| {
            let kernel = self.gpu.streams_spread(out, tokens, way)?;
            let mut launch = self.gpu.launcher(&kernel.function);
            launch.arg(streams).arg(&weights).arg(x).arg(projected);
            for size in &sizes {
                launch.arg(size);
            }
            self.gpu.timed(kernel.name, weights.len(), || {
                // SAFETY: a warp reads its row of `out`, the tokens' int8 rows and injections, and adds to
                // its row of each token's streams.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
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
        let tokens = projected.len() / (rank + copies);
        assert!(tokens > 0, "a token to write");
        let dim = parts.shared.len() / tokens;
        assert!(
            streams.len() == tokens * copies * dim
                && parts.shared.len() == tokens * dim
                && parts.picked.len().is_multiple_of(tokens * dim)
                && projected.len() == tokens * (rank + copies),
            "each token's parts"
        );
        let (count, width) = (parts.picked.len() / (tokens * dim), dim);
        let [count, dim, copies, rank] = [count, dim, copies, rank].map(int);
        let n = streams.len() / tokens;
        let (function, name) = match parts.gates {
            SharedGates::Made(_) => (&self.functions.hyper_write_parts, c"hyper_write_parts"),
            SharedGates::Of { .. } => (
                &self.functions.hyper_write_parts_gating,
                c"hyper_write_parts_gating",
            ),
        };
        let mut launch = self.gpu.launcher(function);
        launch.arg(streams).arg(parts.shared);
        match parts.gates {
            SharedGates::Made(gates) => {
                assert_eq!(gates.len(), tokens, "a gate a token");
                launch.arg(gates)
            }
            SharedGates::Of { x, weight } => {
                assert_eq!(
                    [x.len(), weight.len()],
                    [tokens * width, width],
                    "a weight a value of a token"
                );
                launch.arg(x).arg(weight)
            }
        };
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
        self.gpu.timed(name, 0, || {
            // SAFETY: a thread reads its token's parts and adds to one value of its streams.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The gate of each token's shared expert: the sigmoid of its row of `x` dotted with `weight`, as
    /// [`Kernels::add_gated`] sums it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows as wide as `weight`.
    pub fn shared_gates(
        &self,
        x: &Slice<f32>,
        weight: &Slice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let dim = weight.len();
        assert!(x.len().is_multiple_of(dim), "whole tokens");
        let tokens = x.len() / dim;
        // SAFETY: the kernel writes each token's gate.
        let mut gates = unsafe { self.gpu.unwritten::<f32>(tokens) }?;
        let width = int(dim);
        let mut launch = self.gpu.launcher(&self.functions.shared_gates);
        launch.arg(x).arg(weight).arg(&mut gates).arg(&width);
        self.gpu.timed(c"shared_gates", 0, || {
            // SAFETY: a block reads its token's row and writes its gate.
            unsafe { launch.launch(blocks((tokens, 1))) }?;
            Ok(())
        })?;
        Ok(gates)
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
