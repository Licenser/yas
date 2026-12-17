//! Qwen4's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::backend::Qwen4;
use crate::gpu::{self, Buffer, Gpu, GpuError, GpuMatrix, int8_row_bytes};
use crate::index::IndexKernels;
use crate::quant::WeightType;
use crate::qwen4::config::Config;
use crate::rows::{RowKernels, THREADS, int, spread};
use crate::tokens::TokenId;
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, DeviceRepr, LaunchConfig, PushKernelArg};
use half::f16;

/// The head width `attend_groups` takes, and the query heads that share a key head.
const GROUP_DIM: usize = 256;
const GROUP: usize = 8;

/// The widest head `prepare_heads` takes, and the most rows `ple_history` keeps.
const MOST_HEAD: usize = 256;
const MOST_HELD: usize = 16;

/// The warps of a block of `attend_groups`, and the tokens and keys it takes at a time: a warp's
/// rows of the products are two tokens' query heads.
const GROUP_WARPS: usize = 4;
const GROUP_TOKENS: usize = 2 * GROUP_WARPS;
pub(crate) const GROUP_KEYS: usize = 32;

/// Rows a bit of a [`Mask`] stands for: a byte covers a tile of [`GROUP_KEYS`] rows.
pub(crate) const MASK_BLOCK: usize = GROUP_KEYS / 8;

/// The rows each token attends over, a bit for [`MASK_BLOCK`] of them: a byte a tile of
/// [`GROUP_KEYS`] rows and token, `stride` tokens a tile.
#[derive(Debug)]
pub struct Mask {
    pub(crate) bytes: Buffer<u8>,
    /// The tokens, rounded up to whole blocks of [`GROUP_TOKENS`].
    pub(crate) stride: usize,
}

/// The blocks of rows the tokens of a pass attend over where they see more blocks than they pick,
/// beside their unfinished ones.
#[derive(Debug)]
pub enum Picks<'a> {
    /// Each token's blocks, as bits.
    Mask(&'a Mask),
    /// A single token's blocks of `ratio` rows in key order, as many as `list` holds, gathered.
    Blocks {
        list: CudaView<'a, u32>,
        ratio: usize,
    },
}

/// Shared memory of a block of `attend_groups`: its tokens' queries, a tile of keys and one of
/// values.
const GROUP_BYTES: u32 = (8 * 8 + 2 * 32) * 256 * 2;
const _: () = assert!(
    GROUP_BYTES as usize == (GROUP * GROUP_TOKENS + 2 * GROUP_KEYS) * GROUP_DIM * size_of::<f16>()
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
    pub norm: Option<&'w CudaSlice<f32>>,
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
    functions: Qwen4<CudaFunction>,
    /// The persistent read's barrier count, left as the next launch reads it, a word its warming
    /// blocks may write, and the routed read's count of blocks done, which its last block resets.
    arrived: Buffer<u32>,
}

/// A row's likeliest token and its chance: its share of the softmax over the row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Likeliest {
    pub token: TokenId,
    pub chance: f32,
}

/// Logits a block of `likeliest` takes at least, and the most blocks a row spreads over.
const LIKELIEST_SPAN: usize = 4096;
const LIKELIEST_BLOCKS: usize = 84;

/// The blocks a norm of few rows spreads its rows over.
const SPREAD_BLOCKS: usize = 64;

/// The most copies of the streams a single token's read or write in one launch takes, and threads
/// a block of `hyper_read_up` takes: the kernels' `MOST_COPIES` and `READ_UP_THREADS`.
const MOST_COPIES: usize = 8;
const READ_UP_THREADS: usize = 512;

/// Warps of a block of `hyper_read_persistent` that work, and its threads with the warp that waits
/// at the grid's barriers: the kernel's `PERSIST_WARPS` and `PERSIST_THREADS`.
const PERSIST_WARPS: usize = 16;
const PERSIST_THREADS: usize = 32 * PERSIST_WARPS + 32;

/// Columns of the streams a warp's step of the persistent read's down projection takes, 64 a lane:
/// the kernel's `DOWN_STEP`.
const DOWN_STEP: usize = 2048;

/// Most tokens [`Kernels::hyper_read_persistent`] takes in a launch: the kernels' `PERSIST_TOKENS`.
pub const PERSIST_TOKENS: usize = 8;
/// The warps of the blocks `group_norm` sums a stream in: the kernels' `NORM_WARPS`.
const NORM_WARPS: usize = THREADS as usize / 32;

/// A shape of streams the persistent read has a kernel for: `copies` streams of `dim` values,
/// projected through a bottleneck of `rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadShape {
    copies: usize,
    dim: usize,
    rank: usize,
}

/// The shape the persistent read has kernels for.
const READ_SHAPE: ReadShape = ReadShape {
    copies: 4,
    dim: 2048,
    rank: 256,
};

/// A single token's hyper read: its mix, and its projection, whose values past the bottleneck are
/// the streams' injections.
pub struct HyperRead {
    pub mixed: Buffer<f32>,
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
    read: READ_SHAPE,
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

/// The blocks of the persistent read that wait at its barriers: enough for the rows of the down
/// projection, `PERSIST_WARPS` steps a block, for the 32 columns of the mix each takes, and for
/// each stream's warps of norm sums.
fn persistent_blocks(down_rows: usize, dim: usize, copies: usize) -> usize {
    let rows = PERSIST_WARPS / (copies * dim / DOWN_STEP);
    (down_rows.div_ceil(rows))
        .max(dim / 32)
        .max(copies * NORM_WARPS)
}

/// A single token's output of a mixture of experts in its parts: its shared expert's output,
/// ungated, with the token and the weight that gate it, and its picked experts' outputs, weighted,
/// a row each.
pub struct MoeParts<'a> {
    pub shared: &'a CudaSlice<f32>,
    pub x: &'a CudaSlice<f32>,
    pub gate: &'a CudaSlice<f32>,
    pub picked: &'a CudaSlice<f32>,
}

/// `rows`, checked to hold the int8 rows of `floats` values `cols` to a token, in whole groups.
fn int8_rows(rows: &mut CudaSlice<u8>, floats: usize, cols: usize) -> &mut CudaSlice<u8> {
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
            heads.head_dim == GROUP_DIM && heads.heads == GROUP * heads.kv_heads,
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
        Ok(Self {
            gpu,
            rows: RowKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
            functions,
            arrived: gpu.lasting_zeros(3)?,
        })
    }

    /// Each row of `n` floats of `x` scaled to a root mean square of one, then by its part of
    /// `weight`: rows take the parts of `weight`, `n` floats each, in turn. A token's rows, one to
    /// a part, also go to `rows` as one int8 row where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows or `weight` not whole parts, or `rows` not the tokens' int8 rows.
    pub fn group_norm(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        n: usize,
        eps: f32,
        rows: Option<&mut CudaSlice<u8>>,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(
            x.len().is_multiple_of(n) && weight.len().is_multiple_of(n),
            "whole rows"
        );
        // SAFETY: the kernel writes every row.
        let mut out = unsafe { self.gpu.unwritten::<f32>(x.len()) }?;
        let [width, groups] = [n, weight.len() / n].map(int);
        let mut launch = self.gpu.launcher(&self.functions.group_norm);
        launch
            .arg(x)
            .arg(weight)
            .arg(&mut out)
            .arg(&width)
            .arg(&groups)
            .arg(&eps);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(int8_rows(rows, x.len(), weight.len())),
            None => launch.arg(&null),
        };
        // Few rows spread over blocks, each summing its row; many take a block each, reading it once.
        let count = x.len() / n;
        let parts = (SPREAD_BLOCKS / count).clamp(1, n.div_ceil(THREADS as usize));
        self.gpu.timed(c"group_norm", 0, || {
            // SAFETY: a block reads one row and its part of `weight`, and writes its part of the row.
            unsafe { launch.launch(blocks((count, parts))) }?;
            Ok(())
        })?;
        Ok(out)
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
        projected: &CudaSlice<f32>,
        stride: usize,
        rank: usize,
        copies: usize,
        rows: Option<&mut CudaSlice<u8>>,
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
        normed: &CudaSlice<f32>,
        gates: &CudaSlice<f32>,
        dim: usize,
        copies: usize,
        rows: Option<&mut CudaSlice<u8>>,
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
    fn read_up(&self, kind: WeightType) -> Option<&CudaFunction> {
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
            | WeightType::MXFP4
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ3_S
            | WeightType::IQ2_S
            | WeightType::IQ4_NL => None,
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
        projected: &CudaSlice<f32>,
        up: &GpuMatrix,
        normed: &CudaSlice<f32>,
        dim: usize,
        copies: usize,
        rows: Option<&mut CudaSlice<u8>>,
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

    /// Whether [`Kernels::hyper_read_persistent`] reads a single token's `copies` streams of `dim`
    /// values through `down` and `up`: [`WeightType::Q8_0`] projections the GPU multiplies a token
    /// with in int8, of a shape it has a kernel for, and no more blocks to wait at the barriers
    /// than the GPU runs at once, one a multiprocessor.
    #[must_use]
    pub fn reads_persistent(
        &self,
        down: &GpuMatrix,
        up: &GpuMatrix,
        dim: usize,
        copies: usize,
    ) -> bool {
        let (width, rank) = (copies * dim, up.cols());
        let int8 = |m: &&GpuMatrix| m.kind() == WeightType::Q8_0 && self.gpu.takes_int8(m, 1);
        [down, up].iter().all(int8)
            && (down.cols(), up.rows()) == (width, width)
            && down.rows() >= rank
            && self
                .persistent_read(ReadShape { copies, dim, rank }, 1)
                .is_some()
            && persistent_blocks(down.rows(), dim, copies) <= self.gpu.multiprocessors() as usize
    }

    /// Names a single token's read of `copies` streams of `dim` values through `down` and `up`
    /// where [`Kernels::reads_persistent`] refuses it.
    pub(crate) fn general_read(
        &self,
        [down, up]: [&GpuMatrix; 2],
        dim: usize,
        copies: usize,
    ) -> Option<String> {
        (!self.reads_persistent(down, up, dim, copies)).then(|| {
            let (kinds, rank) = ([down.kind(), up.kind()], up.cols());
            format!("reads of {copies} streams {dim} wide through {kinds:?} matrices {rank} wide")
        })
    }

    /// The persistent read's kernel for `shape` and `tokens`, where it has one.
    fn persistent_read(&self, shape: ReadShape, tokens: usize) -> Option<&CudaFunction> {
        (shape == READ_SHAPE).then_some(if tokens == 1 {
            &self.functions.hyper_read_persistent_4_2048_256
        } else {
            &self.functions.hyper_read_persistent_4_2048_256_few
        })
    }

    /// Up to [`PERSIST_TOKENS`] tokens' hyper reads in one cooperative launch, the bits of
    /// [`Kernels::group_norm`], the down projection's product and [`Kernels::hyper_read_up`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Kernels::reads_persistent`] refuses the projections, `norm` is not a weight a value
    /// of `streams`, `streams` more tokens than [`PERSIST_TOKENS`], or `rows` not the mixes' int8
    /// rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "the streams' shape, weights and outputs"
    )]
    pub fn hyper_read_persistent(
        &self,
        streams: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        [down, up]: [&GpuMatrix; 2],
        dim: usize,
        copies: usize,
        eps: f32,
        mut rows: Option<&mut CudaSlice<u8>>,
    ) -> Result<HyperRead, GpuError> {
        assert!(
            self.reads_persistent(down, up, dim, copies),
            "a shape and type the blocks read"
        );
        let (width, rank, down_rows) = (copies * dim, up.cols(), down.rows());
        assert_eq!(norm.len(), width, "a weight a value");
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let tokens = streams.len() / width;
        assert!(tokens <= PERSIST_TOKENS, "tokens a launch takes");
        if let Some(rows) = rows.as_deref_mut() {
            int8_rows(rows, tokens * dim, dim);
        }
        let function = (self.persistent_read(ReadShape { copies, dim, rank }, tokens))
            .expect("a kernel for the shape reads_persistent takes");
        let blocks = persistent_blocks(down_rows, dim, copies);
        // SAFETY: the kernel writes each value before it reads it.
        let (mut mixed, mut projected, mut x_row, mut sums) = unsafe {
            (
                self.gpu.unwritten::<f32>(tokens * dim)?,
                self.gpu.unwritten::<f32>(tokens * down_rows)?,
                self.gpu.unwritten::<u8>(tokens * int8_row_bytes(width))?,
                self.gpu.unwritten::<f32>(tokens * copies * NORM_WARPS)?,
            )
        };
        let weights = [down.bytes(), up.bytes()];
        let sizes = [down_rows, blocks].map(int);
        let count = int(tokens);
        let config = LaunchConfig {
            grid_dim: (self.gpu.multiprocessors(), 1, 1),
            block_dim: (
                u32::try_from(PERSIST_THREADS).expect("threads fit in u32"),
                1,
                1,
            ),
            shared_mem_bytes: 0,
        };
        let bytes = weights.iter().map(CudaView::len).sum();
        let mut launch = self.gpu.launcher(function);
        launch
            .arg(streams)
            .arg(norm)
            .arg(&weights[0])
            .arg(&weights[1]);
        launch.arg(&mut projected).arg(&mut mixed);
        let null: u64 = 0;
        match rows {
            Some(rows) => launch.arg(rows),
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
        Ok(HyperRead { mixed, projected })
    }

    /// Whether [`Kernels::hyper_read_routed`] takes this read and an f32 `router` of `used` picks.
    #[must_use]
    pub fn routes_in_read(
        &self,
        down: &GpuMatrix,
        up: &GpuMatrix,
        router: &GpuMatrix,
        dim: usize,
        copies: usize,
        used: usize,
    ) -> bool {
        let shape = RouteShape {
            read: ReadShape {
                copies,
                dim,
                rank: up.cols(),
            },
            experts: router.rows(),
            used,
        };
        self.reads_persistent(down, up, dim, copies)
            && router.kind() == WeightType::F32
            && router.cols() == dim
            && self.routed_read(shape).is_some()
    }

    /// Names the route of `used` picks by `router` where [`Kernels::routes_in_read`] refuses it in
    /// a read of `copies` streams through `down` and `up` that is persistent.
    pub(crate) fn general_route(
        &self,
        [down, up]: [&GpuMatrix; 2],
        router: &GpuMatrix,
        copies: usize,
        used: usize,
    ) -> Option<String> {
        let (dim, experts, kind) = (router.cols(), router.rows(), router.kind());
        let apart = self.reads_persistent(down, up, dim, copies)
            && !self.routes_in_read(down, up, router, dim, copies, used);
        apart.then(|| format!("routes to {used} of {experts} experts by {kind:?}"))
    }

    /// The routed read's kernel for `shape`, where it has one.
    fn routed_read(&self, shape: RouteShape) -> Option<&CudaFunction> {
        (shape == ROUTE_SHAPE).then_some(&self.functions.hyper_read_routed_4_2048_256_256_8)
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
        streams: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        [down, up]: [&GpuMatrix; 2],
        router: &GpuMatrix,
        bias: &CudaSlice<f32>,
        used: usize,
        eps: f32,
        rows: Option<&mut CudaSlice<u8>>,
    ) -> Result<RoutedRead, GpuError> {
        let dim = router.cols();
        let copies = streams.len() / dim;
        assert!(
            self.routes_in_read(down, up, router, dim, copies, used),
            "a shape and type the blocks read and route"
        );
        assert_eq!(norm.len(), streams.len(), "a weight a value");
        assert_eq!(bias.len(), router.rows(), "a bias an expert");
        let (width, rank, down_rows) = (copies * dim, up.cols(), down.rows());
        let shape = RouteShape {
            read: ReadShape { copies, dim, rank },
            experts: router.rows(),
            used,
        };
        let function =
            (self.routed_read(shape)).expect("a kernel for the shape routes_in_read takes");
        let blocks = persistent_blocks(down_rows, dim, copies);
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
        let config = LaunchConfig {
            grid_dim: (self.gpu.multiprocessors(), 1, 1),
            block_dim: (
                u32::try_from(PERSIST_THREADS).expect("threads fit in u32"),
                1,
                1,
            ),
            shared_mem_bytes: 0,
        };
        let bytes = matrices.iter().map(CudaView::len).sum();
        self.gpu.timed(c"hyper_read_routed", bytes, || {
            // SAFETY: the blocks read what the blocks wrote before the barrier or ticket they
            // passed; a cooperative launch runs them all at once, as the barriers need.
            unsafe { launch.launch_cooperative(config) }?;
            Ok(())
        })?;
        Ok(RoutedRead {
            read: HyperRead { mixed, projected },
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
    fn write_out(&self, kind: WeightType) -> Option<&CudaFunction> {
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
            | WeightType::MXFP4
            | WeightType::IQ3_XXS
            | WeightType::IQ1_S
            | WeightType::IQ3_S
            | WeightType::IQ2_S
            | WeightType::IQ4_NL => None,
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
        streams: &mut CudaSlice<f32>,
        out: &GpuMatrix,
        x: &CudaSlice<u8>,
        projected: &CudaSlice<f32>,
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
        streams: &mut CudaSlice<f32>,
        out: &CudaSlice<f32>,
        projected: &CudaSlice<f32>,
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
        streams: &mut CudaSlice<f32>,
        parts: &MoeParts,
        projected: &CudaSlice<f32>,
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
        embedded: &CudaSlice<f32>,
        streams: &CudaView<f32>,
        [enorm, hnorm]: [&CudaSlice<f32>; 2],
        eps: f32,
        rows: Option<&mut CudaSlice<u8>>,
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

    /// Each of the `rows` rows' likeliest token, as the host's greedy pick, and its chance;
    /// none where no logit is finite.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `logits` is not `rows` whole rows.
    pub fn likeliest(
        &self,
        logits: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<Vec<Likeliest>, GpuError> {
        assert!(rows > 0 && logits.len().is_multiple_of(rows), "whole rows");
        let n = logits.len() / rows;
        let blocks = n.div_ceil(LIKELIEST_SPAN).min(LIKELIEST_BLOCKS);
        let mut best = self.gpu.zeroed::<u64>(rows)?;
        // SAFETY: each block writes its part's share.
        let mut shares = unsafe { self.gpu.unwritten::<f32>(rows * blocks) }?;
        let n_arg = int(n);
        let count = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (count(blocks), count(rows), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.gpu.launcher(&self.functions.likeliest);
        launch.arg(logits).arg(&n_arg).arg(&mut best);
        self.gpu
            .timed(c"likeliest", logits.len() * size_of::<f32>(), || {
                // SAFETY: a block reads its part of its row and raises its row's key.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        let mut launch = self.gpu.launcher(&self.functions.likeliest_shares);
        launch.arg(logits).arg(&n_arg).arg(&best).arg(&mut shares);
        self.gpu
            .timed(c"likeliest_shares", logits.len() * size_of::<f32>(), || {
                // SAFETY: a block reads its part of its row and its row's key, and writes its share.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        let keys = self.gpu.download(&best)?;
        let shares = self.gpu.download(&shares)?;
        // A key's low half is the complement of its index; a zero key stands for the first id.
        let likeliest = |(key, shares): (u64, &[f32])| {
            let sum: f32 = shares.iter().sum();
            let low = u32::try_from(key & u64::from(u32::MAX)).unwrap_or(u32::MAX);
            Likeliest {
                token: TokenId(if key == 0 { 0 } else { !low }),
                chance: if key == 0 || sum <= 0.0 {
                    0.0
                } else {
                    1.0 / sum
                },
            }
        };
        Ok(keys
            .into_iter()
            .zip(shares.chunks_exact(blocks))
            .map(likeliest)
            .collect())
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
        from: &CudaSlice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut CudaSlice<f16>,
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
        from: &CudaSlice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut CudaSlice<f32>,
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
        function: &CudaFunction,
        from: &CudaSlice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut CudaSlice<T>,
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
    /// the mean of its `ratio` rows of `raw`, `head_dim` f16 a row, prepared as `prepare` says for
    /// the block's first position.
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
        raw: &CudaSlice<f16>,
        prepare: Prepare,
        blocks: &mut CudaSlice<f32>,
        head_dim: usize,
        ratio: usize,
        first: usize,
        count: usize,
    ) -> Result<(), GpuError> {
        assert!(head_dim.is_multiple_of(32), "whole warps");
        let end = first + count;
        assert!(raw.len() >= end * ratio * head_dim, "the blocks' rows");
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
        picks: &CudaSlice<u32>,
        counts: &CudaSlice<i32>,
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
        let stride = tokens.next_multiple_of(GROUP_TOKENS);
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
    /// `gate_layout` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are not 256 wide and 8 to a key head, the rows end before the last token's, the
    /// mask is of other tokens or fewer rows, or blocks are picked for more than one token.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        queries: &CudaView<f16>,
        keys: &CudaSlice<f16>,
        values: &CudaSlice<f16>,
        gates: &CudaView<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        picked: Option<&Picks>,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = queries.len() / (gate_layout.heads * head_dim);
        // Splits of the rows fill the multiprocessors where the tokens' blocks alone leave some idle.
        let blocks = tokens.div_ceil(GROUP_TOKENS) * kv_heads;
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

    /// [`Self::attend`] with the rows split in parts of `part`, merged after, or whole.
    #[allow(clippy::too_many_arguments)]
    fn attend_split(
        &self,
        (queries, [keys, values]): (&CudaView<f16>, [&CudaSlice<f16>; 2]),
        gates: &CudaView<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        part: Option<usize>,
        picked: Option<&Picks>,
    ) -> Result<Buffer<f32>, GpuError> {
        let heads = gate_layout.heads;
        assert!(
            head_dim == GROUP_DIM && heads == GROUP * kv_heads,
            "heads of 256, 8 a key head"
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
        let mut out = unsafe { self.gpu.unwritten::<f32>(tokens * heads * head_dim) }?;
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
        let mut launch = self.gpu.launcher(&self.functions.attend_groups);
        launch.arg(queries).arg(keys).arg(values).arg(gates);
        launch.arg(&stride).arg(&offset).arg(&mut out);
        launch
            .arg(&heads_arg)
            .arg(&kv)
            .arg(&count)
            .arg(&start)
            .arg(&scale);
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
                dim(tokens.div_ceil(GROUP_TOKENS)),
                dim(kv_heads),
                dim(splits),
            ),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes: GROUP_BYTES,
        };
        self.gpu.timed(c"attend_groups", 0, || {
            // SAFETY: a block reads its tokens' queries and the rows they see, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = parts {
            let sizes = [stride, offset, heads_arg, splits_arg, part, start];
            self.merge_groups(&parts, gates, &mut out, sizes, tokens)?;
        }
        Ok(out)
    }

    /// Merges the `splits` parts of `part` rows `attend_groups` left in `parts` into `out`, gated
    /// by `gates`; `sizes` are the gates' stride and offset, the heads, the splits, the part and
    /// the start.
    fn merge_groups(
        &self,
        parts: &CudaSlice<f32>,
        gates: &CudaView<f32>,
        out: &mut CudaSlice<f32>,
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
            .arg(out);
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
        out: &mut CudaSlice<f32>,
        shared: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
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

    /// The per-layer embedding's gated values on each of a token's streams, and those normed for
    /// its convolution: `[gated, normed]`, each as wide as `streams`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the keys, streams and values are not rows of the same tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(
        &self,
        keys: &CudaSlice<f32>,
        streams: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        norms: [&CudaSlice<f32>; 3],
        copies: usize,
        eps: f32,
    ) -> Result<[Buffer<f32>; 2], GpuError> {
        let dim = norms[0].len() / copies;
        let tokens = streams.len() / (copies * dim);
        assert!(
            keys.len() == streams.len() && values.len() == tokens * dim,
            "rows a token"
        );
        // SAFETY: the kernel writes every value of both.
        let (mut gated, mut normed) = unsafe {
            (
                self.gpu.unwritten::<f32>(streams.len())?,
                self.gpu.unwritten::<f32>(streams.len())?,
            )
        };
        let [width, copies_] = [dim, copies].map(int);
        let mut launch = self.gpu.launcher(&self.functions.ple_gate);
        launch.arg(keys).arg(streams).arg(values);
        for norm in norms {
            launch.arg(norm);
        }
        launch
            .arg(&mut gated)
            .arg(&mut normed)
            .arg(&width)
            .arg(&copies_)
            .arg(&eps);
        self.gpu.timed(c"ple_gate", 0, || {
            // SAFETY: a block reads one stream of one token and writes its rows.
            unsafe { launch.launch(blocks((copies, tokens))) }?;
            Ok(())
        })?;
        Ok([gated, normed])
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
        streams: &mut CudaSlice<f32>,
        gated: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        history: &CudaSlice<f32>,
        weights: &CudaSlice<f16>,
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
        history: &mut CudaSlice<f32>,
        normed: &CudaView<f32>,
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
