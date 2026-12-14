//! DeepSeek-V4.1's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::gpu::{Architecture, Buffer, Gpu, GpuError, Modules, Tokens};
use crate::tokens::Position;
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtrMut, DeviceRepr,
    LaunchConfig, PushKernelArg, SyncOnDrop,
};
use half::f16;
use std::sync::{Arc, Mutex, PoisonError};

/// The kernels of `kernels/deepseek.cuh`, compiled from `kernels/<architecture>/deepseek.cu` by the
/// build script.
const DEEPSEEK: Modules = Modules {
    ampere: include_bytes!(concat!(env!("OUT_DIR"), "/ampere/deepseek.fatbin")),
    turing: include_bytes!(concat!(env!("OUT_DIR"), "/turing/deepseek.fatbin")),
};

/// The copies of a token's residual stream the kernels are written for.
pub const COPIES: usize = 4;

/// The coefficients of a token's hyper-connection: pre, post, then comb by source and target.
pub const COEFFICIENTS: usize = (2 + COPIES) * COPIES;

/// Threads of a block of the kernels that walk a token's floats.
pub(crate) const THREADS: u32 = 256;

/// The widest head [`Kernels::attend`] takes.
pub const MOST_DIMS: usize = 512;

/// Key rows a block of [`Kernels::attend`] takes of a token's when it splits them: in f32 a
/// token's result depends on these alone, never on how many tokens a chunk holds.
pub(crate) const PART_KEYS: usize = 64;

/// Most bytes of the parts one launch of [`Kernels::attend`] leaves before merging them.
pub(crate) const PARTS_BYTES: usize = 64 << 20;

/// The head width `attend_tiles` takes.
const TILE_DIMS: usize = 512;

/// Heads a block of `attend_tiles` takes.
const TILE_HEADS: usize = 32;

/// Shared memory of a block of `attend_tiles`: three tiles of keys, the softmax, and the maxima
/// by quarter of two tiles.
const TILE_BYTES: u32 = 3 * 32 * 512 * 2 + 32 * 32 * 2 + 4 * 32 * 4 + 32 * 4;

/// Most groups of heads `attend_tiles` writes apart.
const MOST_GROUPS: usize = 8;

/// Where `attend_tiles` writes the heads: the addresses of the rows of each group of `heads`
/// heads, of f16 where `half`, laid out as the kernel's `HeadGroups`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HeadGroups {
    at: [u64; MOST_GROUPS],
    heads: i32,
    half: i32,
}

// SAFETY: addresses, a count and a flag, which the kernel takes by value.
unsafe impl DeviceRepr for HeadGroups {}

impl HeadGroups {
    /// The rows at `addresses`, a group's each, `heads` heads of a token a row, of f16 where
    /// `half`.
    fn at(addresses: impl IntoIterator<Item = u64>, heads: usize, half: bool) -> Self {
        let mut out = Self {
            at: [0; MOST_GROUPS],
            heads: int(heads),
            half: i32::from(half),
        };
        for (at, address) in out.at.iter_mut().zip(addresses) {
            *at = address;
        }
        out
    }
}

/// Attention's outputs of a group of heads, a row a token: in f32, or in f16 for a product that
/// reads them so.
pub(crate) enum Attended {
    Floats(Buffer<f32>),
    Halves(Buffer<f16>),
}

impl Attended {
    /// Room for `len` outputs, in f16 where `halves`.
    ///
    /// # Safety
    ///
    /// The outputs are written before they are read.
    unsafe fn unwritten(gpu: &Gpu, len: usize, halves: bool) -> Result<Self, GpuError> {
        // SAFETY: the caller writes the outputs before reading them.
        Ok(unsafe {
            if halves {
                Self::Halves(gpu.unwritten(len)?)
            } else {
                Self::Floats(gpu.unwritten(len)?)
            }
        })
    }

    /// The outputs as a product takes them.
    pub(crate) fn tokens(&self) -> Tokens<'_> {
        match self {
            Self::Floats(floats) => Tokens::Floats(floats),
            Self::Halves(halves) => Tokens::Halves(halves),
        }
    }

    /// The outputs in f32.
    ///
    /// # Panics
    ///
    /// When they are in f16.
    pub(crate) fn into_floats(self) -> Buffer<f32> {
        match self {
            Self::Floats(floats) => floats,
            Self::Halves(_) => panic!("outputs in f32"),
        }
    }

    /// The stream that orders the work on the outputs.
    fn stream(&self) -> &Arc<CudaStream> {
        match self {
            Self::Floats(floats) => floats.stream(),
            Self::Halves(halves) => halves.stream(),
        }
    }

    /// The outputs' address, with the guard that records the work on `stream` that writes them
    /// once dropped.
    fn written<'a>(&'a mut self, stream: &'a CudaStream) -> (u64, SyncOnDrop<'a>) {
        match self {
            Self::Floats(floats) => floats.device_ptr_mut(stream),
            Self::Halves(halves) => halves.device_ptr_mut(stream),
        }
    }
}

/// The head width `index_tiles` takes.
const INDEX_TILE_DIMS: usize = 128;

/// Keys and tokens a block of `index_tiles` takes.
const INDEX_TILE_KEYS: usize = 256;
const INDEX_TILE_TOKENS: usize = 32;

/// How [`Kernels::attend_split`] splits its work: each token's keys into parts of `keys` rows,
/// and the tokens into launches of at most `tokens`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    pub keys: usize,
    pub tokens: usize,
}

impl Split {
    /// Parts of [`PART_KEYS`] keys, and as many tokens a launch as leave [`PARTS_BYTES`] of parts,
    /// for lists of `stride` rows and `heads` heads `dim` wide.
    pub(crate) fn of(stride: usize, heads: usize, dim: usize) -> Self {
        let most_parts = stride.div_ceil(PART_KEYS).max(1);
        let per_token = heads * most_parts * (dim + 2) * size_of::<f32>();
        Self {
            keys: PART_KEYS,
            tokens: (PARTS_BYTES / per_token).max(1),
        }
    }
}

/// DeepSeek-V4.1's kernels on `gpu`.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) hyper_post_parts: CudaFunction,
    pub(crate) hyper_finish: CudaFunction,
    pub(crate) engram_gate: CudaFunction,
    norm_rows: CudaFunction,
    rope_rows: CudaFunction,
    fp8_rows: CudaFunction,
    copy_columns: CudaFunction,
    attend_part: CudaFunction,
    attend_merge: CudaFunction,
    store_window: CudaFunction,
    gather_rows: CudaFunction,
    scatter_add_rows: CudaFunction,
    add_picks: CudaFunction,
    route: CudaFunction,
    activate: CudaFunction,
    add: CudaFunction,
    add_likeliest: CudaFunction,
    fp4_rows: CudaFunction,
    pool_groups: CudaFunction,
    index_scores: CudaFunction,
    index_pick: CudaFunction,
    candidate_pick: CudaFunction,
    block_best: CudaFunction,
    candidate_blocks: CudaFunction,
    key_lists: CudaFunction,
    halves: CudaFunction,
    /// The kernels on the tensor cores, where the GPU's module holds them and gives `attend_tiles`
    /// its shared memory.
    tiles: Option<Tiles>,
    /// A one for each token of the longest pass so far.
    ones: Mutex<Arc<Buffer<f32>>>,
}

/// The kernels on the tensor cores.
#[derive(Debug)]
struct Tiles {
    attend: CudaFunction,
    index: CudaFunction,
}

/// The index keys a run of tokens sees: each token those of the groups done by its own token.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// The first token's position.
    pub start: Position,
    pub tokens: usize,
    /// Tokens a group.
    pub ratio: usize,
    /// The index keys there are.
    pub keys: usize,
}

/// An indexer's query heads, and the scale of their weights.
#[derive(Clone, Copy, Debug)]
pub struct IndexHeads {
    pub count: usize,
    pub dim: usize,
    pub scale: f32,
}

/// The blocks of index keys each token may pick from, `keep` slots a token, of `block` keys each.
#[derive(Clone, Copy, Debug)]
pub struct Blocks<'b> {
    pub list: &'b CudaView<'b, u32>,
    pub counts: &'b CudaView<'b, i32>,
    pub keep: usize,
    pub block: usize,
}

/// Each token's picked compressed rows, `per_token` slots a token, and how many it holds.
#[derive(Clone, Copy, Debug)]
pub struct Picked<'p> {
    pub rows: &'p CudaSlice<u32>,
    pub counts: &'p CudaSlice<i32>,
    pub per_token: usize,
}

impl Seen {
    fn args(self) -> [i32; 4] {
        let start = i32::try_from(self.start.0).expect("positions fit in i32");
        [int(self.keys), int(self.tokens), start, int(self.ratio)]
    }
}

/// Which way [`Kernels::rope_rows`] turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Forward,
    Back,
}

/// Where a run of columns starts in rows of floats.
#[derive(Clone, Copy, Debug)]
pub struct Columns {
    /// Floats a row.
    pub width: usize,
    pub offset: usize,
}

/// A token's query heads, and the scale of their scores.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub count: usize,
    pub dim: usize,
    /// The trailing values of a head that are rotated by position.
    pub rope: usize,
    pub scale: f32,
}

/// The key rows a chunk's tokens attend to, numbered across the ring, then the chunk's own rows,
/// then the compressed rows; and the list of them each token reads.
#[derive(Clone, Copy, Debug)]
pub struct KeyRows<'k> {
    /// `window` slots of the keys of earlier tokens.
    pub ring: &'k CudaSlice<f32>,
    pub window: usize,
    /// The keys of the chunk's own tokens.
    pub chunk: &'k CudaSlice<f32>,
    pub compressed: Option<CompressedRows<'k>>,
    /// Per token, `stride` row numbers, of which it reads the first `counts[token]`.
    pub lists: &'k CudaSlice<u32>,
    pub counts: &'k CudaSlice<i32>,
    pub stride: usize,
}

/// Compressed key rows in the one form the kernels read them: f16 where attention runs on the
/// tensor cores, f32 where it does not.
#[derive(Clone, Copy, Debug)]
pub enum CompressedRows<'k> {
    Floats(&'k CudaSlice<f32>),
    Halves(&'k CudaSlice<u16>),
}

/// `n` as the kernels take sizes.
fn int(n: usize) -> i32 {
    i32::try_from(n).expect("sizes fit in i32")
}

/// A block of [`THREADS`] threads a token.
fn per_token(tokens: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Blocks of [`THREADS`] threads, enough for `threads` of them.
fn spread(threads: usize) -> LaunchConfig {
    let blocks = threads.div_ceil(THREADS as usize);
    LaunchConfig {
        grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl<'g> Kernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let module = gpu.module(&DEEPSEEK)?;
        let load = |name: &str| module.load_function(name);
        // Only the Ampere module holds the kernels on the tensor cores.
        let tiles = if gpu.architecture() == Architecture::Ampere {
            let attend = load("attend_tiles")?;
            let room = attend.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                TILE_BYTES.cast_signed(),
            );
            let index = load("index_tiles")?;
            room.is_ok().then_some(Tiles { attend, index })
        } else {
            None
        };
        Ok(Self {
            gpu,
            hyper_post_parts: load("hyper_post_parts")?,
            hyper_finish: load("hyper_finish")?,
            engram_gate: load("engram_gate")?,
            norm_rows: load("norm_rows")?,
            rope_rows: load("rope_rows")?,
            fp8_rows: load("fp8_rows")?,
            copy_columns: load("copy_columns")?,
            attend_part: load("attend_part")?,
            attend_merge: load("attend_merge")?,
            store_window: load("store_window")?,
            gather_rows: load("gather_rows")?,
            scatter_add_rows: load("scatter_add_rows")?,
            add_picks: load("add_picks")?,
            route: load("route")?,
            activate: load("activate")?,
            add: load("add")?,
            add_likeliest: load("add_likeliest")?,
            fp4_rows: load("fp4_rows")?,
            pool_groups: load("pool_groups")?,
            index_scores: load("index_scores")?,
            index_pick: load("index_pick")?,
            candidate_pick: load("candidate_pick")?,
            block_best: load("block_best")?,
            candidate_blocks: load("candidate_blocks")?,
            key_lists: load("key_lists")?,
            halves: load("halves")?,
            tiles,
            ones: Mutex::new(Arc::new(gpu.upload(&[1.0])?)),
        })
    }

    /// The weights of outputs taken whole: a one for each of at least `tokens` tokens, uploaded
    /// only for a pass longer than any before.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    pub fn ones(&self, tokens: usize) -> Result<Arc<Buffer<f32>>, GpuError> {
        let mut ones = self.ones.lock().unwrap_or_else(PoisonError::into_inner);
        if ones.len() < tokens {
            *ones = Arc::new(self.gpu.upload(&vec![1.0; tokens])?);
        }
        Ok(Arc::clone(&ones))
    }

    /// Scales each row of `x`, as wide as `weight`, to a root mean square of one, then by
    /// `weight`, in place, as `ops::rms_norm` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows.
    pub fn norm_rows(
        &self,
        x: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        let n = weight.len();
        let rows = x.len() / n;
        assert_eq!(x.len(), rows * n, "whole rows");
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).expect("rows fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let n = int(n);
        let mut launch = self.gpu.launcher(&self.norm_rows);
        launch.arg(x).arg(weight).arg(&n).arg(&eps);
        self.gpu.timed(c"norm_rows", 0, || {
            // SAFETY: a block reads and writes its row of `x` and reads `weight`, all `n` long.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Turns the last `rope` values of each head of each row of `x`, heads `head_dim` wide, by the
    /// row's rotation in `rotations`, as [`crate::deepseek41::rope::Rope::table`] lays them out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole heads of a rotation's rows.
    pub fn rope_rows(
        &self,
        x: &mut CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        head_dim: usize,
        rope: usize,
        turn: Turn,
    ) -> Result<(), GpuError> {
        let rows = rotations.len() / rope;
        let heads = x.len() / (rows * head_dim);
        assert_eq!(x.len(), rows * heads * head_dim, "whole heads a row");
        assert!(
            rope <= head_dim && rope.is_multiple_of(2),
            "pairs within a head"
        );
        let direction: f32 = match turn {
            Turn::Forward => 1.0,
            Turn::Back => -1.0,
        };
        let config = spread(rows * heads * rope / 2);
        let sizes = [rows, heads, head_dim, rope].map(int);
        let mut launch = self.gpu.launcher(&self.rope_rows);
        launch.arg(x).arg(rotations);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&direction);
        self.gpu.timed(c"rope_rows", 0, || {
            // SAFETY: a thread turns one pair within a head of `x` by one pair of `rotations`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Rounds each block of 32 floats of `x` to e4m3, as `rounding::fp8` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    pub fn fp8_rows(&self, x: &mut CudaSlice<f32>) -> Result<(), GpuError> {
        let n = x.len();
        assert!(n.is_multiple_of(32), "blocks of 32");
        let mut launch = self.gpu.launcher(&self.fp8_rows);
        launch.arg(x).arg(&n);
        self.gpu.timed(c"fp8_rows", 0, || {
            // SAFETY: a warp rounds one block of 32 floats of `x`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Rounds each block of 32 floats of `x` to e2m1 by a power of two, as `rounding::fp4` does;
    /// with `fine`, each block of 16 by an e4m3 scale, as `rounding::fp4_fine` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks of 32.
    pub fn fp4_rows(&self, x: &mut CudaSlice<f32>, fine: bool) -> Result<(), GpuError> {
        let n = x.len();
        assert!(n.is_multiple_of(32), "blocks of 32");
        let fine = i32::from(fine);
        let mut launch = self.gpu.launcher(&self.fp4_rows);
        launch.arg(x).arg(&n).arg(&fine);
        self.gpu.timed(c"fp4_rows", 0, || {
            // SAFETY: a warp rounds whole blocks of `x`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Each group of `ratio` rows of `keys`, `width` floats a row, pooled into one row, value by
    /// value, weighed by a softmax of the group's `scores` for that value.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When `keys` and `scores` differ in length or are not whole groups.
    pub fn pool_groups(
        &self,
        keys: &CudaView<f32>,
        scores: &CudaView<f32>,
        width: usize,
        ratio: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let groups = keys.len() / (width * ratio);
        assert!(
            keys.len() == groups * width * ratio && scores.len() == keys.len(),
            "whole groups"
        );
        // SAFETY: pool_groups writes each value, a thread each.
        let mut out = unsafe { self.gpu.unwritten(groups * width) }?;
        let sizes = [width, groups, ratio].map(int);
        let mut launch = self.gpu.launcher(&self.pool_groups);
        launch.arg(keys).arg(scores).arg(&mut out);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"pool_groups", 0, || {
            // SAFETY: a thread reads a value of each row of its group and writes it pooled.
            unsafe { launch.launch(spread(groups * width)) }?;
            Ok(())
        })?;
        Ok(out)
    }

    /// The score of each token's `queries` against each index key of `keys` it sees, a row of
    /// `seen.keys` scores a token: over its heads, each head's product with the key, below zero
    /// taken as zero, times the head's weight in `weights` times the heads' scale.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When heads are not whole blocks of 32, or the sizes pass what a launch takes.
    pub fn index_scores(
        &self,
        queries: &CudaView<f32>,
        weights: &CudaView<f32>,
        keys: &CudaSlice<f32>,
        heads: IndexHeads,
        seen: Seen,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(heads.dim.is_multiple_of(32), "heads of whole blocks of 32");
        // SAFETY: each score of a key its token sees, the scores read, is written below: a block
        // stops early only when none of its tokens sees its keys.
        let mut scores = unsafe { self.gpu.unwritten((seen.tokens * seen.keys).max(1)) }?;
        let [key_count, tokens, start, ratio] = seen.args();
        let stride = int(seen.keys);
        let (count, dim) = (int(heads.count), int(heads.dim));
        if let Some(tiles) = &self.tiles
            && heads.dim == INDEX_TILE_DIMS
        {
            let config = LaunchConfig {
                grid_dim: (
                    u32::try_from(seen.keys.div_ceil(INDEX_TILE_KEYS)).expect("blocks fit in u32"),
                    u32::try_from(seen.tokens.div_ceil(INDEX_TILE_TOKENS))
                        .expect("blocks fit in u32"),
                    1,
                ),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.gpu.launcher(&tiles.index);
            launch.arg(&mut scores).arg(&stride).arg(queries);
            launch.arg(weights).arg(keys).arg(&key_count);
            launch.arg(&tokens).arg(&count).arg(&heads.scale);
            launch.arg(&start).arg(&ratio);
            self.gpu.timed(c"index_tiles", 0, || {
                // SAFETY: a block reads its tokens' heads and weights and its keys, and writes
                // their scores within the tokens' rows.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
            return Ok(scores);
        }
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(seen.keys.div_ceil(64)).expect("blocks fit in u32"),
                u32::try_from(seen.tokens.div_ceil(64)).expect("blocks fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.gpu.launcher(&self.index_scores);
        launch
            .arg(&mut scores)
            .arg(&stride)
            .arg(queries)
            .arg(weights)
            .arg(keys);
        launch
            .arg(&key_count)
            .arg(&tokens)
            .arg(&count)
            .arg(&dim)
            .arg(&heads.scale);
        launch.arg(&start).arg(&ratio);
        self.gpu.timed(c"index_scores", 0, || {
            // SAFETY: a block reads its tokens' heads and weights and its keys, and writes their
            // scores within the tokens' rows.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(scores)
    }

    /// The `k` index keys with the highest `scores` that each token sees, in key order, into its
    /// `k` slots of `picks`, and how many into `counts`; among the rows of its `blocks` alone,
    /// when given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn index_pick(
        &self,
        scores: &CudaSlice<f32>,
        seen: Seen,
        blocks: Option<Blocks>,
        k: usize,
        picks: &mut CudaViewMut<u32>,
        counts: &mut CudaViewMut<i32>,
    ) -> Result<(), GpuError> {
        let [key_count, _, start, ratio] = seen.args();
        let (stride, k) = (int(seen.keys), int(k));
        let config = per_token(seen.tokens);
        let function = if blocks.is_some() {
            &self.candidate_pick
        } else {
            &self.index_pick
        };
        let mut launch = self.gpu.launcher(function);
        launch.arg(scores).arg(&stride);
        let sizes = blocks.map(|b| [int(b.keep), int(b.block)]);
        if let (Some(blocks), Some([keep, block])) = (&blocks, &sizes) {
            launch
                .arg(blocks.list)
                .arg(blocks.counts)
                .arg(keep)
                .arg(block);
        }
        launch
            .arg(picks)
            .arg(counts)
            .arg(&k)
            .arg(&key_count)
            .arg(&start)
            .arg(&ratio);
        self.gpu.timed(c"index_pick", 0, || {
            // SAFETY: a block reads its token's scores (and blocks) and writes its picks and count.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The blocks of `block` index keys each token may pick from later, in order, into its
    /// `keep` slots of `list`, and how many into `counts`: every block it sees when they are at
    /// most `keep`, else the newest and the `keep - 1` others with the highest best `scores`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    pub fn candidate_blocks(
        &self,
        scores: &CudaSlice<f32>,
        seen: Seen,
        block: usize,
        keep: usize,
        list: &mut CudaViewMut<u32>,
        counts: &mut CudaViewMut<i32>,
    ) -> Result<(), GpuError> {
        let [key_count, tokens, start, ratio] = seen.args();
        let best_stride = seen.keys.div_ceil(block).max(1);
        // SAFETY: block_best writes the best of each block a token sees, of which candidate_blocks
        // reads all but the newest.
        let mut best = unsafe { self.gpu.unwritten::<f32>(seen.tokens * best_stride) }?;
        let (stride, best_width, block, keep) =
            (int(seen.keys), int(best_stride), int(block), int(keep));
        let mut launch = self.gpu.launcher(&self.block_best);
        launch
            .arg(scores)
            .arg(&stride)
            .arg(&mut best)
            .arg(&best_width)
            .arg(&block);
        launch.arg(&tokens).arg(&key_count).arg(&start).arg(&ratio);
        self.gpu.timed(c"block_best", 0, || {
            // SAFETY: a thread reads one block of its token's scores and writes its best.
            unsafe { launch.launch(spread(seen.tokens * best_stride)) }?;
            Ok(())
        })?;
        let mut launch = self.gpu.launcher(&self.candidate_blocks);
        launch
            .arg(&best)
            .arg(&best_width)
            .arg(list)
            .arg(counts)
            .arg(&keep)
            .arg(&block);
        launch.arg(&key_count).arg(&start).arg(&ratio);
        self.gpu.timed(c"candidate_blocks", 0, || {
            // SAFETY: a block reads its token's best scores and writes its blocks and count.
            unsafe { launch.launch(per_token(seen.tokens)) }?;
            Ok(())
        })
    }

    /// Each of `tokens` tokens' key rows as [`Kernels::attend`] numbers them across the ring's
    /// `window` slots, the chunk's keys and the compressed rows: its window's oldest first, then
    /// its `picked` rows. Gives the lists, `stride` entries a token, how many of each it reads,
    /// and the stride.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When the positions or sizes pass `i32`.
    pub fn key_lists(
        &self,
        picked: Option<Picked>,
        start: Position,
        tokens: usize,
        window: usize,
    ) -> Result<(Buffer<u32>, Buffer<i32>, usize), GpuError> {
        let per_token = picked.map_or(0, |p| p.per_token);
        let stride = window + per_token;
        // SAFETY: key_lists writes each entry of each list, a thread each, and each count.
        let (mut lists, mut counts) = unsafe {
            (
                self.gpu.unwritten::<u32>(tokens * stride)?,
                self.gpu.unwritten::<i32>(tokens)?,
            )
        };
        let start = i32::try_from(start.0).expect("positions fit in i32");
        let sizes = [per_token, tokens, stride].map(int);
        let window = int(window);
        let mut launch = self.gpu.launcher(&self.key_lists);
        launch.arg(&mut lists).arg(&mut counts);
        let none = 0_u64;
        match &picked {
            Some(picked) => launch.arg(picked.rows).arg(picked.counts),
            None => launch.arg(&none).arg(&none),
        };
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&start).arg(&window);
        self.gpu.timed(c"key_lists", 0, || {
            // SAFETY: a thread writes one entry of a token's list, reading the token's picks.
            unsafe { launch.launch(spread(tokens * stride)) }?;
            Ok(())
        })?;
        Ok((lists, counts, stride))
    }

    /// Copies `width` floats of each row of `from`, at `from_at`, into `to`, at `to_at`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When either side is not whole rows as many as the other, or the columns run past them.
    pub fn copy_columns(
        &self,
        from: &CudaSlice<f32>,
        from_at: Columns,
        to: &mut CudaSlice<f32>,
        to_at: Columns,
        width: usize,
    ) -> Result<(), GpuError> {
        let rows = from.len() / from_at.width;
        assert_eq!(from.len(), rows * from_at.width, "whole rows");
        assert_eq!(to.len(), rows * to_at.width, "as many rows");
        assert!(from_at.offset + width <= from_at.width && to_at.offset + width <= to_at.width);
        let config = spread(rows * width);
        let [from_width, from_offset, to_width, to_offset, width, rows] = [
            from_at.width,
            from_at.offset,
            to_at.width,
            to_at.offset,
            width,
            rows,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(&self.copy_columns);
        launch.arg(from).arg(&from_width).arg(&from_offset);
        launch.arg(to).arg(&to_width).arg(&to_offset);
        launch.arg(&width).arg(&rows);
        self.gpu.timed(c"copy_columns", 0, || {
            // SAFETY: a thread copies a float within the rows of both buffers.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each head of each token's query in `queries` attends over the key rows of `keys` its list
    /// names, each key also its value, with its sink of `sinks` taking a share; the outputs are
    /// turned back by the tokens' `rotations` and, when `round`, rounded to e4m3.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are wider than [`MOST_DIMS`] or not whole blocks of 32, the buffers do not fit
    /// `heads` and a list a token, or the compressed rows are not in the form its kernel reads.
    pub fn attend(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        if self.in_tiles(heads) {
            let split = self.tile_split(queries, keys, heads);
            let mut out = self.attend_in_tiles(
                queries, keys, sinks, rotations, heads, round, 1, split, false,
            )?;
            return Ok(out.pop().expect("a group").into_floats());
        }
        let split = Split::of(keys.stride, heads.count, heads.dim);
        self.attend_split(queries, keys, sinks, rotations, heads, round, split)
    }

    /// [`Kernels::attend`] with the outputs in `groups` groups of neighbouring heads, a buffer
    /// each, a row of a token's heads of the group, in f16 where `halves` and the tensor cores
    /// take the heads.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Kernels::attend`] does, and when the heads do not split into `groups`.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments, the groups and their type"
    )]
    pub(crate) fn attend_grouped(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
        groups: usize,
        halves: bool,
    ) -> Result<Vec<Attended>, GpuError> {
        assert!(
            groups > 0 && heads.count.is_multiple_of(groups),
            "whole groups of heads"
        );
        if self.in_tiles(heads) && groups <= MOST_GROUPS {
            let split = self.tile_split(queries, keys, heads);
            return self.attend_in_tiles(
                queries, keys, sinks, rotations, heads, round, groups, split, halves,
            );
        }
        let out = self.attend(queries, keys, sinks, rotations, heads, round)?;
        let all = heads.count * heads.dim;
        let (tokens, width) = (out.len() / all, all / groups);
        (0..groups)
            .map(|g| {
                let mut part = self.gpu.zeros(tokens * width)?;
                let from = Columns {
                    width: all,
                    offset: g * width,
                };
                let whole = Columns { width, offset: 0 };
                self.copy_columns(&out, from, &mut part, whole, width)?;
                Ok(Attended::Floats(part))
            })
            .collect()
    }

    /// Whether `attend_tiles` takes heads of `heads`, and so reads the compressed rows in f16.
    pub(crate) fn in_tiles(&self, heads: Heads) -> bool {
        self.tiles.is_some() && heads.dim == TILE_DIMS && heads.count.is_multiple_of(TILE_HEADS)
    }

    /// The keys a block of `attend_tiles` takes of a token's: parts of [`PART_KEYS`] when all of
    /// a step's parts run at once, a block a multiprocessor, so that a few tokens fill the GPU.
    fn tile_split(&self, queries: &CudaSlice<f32>, keys: &KeyRows, heads: Heads) -> Option<usize> {
        let blocks = queries.len() / (heads.dim * TILE_HEADS);
        let parts = keys.stride.div_ceil(PART_KEYS);
        let fits = blocks * parts <= self.gpu.multiprocessors() as usize;
        (parts > 1 && fits).then_some(PART_KEYS)
    }

    /// [`Kernels::attend_grouped`] on the tensor cores in f16, a block a token's 32 heads, over an
    /// f16 copy of the ring's and the chunk's rows and the compressed rows in f16, in the order
    /// the lists number them; with `split`, a block a part of `split` keys of a token's, the parts
    /// then merged.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments, the groups, the split and the groups' type"
    )]
    pub(crate) fn attend_in_tiles(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
        groups: usize,
        split: Option<usize>,
        halves: bool,
    ) -> Result<Vec<Attended>, GpuError> {
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        let per_group = heads.count / groups;
        let len = tokens * per_group * heads.dim;
        let mut outs = (0..groups)
            // SAFETY: attend_tiles below writes each value, a block each of a token's 32 heads.
            .map(|_| unsafe { Attended::unwritten(self.gpu, len, halves) })
            .collect::<Result<Vec<Attended>, GpuError>>()?;
        if tokens == 0 {
            return Ok(outs);
        }
        let ring = keys.ring.slice(..keys.window * heads.dim);
        let own = keys.window + tokens;
        // SAFETY: the halves below write each row, the ring's then the chunk's.
        let mut rows = unsafe { self.gpu.unwritten::<u16>(own * heads.dim) }?;
        self.halves(&ring, &mut rows.slice_mut(..ring.len()))?;
        self.halves(&keys.chunk.slice(..), &mut rows.slice_mut(ring.len()..))?;
        let part = split.unwrap_or(keys.stride).max(1);
        let most_parts = keys.stride.div_ceil(part).max(1);
        let mut parts = split
            // SAFETY: attend_tiles writes the slots of every part that holds keys, the parts
            // attend_merge reads.
            .map(|_| unsafe {
                self.gpu
                    .unwritten::<f32>(tokens * heads.count * most_parts * (heads.dim + 2))
            })
            .transpose()?;
        let [own, stride, rope, head_count] = [own, keys.stride, heads.rope, heads.count].map(int);
        let [part_keys, most] = [part, most_parts].map(int);
        let round = i32::from(round);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * heads.count / TILE_HEADS).expect("blocks fit in u32"),
                u32::try_from(if split.is_some() { most_parts } else { 1 })
                    .expect("parts fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: TILE_BYTES,
        };
        let stream = Arc::clone(outs[0].stream());
        let (addresses, written): (Vec<u64>, Vec<SyncOnDrop>) =
            outs.iter_mut().map(|g| g.written(&stream)).unzip();
        let out = HeadGroups::at(addresses, per_group, halves);
        let null = 0_u64;
        let tiles = (self.tiles.as_ref()).expect("attend_tiles on the GPU");
        let mut launch = self.gpu.launcher(&tiles.attend);
        launch.arg(&out).arg(queries).arg(&rows);
        match keys.compressed {
            Some(CompressedRows::Halves(compressed)) => launch.arg(compressed),
            Some(CompressedRows::Floats(_)) => panic!("tiles read f16 rows"),
            None => launch.arg(&null),
        };
        launch.arg(&own);
        launch.arg(keys.lists).arg(keys.counts).arg(&stride);
        launch.arg(sinks).arg(rotations).arg(&rope).arg(&head_count);
        launch.arg(&heads.scale).arg(&round);
        match &mut parts {
            Some(parts) => launch.arg(parts),
            None => launch.arg(&null),
        };
        launch.arg(&part_keys).arg(&most);
        self.gpu.timed(c"attend_tiles", 0, || {
            // SAFETY: a block reads its token's query, list and rotation, the f16 rows its list
            // names, numbered across `rows`' `own` and the compressed rows, and its heads' sinks;
            // it writes its token's rows of its heads' groups in `outs`, whose addresses `out`
            // holds, or with a split its part's slots of its heads in `parts`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = &parts {
            let merge = Merge {
                parts,
                counts: keys.counts.slice(..),
                part,
                most_parts,
                rotations: rotations.slice(..),
            };
            self.merge(&out, &merge, sinks, heads, round != 0, tokens)?;
        }
        drop(written);
        Ok(outs)
    }

    /// Each float of `from` as an f16 into `to`, rounded to the nearest.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` does not hold a value a float.
    pub(crate) fn halves(
        &self,
        from: &CudaView<f32>,
        to: &mut CudaViewMut<u16>,
    ) -> Result<(), GpuError> {
        let n = from.len();
        assert_eq!(to.len(), n, "a value a float");
        let count = n as u64;
        let mut launch = self.gpu.launcher(&self.halves);
        launch.arg(to).arg(from).arg(&count);
        self.gpu.timed(c"halves", 0, || {
            // SAFETY: a thread reads a float of `from` and writes its f16 within `to`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Folds each head's parts in `merge`, in order, into a softmax its sink of `sinks` starts,
    /// into its row of `out`, turned back by the token's rotation and, when `round`, rounded to
    /// e4m3: a warp a head's 32 dims.
    fn merge(
        &self,
        out: &HeadGroups,
        merge: &Merge,
        sinks: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let [part, most, head_count, head_dim, rope] = [
            merge.part,
            merge.most_parts,
            heads.count,
            heads.dim,
            heads.rope,
        ]
        .map(int);
        let round = i32::from(round);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens).expect("tokens fit in u32"),
                u32::try_from(heads.count.div_ceil(8)).expect("heads fit in u32"),
                u32::try_from(heads.dim / 32).expect("dims fit in u32"),
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.gpu.launcher(&self.attend_merge);
        launch.arg(out).arg(merge.parts).arg(&merge.counts);
        launch
            .arg(&part)
            .arg(&most)
            .arg(sinks)
            .arg(&merge.rotations);
        launch
            .arg(&head_count)
            .arg(&head_dim)
            .arg(&rope)
            .arg(&round);
        self.gpu.timed(c"attend_merge", 0, || {
            // SAFETY: a block reads the parts its token's count gives for its heads, each written
            // before, and writes its token's rows of its heads, whose addresses `out` holds.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// [`Kernels::attend`] with its work split as `split` gives: a block a part of a token's keys
    /// for eight heads, then a block a token's eight heads merging their parts in order.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments and the split"
    )]
    pub(crate) fn attend_split(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
        split: Split,
    ) -> Result<Buffer<f32>, GpuError> {
        let width = heads.count * heads.dim;
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        let mut out = self.gpu.zeros(tokens * width)?;
        if tokens == 0 {
            return Ok(out);
        }
        let most_parts = keys.stride.div_ceil(split.keys).max(1);
        let launched = split.tokens.min(tokens);
        let mut parts = self
            .gpu
            .zeros(launched * heads.count * most_parts * (heads.dim + 2))?;
        let [
            window,
            chunk_tokens,
            stride,
            part,
            most,
            head_count,
            head_dim,
        ] = [
            keys.window,
            tokens,
            keys.stride,
            split.keys,
            most_parts,
            heads.count,
            heads.dim,
        ]
        .map(int);
        let compressed = match keys.compressed {
            Some(CompressedRows::Floats(compressed)) => compressed,
            Some(CompressedRows::Halves(_)) => panic!("split attention reads f32 rows"),
            None => keys.chunk,
        };
        let head_blocks = u32::try_from(heads.count.div_ceil(8)).expect("heads fit in u32");
        for first in (0..tokens).step_by(launched) {
            let here = launched.min(tokens - first);
            let queries = queries.slice(first * width..(first + here) * width);
            let lists = keys
                .lists
                .slice(first * keys.stride..(first + here) * keys.stride);
            let counts = keys.counts.slice(first..first + here);
            let rotations = rotations.slice(first * heads.rope..(first + here) * heads.rope);
            let mut out = out.slice_mut(first * width..(first + here) * width);
            let blocks = u32::try_from(here).expect("tokens fit in u32");
            let grid = |z: usize| LaunchConfig {
                grid_dim: (
                    blocks,
                    head_blocks,
                    u32::try_from(z).expect("parts fit in u32"),
                ),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.gpu.launcher(&self.attend_part);
            launch.arg(&mut parts).arg(&queries);
            launch.arg(keys.ring).arg(keys.chunk).arg(compressed);
            launch.arg(&window).arg(&chunk_tokens);
            launch
                .arg(&lists)
                .arg(&counts)
                .arg(&stride)
                .arg(&part)
                .arg(&most);
            launch.arg(&head_count).arg(&head_dim).arg(&heads.scale);
            self.gpu.timed(c"attend_part", 0, || {
                // SAFETY: a block reads its token's query and list, and the key rows of its part,
                // which the caller numbers within the ring, the chunk and the compressed rows; it
                // writes its part's slot of each of its heads in `parts`.
                unsafe { launch.launch(grid(most_parts)) }?;
                Ok(())
            })?;
            let stream = Arc::clone(parts.stream());
            let (address, written) = out.device_ptr_mut(&stream);
            let groups = HeadGroups::at([address], heads.count, false);
            let merge = Merge {
                parts: &parts,
                counts,
                part: split.keys,
                most_parts,
                rotations,
            };
            self.merge(&groups, &merge, sinks, heads, round, here)?;
            drop(written);
        }
        Ok(out)
    }

    /// Writes the keys in `chunk` of the tokens from `start`, the last `window` of them, into their
    /// slots of `ring`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `chunk` is not whole keys as wide as the ring's.
    pub fn store_window(
        &self,
        ring: &mut CudaSlice<f32>,
        chunk: &CudaSlice<f32>,
        start: Position,
        window: usize,
    ) -> Result<(), GpuError> {
        let head_dim = ring.len() / window;
        let tokens = chunk.len() / head_dim;
        assert_eq!(chunk.len(), tokens * head_dim, "whole keys");
        let config = spread(tokens.min(window) * head_dim);
        let start = i32::try_from(start.0).expect("positions fit in i32");
        let sizes = [tokens, window, head_dim].map(int);
        let mut launch = self.gpu.launcher(&self.store_window);
        launch.arg(ring).arg(chunk).arg(&start);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"store_window", 0, || {
            // SAFETY: a thread copies a float of one of the chunk's last keys to its ring slot.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The rows of `from`, `width` floats each, that `rows` names, in its order.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole rows.
    pub fn gather_rows(
        &self,
        from: &CudaSlice<f32>,
        rows: &CudaView<u32>,
        width: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(from.len().is_multiple_of(width), "whole rows");
        let mut to = self.gpu.zeros(rows.len() * width)?;
        if rows.is_empty() {
            return Ok(to);
        }
        let config = spread(to.len());
        let [count, width] = [rows.len(), width].map(int);
        let mut launch = self.gpu.launcher(&self.gather_rows);
        launch
            .arg(from)
            .arg(rows)
            .arg(&mut to)
            .arg(&count)
            .arg(&width);
        self.gpu.timed(c"gather_rows", 0, || {
            // SAFETY: a thread copies a float of a listed row, each a row of `from`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(to)
    }

    /// Adds each row of `from` to the row of `to` that `rows` names in its place; no two name the
    /// same row.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not a row per name, or `to` not whole rows as wide.
    pub fn scatter_add_rows(
        &self,
        from: &CudaSlice<f32>,
        rows: &CudaView<u32>,
        to: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        if rows.is_empty() {
            assert!(from.is_empty(), "a row per name");
            return Ok(());
        }
        let width = from.len() / rows.len();
        assert_eq!(from.len(), rows.len() * width, "a row per name");
        assert!(to.len().is_multiple_of(width), "whole rows");
        let config = spread(from.len());
        let [count, width] = [rows.len(), width].map(int);
        let mut launch = self.gpu.launcher(&self.scatter_add_rows);
        launch.arg(from).arg(rows).arg(to).arg(&count).arg(&width);
        self.gpu.timed(c"scatter_add_rows", 0, || {
            // SAFETY: a thread adds a float to a named row of `to`, which no other thread writes.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each token's `used` experts of the router's `logits`, highest biased score first, and their
    /// weights: a row of ids and a row of weights a token.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the tokens need more blocks than a launch takes, or a token uses more than 32 experts.
    pub fn route(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        used: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Buffer<u32>, Buffer<f32>), GpuError> {
        let experts = bias.len();
        let tokens = logits.len() / experts;
        assert!(used <= 32, "a lane for each expert a token uses");
        // SAFETY: route writes each token's ids and weights, a lane each.
        let (mut ids, mut weights) = unsafe {
            (
                self.gpu.unwritten::<u32>(tokens * used)?,
                self.gpu.unwritten::<f32>(tokens * used)?,
            )
        };
        let warps = THREADS as usize / 32;
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens.div_ceil(warps)).expect("blocks fit in u32"),
                1,
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let [experts, used, normalize, tokens] =
            [experts, used, usize::from(normalize), tokens].map(int);
        let mut launch = self.gpu.launcher(&self.route);
        launch
            .arg(logits)
            .arg(bias)
            .arg(&mut ids)
            .arg(&mut weights)
            .arg(&experts)
            .arg(&used)
            .arg(&normalize)
            .arg(&scale)
            .arg(&tokens);
        self.gpu.timed(c"route", 0, || {
            // SAFETY: a warp reads its token's logits and writes its token's ids and weights.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((ids, weights))
    }

    /// Adds to each token's row of `to` the rows of `from` its `per_token` entries of `picks`
    /// name, in order; an entry past the rows of `from` ends a token's.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn add_picks(
        &self,
        from: &CudaSlice<f32>,
        picks: &CudaSlice<u32>,
        to: &mut CudaSlice<f32>,
        per_token: usize,
    ) -> Result<(), GpuError> {
        let tokens = picks.len() / per_token;
        let width = to.len() / tokens;
        let count = from.len() / width;
        let config = spread(to.len());
        let [per_token, count, width, tokens] = [per_token, count, width, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.add_picks);
        launch
            .arg(from)
            .arg(picks)
            .arg(to)
            .arg(&per_token)
            .arg(&count)
            .arg(&width)
            .arg(&tokens);
        self.gpu.timed(c"add_picks", 0, || {
            // SAFETY: a thread reads its token's picked rows of `from` and writes one value of `to`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Turns each row of `gate` into its `weights` entry times `silu(gate) * up`, the two clamped
    /// to `limit` when it is positive, as [`crate::deepseek41::moe::activate`] does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `gate` and `up` differ in length or are not a row per weight.
    pub fn activate(
        &self,
        gate: &mut CudaViewMut<f32>,
        up: &CudaView<f32>,
        weights: &CudaView<f32>,
        limit: f32,
    ) -> Result<(), GpuError> {
        let hidden = gate.len() / weights.len();
        assert!(
            gate.len() == up.len() && gate.len() == weights.len() * hidden,
            "a row per weight"
        );
        let config = spread(gate.len());
        let (hidden, n) = (int(hidden), gate.len());
        let mut launch = self.gpu.launcher(&self.activate);
        launch
            .arg(gate)
            .arg(up)
            .arg(weights)
            .arg(&hidden)
            .arg(&n)
            .arg(&limit);
        self.gpu.timed(c"activate", 0, || {
            // SAFETY: a thread turns a value of `gate`, reading the same place of `up`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds `from` to `to` in place.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the two differ in length.
    pub fn add(&self, to: &mut CudaSlice<f32>, from: &CudaSlice<f32>) -> Result<(), GpuError> {
        assert_eq!(to.len(), from.len(), "as long");
        let config = spread(to.len());
        let n = to.len();
        let mut launch = self.gpu.launcher(&self.add);
        launch.arg(to).arg(from).arg(&n);
        self.gpu.timed(c"add", 0, || {
            // SAFETY: a thread adds a float within both buffers.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds `bias` to `row`, then writes to `best` the index of the row's largest float, the
    /// first of equals.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the two differ in length.
    pub fn add_likeliest(
        &self,
        row: &mut CudaViewMut<f32>,
        bias: &CudaSlice<f32>,
        best: &mut CudaSlice<u32>,
    ) -> Result<(), GpuError> {
        assert_eq!(row.len(), bias.len(), "as long");
        let n = int(row.len());
        let mut launch = self.gpu.launcher(&self.add_likeliest);
        launch.arg(row).arg(bias).arg(&n).arg(best);
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"add_likeliest", 0, || {
            // SAFETY: one block adds within both rows, then writes the one index of `best`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// What `attend_merge` folds: the parts of `part` keys a token's head, `most_parts` slots each,
/// the tokens' counts of keys and their rotations.
struct Merge<'m> {
    parts: &'m CudaSlice<f32>,
    counts: CudaView<'m, i32>,
    part: usize,
    most_parts: usize,
    rotations: CudaView<'m, f32>,
}

/// How many tokens' queries `queries` holds, once the buffers [`Kernels::attend`] takes are
/// checked to fit `heads` and each other.
fn attended_tokens(
    queries: &CudaSlice<f32>,
    keys: &KeyRows,
    sinks: &CudaSlice<f32>,
    rotations: &CudaSlice<f32>,
    heads: Heads,
) -> usize {
    let width = heads.count * heads.dim;
    let tokens = queries.len() / width;
    assert_eq!(queries.len(), tokens * width, "whole tokens");
    assert!(
        heads.dim <= MOST_DIMS && heads.dim.is_multiple_of(32),
        "heads of whole warps"
    );
    assert_eq!(sinks.len(), heads.count, "a sink a head");
    assert_eq!(rotations.len(), tokens * heads.rope, "a rotation a token");
    assert_eq!(keys.chunk.len(), tokens * heads.dim, "a key a token");
    assert_eq!(
        keys.ring.len(),
        keys.window * heads.dim,
        "a ring of the window"
    );
    assert!(keys.lists.len() == tokens * keys.stride && keys.counts.len() == tokens);
    tokens
}
