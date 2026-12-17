//! DeepSeek-V4.1's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::gpu::{Architecture, Buffer, Gpu, GpuError, Modules, Tokens};
use crate::index::{IndexHeads, IndexKernels, Seen};
use crate::rows::{RowKernels, THREADS, int, spread};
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

/// The widest head [`Kernels::attend`] takes.
pub const MOST_DIMS: usize = 512;

/// Key rows a block of [`Kernels::attend`] takes of a token's when it splits them: in f32 a
/// token's result depends on these alone, never on how many tokens a chunk holds.
pub(crate) const PART_KEYS: usize = 64;

/// Most bytes of the parts one launch of [`Kernels::attend`] leaves before merging them.
pub(crate) const PARTS_BYTES: usize = 64 << 20;

/// The widest key `finish_keys` takes.
const MOST_KEY: usize = 512;

/// The head width `attend_tiles` takes.
const TILE_DIMS: usize = 512;

/// Heads a block of `attend_tiles` takes.
const TILE_HEADS: usize = 32;

/// Heads a block of `attend_tiles_few` takes.
const FEW_TILE_HEADS: usize = 16;

/// Shared memory of a block of `attend_tiles`: three tiles of keys, the softmax, and the maxima
/// by quarter of two tiles.
const TILE_BYTES: u32 = 3 * 32 * 512 * 2 + 32 * 32 * 2 + 4 * 32 * 4 + 32 * 4;

/// Most floats of its row a block of `add_likeliest` takes.
const LIKELIEST_SPAN: usize = 2048;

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

/// Keys a block of `index_tiles_few` takes, and the most heads of a token.
const INDEX_FEW_KEYS: usize = 32;
const INDEX_FEW_HEADS: usize = 32;

/// The longest pass `index_tiles_few` scores: past a quarter of the tokens `index_tiles` always
/// multiplies, reading each token's heads apart costs more than the empty rows.
const INDEX_FEW_TOKENS: usize = INDEX_TILE_TOKENS / 4;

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
    pub(crate) hyper_mix: CudaFunction,
    pub(crate) engram_gate: CudaFunction,
    /// The kernels over rows that any model runs.
    pub(crate) rows: RowKernels<'g>,
    /// The indexer's kernels that any model runs.
    index: IndexKernels<'g>,
    rope_rows: CudaFunction,
    fp8_rows: CudaFunction,
    finish_keys: CudaFunction,
    copy_columns: CudaFunction,
    attend_part: CudaFunction,
    attend_merge: CudaFunction,
    store_window: CudaFunction,
    add_likeliest: CudaFunction,
    fp4_rows: CudaFunction,
    pool_groups: CudaFunction,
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
    attend_few: CudaFunction,
    index: CudaFunction,
    index_few: CudaFunction,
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
    /// Both in f16, the chunk's after the ring's, where attention reads them so.
    pub halves: Option<&'k CudaSlice<u16>>,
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

/// A block of [`THREADS`] threads a token.
fn per_token(tokens: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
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
            let (attend, attend_few) = (load("attend_tiles")?, load("attend_tiles_few")?);
            let room = [&attend, &attend_few].map(|attend| {
                attend.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    TILE_BYTES.cast_signed(),
                )
            });
            let index = load("index_tiles")?;
            let index_few = load("index_tiles_few")?;
            room.iter().all(Result::is_ok).then_some(Tiles {
                attend,
                attend_few,
                index,
                index_few,
            })
        } else {
            None
        };
        Ok(Self {
            gpu,
            hyper_post_parts: load("hyper_post_parts")?,
            hyper_finish: load("hyper_finish")?,
            hyper_mix: load("hyper_mix")?,
            engram_gate: load("engram_gate")?,
            rows: RowKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
            rope_rows: load("rope_rows")?,
            fp8_rows: load("fp8_rows")?,
            finish_keys: load("finish_keys")?,
            copy_columns: load("copy_columns")?,
            attend_part: load("attend_part")?,
            attend_merge: load("attend_merge")?,
            store_window: load("store_window")?,
            add_likeliest: load("add_likeliest")?,
            fp4_rows: load("fp4_rows")?,
            pool_groups: load("pool_groups")?,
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

    /// Finishes the key row of each token in `keys`, as wide as `weight`, in place: normed as
    /// [`RowKernels::norm_rows`] does, its last `rope` values turned as [`Kernels::rope_rows`] does
    /// and rounded as [`Kernels::fp8_rows`] does; its f16 into the last rows of `halves`, when
    /// given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `keys` is not a row a rotation, of blocks of 32 values, [`MOST_KEY`] at most.
    pub(crate) fn finish_keys(
        &self,
        keys: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        eps: f32,
        (rotations, rope): (&CudaSlice<f32>, usize),
        halves: Option<&mut Buffer<u16>>,
    ) -> Result<(), GpuError> {
        let (n, tokens) = (weight.len(), rotations.len() / rope);
        assert_eq!(keys.len(), tokens * n, "a row a rotation");
        assert!(n.is_multiple_of(32) && n <= MOST_KEY, "blocks of 32");
        assert!(rope <= n && rope.is_multiple_of(2), "pairs within a key");
        let mut halves = halves.map(|halves| {
            let chunk = halves.len() - keys.len();
            halves.slice_mut(chunk..)
        });
        let (sizes, null) = ([n, rope].map(int), 0_u64);
        let mut launch = self.gpu.launcher(&self.finish_keys);
        launch.arg(keys).arg(weight).arg(rotations);
        match halves.as_mut() {
            Some(halves) => launch.arg(halves),
            None => launch.arg(&null),
        };
        launch.arg(&sizes[0]).arg(&sizes[1]).arg(&eps);
        self.gpu.timed(c"finish_keys", 0, || {
            // SAFETY: a block reads its token's row of `keys` and of `rotations` and the weights,
            // and writes its row of `keys` and, when given, of the chunk's `halves`.
            unsafe { launch.launch(per_token(tokens)) }?;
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
        let Some(tiles) = self.tiles.as_ref().filter(|_| heads.dim == INDEX_TILE_DIMS) else {
            return self.index.scores(queries, weights, keys, heads, seen);
        };
        // SAFETY: each score of a key its token sees, the scores read, is written below: a block
        // stops early only when none of its tokens sees its keys.
        let mut scores = unsafe { self.gpu.unwritten((seen.tokens * seen.keys).max(1)) }?;
        let [key_count, tokens, start, ratio] = seen.args();
        let stride = int(seen.keys);
        let count = int(heads.count);
        let few = seen.tokens <= INDEX_FEW_TOKENS && heads.count <= INDEX_FEW_HEADS;
        let (kernel, name, threads, keys_each, tokens_each) = if few {
            // Each token's keys go to blocks of their own while a multiprocessor takes each block.
            let blocks = seen.keys.div_ceil(INDEX_FEW_KEYS);
            let apart = blocks * seen.tokens <= self.gpu.multiprocessors() as usize;
            let run = if apart { 1 } else { seen.tokens };
            (
                &tiles.index_few,
                c"index_tiles_few",
                64,
                INDEX_FEW_KEYS,
                run,
            )
        } else {
            (
                &tiles.index,
                c"index_tiles",
                THREADS,
                INDEX_TILE_KEYS,
                INDEX_TILE_TOKENS,
            )
        };
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(seen.keys.div_ceil(keys_each)).expect("blocks fit in u32"),
                u32::try_from(seen.tokens.div_ceil(tokens_each)).expect("blocks fit in u32"),
                1,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let run = int(tokens_each);
        let mut launch = self.gpu.launcher(kernel);
        launch.arg(&mut scores).arg(&stride).arg(queries);
        launch.arg(weights).arg(keys).arg(&key_count);
        launch.arg(&tokens).arg(&count).arg(&heads.scale);
        launch.arg(&start).arg(&ratio);
        if few {
            launch.arg(&run);
        }
        self.gpu.timed(name, 0, || {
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
        let Some(blocks) = blocks else {
            return self.index.pick(scores, seen, k, picks, counts);
        };
        let [key_count, _, start, ratio] = seen.args();
        let (stride, k) = (int(seen.keys), int(k));
        let (keep, block) = (int(blocks.keep), int(blocks.block));
        let config = per_token(seen.tokens);
        let mut launch = self.gpu.launcher(&self.candidate_pick);
        launch.arg(scores).arg(&stride);
        launch
            .arg(blocks.list)
            .arg(blocks.counts)
            .arg(&keep)
            .arg(&block);
        launch
            .arg(picks)
            .arg(counts)
            .arg(&k)
            .arg(&key_count)
            .arg(&start)
            .arg(&ratio);
        self.gpu.timed(c"candidate_pick", 0, || {
            // SAFETY: a block reads its token's scores and blocks and writes its picks and count.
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
        let own = keys.window + tokens;
        let rows = keys.halves.expect("f16 rows for tiles");
        assert_eq!(
            rows.len(),
            own * heads.dim,
            "the ring's and the chunk's rows"
        );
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
        let tiles = (self.tiles.as_ref()).expect("attend_tiles on the GPU");
        let blocks = |block_heads| tokens * heads.count / block_heads * most_parts;
        // Blocks of fewer heads are done sooner while each has a multiprocessor of its own.
        let few = blocks(FEW_TILE_HEADS) <= self.gpu.multiprocessors() as usize;
        let (attend, block_heads) = if few {
            (&tiles.attend_few, FEW_TILE_HEADS)
        } else {
            (&tiles.attend, TILE_HEADS)
        };
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * heads.count / block_heads).expect("blocks fit in u32"),
                u32::try_from(most_parts).expect("parts fit in u32"),
                1,
            ),
            block_dim: (
                u32::try_from(block_heads * 8).expect("threads fit in u32"),
                1,
                1,
            ),
            shared_mem_bytes: TILE_BYTES,
        };
        let stream = Arc::clone(outs[0].stream());
        let (addresses, written): (Vec<u64>, Vec<SyncOnDrop>) =
            outs.iter_mut().map(|g| g.written(&stream)).unzip();
        let out = HeadGroups::at(addresses, per_group, halves);
        let null = 0_u64;
        let mut launch = self.gpu.launcher(attend);
        launch.arg(&out).arg(queries).arg(rows);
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

    /// The rows of the `ring`'s `window` slots in f16 and after them room for those of a chunk of
    /// `tokens`, where attention with `heads` reads them so.
    ///
    /// # Safety
    ///
    /// The chunk's rows are written before they are read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) unsafe fn ring_halves(
        &self,
        ring: &CudaSlice<f32>,
        window: usize,
        tokens: usize,
        heads: Heads,
    ) -> Result<Option<Buffer<u16>>, GpuError> {
        if !self.in_tiles(heads) {
            return Ok(None);
        }
        let ring = ring.slice(..window * heads.dim);
        // SAFETY: the halves below write the ring's rows and the caller the chunk's.
        let mut rows = unsafe { (self.gpu).unwritten::<u16>(ring.len() + tokens * heads.dim) }?;
        self.halves(&ring, &mut rows.slice_mut(..ring.len()))?;
        Ok(Some(rows))
    }

    /// The rows of the `ring`'s `window` slots and after them the `chunk`'s in f16, where attention
    /// with `heads` reads them so.
    #[cfg(test)]
    pub(crate) fn own_halves(
        &self,
        ring: &CudaSlice<f32>,
        window: usize,
        chunk: &CudaSlice<f32>,
        heads: Heads,
    ) -> Option<Buffer<u16>> {
        let tokens = chunk.len() / heads.dim;
        // SAFETY: the halves below write the chunk's rows.
        let mut rows = unsafe { self.ring_halves(ring, window, tokens, heads) }.unwrap()?;
        let at = rows.len() - chunk.len();
        self.halves(&chunk.slice(..), &mut rows.slice_mut(at..))
            .unwrap();
        Some(rows)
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
        let blocks = row.len().div_ceil(LIKELIEST_SPAN);
        // The largest key so far and the blocks done.
        let mut most = self.gpu.zeroed::<u64>(2)?;
        let mut launch = self.gpu.launcher(&self.add_likeliest);
        launch.arg(row).arg(bias).arg(&n).arg(&mut most).arg(best);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"add_likeliest", 0, || {
            // SAFETY: one thread adds each float, and the last block alone writes to `best`.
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
