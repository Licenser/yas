//! The lightning indexer's kernels that any model runs: the scores of queries against the index
//! keys they see, and each token's best keys.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, Modules};
use crate::rows::{THREADS, int};
use crate::tokens::Position;
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};

/// The kernels of `kernels/index.cuh`, compiled from `kernels/<architecture>/index.cu` by the
/// build script.
const INDEX: Modules = Modules {
    ampere: include_bytes!(concat!(env!("OUT_DIR"), "/ampere/index.fatbin")),
    turing: include_bytes!(concat!(env!("OUT_DIR"), "/turing/index.fatbin")),
};

/// Most scores an indexer holds on a GPU at once.
pub const MOST_SCORES: usize = 16 << 20;

/// The most tokens `index_scores_few` scores, a thread a key and token.
const FEW_TOKENS: usize = 16;

/// The most shared memory `index_scores_few` takes for a token's heads.
const FEW_BYTES: usize = 48 << 10;

/// The keys a block of `index_scores_few` scores, a thread a key.
const FEW_KEYS: u32 = 64;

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

impl Seen {
    /// The key count, tokens, start and ratio, as the kernels take them.
    pub(crate) fn args(self) -> [i32; 4] {
        let start = i32::try_from(self.start.0).expect("positions fit in i32");
        [int(self.keys), int(self.tokens), start, int(self.ratio)]
    }
}

/// An indexer's query heads, and the scale of their weights.
#[derive(Clone, Copy, Debug)]
pub struct IndexHeads {
    pub count: usize,
    pub dim: usize,
    pub scale: f32,
}

/// The indexer's kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct IndexKernels<'g> {
    pub(crate) gpu: &'g Gpu,
    index_scores: CudaFunction,
    index_scores_few: CudaFunction,
    index_pick: CudaFunction,
}

impl<'g> IndexKernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let module = gpu.module(&INDEX)?;
        let load = |name: &str| module.load_function(name);
        Ok(Self {
            gpu,
            index_scores: load("index_scores")?,
            index_scores_few: load("index_scores_few")?,
            index_pick: load("index_pick")?,
        })
    }

    /// The score of each of `seen.tokens` queries in `queries` against each index key in `keys`
    /// it sees, `seen.keys` scores a token: over its heads, each head's product with the key,
    /// below zero taken as zero, times the head's weight in `weights` times the heads' scale.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When heads are not whole blocks of 32, or the sizes pass what a launch takes.
    pub fn scores(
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
        let head_bytes = heads.count * heads.dim * size_of::<f32>();
        if seen.tokens <= FEW_TOKENS && head_bytes <= FEW_BYTES {
            let config = LaunchConfig {
                grid_dim: (
                    u32::try_from(seen.keys.div_ceil(FEW_KEYS as usize))
                        .expect("blocks fit in u32"),
                    u32::try_from(seen.tokens).expect("tokens fit in u32"),
                    1,
                ),
                block_dim: (FEW_KEYS, 1, 1),
                shared_mem_bytes: u32::try_from(head_bytes).expect("heads fit in shared memory"),
            };
            let mut launch = self.gpu.launcher(&self.index_scores_few);
            launch
                .arg(&mut scores)
                .arg(&stride)
                .arg(queries)
                .arg(weights)
                .arg(keys);
            launch
                .arg(&key_count)
                .arg(&count)
                .arg(&dim)
                .arg(&heads.scale)
                .arg(&start)
                .arg(&ratio);
            self.gpu.timed(c"index_scores_few", 0, || {
                // SAFETY: a block reads its token's heads and weights and its keys, and writes
                // their scores within the token's row.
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

    /// The `k` index keys with the highest `scores` that each token sees, in key order, an
    /// earlier of equal scores before a later one, into its `k` slots of `picks`, and how many
    /// into `counts`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the sizes pass what a launch takes.
    pub fn pick(
        &self,
        scores: &CudaSlice<f32>,
        seen: Seen,
        k: usize,
        picks: &mut CudaViewMut<u32>,
        counts: &mut CudaViewMut<i32>,
    ) -> Result<(), GpuError> {
        let [key_count, _, start, ratio] = seen.args();
        let (stride, k) = (int(seen.keys), int(k));
        let config = LaunchConfig {
            grid_dim: (u32::try_from(seen.tokens).expect("tokens fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.gpu.launcher(&self.index_pick);
        launch.arg(scores).arg(&stride);
        launch
            .arg(picks)
            .arg(counts)
            .arg(&k)
            .arg(&key_count)
            .arg(&start)
            .arg(&ratio);
        self.gpu.timed(c"index_pick", 0, || {
            // SAFETY: a block reads its token's scores and writes its picks and count.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}
