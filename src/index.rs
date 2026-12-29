//! The lightning indexer's kernels that any model runs: the scores of queries against the index
//! keys they see, and each token's best keys.

#[cfg(test)]
mod tests;

use crate::backend::{Index, IndexWide, ScoreBlock};
use crate::gpu::{
    Buffer, CLUSTER, Choice, Function, Gpu, GpuError, Launch, LaunchConfig, Slice, View, ViewMut,
    Way,
};
use crate::rows::{THREADS, int};
use crate::tokens::Position;
use std::ops::Range;

/// Most scores an indexer holds on a GPU at once.
const MOST_SCORES: usize = 16 << 20;

/// The most tokens `index_scores_few` scores, a thread a key and token.
const FEW_TOKENS: usize = 16;

/// The most shared memory `index_scores_few` takes for a token's heads.
const FEW_BYTES: usize = 48 << 10;

/// The keys a block of `index_scores_few` scores, a thread a key.
const FEW_KEYS: u32 = 64;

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
// TODO: have yas time it, in conversations of more keys than its passes have.
pub(crate) const INDEX_FEW_TOKENS: usize = INDEX_TILE_TOKENS / 4;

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

/// The narrowest floats that hold an indexer's query heads and index keys as they are. A model
/// states its own, as the scores of any others would lose bits on the tensor cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exact {
    /// F16 holds them, so that the tensor cores may multiply them.
    InF16,
    InF32,
}

/// An indexer's query heads, and the scale of their weights.
#[derive(Clone, Copy, Debug)]
pub struct IndexHeads {
    pub count: usize,
    pub dim: usize,
    pub scale: f32,
    /// What holds the heads and the keys they score.
    pub exact: Exact,
}

/// The indexer's kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct IndexKernels<'g> {
    pub(crate) gpu: &'g Gpu,
    functions: Index<Function>,
    pick_in_cluster: Option<Function>,
    /// What a block of `index_scores` takes.
    block: ScoreBlock,
    /// How it scores keys [`INDEX_TILE_DIMS`] wide that f16 holds.
    wide: IndexWide<Function>,
}

impl<'g> IndexKernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let load = |entry| gpu.function(entry);
        let (entries, block) = (gpu.backend().index(), gpu.backend().score_block());
        let mut functions = entries.load(load)?;
        functions.index_scores = gpu.function_sharing(entries.index_scores, block.shared)?;
        let clustered = gpu.backend().clustered();
        let pick_in_cluster = clustered
            .map(|kernels| load(kernels.index_pick))
            .transpose()?;
        let wide = match gpu.backend().index_wide() {
            IndexWide::Tiles { all, few } => IndexWide::Tiles {
                all: load(all)?,
                few: load(few)?,
            },
            IndexWide::Scores => IndexWide::Scores,
        };
        Ok(Self {
            gpu,
            functions,
            pick_in_cluster,
            block,
            wide,
        })
    }

    /// Names the scores of keys `dim` wide that f16 holds, where the GPU's tiles take others.
    pub(crate) fn general(&self, dim: usize) -> Option<String> {
        let tiles = matches!(self.wide, IndexWide::Tiles { .. });
        (tiles && dim != INDEX_TILE_DIMS).then(|| format!("scores of index keys {dim} wide"))
    }

    /// Scores the queries as [`IndexKernels::scores`] does, in runs of tokens whose scores fit in
    /// memory together, and gives `pick` each run's scores, what its tokens see, and which of the
    /// tokens they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work, and `pick`'s own errors.
    ///
    /// # Panics
    ///
    /// As [`IndexKernels::scores`], and when no token sees a key.
    pub fn scores_in_runs(
        &self,
        queries: &Slice<f32>,
        weights: &Slice<f32>,
        keys: &Slice<f32>,
        heads: IndexHeads,
        seen: Seen,
        mut pick: impl FnMut(&Slice<f32>, Seen, Range<usize>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let width = heads.count * heads.dim;
        for run in runs(seen.tokens, seen.keys) {
            let first = u32::try_from(run.start).expect("tokens fit in u32");
            let seen = Seen {
                start: Position(seen.start.0 + first),
                tokens: run.len(),
                ..seen
            };
            let queries = queries.slice(run.start * width..run.end * width);
            let weights = weights.slice(run.start * heads.count..run.end * heads.count);
            let scores = self.scores(&queries, &weights, keys, heads, seen)?;
            pick(&scores, seen, run)?;
        }
        Ok(())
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
        queries: &View<f32>,
        weights: &View<f32>,
        keys: &Slice<f32>,
        heads: IndexHeads,
        seen: Seen,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(heads.dim.is_multiple_of(32), "heads of whole blocks of 32");
        if let IndexWide::Tiles { all, few } = &self.wide
            && heads.exact == Exact::InF16
            && heads.dim == INDEX_TILE_DIMS
        {
            return self.scores_in_tiles([all, few], queries, weights, keys, heads, seen);
        }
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
            let mut launch = self.gpu.launcher(&self.functions.index_scores_few);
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
                u32::try_from(seen.keys.div_ceil(self.block.keys)).expect("blocks fit in u32"),
                u32::try_from(seen.tokens.div_ceil(self.block.tokens)).expect("blocks fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: self.block.shared,
        };
        let mut launch = self.gpu.launcher(&self.functions.index_scores);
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

    /// [`IndexKernels::scores`] on the tensor cores, by the kernels `index_tiles` and
    /// `index_tiles_few`, of heads [`INDEX_TILE_DIMS`] wide that f16 holds.
    fn scores_in_tiles(
        &self,
        [all, few_tokens]: [&Function; 2],
        queries: &View<f32>,
        weights: &View<f32>,
        keys: &Slice<f32>,
        heads: IndexHeads,
        seen: Seen,
    ) -> Result<Buffer<f32>, GpuError> {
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
            (few_tokens, c"index_tiles_few", 64, INDEX_FEW_KEYS, run)
        } else {
            (
                all,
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
        scores: &Slice<f32>,
        seen: Seen,
        k: usize,
        picks: &mut ViewMut<u32>,
        counts: &mut ViewMut<i32>,
    ) -> Result<(), GpuError> {
        let [key_count, _, start, ratio] = seen.args();
        let (stride, k) = (int(seen.keys), int(k));
        let functions = (&self.functions.index_pick, self.pick_in_cluster.as_ref());
        let sizes = (seen.tokens, seen.keys);
        pick_keys(self.gpu, functions, sizes, false, |mut launch, config| {
            launch.arg(scores).arg(&stride);
            launch
                .arg(picks)
                .arg(counts)
                .arg(&k)
                .arg(&key_count)
                .arg(&start)
                .arg(&ratio);
            self.gpu.timed(c"index_pick", 0, || {
                // SAFETY: a block, or a cluster of them, reads its token's scores and writes its picks and count.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
        })
    }
}

/// Values from which a pick begins in a cluster: more than a block loads at once.
const CLUSTER_FROM: usize = 2048;

/// Picks the best of up to `keys` keys for each of `tokens` tokens, those `of_blocks` or not, by `launch_by`: given a
/// launch of the function that takes a block a token, or of the one that takes a cluster, whichever is sooner.
pub(crate) fn pick_keys<'a>(
    gpu: &'a Gpu,
    (spread, clustered): (&'a Function, Option<&'a Function>),
    (tokens, keys): (usize, usize),
    of_blocks: bool,
    launch_by: impl FnOnce(Launch<'a>, LaunchConfig) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    let count = |n: usize| u32::try_from(n).expect("counts fit in u32");
    let block_dim = (THREADS, 1, 1);
    let config = |grid_dim| LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    };
    let choice = Choice::PickedKeys {
        keys: count(keys.next_power_of_two()),
        of_blocks,
    };
    let begun = if clustered.is_some() && keys > CLUSTER_FROM && gpu.runs_clusters(tokens) {
        Way::InCluster
    } else {
        Way::Spread
    };
    let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
    gpu.choose(choice, tokens, begun, runs, |way| match clustered {
        Some(function) if way == Way::InCluster => {
            let blocks = gpu.cluster(CLUSTER);
            let launch = gpu.clustered_launcher(function, blocks);
            launch_by(launch, config((blocks, count(tokens), 1)))
        }
        _ => launch_by(gpu.launcher(spread), config((count(tokens), 1, 1))),
    })
}

/// The runs of `tokens` tokens whose scores of `keys` keys each are at most [`MOST_SCORES`], or a
/// token alone.
fn runs(tokens: usize, keys: usize) -> impl Iterator<Item = Range<usize>> {
    let each = (MOST_SCORES / keys).max(1);
    (0..tokens)
        .step_by(each)
        .map(move |from| from..(from + each).min(tokens))
}
