//! The lightning indexer's kernels that any model runs: the scores of queries against the index
//! keys they see, and each token's best keys.

#[cfg(test)]
mod tests;

use crate::backend::{Index, IndexWide, NearFrom, ScoreBlock};
use crate::gpu::{
    Buffer, CLUSTER, Choice, Function, Gpu, GpuError, Launch, LaunchConfig, Slice, View, ViewMut,
    Way,
};
use crate::ops::dot;
use crate::rows::{THREADS, int};
use crate::tokens::Position;
use std::ops::Range;

/// Most scores an indexer holds on a GPU at once.
const MOST_SCORES: usize = 16 << 20;

/// The most tokens `index_scores_few` scores, a thread a key and token.
// TODO: keep the index keys in f16 too: one token reads 17 MB of them at 33,877 keys, 34 of its 87 us (A40).
pub(crate) const FEW_TOKENS: usize = 16;

/// The most shared memory `index_scores_few` takes for a token's heads.
const FEW_BYTES: usize = 48 << 10;

/// The keys a block of `index_scores_few` scores, a thread a key.
const FEW_KEYS: u32 = 64;

/// The head width `index_tiles` takes.
const INDEX_TILE_DIMS: usize = 128;

/// Keys and tokens a block of `index_tiles` takes.
const INDEX_TILE_KEYS: usize = 128;
const INDEX_TILE_TOKENS: usize = 32;

/// Keys a block of `index_tiles_few` takes, and the most heads of a token.
const INDEX_FEW_KEYS: usize = 32;
const INDEX_FEW_HEADS: usize = 32;

/// Keys and tokens a block of `index_tiles_near` takes, and the most heads of a token.
const INDEX_NEAR_KEYS: usize = 128;
const INDEX_NEAR_TOKENS: usize = 32;
const INDEX_NEAR_HEADS: usize = 32;

/// The most tokens that pick from scores in f16 however few keys they see.
pub(crate) const INDEX_MOST_TOKENS_OF_FEW_KEYS: usize = 512;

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

impl NearFrom {
    /// Whether a pass of `seen` is one of these.
    const fn holds(self, seen: Seen) -> bool {
        let Seen { tokens, keys, .. } = seen;
        tokens >= self.tokens
            && (tokens > FEW_TOKENS || tokens * keys >= self.scores_of_few)
            && (tokens <= INDEX_MOST_TOKENS_OF_FEW_KEYS || keys >= self.keys_of_many)
    }
}

impl Seen {
    /// What the tokens of `run` see of it.
    fn of(self, run: &Range<usize>) -> Self {
        let first = u32::try_from(run.start).expect("tokens fit in u32");
        Self {
            start: Position(self.start.0 + first),
            tokens: run.len(),
            ..self
        }
    }

    /// The key count, tokens, start and ratio, as the kernels take them.
    pub(crate) fn args(self) -> [i32; 4] {
        let start = i32::try_from(self.start.0).expect("positions fit in i32");
        [int(self.keys), int(self.tokens), start, int(self.ratio)]
    }

    /// The most index keys that one of the tokens sees.
    pub(crate) fn most(self) -> usize {
        ((self.start.0 as usize + self.tokens) / self.ratio).min(self.keys)
    }
}

/// Of a picking kernel's `forms`, whose threads load 8, 16, 32 and 64 scores at once, the fastest
/// for tokens of `scores` scores each, `many` of them or few: the first that holds them all, as it
/// loads them once. For few tokens that of 64 costs more than the three loads of 16 it saves, but not
/// four. More scores than any holds go to that of 16.
// TODO: have yas time them: over 4,300 to 5,800 scores of a token, 32 takes 1.2 us less than 8 on an A40, 0.5 more on an RTX 2080 Ti.
pub(crate) fn picking<F>(forms: [&F; 4], scores: usize, many: bool) -> &F {
    let [eight, sixteen, thirty_two, sixty_four] = forms;
    match scores.div_ceil(8 * THREADS as usize) {
        0..=1 => eight,
        3..=4 => thirty_two,
        5..=6 if many => sixty_four,
        7..=8 => sixty_four,
        _ => sixteen,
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

/// Where tokens' best index keys go: up to `k` a token into its `k` slots of `picks`, and how many into `counts`.
#[derive(Debug)]
pub struct Best<'a> {
    pub k: usize,
    pub picks: &'a mut Slice<u32>,
    pub counts: &'a mut Slice<i32>,
}

/// The indexer's kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct IndexKernels<'g> {
    pub(crate) gpu: &'g Gpu,
    functions: Index<Function>,
    /// By how many scores a thread loads at once: 8 or 16.
    pick_in_cluster: Option<[Function; 2]>,
    pick_near_in_cluster: Option<Function>,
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
            .map(|kernels| {
                let [eight, sixteen] = kernels.index_pick;
                Ok::<_, GpuError>([load(eight)?, load(sixteen)?])
            })
            .transpose()?;
        let pick_near_in_cluster = clustered
            .map(|kernels| load(kernels.index_pick_near))
            .transpose()?;
        let wide = match gpu.backend().index_wide() {
            IndexWide::Tiles {
                all,
                few,
                near,
                near_from,
            } => IndexWide::Tiles {
                all: load(all)?,
                few: load(few)?,
                near: [load(near[0])?, load(near[1])?],
                near_from,
            },
            IndexWide::Scores => IndexWide::Scores,
        };
        Ok(Self {
            gpu,
            functions,
            pick_in_cluster,
            pick_near_in_cluster,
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
            let seen = seen.of(&run);
            let queries = queries.slice(run.start * width..run.end * width);
            let weights = weights.slice(run.start * heads.count..run.end * heads.count);
            let scores = self.scores(&queries, &weights, keys, heads, seen)?;
            pick(&scores, seen, run)?;
        }
        Ok(())
    }

    /// The keys that [`IndexKernels::pick`] takes of each token's [`IndexKernels::scores`], into `best`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// As [`IndexKernels::scores`], and when no token sees a key.
    pub fn best(
        &self,
        queries: &Slice<f32>,
        weights: &Slice<f32>,
        keys: &Slice<f32>,
        heads: IndexHeads,
        seen: Seen,
        best: Best,
    ) -> Result<(), GpuError> {
        let Best { k, picks, counts } = best;
        // TODO: check at the start that the card's tensor cores round as the bound of `index_pick_near` takes them to, at most 2^-23 of the largest value a product, and score in f32 where they do not.
        // TODO: have yas time from which counts it does, once its trials have indexers pick: 2,048 tokens take 7 us longer so at
        // 1,024 keys and 15 us less at 1,280 (A40).
        if let IndexWide::Tiles {
            near, near_from, ..
        } = &self.wide
            && heads.dim == INDEX_TILE_DIMS
            && heads.count <= INDEX_NEAR_HEADS
            && near_from.holds(seen)
        {
            let best = Best { k, picks, counts };
            return self.best_near(near, [queries, weights, keys], heads, seen, best);
        }
        self.scores_in_runs(queries, weights, keys, heads, seen, |scores, seen, run| {
            let picks = &mut picks.slice_mut(run.start * k..run.end * k);
            self.pick(scores, seen, k, picks, &mut counts.slice_mut(run))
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
        queries: &View<f32>,
        weights: &View<f32>,
        keys: &Slice<f32>,
        heads: IndexHeads,
        seen: Seen,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(heads.dim.is_multiple_of(32), "heads of whole blocks of 32");
        if let IndexWide::Tiles { all, few, .. } = &self.wide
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
            // TODO: time tokens along x for OpenCL, which lacks `index_tiles_near`: 3 at 33,877 keys, 140 to 100 us in CUDA.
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
        let few =
            seen.tokens <= self.gpu.counts().index_few_tokens && heads.count <= INDEX_FEW_HEADS;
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
                u32::try_from(seen.tokens.div_ceil(tokens_each)).expect("blocks fit in u32"),
                u32::try_from(seen.keys.div_ceil(keys_each)).expect("blocks fit in u32"),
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

    /// [`IndexKernels::best`] of heads [`INDEX_TILE_DIMS`] wide from scores in f16, by the kernels
    /// `index_tiles_near` and `index_pick_near`, which works out in f32 those near the last picked.
    fn best_near(
        &self,
        [score, pick]: &[Function; 2],
        [queries, weights, keys]: [&Slice<f32>; 3],
        heads: IndexHeads,
        seen: Seen,
        best: Best,
    ) -> Result<(), GpuError> {
        let Best { k, picks, counts } = best;
        let (gpu, width) = (self.gpu, heads.count * heads.dim);
        // In place of a token's scores come the near keys', in f32, and at most a byte for each four keys.
        let row = seen.keys.next_multiple_of(4) + seen.keys.div_ceil(16).next_multiple_of(4);
        let (stride, count, most) = (int(2 * row), int(heads.count), int(k));
        let key_blocks = seen.keys.div_ceil(INDEX_NEAR_KEYS);
        for run in runs(seen.tokens, row) {
            let seen = seen.of(&run);
            let queries = queries.slice(run.start * width..run.end * width);
            let weights = weights.slice(run.start * heads.count..run.end * heads.count);
            let picks = &mut picks.slice_mut(run.start * k..run.end * k);
            let counts = &mut counts.slice_mut(run);
            // SAFETY: of each the values read are written below: the scores of the keys a token sees, where it
            // sees more than it picks, and the lengths of those the last token sees.
            let (mut scores, mut longest) = unsafe {
                (
                    gpu.unwritten::<f32>(seen.tokens * row)?,
                    gpu.unwritten::<f32>(2 * key_blocks)?,
                )
            };
            let [key_count, tokens, start, ratio] = seen.args();
            let blocks = |of: usize| u32::try_from(of).expect("blocks fit in u32");
            let config = LaunchConfig {
                grid_dim: (
                    blocks(seen.tokens.div_ceil(INDEX_NEAR_TOKENS)),
                    blocks(key_blocks),
                    1,
                ),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = gpu.launcher(score);
            launch.arg(&mut longest).arg(&mut scores).arg(&stride);
            launch.arg(&queries).arg(&weights).arg(keys);
            launch.arg(&key_count).arg(&tokens).arg(&count);
            launch.arg(&heads.scale).arg(&start).arg(&ratio).arg(&most);
            gpu.timed(c"index_tiles_near", 0, || {
                // SAFETY: a block reads its tokens' heads and weights and its keys, and writes their scores
                // within the tokens' rows and its keys' lengths.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
            let choice = Choice::NearKeys {
                keys: blocks(seen.keys.next_power_of_two()),
            };
            let clustered = self.pick_near_in_cluster.as_ref();
            let begun = begun_pick(gpu, clustered.is_some(), (seen.tokens, seen.keys));
            let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
            gpu.choose(choice, seen.tokens, begun, runs, |way| {
                let each = gpu.cluster(CLUSTER);
                let (mut launch, grid_dim) = match clustered {
                    Some(function) if way == Way::InCluster => (
                        gpu.clustered_launcher(function, each),
                        (each, blocks(seen.tokens), 1),
                    ),
                    _ => (gpu.launcher(pick), (blocks(seen.tokens), 1, 1)),
                };
                let config = LaunchConfig {
                    grid_dim,
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: near_shared(heads.count),
                };
                launch.arg(&mut scores).arg(&stride).arg(&longest);
                launch.arg(&queries).arg(&weights).arg(keys);
                launch.arg(&count).arg(&heads.scale);
                launch.arg(picks).arg(counts).arg(&most);
                launch.arg(&key_count).arg(&start).arg(&ratio);
                gpu.timed(c"index_pick_near", 0, || {
                    // SAFETY: a block, or a cluster of them, reads its token's heads and weights, the keys and their
                    // lengths, and writes its token's scores, picks and count.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })
            })?;
        }
        Ok(())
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
        let f = &self.functions;
        let forms = [
            &f.index_pick_8,
            &f.index_pick_16,
            &f.index_pick_32,
            &f.index_pick_64,
        ];
        let functions = (forms, self.pick_in_cluster.as_ref());
        let sizes = (seen.tokens, seen.most());
        let choice = |keys| Choice::PickedKeys {
            keys,
            of_blocks: false,
        };
        pick_keys(self.gpu, functions, sizes, choice, |mut launch, config| {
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

/// Values from which a pick begins in a cluster: more than 8 for each thread of a block.
const CLUSTER_FROM: usize = 2048;

/// The way that picks of up to `keys` keys for each of `tokens` tokens begin with, before yas has timed any: in
/// clusters, where there are such kernels, of many keys and while the clusters of all tokens run at once.
fn begun_pick(gpu: &Gpu, clustered: bool, (tokens, keys): (usize, usize)) -> Way {
    if clustered && keys > CLUSTER_FROM && gpu.runs_clusters(tokens) {
        Way::InCluster
    } else {
        Way::Spread
    }
}

/// Picks the best of up to `keys` keys for each of `tokens` tokens by `launch_by`: given a launch of the one of `forms`
/// that [`picking`] gives, a block a token, or of one that takes a cluster, whichever is sooner by the times of the
/// `choice` for that many keys, a power of two.
pub(crate) fn pick_keys<'a>(
    gpu: &'a Gpu,
    (forms, clustered): ([&'a Function; 4], Option<&'a [Function; 2]>),
    (tokens, keys): (usize, usize),
    choice: impl FnOnce(u32) -> Choice,
    launch_by: impl FnOnce(Launch<'a>, LaunchConfig) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    let count = |n: usize| u32::try_from(n).expect("counts fit in u32");
    let block_dim = (THREADS, 1, 1);
    let config = |grid_dim| LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    };
    let choice = choice(count(keys.next_power_of_two()));
    let begun = begun_pick(gpu, clustered.is_some(), (tokens, keys));
    let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
    gpu.choose(choice, tokens, begun, runs, |way| match clustered {
        Some([eight, sixteen]) if way == Way::InCluster => {
            let blocks = gpu.cluster(CLUSTER);
            let held_by_eight = 8 * (THREADS * blocks) as usize;
            let function = if keys <= held_by_eight {
                eight
            } else {
                sixteen
            };
            let launch = gpu.clustered_launcher(function, blocks);
            launch_by(launch, config((blocks, count(tokens), 1)))
        }
        _ => {
            let many = tokens > gpu.multiprocessors() as usize;
            let launch = gpu.launcher(picking(forms, keys, many));
            launch_by(launch, config((count(tokens), 1, 1)))
        }
    })
}

/// The shared memory a block of `index_pick_near` takes for a token's `heads` heads and what weighs them.
fn near_shared(heads: usize) -> u32 {
    let bytes = heads * (INDEX_TILE_DIMS + 1) * size_of::<f32>();
    u32::try_from(bytes).expect("heads fit in shared memory")
}

/// The runs of `tokens` tokens whose scores of `keys` keys each are at most [`MOST_SCORES`], or a
/// token alone.
fn runs(tokens: usize, keys: usize) -> impl Iterator<Item = Range<usize>> {
    let each = (MOST_SCORES / keys).max(1);
    (0..tokens)
        .step_by(each)
        .map(move |from| from..(from + each).min(tokens))
}

/// The score of each of `keys` for a token, a head's product with it, zero in place of a negative one, times the head's
/// weight, summed over its `heads`, one a weight of `weights`.
pub(crate) fn scores(heads: &[f32], weights: &[f32], keys: &[f32]) -> Vec<f32> {
    let dim = heads.len() / weights.len();
    let score = |key| {
        let each = heads.chunks_exact(dim).zip(weights);
        each.map(|(head, weight)| dot(head, key).max(0.0) * weight)
            .sum()
    };
    keys.chunks_exact(dim).map(score).collect()
}

/// The `k` positions of `allowed` with the highest `scores`, in position order.
pub(crate) fn top(scores: &[f32], mut allowed: Vec<usize>, k: usize) -> Vec<usize> {
    if k < allowed.len() {
        allowed.select_nth_unstable_by(k - 1, |a, b| scores[*b].total_cmp(&scores[*a]));
        allowed.truncate(k);
    }
    allowed.sort_unstable();
    allowed
}
