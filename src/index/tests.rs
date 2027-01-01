use super::{
    Best, CLUSTER_FROM, Exact, INDEX_TILE_DIMS, IndexHeads, IndexKernels, IndexWide, MOST_SCORES,
    Seen, THREADS, begun_pick, picking, runs, top,
};
use crate::fixture::values;
use crate::gpu::{
    Architecture, LaunchConfig, Slice, Way, architecture, each_architecture, own_blackwell,
};
use crate::ops::dot;
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::ops::Range;
use std::sync::LazyLock;

/// The kernels on each of [`each_architecture`].
static KERNELS: LazyLock<Vec<IndexKernels<'static>>> = LazyLock::new(|| {
    each_architecture()
        .iter()
        .map(|gpu| IndexKernels::new(gpu).unwrap())
        .collect()
});

/// The kernels on the GPU of [`own_blackwell`].
static KERNELS_IN_CLUSTERS: LazyLock<Option<IndexKernels<'static>>> =
    LazyLock::new(|| own_blackwell().map(|gpu| IndexKernels::new(gpu).unwrap()));

/// The kernels on the one of [`each_architecture`] of `architecture`.
fn kernels_of(architecture: Architecture) -> &'static IndexKernels<'static> {
    KERNELS
        .iter()
        .find(|kernels| kernels.gpu.architecture() == architecture)
        .unwrap()
}

/// An indexer's heads, their weights and the keys they score, the first token at `start`.
#[derive(Clone, Debug)]
struct Case {
    shape: IndexHeads,
    tokens: usize,
    keys: usize,
    queries: Vec<f32>,
    weights: Vec<f32>,
    rows: Vec<f32>,
    start: usize,
    ratio: usize,
}

/// The scale of the drawn heads' weights.
const SCALE: f32 = 0.5;

/// Cases of heads and keys that f16 holds, and of others.
fn cases() -> impl Strategy<Value = Case> {
    let shapes = (1_usize..9, select(vec![32_usize, 128]), any::<bool>());
    let sizes = (1_usize..70, 1_usize..300, 0_usize..600, 1_usize..5);
    (shapes, sizes).prop_flat_map(|((count, dim, halved), (tokens, keys, start, ratio))| {
        let value = if halved {
            // Multiples of 1/64 up to 2.
            (-128_i16..128).prop_map(|v| f32::from(v) / 64.0).boxed()
        } else {
            (-1.0_f32..1.0).boxed()
        };
        let shape = IndexHeads {
            count,
            dim,
            scale: SCALE,
            exact: if halved { Exact::InF16 } else { Exact::InF32 },
        };
        let queries = vec(value.clone(), tokens * count * dim);
        let weights = vec(0.0_f32..1.0, tokens * count);
        (queries, weights, vec(value, keys * dim)).prop_map(move |(queries, weights, rows)| Case {
            shape,
            tokens,
            keys,
            queries,
            weights,
            rows,
            start,
            ratio,
        })
    })
}

/// How the index keys that tokens pick from lie to each other.
#[derive(Clone, Copy, Debug)]
enum Keys {
    /// Each drawn by itself.
    Apart,
    /// So many keys over and over, so that scores tie.
    Repeated(usize),
    /// One key moved by up to so much of it, which f16 tells from the others by little or not at all.
    Near(f32),
    /// Each turned away from its token's heads or near them, so that many score zero.
    Away,
    /// One key moved by little, weighed so that each token's scores lie on both sides of the largest f16.
    PastF16,
}

/// What the values hold beside those drawn.
#[derive(Clone, Copy, Debug)]
enum Odd {
    Nothing,
    /// One weight, value of a head or value of a key that is NaN or infinite.
    Weight(f32),
    Head(f32),
    Key(f32),
    /// Every other head so small that f32 loses its squares, under a weight that makes up for it.
    Lost,
}

/// The largest f16.
const MOST: f32 = 65504.0;

/// Cases of `sizes`, the heads, tokens and keys, whose values f16 rounds or cannot hold, by which their scores tie or
/// lie close to each other.
fn close_cases(sizes: impl Strategy<Value = (usize, usize, usize)>) -> impl Strategy<Value = Case> {
    let lie = prop_oneof![
        Just(Keys::Apart),
        (1_usize..400).prop_map(Keys::Repeated),
        select(vec![1e-2_f32, 1e-3, 1e-5]).prop_map(Keys::Near),
        Just(Keys::Away),
        Just(Keys::PastF16),
    ];
    let unbounded = || select(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    let odd = prop_oneof![
        4 => Just(Odd::Nothing),
        1 => unbounded().prop_map(Odd::Weight),
        1 => unbounded().prop_map(Odd::Head),
        1 => unbounded().prop_map(Odd::Key),
        1 => Just(Odd::Lost),
    ];
    // Of 1e-6 and 1e4 f16 loses the scores, of 1e6 the keys too.
    let size = select(vec![1.0_f32, 1.0, 1e-6, 1e4, 1e6]);
    let seen = (0_usize..6000, 1_usize..3);
    (lie, odd, size, sizes, seen, any::<u64>()).prop_map(
        |(lie, odd, size, (count, tokens, keys), (start, ratio), seed)| {
            let shape = IndexHeads {
                count,
                dim: INDEX_TILE_DIMS,
                scale: SCALE,
                exact: Exact::InF32,
            };
            let mut case = Case {
                shape,
                tokens,
                keys,
                queries: values(seed, tokens * count * shape.dim, 1.0),
                weights: values(seed ^ 2, tokens * count, 1.0),
                rows: values(seed ^ 1, keys * shape.dim, size),
                start,
                ratio,
            };
            case.lay(lie);
            case.spoil(odd, seed);
            case
        },
    )
}

/// Moves each of the keys `rows` but the first, `dim` wide, to within `by` of itself from the first.
fn draw_near(rows: &mut [f32], dim: usize, by: f32) {
    let (first, others) = rows.split_at_mut(dim);
    for row in others.chunks_exact_mut(dim) {
        for (v, &near) in row.iter_mut().zip(&*first) {
            *v = near + *v * by;
        }
    }
}

/// The `k` keys with the highest of a token's `scores` in key order, an earlier of equal ones before a later one.
fn highest(scores: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(k);
    order.sort_unstable();
    order.iter().map(|&i| u32::try_from(i).unwrap()).collect()
}

impl Case {
    /// Has the drawn keys `lie` to each other as told.
    fn lay(&mut self, lie: Keys) {
        let IndexHeads { count, dim, .. } = self.shape;
        let rows = &mut self.rows;
        match lie {
            Keys::Apart => {}
            Keys::Repeated(each) => {
                for at in (each * dim..rows.len()).step_by(dim) {
                    rows.copy_within(at - each * dim..at - (each - 1) * dim, at);
                }
            }
            Keys::Near(by) => draw_near(rows, dim, by),
            Keys::Away => {
                for v in &mut self.queries {
                    *v = v.abs();
                }
                for (key, row) in rows.chunks_exact_mut(dim).enumerate() {
                    let to = if key % 5 == 0 { 1.0 } else { -1.0 };
                    for v in row {
                        *v = v.abs() * to;
                    }
                }
            }
            Keys::PastF16 => {
                draw_near(rows, dim, 1e-3);
                let heads = self.queries.chunks_exact(count * dim);
                for (heads, weights) in heads.zip(self.weights.chunks_exact_mut(count)) {
                    let products = heads
                        .chunks_exact(dim)
                        .map(|head| dot(head, &rows[..dim]).max(0.0));
                    let score: f32 = (products.zip(&*weights))
                        .map(|(product, weight)| product * weight * SCALE)
                        .sum();
                    if score != 0.0 {
                        for weight in weights {
                            *weight *= MOST / score;
                        }
                    }
                }
            }
        }
    }

    /// Puts `odd` among the values, at a place by `seed`.
    fn spoil(&mut self, odd: Odd, seed: u64) {
        let put = |values: &mut [f32], value| {
            let place = seed % u64::try_from(values.len()).unwrap();
            values[usize::try_from(place).unwrap()] = value;
        };
        match odd {
            Odd::Nothing => {}
            Odd::Weight(value) => put(&mut self.weights, value),
            Odd::Head(value) => put(&mut self.queries, value),
            Odd::Key(value) => put(&mut self.rows, value),
            Odd::Lost => {
                let heads = self.queries.chunks_exact_mut(self.shape.dim);
                for (head, weight) in heads.zip(&mut self.weights).step_by(2) {
                    for v in head {
                        *v *= 1e-30;
                    }
                    *weight *= 1e30;
                }
            }
        }
    }

    /// How many keys token `token` sees.
    fn visible(&self, token: usize) -> usize {
        visible(self.start + token, self.ratio, self.keys)
    }

    /// Checks that `kernels` pick for each token the `k` keys it sees with the highest f32 scores, from ones in f16
    /// where they have those.
    fn picks_its_best(&self, kernels: &IndexKernels, k: usize) -> Result<(), TestCaseError> {
        let gpu = kernels.gpu;
        let on_gpu = |values: &[f32]| gpu.upload(values).unwrap();
        let (queries, weights) = (on_gpu(&self.queries), on_gpu(&self.weights));
        let rows = on_gpu(&self.rows);
        let seen = Seen {
            start: Position(u32::try_from(self.start).unwrap()),
            tokens: self.tokens,
            ratio: self.ratio,
            keys: self.keys,
        };
        let mut picks = gpu.zeroed::<u32>(self.tokens * k).unwrap();
        let mut counts = gpu.zeroed::<i32>(self.tokens).unwrap();
        let best = Best {
            k,
            picks: &mut picks,
            counts: &mut counts,
        };
        match &kernels.wide {
            IndexWide::Tiles { near, .. } => {
                kernels.best_near(near, [&queries, &weights, &rows], self.shape, seen, best)
            }
            IndexWide::Scores => kernels.best(&queries, &weights, &rows, self.shape, seen, best),
        }
        .unwrap();
        let picks = gpu.download(&picks).unwrap();
        let counts = gpu.download(&counts).unwrap();
        let scores = self.scores(kernels, 0..self.tokens);
        for token in 0..self.tokens {
            let want = highest(&scores[token * self.keys..][..self.visible(token)], k);
            let count = usize::try_from(counts[token]).unwrap();
            prop_assert_eq!(count, want.len(), "token {}", token);
            prop_assert_eq!(
                &picks[token * k..][..want.len()],
                &want[..],
                "token {}",
                token
            );
        }
        Ok(())
    }

    /// The scores of a pass of `tokens` on the GPU, a row of [`Case::keys`] a token.
    fn scores(&self, kernels: &IndexKernels, tokens: Range<usize>) -> Vec<f32> {
        let gpu = kernels.gpu;
        let seen = Seen {
            start: Position(u32::try_from(self.start + tokens.start).unwrap()),
            tokens: tokens.len(),
            ratio: self.ratio,
            keys: self.keys,
        };
        let part = |values: &[f32], each: usize| {
            gpu.upload(&values[tokens.start * each..tokens.end * each])
                .unwrap()
        };
        let queries = part(&self.queries, self.shape.count * self.shape.dim);
        let weights = part(&self.weights, self.shape.count);
        let rows = gpu.upload(&self.rows).unwrap();
        let (queries, weights) = (queries.slice(..), weights.slice(..));
        let scores = kernels.scores(&queries, &weights, &rows, self.shape, seen);
        gpu.download(&scores.unwrap()).unwrap()
    }
}

/// Runs take every token once, in order, as many at once as the memory for scores holds.
#[test]
fn runs_take_each_token_once_and_fit_in_memory() {
    for (tokens, keys) in [
        (1, 1),
        (8192, 100),
        (8192, 262_144),
        (3, MOST_SCORES + 1),
        (0, 5),
    ] {
        let runs: Vec<_> = runs(tokens, keys).collect();
        assert!(
            runs.iter().cloned().flatten().eq(0..tokens),
            "{tokens} tokens, {keys} keys"
        );
        let fits = |run: &Range<usize>| run.len() == 1 || run.len() * keys <= MOST_SCORES;
        assert!(runs.iter().all(fits), "{tokens} tokens, {keys} keys");
        let full = |run: &Range<usize>| (run.len() + 1) * keys > MOST_SCORES;
        assert!(
            runs.iter().rev().skip(1).all(full),
            "{tokens} tokens, {keys} keys"
        );
    }
}

/// Scored in more than one run, each token has the scores of its own heads, weights and position.
#[test]
fn runs_give_each_token_its_own_scores() {
    let (tokens, dim, keys) = (257, 32, MOST_SCORES / 256);
    let value = |i: usize| f32::from(u8::try_from(i % 251).unwrap()) / 64.0 - 2.0;
    for kernels in &*KERNELS {
        let gpu = kernels.gpu;
        let drawn = |n: usize| gpu.upload(&(0..n).map(value).collect::<Vec<_>>()).unwrap();
        let (queries, weights, rows) = (drawn(tokens * dim), drawn(tokens), drawn(keys * dim));
        let shape = IndexHeads {
            count: 1,
            dim,
            scale: 1.0,
            exact: Exact::InF16,
        };
        let from = |token: usize, tokens| Seen {
            start: Position(u32::try_from(keys / 2 + token).unwrap()),
            tokens,
            ratio: 1,
            keys,
        };
        let mut ran = Vec::new();
        let check = |scores: &Slice<f32>, _: Seen, run: Range<usize>| {
            let scores = gpu.download(scores)?;
            for token in [run.start, run.end - 1] {
                let query = queries.slice(token * dim..(token + 1) * dim);
                let weight = weights.slice(token..=token);
                let alone = kernels.scores(&query, &weight, &rows, shape, from(token, 1))?;
                let visible = visible(keys / 2 + token, 1, keys);
                let got = &scores[(token - run.start) * keys..][..visible];
                assert!(got == &gpu.download(&alone)?[..visible], "token {token}");
            }
            ran.push(run);
            Ok(())
        };
        let whole = from(0, tokens);
        (kernels.scores_in_runs(&queries, &weights, &rows, shape, whole, check)).unwrap();
        assert_eq!(ran, [0..256, 256..257]);
    }
}

/// How many keys a token at `position` sees.
fn visible(position: usize, ratio: usize, keys: usize) -> usize {
    ((position + 1) / ratio).min(keys)
}

/// Scores go to the form that holds them all with the fewest a thread, few tokens' past 8,192 to that of 64 only once that
/// of 16 loads four times, and what no form holds to that of 16.
#[test]
fn scores_go_to_the_form_that_holds_them() {
    for (scores, few, many) in [
        (0, 8, 8),
        (2048, 8, 8),
        (2049, 16, 16),
        (4096, 16, 16),
        (4097, 32, 32),
        (8192, 32, 32),
        (8193, 16, 64),
        (12_288, 16, 64),
        (12_289, 64, 64),
        (16_384, 64, 64),
        (16_385, 16, 16),
    ] {
        let picked = |many| *picking([&8, &16, &32, &64], scores, many);
        assert_eq!(
            (picked(false), picked(true)),
            (few, many),
            "{scores} scores"
        );
    }
}

/// Passes of enough tokens pick from scores in f16, those of a few from enough scores and those of many from enough keys.
#[cfg(feature = "warps")]
#[test]
fn passes_pick_from_f16_scores_from_enough_of_them() {
    use super::NearFrom;
    let from = NearFrom {
        tokens: 2,
        scores_of_few: 40_000,
        keys_of_many: 1000,
    };
    for (tokens, keys, near) in [
        (1, 100_000, false),
        (2, 19_999, false),
        (2, 20_000, true),
        (16, 2499, false),
        (16, 2500, true),
        (17, 1, true),
        (512, 1, true),
        (513, 999, false),
        (513, 1000, true),
    ] {
        let seen = Seen {
            start: Position(0),
            tokens,
            ratio: 1,
            keys,
        };
        assert_eq!(from.holds(seen), near, "{tokens} tokens, {keys} keys");
    }
}

/// Tokens, the keys that each has a score of, and the first token's position: some see fewer than a thread each, some
/// more than the threads of any form hold.
fn picks() -> impl Strategy<Value = (usize, usize, usize)> {
    prop_oneof![
        (1_usize..20, 1_usize..3000, 0_usize..3000),
        (1_usize..4, 2000_usize..20_000, Just(1 << 17)),
    ]
}

proptest! {
    /// The most keys a run is said to see are those of the token that sees the most.
    #[test]
    fn a_run_sees_the_most_that_a_token_sees(
        (start, tokens) in (0_u32..3000, 1_usize..300),
        ratio in 1_usize..5,
        keys in 0_usize..3000,
    ) {
        let seen = Seen { start: Position(start), tokens, ratio, keys };
        let of_tokens = (0..tokens).map(|token| visible(start as usize + token, ratio, keys));
        prop_assert_eq!(Some(seen.most()), of_tokens.max());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Each token scores each key it sees as the host does, up to the order of the f32 sums: over
    /// its heads, the head's product with the key, below zero taken as zero, times the head's
    /// weight and the scale; on the tensor cores too, where f16 holds the values and the GPU's
    /// module has them.
    #[test]
    fn tokens_score_the_keys_they_see_as_on_the_host(architecture in architecture(), case in cases()) {
        let IndexHeads { count, dim, scale, .. } = case.shape;
        let scores = case.scores(kernels_of(architecture), 0..case.tokens);
        for token in 0..case.tokens {
            let heads = case.queries[token * count * dim..][..count * dim].chunks_exact(dim);
            let weights = &case.weights[token * count..][..count];
            for (key, row) in case.rows.chunks_exact(dim).enumerate().take(case.visible(token)) {
                let want: f32 = (heads.clone().zip(weights))
                    .map(|(head, weight)| dot(head, row).max(0.0) * weight * scale)
                    .sum();
                let got = scores[token * case.keys + key];
                prop_assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{token}, {key}: {got} for {want}");
            }
        }
    }

    /// A token scores each key it sees to the same bits in passes of any length: decoding picks
    /// the keys a longer pass would.
    #[test]
    fn a_token_scores_alike_in_passes_of_any_length(
        architecture in architecture(),
        case in cases(),
        each in 1_usize..20,
    ) {
        let kernels = kernels_of(architecture);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let whole = case.scores(kernels, 0..case.tokens);
        for from in (0..case.tokens).step_by(each) {
            let part = from..(from + each).min(case.tokens);
            let scores = case.scores(kernels, part.clone());
            for (token, row) in part.zip(scores.chunks_exact(case.keys)) {
                let seen = case.visible(token);
                prop_assert_eq!(bits(&row[..seen]), bits(&whole[token * case.keys..][..seen]), "token {}", token);
            }
        }
    }

    /// Each token picks, in key order, the `k` keys it sees with the highest scores, an earlier of
    /// equal scores before a later one, and all it sees when they are at most `k`.
    #[test]
    fn tokens_pick_their_best_keys_earliest_first(
        architecture in architecture(),
        ((tokens, keys, start), scores) in (picks(), any::<bool>()).prop_flat_map(|(picks, few)| {
            // Few values, so that equal scores are common, or any of a range.
            let scores = if few {
                vec((0_u8..8).prop_map(f32::from), picks.1).boxed()
            } else {
                vec(-100.0_f32..100.0, picks.1).boxed()
            };
            (Just(picks), scores)
        }),
        k in prop_oneof![1_usize..600, 1_usize..3000],
        ratio in 1_usize..5,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        // Each token has the scores of the one before, seven keys on.
        let scores: Vec<f32> =
            (0..tokens).flat_map(|token| scores.iter().cycle().skip(token * 7).take(keys).copied()).collect();
        let seen = Seen { start: Position(u32::try_from(start).unwrap()), tokens, ratio, keys };
        let on_gpu = gpu.upload(&scores).unwrap();
        let (mut picks, mut counts) = (gpu.zeroed::<u32>(tokens * k).unwrap(), gpu.zeroed::<i32>(tokens).unwrap());
        kernels.pick(&on_gpu, seen, k, &mut picks.slice_mut(..), &mut counts.slice_mut(..)).unwrap();
        let (picks, counts) = (gpu.download(&picks).unwrap(), gpu.download(&counts).unwrap());
        for token in 0..tokens {
            let row = &scores[token * keys..][..keys];
            let n = visible(start + token, ratio, keys);
            let want = highest(&row[..n], k);
            let count = usize::try_from(counts[token]).unwrap();
            prop_assert_eq!(count, want.len());
            prop_assert_eq!(&picks[token * k..][..count], &want[..]);
        }
    }

    /// A cluster picks the keys that a block picks, by either kernel: few values with many ties or any, up to more than a
    /// cluster loads at once.
    #[test]
    fn a_cluster_picks_the_keys_that_a_block_picks(
        (keys, k) in prop_oneof![(1_usize..3000, 0_usize..600), (16_000_usize..40_000, 1_usize..600)],
        (tokens, start) in (1_usize..4, 0_usize..40_000),
        few in any::<bool>(),
        ahead in 0_usize..2,
        seed in any::<u64>(),
    ) {
        let Some(gpu) = own_blackwell() else { return Ok(()) };
        let kernels = KERNELS_IN_CLUSTERS.as_ref().expect("the kernels of the same GPU");
        let clustered = &kernels.pick_in_cluster.as_ref().expect("kernels in clusters")[ahead];
        let mut scores = values(seed, tokens * keys, 100.0);
        if few {
            for score in &mut scores {
                *score = (*score / 25.0).round();
            }
        }
        let on_gpu = gpu.upload(&scores).unwrap();
        let seen = Seen { start: Position(u32::try_from(start).unwrap()), tokens, ratio: 1, keys };
        let [key_count, _, first, ratio] = seen.args();
        let [stride, most] = [keys, k].map(crate::rows::int);
        let count = |n: usize| u32::try_from(n).unwrap();
        let picked = |in_cluster: bool| {
            let (mut picks, mut counts) =
                (gpu.zeroed::<u32>((tokens * k).max(1)).unwrap(), gpu.zeroed::<i32>(tokens).unwrap());
            let blocks = gpu.cluster(crate::gpu::CLUSTER);
            let (mut launch, grid_dim) = if in_cluster {
                (gpu.clustered_launcher(clustered, blocks), (blocks, count(tokens), 1))
            } else {
                (gpu.launcher(&kernels.functions.index_pick_8), (count(tokens), 1, 1))
            };
            launch.arg(&on_gpu).arg(&stride).arg(&mut picks).arg(&mut counts);
            launch.arg(&most).arg(&key_count).arg(&first).arg(&ratio);
            let config = LaunchConfig { grid_dim, block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: as `IndexKernels::pick`.
            unsafe { launch.launch(config) }.unwrap();
            (gpu.download(&picks).unwrap(), gpu.download(&counts).unwrap())
        };
        prop_assert!(picked(true) == picked(false));
    }

    /// The best keys of many tokens are those with the highest f32 scores, however close the others lie, whatever f16
    /// makes of them and however many tie.
    #[test]
    fn the_best_keys_are_those_of_the_f32_scores(
        architecture in architecture(),
        case in close_cases((1_usize..7, 1_usize..70, 1_usize..3000)),
        k in 1_usize..1200,
    ) {
        case.picks_its_best(kernels_of(architecture), k)?;
    }

    /// So are those that a cluster of blocks picks for each token.
    #[test]
    fn a_cluster_picks_the_best_keys_by_the_f32_scores(
        case in close_cases((1_usize..7, 1_usize..4, CLUSTER_FROM + 1..5000)),
        k in 1_usize..1200,
    ) {
        let Some(kernels) = &*KERNELS_IN_CLUSTERS else { return Ok(()) };
        let clustered = kernels.pick_near_in_cluster.is_some();
        let begun = begun_pick(kernels.gpu, clustered, (case.tokens, case.keys));
        prop_assert_eq!(begun, Way::InCluster);
        case.picks_its_best(kernels, k)?;
    }
}

proptest! {
    /// Picks are the best-scoring allowed positions, in position order.
    #[test]
    fn picks_take_the_best_allowed_scores(
        (scores, allowed) in (1_usize..40).prop_flat_map(|n| {
            let positions: Vec<usize> = (0..n).collect();
            (vec(-10.0_f32..10.0, n), proptest::sample::subsequence(positions, 1..=n))
        }),
        k in 1_usize..8,
    ) {
        let picked = top(&scores, allowed.clone(), k);
        prop_assert!(picked.windows(2).all(|w| w[0] < w[1]), "{picked:?} in order");
        prop_assert_eq!(picked.len(), k.min(allowed.len()));
        prop_assert!(picked.iter().all(|p| allowed.contains(p)));
        let weakest = picked.iter().map(|&p| scores[p]).fold(f32::MAX, f32::min);
        for left in allowed.iter().filter(|p| !picked.contains(p)) {
            prop_assert!(scores[*left] <= weakest, "{left} beats a pick");
        }
    }
}
