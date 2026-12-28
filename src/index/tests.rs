use super::{Exact, IndexHeads, IndexKernels, MOST_SCORES, Seen, THREADS, picking, runs};
use crate::fixture::values;
use crate::gpu::{
    Architecture, LaunchConfig, Slice, architecture, each_architecture, own_blackwell,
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
            scale: 0.5,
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

impl Case {
    /// How many keys token `token` sees.
    fn visible(&self, token: usize) -> usize {
        visible(self.start + token, self.ratio, self.keys)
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
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let mut want: Vec<u32> = order.iter().take(k).map(|&i| u32::try_from(i).unwrap()).collect();
            want.sort_unstable();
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
}
