use super::{IndexHeads, IndexKernels, Seen};
use crate::gpu::{Architecture, Gpu};
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::LazyLock;

/// The roomiest GPU of each architecture the machine has, shared by the tests of this process: the
/// tests run each architecture's module.
static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(|| {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap();
    ordinals
        .into_iter()
        .map(|ordinal| Gpu::new(ordinal).unwrap())
        .collect()
});

/// The kernels on each of [`GPUS`].
static KERNELS: LazyLock<Vec<IndexKernels<'static>>> = LazyLock::new(|| {
    GPUS.iter()
        .map(|gpu| IndexKernels::new(gpu).unwrap())
        .collect()
});

/// The architecture of one of [`GPUS`], each as likely.
fn architecture() -> impl Strategy<Value = Architecture> {
    select(GPUS.iter().map(Gpu::architecture).collect::<Vec<_>>())
}

/// The kernels on the one of [`GPUS`] of `architecture`.
fn kernels_of(architecture: Architecture) -> &'static IndexKernels<'static> {
    KERNELS
        .iter()
        .find(|kernels| kernels.gpu.architecture() == architecture)
        .unwrap()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// How many keys a token at `position` sees.
fn visible(position: usize, ratio: usize, keys: usize) -> usize {
    ((position + 1) / ratio).min(keys)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Each token scores each key it sees as the host does, up to the order of the f32 sums: over
    /// its heads, the head's product with the key, below zero taken as zero, times the head's
    /// weight and the scale.
    #[test]
    fn tokens_score_the_keys_they_see_as_on_the_host(
        architecture in architecture(),
        (heads, dim, tokens, keys, queries, weights, rows) in
            (1_usize..9, select(vec![32_usize, 128]), 1_usize..70, 1_usize..200)
                .prop_flat_map(|(heads, dim, tokens, keys)| (
                    Just(heads),
                    Just(dim),
                    Just(tokens),
                    Just(keys),
                    vec(-1.0_f32..1.0, tokens * heads * dim),
                    vec(0.0_f32..1.0, tokens * heads),
                    vec(-1.0_f32..1.0, keys * dim),
                )),
        start in 0_usize..500,
        ratio in 1_usize..5,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let seen = Seen { start: Position(u32::try_from(start).unwrap()), tokens, ratio, keys };
        let shape = IndexHeads { count: heads, dim, scale: 0.5 };
        let (q, w) = (gpu.upload(&queries).unwrap(), gpu.upload(&weights).unwrap());
        let k = gpu.upload(&rows).unwrap();
        let scores = kernels.scores(&q.slice(..), &w.slice(..), &k, shape, seen).unwrap();
        let scores = gpu.download(&scores).unwrap();
        for token in 0..tokens {
            for key in 0..visible(start + token, ratio, keys) {
                let want: f32 = (0..heads)
                    .map(|h| {
                        let head = &queries[(token * heads + h) * dim..][..dim];
                        dot(head, &rows[key * dim..][..dim]).max(0.0) * weights[token * heads + h] * 0.5
                    })
                    .sum();
                let got = scores[token * keys + key];
                prop_assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{token}, {key}: {got} for {want}");
            }
        }
    }

    /// A token scores each key it sees to the same bits alone as in a batch of any size.
    #[test]
    fn a_token_scores_alike_alone_and_in_a_batch(
        architecture in architecture(),
        (heads, dim, tokens, keys, queries, weights, rows) in
            (1_usize..9, select(vec![32_usize, 128]), 2_usize..70, 1_usize..300)
                .prop_flat_map(|(heads, dim, tokens, keys)| (
                    Just(heads),
                    Just(dim),
                    Just(tokens),
                    Just(keys),
                    vec(-1.0_f32..1.0, tokens * heads * dim),
                    vec(0.0_f32..1.0, tokens * heads),
                    vec(-1.0_f32..1.0, keys * dim),
                )),
        start in 0_usize..500,
        ratio in 1_usize..5,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let shape = IndexHeads { count: heads, dim, scale: 0.5 };
        let (q, w) = (gpu.upload(&queries).unwrap(), gpu.upload(&weights).unwrap());
        let k = gpu.upload(&rows).unwrap();
        let seen = |from: usize, tokens: usize| Seen {
            start: Position(u32::try_from(start + from).unwrap()),
            tokens,
            ratio,
            keys,
        };
        let all = kernels.scores(&q.slice(..), &w.slice(..), &k, shape, seen(0, tokens)).unwrap();
        let all = gpu.download(&all).unwrap();
        for token in 0..tokens {
            let mine = q.slice(token * heads * dim..(token + 1) * heads * dim);
            let its = w.slice(token * heads..(token + 1) * heads);
            let alone = kernels.scores(&mine, &its, &k, shape, seen(token, 1)).unwrap();
            let alone = gpu.download(&alone).unwrap();
            let n = visible(start + token, ratio, keys);
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            prop_assert_eq!(bits(&alone[..n]), bits(&all[token * keys..][..n]), "token {}", token);
        }
    }

    /// Each token picks, in key order, the `k` keys it sees with the highest scores, an earlier of
    /// equal scores before a later one, and all it sees when they are at most `k`.
    #[test]
    fn tokens_pick_their_best_keys_earliest_first(
        architecture in architecture(),
        (tokens, keys, scores) in (1_usize..20, 1_usize..3000, any::<bool>()).prop_flat_map(|(tokens, keys, few)| (
            Just(tokens),
            Just(keys),
            // Few values, so that equal scores are common, or any of a range.
            if few {
                vec((0_u8..8).prop_map(f32::from), tokens * keys).boxed()
            } else {
                vec(-100.0_f32..100.0, tokens * keys).boxed()
            },
        )),
        k in 1_usize..600,
        start in 0_usize..3000,
        ratio in 1_usize..5,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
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
}
