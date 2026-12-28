use super::{Indexer, candidate_blocks, top};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::kernels::{Blocks, Kernels};
use crate::deepseek41::load::Loader;
use crate::gpu::each_architecture;
use crate::index::Seen;
use crate::tokens::Position;
use crate::weights::read_in;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::LazyLock;

/// The model's kernels on each of [`each_architecture`].
static KERNELS: LazyLock<Vec<Kernels<'static>>> = LazyLock::new(|| {
    let gpus = each_architecture().iter();
    gpus.map(|gpu| Kernels::new(gpu).unwrap()).collect()
});

#[test]
fn keys_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let latents = Reference::open("compressor.gguf");
    let reference = Reference::open("indexer.gguf");
    for layer in [2, 4] {
        let weights = Loader::new(tiny.gguf(), config.clone()).indexer(layer, true);
        let mut indexer = Indexer::new(weights.unwrap(), &config, layer);
        read_in(tiny.gguf(), indexer.weights_mut()).unwrap();
        let latents = latents.floats(&format!("compressor.{layer}.latents"));
        let (first, rest) = latents.split_at(3 * config.attention.head_dim);
        let keys = [indexer.keys(first, 0), indexer.keys(rest, 3)].concat();
        let want = reference.floats(&format!("indexer.{layer}.keys"));
        assert_close(&keys, &want, 1e-6, &format!("layer {layer}"));
    }
}

proptest! {
    /// The newest block always stays, beside the blocks with the best scores, up to `keep`.
    #[test]
    fn candidate_blocks_keep_the_newest_and_the_best(
        scores in vec(-10.0_f32..10.0, 1..60),
        keep in 1_usize..6,
        block_size in 1_usize..5,
    ) {
        let blocks = scores.len().div_ceil(block_size);
        let kept = candidate_blocks(&scores, keep, block_size);
        prop_assert!(kept.windows(2).all(|w| w[0] < w[1]), "{kept:?} in order");
        prop_assert_eq!(kept.len(), keep.min(blocks));
        prop_assert_eq!(kept.last(), Some(&(blocks - 1)));
        let best = |b: usize| {
            let block = scores.chunks(block_size).nth(b).unwrap();
            block.iter().fold(f32::MIN, |m, s| m.max(*s))
        };
        let weakest = kept[..kept.len() - 1].iter().map(|&b| best(b)).fold(f32::MAX, f32::min);
        for dropped in (0..blocks).filter(|b| !kept.contains(b)) {
            prop_assert!(best(dropped) <= weakest, "dropped {dropped} beats a kept block");
        }
    }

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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// The GPU keeps the blocks of keys that the host keeps for each token, and picks what the host picks among them.
    #[test]
    fn candidates_and_the_picks_among_them_are_the_hosts(
        kernels in select(KERNELS.iter().collect::<Vec<_>>()),
        tokens in 1_usize..4,
        order in (1_u16..20_000).prop_flat_map(|keys| Just((0..keys).collect::<Vec<_>>()).prop_shuffle()),
        (keep, block) in (1_usize..3000, 1_usize..9),
        k in 1_usize..600,
        unseen in 0_usize..4,
    ) {
        let (gpu, keys) = (kernels.gpu, order.len());
        // No two scores of a token are equal, as the host takes any of equal ones.
        let row = |token: usize| order.iter().cycle().skip(token * 7).take(keys).map(|&score| f32::from(score));
        let scores: Vec<f32> = (0..tokens).flat_map(row).collect();
        let start = Position(u32::try_from(keys.saturating_sub(unseen)).unwrap());
        let seen = Seen { start, tokens, ratio: 1, keys };
        let on_gpu = gpu.upload(&scores).unwrap();
        let room = |slots: usize| (gpu.zeroed::<u32>(tokens * slots).unwrap(), gpu.zeroed::<i32>(tokens).unwrap());
        let ((mut list, mut held), (mut picks, mut counts)) = (room(keep), room(k));
        let (list_to, held_to) = (&mut list.slice_mut(..), &mut held.slice_mut(..));
        kernels.candidate_blocks(&on_gpu, seen, block, keep, list_to, held_to).unwrap();
        let blocks = Blocks { list: &list.slice(..), counts: &held.slice(..), keep, block };
        let (picks_to, counts_to) = (&mut picks.slice_mut(..), &mut counts.slice_mut(..));
        kernels.index_pick(&on_gpu, seen, Some(blocks), k, picks_to, counts_to).unwrap();
        let ids = |rows: &[u32], counts: &[i32], slots: usize, token: usize| -> Vec<usize> {
            let count = usize::try_from(counts[token]).unwrap();
            rows[token * slots..][..count].iter().map(|&id| id as usize).collect()
        };
        let (list, held) = (gpu.download(&list).unwrap(), gpu.download(&held).unwrap());
        let (picks, counts) = (gpu.download(&picks).unwrap(), gpu.download(&counts).unwrap());
        for token in 0..tokens {
            let visible = (start.0 as usize + token + 1).min(keys);
            let row = &scores[token * keys..][..visible];
            let want = candidate_blocks(row, keep, block);
            prop_assert_eq!(&ids(&list, &held, keep, token), &want);
            let allowed = want.iter().flat_map(|b| b * block..((b + 1) * block).min(visible)).collect();
            prop_assert_eq!(ids(&picks, &counts, k, token), top(row, allowed, k));
        }
    }
}
