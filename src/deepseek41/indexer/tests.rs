use super::{Indexer, candidate_blocks, top};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::weights::read_in;
use proptest::collection::vec;
use proptest::prelude::*;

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
