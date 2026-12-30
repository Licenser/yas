use super::selector::{Picked, Selector};
use super::{listed, padded, runs};
use crate::logits::Logits;
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::tokens::TokenId;
use crate::weights::Weights;
use proptest::prelude::*;

proptest! {
    /// Every token of a block attends over the last positions that the window reaches, oldest first, then over the
    /// block, up to itself where that is causal.
    #[test]
    fn a_token_attends_over_the_window_and_its_block(
        end in 0_usize..200,
        block in 1_usize..9,
        reach in 1_usize..64,
        causal in any::<bool>(),
    ) {
        let slots = reach + 16;
        let (list, counts) = listed(end, block, [reach, slots], causal);
        let each = list.len() / block;
        for (token, (list, count)) in list.chunks(each).zip(&counts).enumerate() {
            let last = end + if causal { token + 1 } else { block };
            let want: Vec<usize> = (end.saturating_sub(reach)..last).map(|at| at % slots).collect();
            let got: Vec<usize> = list[..usize::try_from(*count).unwrap()].iter().map(|&slot| slot as usize).collect();
            prop_assert_eq!(got, want);
        }
    }

    /// Runs hold every position once, in order, each in its slot of the window.
    #[test]
    fn runs_put_every_position_in_its_slot(start in 0_usize..300, count in 0_usize..200, slots in 1_usize..80) {
        let mut next = start;
        for (slot, run) in runs(start..start + count, slots) {
            prop_assert_eq!(run.start, next);
            prop_assert!(!run.is_empty() && slot + run.len() <= slots);
            prop_assert_eq!(slot, run.start % slots);
            next = run.end;
        }
        prop_assert_eq!(next, start + count);
    }

    /// A query beside zeros scores two key heads side by side as it scores its own of them, and its outputs are that
    /// one's values.
    #[test]
    fn a_padded_query_meets_its_own_key_head(block in 1_usize..9, pairs in 1_usize..5, group in 1_usize..9) {
        let kv_heads = 2 * pairs;
        let heads = group * kv_heads;
        let [queries, outputs] = padded(block, [heads, kv_heads]);
        prop_assert_eq!(outputs.len(), block * heads);
        for (head, &output) in outputs.iter().enumerate() {
            let own = head % heads / group;
            // The attention gives each pair of key heads as many wider queries as two groups have.
            prop_assert_eq!(head % heads / (2 * group), own / 2);
            let halves = [2 * head, 2 * head + 1];
            let held = halves.map(|half| queries[half] as usize);
            prop_assert_eq!(held[own % 2], head);
            prop_assert_eq!(held[1 - own % 2], block * heads);
            prop_assert_eq!(output as usize, halves[own % 2]);
        }
    }
}

/// A draft is the candidate whose logit, with what the pick before it and its row say of it, is the highest; its chance
/// is its share of the softmax over the candidates.
#[test]
fn a_draft_follows_from_the_one_before() {
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // Two values a token: token 0 is for the first, token 1 for the second.
    let before = bytes(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let after = bytes(&[0.0, 2.0, 3.0, 0.0, 0.0, 5.0, 0.0, 0.0]);
    let table = |bytes| Matrix::new(NumberFormat::F32, &[2, 4], bytes).unwrap();
    let selector = Selector {
        hidden: Weights::Mapped(table(&before)),
        before: table(&before),
        after: table(&after),
    };
    let candidates = |logits: [f32; 3]| Logits::Likeliest {
        ids: [1, 2, 3].map(TokenId).to_vec(),
        logits: logits.to_vec(),
    };
    let rows = [candidates([0.0, 1.0, 2.0]), candidates([0.0, 1.0, 2.0])];
    let picked = selector.select(TokenId(0), &rows, &[1.0, 1.0, 1.0, 1.0]);
    let share = |scores: [f32; 3], at: usize| {
        scores[at].exp() / scores.iter().map(|score| score.exp()).sum::<f32>()
    };
    let want = [
        (1, share([3.0, 1.0, 2.0], 0)),
        (2, share([0.0, 6.0, 2.0], 1)),
    ];
    for (Picked { token, chance }, (id, share)) in picked.into_iter().zip(want) {
        assert_eq!(token, TokenId(id));
        assert!((chance - share).abs() < 1e-6, "{chance} for {share}");
    }
}
