//! Picks a block's drafts among each row's likeliest tokens, each by the one before it.

use crate::gpu::{Gpu, GpuError, Slice};
use crate::logits::Logits;
use crate::matrix::Matrix;
use crate::tokens::TokenId;
use crate::weights::Weights;

/// Adds to a candidate's logit what the pick before it and the row say of it: the products, summed, of its values in
/// one codebook with the pick's in the other and with the row's.
pub(super) struct Selector<'a> {
    /// Makes a row's values.
    pub hidden: Weights<'a>,
    /// A row a token: as the one before, and as a candidate.
    pub before: Matrix<'a>,
    pub after: Matrix<'a>,
}

/// A draft, and its share of the softmax over the candidates' scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Picked {
    pub token: TokenId,
    pub chance: f32,
}

impl Selector<'_> {
    /// The values of each of `rows`, on the host.
    pub fn values(&self, gpu: &Gpu, rows: &Slice<f32>) -> Result<Vec<f32>, GpuError> {
        let values = self.hidden.apply_on_gpu(gpu, rows)?;
        gpu.download(&values)
    }

    /// The drafts after `anchor`: one of the candidates in each of `logits`, whose rows have the `values`.
    pub fn select(&self, anchor: TokenId, logits: &[Logits], values: &[f32]) -> Vec<Picked> {
        let rank = self.before.cols();
        let [mut before, mut after] = [(); 2].map(|()| vec![0.0; rank]);
        let mut last = anchor;
        let rows = logits.iter().zip(values.chunks_exact(rank));
        rows.map(|(logits, values)| {
            self.before.row(last.0 as usize, &mut before);
            for (before, value) in before.iter_mut().zip(values) {
                *before *= value;
            }
            let Logits::Likeliest { ids, logits } = logits else {
                panic!("the likeliest tokens alone, as asked for");
            };
            let scored = ids.iter().zip(logits).map(|(&token, logit)| {
                self.after.row(token.0 as usize, &mut after);
                let added: f32 = before.iter().zip(&after).map(|(b, a)| b * a).sum();
                (token, logit + added)
            });
            let picked = likeliest(&scored.collect::<Vec<_>>());
            last = picked.token;
            picked
        })
        .collect()
    }
}

/// The one of the highest score, the first among equals, and its share of the softmax over all.
fn likeliest(scored: &[(TokenId, f32)]) -> Picked {
    let mut best = scored[0];
    for &(token, score) in &scored[1..] {
        if score > best.1 {
            best = (token, score);
        }
    }
    let sum: f32 = scored.iter().map(|(_, score)| (score - best.1).exp()).sum();
    Picked {
        token: best.0,
        chance: 1.0 / sum,
    }
}
