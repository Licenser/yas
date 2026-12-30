//! The gates of the layers that run twice: how much of what a round of them does to a token stays.

#[cfg(test)]
mod tests;

use crate::ops::{dot, mean_square, sigmoid};

/// What keeps a square root of zeros finite.
const EPS: f32 = f32::EPSILON;

/// The gate of a round.
#[derive(Debug)]
pub(super) struct Gate {
    pub weight: Vec<f32>,
    pub bias: f32,
}

impl Gate {
    /// Takes the tokens of `x`, which were `before` a round, back towards that: of what the round did to a token stays the
    /// share that the gate gives for it as it was before.
    ///
    /// # Panics
    ///
    /// When the two are not as many tokens.
    pub fn keep_shares(&self, before: &[f32], x: &mut [f32]) {
        assert_eq!(before.len(), x.len(), "the tokens before the round");
        let dim = self.weight.len();
        for (before, x) in before.chunks_exact(dim).zip(x.chunks_exact_mut(dim)) {
            let to_one = (mean_square(before) + EPS).sqrt().recip();
            let share = sigmoid(dot(&self.weight, before) * to_one + self.bias);
            for (x, before) in x.iter_mut().zip(before) {
                *x = before + share * (*x - before);
            }
        }
    }
}
