//! How an expert turns the products of its inner matrices into what its down matrix reads.

/// The function an expert applies to each of its inner products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    /// `silu(gate) * up`, the two clamped to `limit` when it is positive.
    SwiGlu { limit: f32 },
    /// The square of `limit * tanh(up / limit)` where `up` is positive, of an expert without a gate.
    SquaredRelu { limit: f32 },
}

impl Activation {
    /// How many inner matrices it takes the products of.
    #[must_use]
    pub const fn inner(self) -> usize {
        match self {
            Self::SwiGlu { .. } => 2,
            Self::SquaredRelu { .. } => 1,
        }
    }

    /// Turns each row of `first`, the products of the first inner matrix, into its token's `weights`
    /// entry times the activation of it and, where there is a second, the same row of `up`.
    ///
    /// # Panics
    ///
    /// When `up` is missing for a gate.
    pub(crate) fn apply(self, first: &mut [f32], up: Option<&[f32]>, weights: &[f32]) {
        let hidden = first.len() / weights.len();
        let rows = first.chunks_exact_mut(hidden).zip(weights);
        match self {
            Self::SwiGlu { limit } => {
                let up = up.expect("the gate's up").chunks_exact(hidden);
                for ((gates, &weight), ups) in rows.zip(up) {
                    for (gate, &up) in gates.iter_mut().zip(ups) {
                        *gate = weight * gated(*gate, up, limit);
                    }
                }
            }
            Self::SquaredRelu { limit } => {
                for (ups, &weight) in rows {
                    for up in ups {
                        *up = weight * squared(*up, limit);
                    }
                }
            }
        }
    }

    /// [`Activation::apply`] on products that lie by row of the matrices, a token's after another's:
    /// they take the tokens' `weights` in turn. `up` is read for a gate alone.
    pub(super) fn apply_by_row(
        self,
        first: &mut [f32],
        up: &[f32],
        weights: impl Iterator<Item = f32> + Clone,
    ) {
        let weights = weights.cycle();
        match self {
            Self::SwiGlu { limit } => {
                for ((gate, &up), weight) in first.iter_mut().zip(up).zip(weights) {
                    *gate = weight * gated(*gate, up, limit);
                }
            }
            Self::SquaredRelu { limit } => {
                for (up, weight) in first.iter_mut().zip(weights) {
                    *up = weight * squared(*up, limit);
                }
            }
        }
    }
}

/// `silu(gate) * up`, the two clamped to `limit` when it is positive.
fn gated(gate: f32, up: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    g / (1.0 + (-g).exp()) * u
}

/// The square of `limit * tanh(up / limit)` where `up` is positive, else zero.
fn squared(up: f32, limit: f32) -> f32 {
    if up > 0.0 {
        let kept = limit * (up / limit).tanh();
        kept * kept
    } else {
        0.0
    }
}
