//! The rotation of tokens that some types of weights are stored for: each run of [`TURNED`] values times the
//! normalised Walsh-Hadamard matrix, which spreads an outlier over its run.

/// Values that are rotated together.
pub const TURNED: usize = 128;

/// What the sums of a run are scaled by, one over the root of [`TURNED`], so that a second rotation undoes
/// the first.
const SCALE: f32 = std::f32::consts::FRAC_1_SQRT_2 / 8.0;

/// How tokens are rounded to int8 for the weights of a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// As they are.
    Plain = 0,
    /// Rotated first.
    Rotated = 1,
}

/// Rotates `values`, whole runs of [`TURNED`].
///
/// # Panics
///
/// When `values` are not whole runs.
pub fn rotate(values: &mut [f32]) {
    let (runs, rest) = values.as_chunks_mut::<TURNED>();
    assert!(rest.is_empty(), "whole runs of {TURNED} values");
    for run in runs {
        let mut half = 1;
        while half < TURNED {
            for pair in run.chunks_exact_mut(2 * half) {
                let (first, second) = pair.split_at_mut(half);
                for (a, b) in first.iter_mut().zip(second) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            half *= 2;
        }
        for value in run {
            *value *= SCALE;
        }
    }
}
