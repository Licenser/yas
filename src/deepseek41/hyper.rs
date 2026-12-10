//! Hyper-connections: the residual stream is carried as several copies, which each sublayer reads
//! through a weighted collapse and writes back through a mixing matrix.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::Hyper;
use crate::ops::sigmoid;
use crate::weights::Weights;

/// The weights that derive a sublayer's coefficients from the stream it reads.
#[derive(Debug)]
pub struct HyperConnection<'a> {
    project: Weights<'a>,
    base: Vec<f32>,
    scale: [f32; 3],
    sizes: Hyper,
    norm_eps: f32,
}

/// One token's coefficients: `pre` collapses the copies; `post` and `comb` expand them again.
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    copies: usize,
    /// `pre`, `post`, then `comb` by source copy and target copy.
    values: Vec<f32>,
}

impl<'a> HyperConnection<'a> {
    /// # Panics
    ///
    /// When the projection and `base` do not give `(2 + copies) × copies` coefficients from
    /// `copies` copies.
    #[must_use]
    pub fn new(
        project: Weights<'a>,
        base: Vec<f32>,
        scale: [f32; 3],
        sizes: &Hyper,
        norm_eps: f32,
    ) -> Self {
        let coefficients = (2 + sizes.copies) * sizes.copies;
        assert_eq!(project.rows(), coefficients, "projection rows");
        assert_eq!(base.len(), coefficients, "base");
        assert_eq!(project.cols() % sizes.copies, 0, "projection columns");
        Self {
            project,
            base,
            scale,
            sizes: sizes.clone(),
            norm_eps,
        }
    }

    /// The matrix that derives the coefficients.
    pub fn weights_mut(&mut self) -> &mut Weights<'a> {
        &mut self.project
    }

    /// The coefficients for each token of `streams`, every token's copies flattened in turn.
    ///
    /// # Panics
    ///
    /// When `streams` is not whole tokens.
    #[must_use]
    pub fn mix(&self, streams: &[f32]) -> Vec<Mix> {
        let (width, rows) = (self.project.cols(), self.project.rows());
        assert_eq!(streams.len() % width, 0, "whole tokens");
        let mut values = vec![0.0; streams.len() / width * rows];
        self.project.apply(streams, &mut values);
        streams
            .chunks_exact(width)
            .zip(values.chunks_exact(rows))
            .map(|(stream, values)| {
                let squares: f64 = stream.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "stream widths are far below 2^52"
                )]
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the reference normalizes in f32"
                )]
                let mean = (squares / width as f64) as f32;
                let norm = 1.0 / (mean + self.norm_eps).sqrt();
                self.split(values.iter().map(|v| v * norm).collect())
            })
            .collect()
    }

    /// Turns projected values into coefficients: gates for `pre` and `post`, and for `comb` a
    /// softmax per source made doubly stochastic by Sinkhorn's alternating normalizations.
    fn split(&self, mut values: Vec<f32>) -> Mix {
        let Hyper {
            copies,
            iterations,
            eps,
        } = self.sizes;
        let [pre_scale, post_scale, comb_scale] = self.scale;
        let (pre, rest) = values.split_at_mut(copies);
        let (post, comb) = rest.split_at_mut(copies);
        let (pre_base, rest) = self.base.split_at(copies);
        let (post_base, comb_base) = rest.split_at(copies);
        for (value, base) in pre.iter_mut().zip(pre_base) {
            *value = sigmoid(*value * pre_scale + base) + eps;
        }
        for (value, base) in post.iter_mut().zip(post_base) {
            *value = 2.0 * sigmoid(*value * post_scale + base);
        }
        for (value, base) in comb.iter_mut().zip(comb_base) {
            *value = *value * comb_scale + base;
        }
        for row in comb.chunks_exact_mut(copies) {
            let max = row.iter().fold(f32::NEG_INFINITY, |max, v| max.max(*v));
            for v in row.iter_mut() {
                *v = (*v - max).exp();
            }
            let total: f32 = row.iter().sum();
            for v in row.iter_mut() {
                *v = *v / total + eps;
            }
        }
        normalize_targets(comb, copies, eps);
        for _ in 1..iterations {
            for row in comb.chunks_exact_mut(copies) {
                let total: f32 = row.iter().sum();
                for v in row.iter_mut() {
                    *v /= total + eps;
                }
            }
            normalize_targets(comb, copies, eps);
        }
        Mix { copies, values }
    }
}

/// Scales each target copy's weights to sum to one.
fn normalize_targets(comb: &mut [f32], copies: usize, eps: f32) {
    for target in 0..copies {
        let total: f32 = comb.iter().skip(target).step_by(copies).sum();
        comb.iter_mut()
            .skip(target)
            .step_by(copies)
            .for_each(|v| *v /= total + eps);
    }
}

impl Mix {
    /// The weight of each copy in the collapsed sublayer input.
    #[must_use]
    pub fn pre(&self) -> &[f32] {
        &self.values[..self.copies]
    }

    /// The scale of the sublayer output added to each copy.
    #[must_use]
    pub fn post(&self) -> &[f32] {
        &self.values[self.copies..2 * self.copies]
    }

    /// The weight of residual copy `j` in written copy `k`, at `j × copies + k`.
    #[must_use]
    pub fn comb(&self) -> &[f32] {
        &self.values[2 * self.copies..]
    }

    /// Writes the copies of the new stream: the sublayer output `x` scaled by `post`, plus the
    /// `residual` copies mixed by `comb`.
    ///
    /// # Panics
    ///
    /// When `residual` and `out` are not one `x` per copy.
    pub fn expand(&self, x: &[f32], residual: &[f32], out: &mut [f32]) {
        let dim = x.len();
        assert!(
            residual.len() == self.copies * dim && out.len() == residual.len(),
            "a copy of x each"
        );
        let comb = self.comb();
        for (target, (out, post)) in out.chunks_exact_mut(dim).zip(self.post()).enumerate() {
            out.fill(0.0);
            for (source, copy) in residual.chunks_exact(dim).enumerate() {
                let weight = comb[source * self.copies + target];
                for (out, value) in out.iter_mut().zip(copy) {
                    *out += weight * value;
                }
            }
            for (out, value) in out.iter_mut().zip(x) {
                *out += post * value;
            }
        }
    }
}

/// Collapses the copies of `stream` into one sublayer input, weighted by `pre`.
///
/// # Panics
///
/// When `stream` is not one `out` per weight.
pub fn collapse(stream: &[f32], pre: &[f32], out: &mut [f32]) {
    assert_eq!(stream.len(), pre.len() * out.len(), "a copy per weight");
    out.fill(0.0);
    for (copy, weight) in stream.chunks_exact(out.len()).zip(pre) {
        for (out, value) in out.iter_mut().zip(copy) {
            *out += weight * value;
        }
    }
}
