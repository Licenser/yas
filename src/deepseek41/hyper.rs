//! Hyper-connections: the residual stream is carried as several copies, which each sublayer reads
//! through a weighted collapse and writes back through a mixing matrix.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::Hyper;
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels, THREADS};
use crate::gpu::{Buffer, GpuError};
use crate::ops::sigmoid;
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg};
use std::ptr;

/// What the coefficients kernel adds to a token's projected values, as its `HyperConstants`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    scale: [f32; 3],
    base: [f32; COEFFICIENTS],
}

// SAFETY: floats alone, laid out as the kernel's `HyperConstants`.
unsafe impl DeviceRepr for Constants {}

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

    /// Each token's coefficients on the GPU of `kernels`, [`COEFFICIENTS`] a token as `mix` gives
    /// them, from its streams in `streams` and one over their root mean square in `inverse_rms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the projection is not on the kernels' GPU, the streams have other than [`COPIES`]
    /// copies, or `streams` is not one stream for each of `inverse_rms`.
    pub fn mix_on_gpu(
        &self,
        kernels: &Kernels,
        streams: &CudaSlice<f32>,
        inverse_rms: &CudaSlice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let Weights::Gpu(gpu, project) = &self.project else {
            panic!("the projection is on a GPU");
        };
        assert!(
            ptr::eq(*gpu, kernels.gpu),
            "the projection is on the kernels' GPU"
        );
        assert_eq!(self.sizes.copies, COPIES, "the kernels' copies");
        let tokens = inverse_rms.len();
        assert_eq!(
            streams.len(),
            tokens * self.project.cols(),
            "a stream a token"
        );
        // SAFETY: `apply` writes every product.
        let mut values = unsafe { gpu.unwritten(tokens * COEFFICIENTS) }?;
        project.apply(gpu, streams, &mut values)?;
        let constants = Constants {
            scale: self.scale,
            base: self
                .base
                .as_slice()
                .try_into()
                .expect("a base for each coefficient"),
        };
        let iterations = i32::try_from(self.sizes.iterations).expect("iterations fit in i32");
        let count = i32::try_from(tokens).expect("tokens fit in i32");
        let threads = u32::try_from(16 * tokens).expect("tokens fit in u32");
        let config = LaunchConfig {
            grid_dim: (threads.div_ceil(THREADS), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = gpu.launcher(&kernels.hyper_coefficients);
        launch
            .arg(&mut values)
            .arg(inverse_rms)
            .arg(&constants)
            .arg(&self.sizes.eps)
            .arg(&iterations)
            .arg(&count);
        gpu.timed(c"hyper_coefficients", 0, || {
            // SAFETY: the kernel reads and writes `COEFFICIENTS` floats of `values` and reads one
            // float of `inverse_rms` for each of `count` tokens, which the buffers hold.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(values)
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

/// On the GPU of `kernels`: adds each token's sublayer `output` to its `streams` as its
/// `coefficients` give, when there is an output; then collapses the streams by the same
/// coefficients' `pre`, normalized and scaled by `weight`. Gives the collapsed rows, and one over the
/// root mean square of each token's streams.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot do the work.
///
/// # Panics
///
/// When the buffers are not [`COPIES`] streams of `weight`'s length, one output and
/// [`COEFFICIENTS`] coefficients a token, or a token's floats exceed the kernel's shared memory.
pub fn expand_and_collapse(
    kernels: &Kernels,
    output: Option<&CudaSlice<f32>>,
    streams: &mut CudaSlice<f32>,
    coefficients: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    eps: f32,
) -> Result<(Buffer<f32>, Buffer<f32>), GpuError> {
    let gpu = kernels.gpu;
    let dim = weight.len();
    let tokens = coefficients.len() / COEFFICIENTS;
    assert_eq!(coefficients.len(), tokens * COEFFICIENTS, "whole tokens");
    assert_eq!(
        streams.len(),
        tokens * COPIES * dim,
        "the streams of each token"
    );
    assert!(
        output.is_none_or(|o| o.len() == tokens * dim),
        "an output a token"
    );
    // SAFETY: the kernel writes each token's row and inverse root mean square.
    let (mut collapsed, mut inverse_rms) =
        unsafe { (gpu.unwritten(tokens * dim)?, gpu.unwritten(tokens)?) };
    let shared = u32::try_from(dim * size_of::<f32>()).expect("a row fits in u32");
    assert!(
        shared <= 48 << 10,
        "a token's collapsed row fits in shared memory"
    );
    let config = LaunchConfig {
        grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: shared,
    };
    let (n, null) = (i32::try_from(dim).expect("rows fit in i32"), 0_u64);
    let mut launch = gpu.launcher(&kernels.hyper_post_collapse);
    match output {
        Some(output) => launch.arg(output),
        None => launch.arg(&null),
    };
    launch
        .arg(streams)
        .arg(coefficients)
        .arg(weight)
        .arg(&mut collapsed)
        .arg(&mut inverse_rms)
        .arg(&n)
        .arg(&eps);
    gpu.timed(c"hyper_post_collapse", 0, || {
        // SAFETY: the kernel reads a token's output, when given, its coefficients and `dim`
        // floats of `weight`; reads and writes its streams; and writes its collapsed row and one
        // float of `inverse_rms`, for each of `tokens` tokens, which the buffers hold.
        unsafe { launch.launch(config) }?;
        Ok(())
    })?;
    Ok((collapsed, inverse_rms))
}
