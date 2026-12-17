//! Hyper-connections: the residual stream is carried as several copies, which each sublayer reads
//! through a weighted collapse and writes back through a mixing matrix.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::Hyper;
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels};
use crate::gpu::{Buffer, GpuError, GpuMatrix, Tokens, int8_row_bytes};
use crate::ops::sigmoid;
use crate::rows::THREADS;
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

    /// The projection on the GPU of `kernels`, and the constants its coefficients take there.
    ///
    /// # Panics
    ///
    /// When the projection is not on the kernels' GPU or the streams have other than [`COPIES`]
    /// copies.
    fn on_gpu(&self, kernels: &Kernels) -> (&GpuMatrix, Constants) {
        let Weights::Gpu(gpu, project) = &self.project else {
            panic!("the projection is on a GPU");
        };
        assert!(
            ptr::eq(*gpu, kernels.gpu),
            "the projection is on the kernels' GPU"
        );
        assert_eq!(self.sizes.copies, COPIES, "the kernels' copies");
        let constants = Constants {
            scale: self.scale,
            base: self
                .base
                .as_slice()
                .try_into()
                .expect("a base for each coefficient"),
        };
        (project, constants)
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

/// A sublayer's input on a GPU, a row a token.
#[derive(Debug)]
pub struct Collapsed {
    floats: Buffer<f32>,
    /// The int8 row of each, where the sublayer's products read them.
    rounded: Option<Buffer<u8>>,
}

impl Collapsed {
    /// The rows as the sublayer's products take them.
    #[must_use]
    pub fn tokens(&self) -> Tokens<'_> {
        match &self.rounded {
            Some(rounded) => Tokens::Rounded(&self.floats, rounded),
            None => Tokens::Floats(&self.floats),
        }
    }
}

/// On the GPU of `kernels`: adds each token's sublayer `output` to its `streams` as its
/// `coefficients` give, when there is an output; then collapses the streams by the same
/// coefficients' `pre`, normalized and scaled by `weight`. Gives the collapsed rows.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot do the work.
///
/// # Panics
///
/// When the buffers are not [`COPIES`] streams of `weight`'s length, one output and
/// [`COEFFICIENTS`] coefficients a token.
pub fn expand_and_collapse(
    kernels: &Kernels,
    output: Option<&CudaSlice<f32>>,
    streams: &mut CudaSlice<f32>,
    coefficients: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    eps: f32,
) -> Result<Buffer<f32>, GpuError> {
    let step = Step {
        kernels,
        coefficients,
        weight,
        eps,
    };
    Ok(step.run(output, streams, None, false)?.0.floats)
}

/// [`expand_and_collapse`], then the coefficients of `next`, [`COEFFICIENTS`] a token as
/// [`HyperConnection::mix`] gives them, from the new streams. The collapsed rows come with their
/// int8 rows where `rounded`.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot do the work.
///
/// # Panics
///
/// As [`expand_and_collapse`] does, when `next`'s projection is not on the kernels' GPU, and when
/// rows to round are not whole groups of 32.
#[expect(
    clippy::too_many_arguments,
    reason = "the step, what follows it and the form of its rows"
)]
pub fn expand_collapse_and_mix(
    kernels: &Kernels,
    output: Option<&CudaSlice<f32>>,
    streams: &mut CudaSlice<f32>,
    coefficients: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    eps: f32,
    next: &HyperConnection,
    rounded: bool,
) -> Result<(Collapsed, Buffer<f32>), GpuError> {
    let step = Step {
        kernels,
        coefficients,
        weight,
        eps,
    };
    let (collapsed, mixes) = step.run(output, streams, Some(next), rounded)?;
    Ok((collapsed, mixes.expect("mixes for a next hyper-connection")))
}

/// Columns of a token's streams a block of `hyper_post_parts` takes, one a thread of its
/// `PART_WARPS` warps.
const PART_COLUMNS: usize = 128;

/// Most tokens a block of `hyper_post_parts` takes, the kernels' `PART_RUN`.
const RUN: usize = 96;

/// The sums a part of a token's columns gives besides the projection, as the kernels'
/// `PART_SQUARES`.
const PART_SQUARES: usize = 2;

// `hyper_finish` sums each of a part's sums with eight threads of a block.
const _: () = assert!((PART_SQUARES + COEFFICIENTS) * 8 <= THREADS as usize);

/// The coefficients and norm of one expand and collapse.
struct Step<'s> {
    kernels: &'s Kernels<'s>,
    coefficients: &'s CudaSlice<f32>,
    weight: &'s CudaSlice<f32>,
    eps: f32,
}

/// The sums `hyper_post_parts` leaves for `hyper_finish`: `count` parts a token of `stride` each.
struct Parts {
    sums: Buffer<f32>,
    count: i32,
    stride: i32,
}

impl Step<'_> {
    /// Expands `streams` by `output` and collapses them, a token's columns over many blocks, then
    /// sums the blocks' parts and normalizes the collapse, mixing `next`'s coefficients when given
    /// and rounding the collapse to int8 where `rounded`.
    fn run(
        &self,
        output: Option<&CudaSlice<f32>>,
        streams: &mut CudaSlice<f32>,
        next: Option<&HyperConnection>,
        rounded: bool,
    ) -> Result<(Collapsed, Option<Buffer<f32>>), GpuError> {
        let gpu = self.kernels.gpu;
        let (dim, tokens) = (self.weight.len(), self.tokens());
        assert_eq!(
            streams.len(),
            tokens * COPIES * dim,
            "the streams of each token"
        );
        assert!(
            output.is_none_or(|o| o.len() == tokens * dim),
            "an output a token"
        );
        let next = next.map(|next| (next, next.on_gpu(self.kernels)));
        let projected = next.as_ref().map(|(_, (project, _))| *project);
        let run = run(tokens, projected.is_some());
        let (collapsed, parts) = self.parts(output, streams, projected, run)?;
        let mixes = match &next {
            None => None,
            // SAFETY: hyper_finish writes each token's coefficients.
            Some(_) => Some(unsafe { gpu.unwritten(tokens * COEFFICIENTS) }?),
        };
        let next = next.map(|(next, (_, constants))| (next, constants));
        let rounded = rounded
            // SAFETY: hyper_finish writes every byte.
            .then(|| unsafe { gpu.unwritten::<u8>(tokens * int8_row_bytes(dim)) })
            .transpose()?;
        let collapsed = Collapsed {
            floats: collapsed,
            rounded,
        };
        self.finish(&parts, collapsed, mixes, next)
    }

    /// The tokens of the step.
    fn tokens(&self) -> usize {
        let tokens = self.coefficients.len() / COEFFICIENTS;
        assert_eq!(
            self.coefficients.len(),
            tokens * COEFFICIENTS,
            "whole tokens"
        );
        tokens
    }

    /// Launches `hyper_post_parts`, a block taking `run` tokens: the streams expanded by `output`,
    /// their collapse not yet normalized, and each part's sums, with the streams' product with
    /// `projected` when given.
    fn parts(
        &self,
        output: Option<&CudaSlice<f32>>,
        streams: &mut CudaSlice<f32>,
        projected: Option<&GpuMatrix>,
        run: usize,
    ) -> Result<(Buffer<f32>, Parts), GpuError> {
        assert!((1..=RUN).contains(&run), "a block takes 1 to {RUN} tokens");
        let gpu = self.kernels.gpu;
        let (dim, tokens) = (self.weight.len(), self.tokens());
        let count = dim.div_ceil(PART_COLUMNS);
        let stride = PART_SQUARES + projected.map_or(0, |_| COEFFICIENTS);
        // SAFETY: hyper_post_parts writes each token's collapse and each part's sums.
        let (mut collapsed, mut sums) = unsafe {
            (
                gpu.unwritten(tokens * dim)?,
                gpu.unwritten(tokens * count * stride)?,
            )
        };
        let [n, count, stride, all, run] = [dim, count, stride, tokens, run].map(int);
        let null = 0_u64;
        let mut launch = gpu.launcher(&self.kernels.hyper_post_parts);
        match output {
            Some(output) => launch.arg(output),
            None => launch.arg(&null),
        };
        launch.arg(&mut *streams).arg(self.coefficients);
        let project = projected.map(GpuMatrix::bytes);
        match &project {
            Some(project) => launch.arg(project),
            None => launch.arg(&null),
        };
        launch
            .arg(&mut collapsed)
            .arg(&mut sums)
            .arg(&n)
            .arg(&all)
            .arg(&run);
        let config = LaunchConfig {
            grid_dim: (
                count.cast_unsigned(),
                all.cast_unsigned().div_ceil(run.cast_unsigned()),
                1,
            ),
            block_dim: (
                u32::try_from(PART_COLUMNS).expect("a block fits in u32"),
                1,
                1,
            ),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"hyper_post_parts", 0, || {
            // SAFETY: a block reads its tokens' outputs, when given, their coefficients and, when
            // given, its columns of the projection's rows; reads and writes its columns of the
            // tokens' streams; and writes them collapsed and its parts' sums, which the buffers
            // hold.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        let parts = Parts {
            sums,
            count,
            stride,
        };
        Ok((collapsed, parts))
    }

    /// Launches `hyper_finish`: the collapse normalized, its int8 rows where it holds them, and
    /// `next`'s coefficients in `mixes`, from the parts' projection.
    fn finish(
        &self,
        parts: &Parts,
        mut collapsed: Collapsed,
        mut mixes: Option<Buffer<f32>>,
        next: Option<(&HyperConnection, Constants)>,
    ) -> Result<(Collapsed, Option<Buffer<f32>>), GpuError> {
        let gpu = self.kernels.gpu;
        let unmixed = Constants {
            scale: [0.0; 3],
            base: [0.0; COEFFICIENTS],
        };
        let (constants, norm_eps, mix_eps, iterations) = match next {
            Some((next, constants)) => (
                constants,
                next.norm_eps,
                next.sizes.eps,
                next.sizes.iterations,
            ),
            None => (unmixed, 0.0, 0.0, 0),
        };
        assert!(
            collapsed.rounded.is_none() || self.weight.len().is_multiple_of(32),
            "whole groups of 32"
        );
        let [iterations, n] = [iterations, self.weight.len()].map(int);
        let null = 0_u64;
        let mut launch = gpu.launcher(&self.kernels.hyper_finish);
        launch.arg(&parts.sums).arg(&parts.count).arg(&parts.stride);
        launch.arg(&mut collapsed.floats).arg(self.weight);
        match &mut mixes {
            Some(mixes) => launch.arg(mixes),
            None => launch.arg(&null),
        };
        launch
            .arg(&constants)
            .arg(&self.eps)
            .arg(&norm_eps)
            .arg(&mix_eps);
        launch.arg(&iterations).arg(&n);
        match &mut collapsed.rounded {
            Some(rounded) => launch.arg(rounded),
            None => launch.arg(&null),
        };
        let config = LaunchConfig {
            grid_dim: (
                n.cast_unsigned().div_ceil(THREADS),
                u32::try_from(self.tokens()).expect("tokens fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"hyper_finish", 0, || {
            // SAFETY: a block reads its token's parts and its columns of `weight` and scales
            // its columns of the token's collapsed row, writing their int8 groups when given; the
            // first reads and writes the token's coefficients when given; the buffers hold them
            // all.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((collapsed, mixes))
    }
}

/// Tokens a block of `hyper_post_parts` takes in a step of `tokens`: with a projection a quarter
/// of them, from 4 up to [`RUN`], so that few tokens spread over the GPU and many read the
/// projection's columns once for many; without, one.
fn run(tokens: usize, projected: bool) -> usize {
    if projected {
        (tokens / 4).clamp(4, RUN)
    } else {
        1
    }
}

/// `value` as the kernels' `int`.
fn int(value: usize) -> i32 {
    i32::try_from(value).expect("fits in i32")
}
