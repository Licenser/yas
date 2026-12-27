//! Hyper-connections: the residual stream is carried as several copies, which each sublayer reads
//! through a weighted collapse and writes back through a mixing matrix.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::Hyper;
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels};
use crate::gpu::{
    Buffer, DeviceRepr, Gpu, GpuError, GpuMatrix, INT8_GROUP, LaunchConfig, Slice, TokenFloats,
    int8_row_bytes,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::ops::sigmoid;
use crate::rows::THREADS;
use crate::weights::Weights;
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

    /// Copies a projection still in the model's file to `gpu` in f32, which its kernels read, where the
    /// file holds it in another type.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    ///
    /// # Panics
    ///
    /// Never, as f32 values of any shape are a matrix.
    pub fn floats_on(&mut self, gpu: &'a Gpu) -> Result<(), GpuError> {
        let of_another_type = |matrix: &Matrix| matrix.kind() != NumberFormat::F32;
        let Some(matrix) = self.project.mapped().filter(of_another_type) else {
            return Ok(());
        };
        let mut values = vec![0.0; matrix.rows() * matrix.cols()];
        for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
            matrix.row(row, out);
        }
        let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let shape = [matrix.cols(), matrix.rows()].map(|n| n as u64);
        let floats = Matrix::new(NumberFormat::F32, &shape, &bytes).expect("rows of floats");
        self.project = Weights::Gpu(gpu, gpu.matrix(&floats)?);
        Ok(())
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
    output: Option<&Slice<f32>>,
    streams: &mut Slice<f32>,
    coefficients: &Slice<f32>,
    weight: &Slice<f32>,
    eps: f32,
) -> Result<Buffer<f32>, GpuError> {
    let step = Step {
        kernels,
        coefficients,
        weight,
        eps,
    };
    step.check(output, streams);
    let (collapsed, parts) = step.parts(output, streams, None, run(step.tokens(), false))?;
    Ok(step.finish(&parts, collapsed, false)?.into_floats())
}

/// Columns of a token's streams a block of `hyper_post_parts` takes, one a thread of its
/// `PART_WARPS` warps.
// TODO: time fewer for one token, for more blocks: at most 0.02 ms a token less on an A40.
const PART_COLUMNS: usize = 128;

/// Most tokens a block of `hyper_post_parts` takes, the kernels' `PART_RUN`.
const RUN: usize = 96;

/// The sums a part of a token's columns gives besides the projection, as the kernels'
/// `PART_SQUARES`.
const PART_SQUARES: usize = 2;

// `hyper_mix` sums each of a part's sums with eight threads of a block.
const _: () = assert!((PART_SQUARES + COEFFICIENTS) * 8 <= THREADS as usize);

/// One expand and collapse on the GPU of `kernels`, as [`expand_and_collapse`] takes it.
#[derive(Debug)]
pub struct Step<'s> {
    pub kernels: &'s Kernels<'s>,
    pub coefficients: &'s Slice<f32>,
    pub weight: &'s Slice<f32>,
    pub eps: f32,
}

/// The sums `hyper_post_parts` leaves for `hyper_finish` and `hyper_mix`: `count` parts a token,
/// of `stride` each.
struct Parts {
    sums: Buffer<f32>,
    count: i32,
    stride: i32,
}

impl Step<'_> {
    /// [`expand_and_collapse`], then `sublayer` on the collapsed rows, which come with their int8
    /// rows where `rounded`; beside both, the coefficients of `next`, [`COEFFICIENTS`] a token as
    /// [`HyperConnection::mix`] gives them, from the new streams. Gives the rows, the coefficients
    /// and what `sublayer` gives.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work, and `sublayer`'s own errors.
    ///
    /// # Panics
    ///
    /// As [`expand_and_collapse`] does, when `next`'s projection is not on the kernels' GPU, and
    /// when rows to round are not whole groups of 32.
    // TODO: take so many of a long pass's tokens at once, as Qwen4's reads do, for yas to time.
    // TODO: time a token's launches as one with grid barriers, as Qwen4's read is, where that took 7.11 ms a token for 7.26 (A40).
    pub fn mix_beside<T>(
        &self,
        output: Option<&Slice<f32>>,
        streams: &mut Slice<f32>,
        next: &HyperConnection,
        rounded: bool,
        sublayer: impl FnOnce(&TokenFloats) -> Result<T, GpuError>,
    ) -> Result<(TokenFloats, Buffer<f32>, T), GpuError> {
        self.check(output, streams);
        let (project, constants) = next.on_gpu(self.kernels);
        let run = run(self.tokens(), true);
        let (collapsed, parts) = self.parts(output, streams, Some(project), run)?;
        let mix = || self.mix(&parts, next, constants);
        let (mixes, (collapsed, made)) = self.kernels.gpu.beside(mix, || {
            let collapsed = self.finish(&parts, collapsed, rounded)?;
            let made = sublayer(&collapsed)?;
            Ok((collapsed, made))
        })?;
        Ok((collapsed, mixes, made))
    }

    /// Checks that `output` and `streams` hold the step's tokens.
    fn check(&self, output: Option<&Slice<f32>>, streams: &Slice<f32>) {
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
        output: Option<&Slice<f32>>,
        streams: &mut Slice<f32>,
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
        let mut launch = gpu.launcher(&self.kernels.functions.hyper_post_parts);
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

    /// Launches `hyper_finish`: the collapse normalized, with its int8 rows where `rounded`.
    fn finish(
        &self,
        parts: &Parts,
        mut floats: Buffer<f32>,
        rounded: bool,
    ) -> Result<TokenFloats, GpuError> {
        let gpu = self.kernels.gpu;
        let (dim, tokens) = (self.weight.len(), self.tokens());
        assert!(
            !rounded || dim.is_multiple_of(INT8_GROUP),
            "whole groups of {INT8_GROUP}"
        );
        let mut rounded = rounded
            // SAFETY: hyper_finish writes every byte.
            .then(|| unsafe { gpu.unwritten::<u8>(tokens * int8_row_bytes(dim)) })
            .transpose()?;
        let (n, null) = (int(dim), 0_u64);
        let mut launch = gpu.launcher(&self.kernels.functions.hyper_finish);
        launch.arg(&parts.sums).arg(&parts.count).arg(&parts.stride);
        launch.arg(&mut floats).arg(self.weight);
        launch.arg(&self.eps).arg(&n);
        match &mut rounded {
            Some(rounded) => launch.arg(rounded),
            None => launch.arg(&null),
        };
        let config = LaunchConfig {
            grid_dim: (
                n.cast_unsigned().div_ceil(THREADS),
                u32::try_from(tokens).expect("tokens fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"hyper_finish", 0, || {
            // SAFETY: a block reads its token's parts and its columns of `weight` and scales its
            // columns of the token's collapsed row, writing their int8 groups when given; the
            // buffers hold them all.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(TokenFloats::new(floats, rounded))
    }

    /// Launches `hyper_mix`: `next`'s coefficients, with its `constants`, from the parts'
    /// projection.
    fn mix(
        &self,
        parts: &Parts,
        next: &HyperConnection,
        constants: Constants,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = self.kernels.gpu;
        let tokens = self.tokens();
        // SAFETY: hyper_mix writes each token's coefficients.
        let mut mixes = unsafe { gpu.unwritten(tokens * COEFFICIENTS) }?;
        let [iterations, n] = [next.sizes.iterations, self.weight.len()].map(int);
        let mut launch = gpu.launcher(&self.kernels.functions.hyper_mix);
        launch.arg(&parts.sums).arg(&parts.count).arg(&mut mixes);
        launch
            .arg(&constants)
            .arg(&next.norm_eps)
            .arg(&next.sizes.eps)
            .arg(&iterations)
            .arg(&n);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"hyper_mix", 0, || {
            // SAFETY: a block reads its token's parts, with their projection, and writes the
            // token's coefficients, which the buffers hold.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(mixes)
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
