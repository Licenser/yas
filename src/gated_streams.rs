//! Hyper-connections without a mixing matrix: a sublayer reads the sum of a token's residual streams by a gate for each,
//! and each stream takes its output by another, all made of the streams that it reads.

#[cfg(test)]
mod tests;

use crate::attention::or_null;
use crate::gpu::{Buffer, DeviceRepr, Formed, Forms, GpuError, GpuMatrix, LaunchConfig, Slice};
use crate::ops::{mean_square, sigmoid};
use crate::quant::WeightType;
use crate::rows::{READ_AT_ONCE, RowKernels, THREADS, int};
use crate::stream_parts::{self, COPIES};
use crate::weights::Weights;
use std::ptr;

/// The hyper-connections that sublayers read the residual streams through and add to them by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateSizes {
    /// The residual streams of a token.
    pub copies: usize,
    /// Added to each gate.
    pub eps: f32,
    /// The most that a stream takes of a sublayer's output.
    pub magnitude: f32,
}

/// The weights that make a sublayer's gates of the streams it reads: those to read by, then those to write by.
#[derive(Debug)]
pub struct GatedConnection<'a> {
    project: Weights<'a>,
    /// A value for each gate.
    base: Vec<f32>,
    /// For the gates that read and, where there are some, those that write.
    scale: Vec<f32>,
    sizes: GateSizes,
    /// Epsilon of the norm of the streams that are projected.
    norm_eps: f32,
}

/// A token's gates.
#[derive(Clone, Debug, PartialEq)]
pub struct Gates {
    /// The weight of each stream in what the sublayer reads.
    pub reads: Vec<f32>,
    /// What each stream takes of the sublayer's output, none after the last layer.
    pub writes: Vec<f32>,
}

impl<'a> GatedConnection<'a> {
    /// # Panics
    ///
    /// When `project` does not give a gate or two for each stream, with a `base` for each and a `scale` for those that
    /// read and for those that write.
    #[must_use]
    pub fn new(
        project: Weights<'a>,
        base: Vec<f32>,
        scale: Vec<f32>,
        sizes: GateSizes,
        norm_eps: f32,
    ) -> Self {
        let rows = project.rows();
        assert!(
            (1..=2).contains(&scale.len()),
            "gates that read, or write too"
        );
        assert_eq!(rows, scale.len() * sizes.copies, "a gate for each stream");
        assert_eq!(base.len(), rows, "a base for each gate");
        assert!(project.cols().is_multiple_of(sizes.copies), "whole streams");
        Self {
            project,
            base,
            scale,
            sizes,
            norm_eps,
        }
    }

    /// The matrix that makes the gates.
    pub fn weights_mut(&mut self) -> &mut Weights<'a> {
        &mut self.project
    }

    /// The gates of each token of `streams`, whose copies follow one another.
    ///
    /// # Panics
    ///
    /// When `streams` is not whole tokens.
    #[must_use]
    pub fn gates(&self, streams: &[f32]) -> Vec<Gates> {
        let (width, rows) = (self.project.cols(), self.project.rows());
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let mut values = vec![0.0; streams.len() / width * rows];
        self.project.apply(streams, &mut values);
        let tokens = streams.chunks_exact(width).zip(values.chunks_exact(rows));
        tokens
            .map(|(token, values)| {
                let factor = 1.0 / (mean_square(token) + self.norm_eps).sqrt();
                let open = |i: usize| {
                    let scale = self.scale[i / self.sizes.copies];
                    sigmoid(values[i] * factor * scale + self.base[i])
                };
                let GateSizes {
                    copies,
                    eps,
                    magnitude,
                } = self.sizes;
                Gates {
                    reads: (0..copies).map(|i| open(i) + eps).collect(),
                    writes: (copies..rows).map(|i| magnitude * open(i) + eps).collect(),
                }
            })
            .collect()
    }

    /// The projection on the GPU of `kernels`, and what its kernels make gates of the projected values with.
    ///
    /// # Panics
    ///
    /// When the projection is not on that GPU in f32, or the streams have other than [`COPIES`] copies.
    fn on_gpu(&self, kernels: &RowKernels) -> (&GpuMatrix, Constants) {
        let Weights::Gpu(gpu, project) = &self.project else {
            panic!("the projection is on a GPU");
        };
        assert!(ptr::eq(*gpu, kernels.gpu), "on the kernels' GPU");
        assert_eq!(project.kind(), Some(WeightType::F32), "a projection in f32");
        assert_eq!(self.sizes.copies, COPIES, "the kernels' streams");
        let mut constants = Constants {
            scale: [0.0; 2],
            base: [0.0; GATES],
            magnitude: self.sizes.magnitude,
            least: self.sizes.eps,
        };
        constants.scale[..self.scale.len()].copy_from_slice(&self.scale);
        constants.base[..self.base.len()].copy_from_slice(&self.base);
        (project, constants)
    }
}

impl Gates {
    /// The sum of a token's `streams` by the gates that read, into `out`.
    ///
    /// # Panics
    ///
    /// When `streams` is not one `out` for each gate.
    pub fn read(&self, streams: &[f32], out: &mut [f32]) {
        assert_eq!(streams.len(), self.reads.len() * out.len(), "a gate each");
        out.fill(0.0);
        for (stream, gate) in streams.chunks_exact(out.len()).zip(&self.reads) {
            for (out, value) in out.iter_mut().zip(stream) {
                *out += gate * value;
            }
        }
    }

    /// Adds the sublayer's `output` to each of a token's `streams` by the gates that write.
    ///
    /// # Panics
    ///
    /// When `streams` is not one `output` for each gate.
    pub fn write(&self, output: &[f32], streams: &mut [f32]) {
        assert_eq!(
            streams.len(),
            self.writes.len() * output.len(),
            "a gate each"
        );
        for (stream, gate) in streams.chunks_exact_mut(output.len()).zip(&self.writes) {
            for (value, added) in stream.iter_mut().zip(output) {
                *value += gate * added;
            }
        }
    }
}

/// A connection's gates in the kernels, their `GATES`.
const GATES: usize = 2 * COPIES;

/// The sums of a part of a token's columns, the kernels' `GATE_SUMS`.
const GATE_SUMS: usize = COPIES * (COPIES + 1) / 2 + GATES;

/// What the kernels turn projected values into gates with, their `StreamGates`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    scale: [f32; 2],
    base: [f32; GATES],
    magnitude: f32,
    least: f32,
}

// SAFETY: floats alone, laid out as the kernel's `StreamGates`.
unsafe impl DeviceRepr for Constants {}

/// The residual streams of a pass's tokens on a GPU. A sublayer's output joins them with the next read, in its launch.
#[derive(Debug)]
pub struct GatedStreams {
    values: Buffer<f32>,
    /// Width of a stream.
    dim: usize,
    /// The output that waits for the next read, and the gates it is written by.
    output: Option<(Buffer<f32>, WriteGates)>,
}

/// The gates that a sublayer's output is written by, [`COPIES`] a token, as its read made them.
#[derive(Debug)]
pub struct WriteGates(Buffer<f32>);

impl GatedStreams {
    /// The streams in `values`, [`COPIES`] of `dim` floats for each token, one after another.
    ///
    /// # Panics
    ///
    /// When those are not whole tokens.
    #[must_use]
    pub fn new(values: Buffer<f32>, dim: usize) -> Self {
        assert!(values.len().is_multiple_of(COPIES * dim), "whole tokens");
        Self {
            values,
            dim,
            output: None,
        }
    }

    /// How many tokens they are of.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.values.len() / (COPIES * self.dim)
    }

    /// The row that a sublayer reads of each token through `connection`, normed by the floats of `norm` with `eps`, in
    /// `forms`, and the gates to write its output by where the connection has some.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `connection` is not on the GPU of `kernels` or of streams of another width, or rows to round are not whole
    /// int8 groups.
    // TODO: take so many of a long pass's tokens at once, as Qwen4's reads do, for yas to time.
    pub(crate) fn read(
        &mut self,
        kernels: &RowKernels,
        connection: &GatedConnection,
        (norm, eps): (&Slice<f32>, f32),
        forms: Forms,
    ) -> Result<(Formed, Option<WriteGates>), GpuError> {
        let (dim, tokens) = (self.dim, self.tokens());
        assert_eq!(connection.project.cols(), COPIES * dim, "as wide streams");
        assert_eq!(norm.len(), dim, "a norm for each value");
        assert!(dim.is_multiple_of(READ_AT_ONCE), "whole threads");
        let gpu = kernels.gpu;
        let (project, constants) = connection.on_gpu(kernels);
        let parts = self.parts(kernels, Some(project), stream_parts::run(tokens))?;
        let parts = parts.expect("sums of a projection");
        // SAFETY: gate_streams writes each token's row in each form.
        let mut rows = unsafe { Formed::unwritten(gpu, tokens, dim, forms) }?;
        let mut gates = (connection.scale.len() == 2)
            // SAFETY: gate_streams writes each token's gates.
            .then(|| unsafe { gpu.unwritten(tokens * COPIES) })
            .transpose()?;
        let [count, n] = [stream_parts::count(dim), dim].map(int);
        let mut launch = gpu.launcher(&kernels.functions.gate_streams);
        launch.arg(&parts).arg(&count).arg(&self.values);
        launch.arg(&constants).arg(&connection.norm_eps);
        launch.arg(norm).arg(&eps).arg(&n).arg(gates.as_mut());
        rows.push_to(&mut launch);
        let fits = |n: usize| u32::try_from(n).expect("fits in u32");
        let stretches = dim.div_ceil(THREADS as usize * READ_AT_ONCE);
        let config = LaunchConfig {
            grid_dim: (fits(stretches), fits(tokens), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"gate_streams", 0, || {
            // SAFETY: a block reads its token's parts, its columns of the token's streams and of the norm, and writes
            // its columns of the token's row in each form, and the first block of a token its gates.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((rows, gates.map(WriteGates)))
    }

    /// The row in floats that the model's head reads of each token through `connection`, normed by the floats of `norm`
    /// with its epsilon.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `connection` is not on the GPU of `kernels` or of streams of another width.
    pub fn read_last(
        &mut self,
        kernels: &RowKernels,
        connection: &GatedConnection,
        norm: (&Slice<f32>, f32),
    ) -> Result<Formed, GpuError> {
        let (rows, _) = self.read(kernels, connection, norm, Forms::FLOATS)?;
        Ok(rows)
    }

    /// Takes in a sublayer's `output`, a row for each token, by the `gates` of its read.
    ///
    /// # Panics
    ///
    /// When it is not that, or another output still waits.
    pub fn write(&mut self, output: Buffer<f32>, gates: WriteGates) {
        assert_eq!(output.len(), self.tokens() * self.dim, "a row a token");
        assert_eq!(gates.0.len(), self.tokens() * COPIES, "a gate a stream");
        let before = self.output.replace((output, gates));
        assert!(before.is_none(), "one output for each read");
    }

    /// The streams to change in place before the output that waits joins them.
    pub const fn before_output(&mut self) -> &mut Buffer<f32> {
        &mut self.values
    }

    /// The streams with every output in them, to change in place.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn settled(&mut self, kernels: &RowKernels) -> Result<&mut Buffer<f32>, GpuError> {
        if self.output.is_some() {
            self.parts(kernels, None, 1)?;
        }
        Ok(&mut self.values)
    }

    /// Launches `gate_parts`, a block taking `run` tokens: the output that waits joins the streams. Gives the sums of
    /// each part of their columns where they are `projected`.
    fn parts(
        &mut self,
        kernels: &RowKernels,
        projected: Option<&GpuMatrix>,
        run: usize,
    ) -> Result<Option<Buffer<f32>>, GpuError> {
        let (gpu, dim, tokens) = (kernels.gpu, self.dim, self.tokens());
        let (output, gates) = self.output.take().unzip();
        let sums = tokens * stream_parts::count(dim) * GATE_SUMS;
        let mut parts = projected
            // SAFETY: gate_parts writes each part's sums.
            .map(|_| unsafe { gpu.unwritten(sums) })
            .transpose()?;
        let rows = int(projected.map_or(0, GpuMatrix::rows));
        let [n, all, each] = [dim, tokens, run].map(int);
        let project = projected.map(GpuMatrix::bytes);
        let mut launch = gpu.launcher(&kernels.functions.gate_parts);
        or_null(&mut launch, output.as_ref());
        launch.arg(&mut self.values);
        or_null(&mut launch, gates.as_ref().map(|gates| &gates.0));
        or_null(&mut launch, project.as_ref());
        launch.arg(&rows);
        or_null(&mut launch, parts.as_mut());
        launch.arg(&n).arg(&all).arg(&each);
        let config = stream_parts::blocks(dim, tokens, run);
        gpu.timed(c"gate_parts", 0, || {
            // SAFETY: a block reads its tokens' outputs, when given, their gates and, when given, its columns of the
            // projection's rows; reads and writes its columns of the tokens' streams; and writes its parts' sums.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(parts)
    }
}
