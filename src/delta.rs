//! The gated delta net that mixes tokens in most layers of Qwen3-Next, Qwen3.5 and Qwen4: a causal
//! convolution of each channel, then per value head a matrix that each token decays, updates by
//! the delta rule and reads with its query.

#[cfg(test)]
mod tests;

use crate::backend::DeltaMany;
use crate::gpu::{self, Buffer, Bytes, Function, Gpu, GpuError, LaunchConfig, Slice, View};
use crate::sequence::{Part, Walk};
use half::f16;
use std::mem;

/// The taps the kernels are built for.
const TAPS: usize = 4;

/// The head widths the kernels are built for, the second the chunked form's too.
const NARROW: usize = 16;
const WIDE: usize = 128;

/// Groups a head's rows split into between a block's threads, the kernels' `ROW_GROUPS`.
const ROW_GROUPS: usize = 4;

/// Tokens of a chunk, the kernels' `CHUNK`.
const CHUNK: usize = 32;

/// The sizes of a layer's delta net.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSizes {
    /// Width of every head, and the side of each value head's matrix.
    pub head_dim: usize,
    /// Query and key heads.
    pub key_heads: usize,
    /// Value heads, a multiple of the key heads; value head `h` reads key head `h % key_heads`.
    pub value_heads: usize,
    /// Taps of the convolution, the last the token's own.
    pub taps: usize,
}

impl DeltaSizes {
    /// Channels the convolution mixes: the query, key and value heads.
    #[must_use]
    pub fn channels(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.head_dim
    }

    /// Floats of a token's projection: the convolved channels, then the output's gate.
    #[must_use]
    pub fn projected(&self) -> usize {
        self.channels() + self.output()
    }

    /// Floats of a token's gates: each value head's beta, then each one's decay.
    #[must_use]
    pub fn gates(&self) -> usize {
        2 * self.value_heads
    }

    /// Floats of a token's output.
    #[must_use]
    pub fn output(&self) -> usize {
        self.value_heads * self.head_dim
    }

    /// Floats of the convolution's history: per value head, the last `taps - 1` inputs of its
    /// query, key and value channels.
    fn history(&self) -> usize {
        self.value_heads * (self.taps - 1) * 3 * self.head_dim
    }

    /// Floats of the value heads' matrices.
    fn recurrent(&self) -> usize {
        self.value_heads * self.head_dim * self.head_dim
    }

    /// GPU memory of the net's state.
    pub(crate) fn state_bytes(&self) -> usize {
        (self.history() + self.recurrent()) * size_of::<f32>()
    }

    /// GPU memory a call takes for a token: its projection, gates and outputs, and its part of a
    /// chunk's images, matrices and scalars.
    pub(crate) fn token_bytes(&self) -> usize {
        let floats = self.projected() + self.gates() + self.output() + 4 * self.value_heads;
        let halves = 3 * (self.key_heads * self.head_dim + self.value_heads * CHUNK);
        floats * size_of::<f32>() + halves * size_of::<f16>()
    }
}

/// The projections of a call's tokens, a row a token.
#[derive(Clone, Copy, Debug)]
pub enum Projected<'a> {
    /// The convolved channels, then the output's gate.
    Together(&'a Slice<f32>),
    /// The channels, and the output's gate in rows of its own.
    Apart([&'a Slice<f32>; 2]),
}

/// What the kernels read of a call's tokens, a row a token.
struct Inputs<'a> {
    /// The convolved channels and the output's gate, and the floats from a row of each to its next.
    channels: View<'a, f32>,
    output: View<'a, f32>,
    strides: [i32; 2],
    gates: &'a Slice<f32>,
    tokens: usize,
}

impl<'a> Inputs<'a> {
    /// Those of `tokens` tokens in `projected` and `gates`.
    ///
    /// # Panics
    ///
    /// When either is not `tokens` rows of `sizes`.
    fn new(
        sizes: DeltaSizes,
        projected: Projected<'a>,
        gates: &'a Slice<f32>,
        tokens: usize,
    ) -> Self {
        let (channels, output) = (sizes.channels(), sizes.output());
        let ([rows, outputs], strides) = match projected {
            Projected::Together(rows) => {
                assert_eq!(rows.len(), tokens * sizes.projected(), "projections");
                (
                    [rows.slice(..), rows.slice(channels..)],
                    [sizes.projected(); 2],
                )
            }
            Projected::Apart([rows, outputs]) => {
                assert_eq!(rows.len(), tokens * channels, "channels");
                assert_eq!(outputs.len(), tokens * output, "output gates");
                ([rows.slice(..), outputs.slice(..)], [channels, output])
            }
        };
        assert_eq!(gates.len(), tokens * sizes.gates(), "gates");
        Self {
            channels: rows,
            output: outputs,
            strides: strides.map(int),
            gates,
            tokens,
        }
    }
}

/// A layer's weights of its delta net, on the GPU.
#[derive(Debug)]
pub struct DeltaWeights {
    /// The convolution, `taps` a channel, the token's own last.
    pub conv: Buffer<f32>,
    /// Each value head's bias of its decay.
    pub dt: Buffer<f32>,
    /// Each value head's decay rate, negative.
    pub a: Buffer<f32>,
    /// The output's norm, `head_dim` floats every value head shares.
    pub norm: Buffer<f32>,
}

/// A sequence's state at one layer.
#[derive(Debug)]
pub struct DeltaState {
    /// Per value head, by tap, the inputs of its query, key and value channels, oldest first.
    history: Part<f32>,
    /// Per value head, its matrix, a row a key dimension.
    recurrent: Part<f32>,
}

impl DeltaState {
    /// Shows its parts to `walk`, after the sequence read `at` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        walk.part(&mut self.history, at)?;
        walk.part(&mut self.recurrent, at)
    }
}

/// The states of a sequence at one layer after each token of a call but its last, the first
/// token's first, in GPU memory that outlasts passes.
#[derive(Debug)]
pub struct DeltaSteps {
    /// Room for the steps of this many tokens.
    tokens: usize,
    history: Buffer<f32>,
    recurrent: Buffer<f32>,
}

impl DeltaSteps {
    /// The most tokens a call keeps the steps of.
    #[must_use]
    pub fn room(&self) -> usize {
        self.tokens
    }

    /// GPU memory they take.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        Bytes((self.history.len() + self.recurrent.len()) * size_of::<f32>())
    }
}

/// A delta net's kernels on a GPU.
#[derive(Debug)]
pub struct Delta<'g> {
    gpu: &'g Gpu,
    sizes: DeltaSizes,
    eps: f32,
    /// Runs a call's tokens in order, a block a value head.
    scan: Function,
    /// How it runs many tokens.
    many: DeltaMany<Function>,
}

impl<'g> Delta<'g> {
    /// The kernels for `sizes`, on `gpu`, normalizing with `eps`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel takes `sizes`, [`GpuError::Driver`] when CUDA cannot
    /// load them.
    pub fn new(gpu: &'g Gpu, sizes: DeltaSizes, eps: f32) -> Result<Self, GpuError> {
        let scans = gpu.backend().delta().load(|entry| gpu.function(entry))?;
        let heads = sizes.key_heads > 0 && sizes.value_heads.is_multiple_of(sizes.key_heads);
        let (scan, many) = match (sizes.head_dim, sizes.taps) {
            (NARROW, TAPS) if heads => {
                let chunks = matches!(gpu.backend().delta_many(), DeltaMany::Chunks { .. });
                let steps = chunks.then(|| format!("a delta net of heads {NARROW} wide"));
                gpu::tell_general(steps);
                (scans.delta_scan_16, DeltaMany::Steps)
            }
            (WIDE, TAPS) if heads => (scans.delta_scan_128, gpu.backend().delta_many()),
            _ => return Err(GpuError::Shape(format!("a delta net of {sizes:?}"))),
        };
        let many = match many {
            DeltaMany::Chunks {
                prep,
                walk,
                from,
                shared,
            } => {
                debug_assert!(from >= TAPS, "a history from the call's last rows");
                DeltaMany::Chunks {
                    prep: gpu.function(prep)?,
                    walk: gpu.function_sharing(walk, shared)?,
                    from,
                    shared,
                }
            }
            DeltaMany::Steps => DeltaMany::Steps,
        };
        Ok(Self {
            gpu,
            sizes,
            eps,
            scan,
            many,
        })
    }

    /// The sizes it runs.
    #[must_use]
    pub fn sizes(&self) -> DeltaSizes {
        self.sizes
    }

    /// A state of zeros, as before the first token; its sequence gives it GPU memory.
    #[must_use]
    pub fn state(&self) -> DeltaState {
        DeltaState {
            history: Part::state(self.sizes.history()),
            recurrent: Part::state(self.sizes.recurrent()),
        }
    }

    /// Room for the steps of a call of up to `tokens` tokens.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn steps(&self, tokens: usize) -> Result<DeltaSteps, GpuError> {
        let steps = tokens.saturating_sub(1);
        Ok(DeltaSteps {
            tokens,
            history: self.gpu.lasting_zeros(steps * self.sizes.history())?,
            recurrent: self.gpu.lasting_zeros(steps * self.sizes.recurrent())?,
        })
    }

    /// Takes `state` back to after the first `kept` tokens of the last call that kept `steps`;
    /// a lone step trades buffers with `state`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// When `kept` is 0 or not before the steps' last token.
    pub fn take_step(
        &self,
        steps: &mut DeltaSteps,
        kept: usize,
        state: &mut DeltaState,
    ) -> Result<(), GpuError> {
        assert!(
            kept > 0 && kept < steps.tokens,
            "a token kept and one dropped"
        );
        if steps.tokens == 2 {
            mem::swap(&mut steps.history, state.history.on_gpu_mut());
            mem::swap(&mut steps.recurrent, state.recurrent.on_gpu_mut());
            return Ok(());
        }
        let (history, recurrent) = (self.sizes.history(), self.sizes.recurrent());
        let step = kept - 1;
        let gpu = self.gpu;
        let from = steps.history.slice(step * history..(step + 1) * history);
        gpu.copy_into(&from, &mut state.history.on_gpu_mut().slice_mut(..))?;
        let from = steps
            .recurrent
            .slice(step * recurrent..(step + 1) * recurrent);
        gpu.copy_into(&from, &mut state.recurrent.on_gpu_mut().slice_mut(..))
    }

    /// The outputs of `tokens` tokens of a sequence in order, a row a token, from their rows of
    /// `projected` and `gates`, carrying `state` from the token before the first to the last; the
    /// state after each token but the last goes to `steps` where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the outputs or do the work.
    ///
    /// # Panics
    ///
    /// When `tokens` is 0, the inputs are not `tokens` rows, or `steps` has no room for them.
    pub fn forward(
        &self,
        weights: &DeltaWeights,
        projected: Projected,
        gates: &Slice<f32>,
        tokens: usize,
        state: &mut DeltaState,
        steps: Option<&mut DeltaSteps>,
    ) -> Result<Buffer<f32>, GpuError> {
        let sizes = self.sizes;
        assert!(tokens > 0, "a token");
        let inputs = &Inputs::new(sizes, projected, gates, tokens);
        // SAFETY: either form writes every token's every output.
        let mut y = unsafe { self.gpu.unwritten(tokens * sizes.output()) }?;
        match (&self.many, steps) {
            (
                DeltaMany::Chunks {
                    prep,
                    walk,
                    from,
                    shared,
                },
                None,
            ) if tokens >= *from => {
                self.walk((prep, walk, *shared), weights, inputs, state, &mut y)?;
            }
            (_, steps) => {
                assert!(
                    steps.as_ref().is_none_or(|s| tokens <= s.tokens),
                    "room for the steps"
                );
                self.scan(weights, inputs, state, steps, &mut y)?;
            }
        }
        Ok(y)
    }

    /// The tokens of `inputs` a token at a time, the state after each but the last to `steps`
    /// where given.
    fn scan(
        &self,
        weights: &DeltaWeights,
        inputs: &Inputs,
        state: &mut DeltaState,
        steps: Option<&mut DeltaSteps>,
        y: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        let (sizes, tokens) = (self.sizes, inputs.tokens);
        let config = LaunchConfig {
            grid_dim: (count(sizes.value_heads), 1, 1),
            block_dim: (count(ROW_GROUPS * sizes.head_dim), 1, 1),
            shared_mem_bytes: 0,
        };
        let [key_heads, value_heads, tokens_in] =
            [sizes.key_heads, sizes.value_heads, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.scan);
        launch.arg(&inputs.channels).arg(&inputs.output);
        launch.arg(inputs.gates);
        launch
            .arg(&weights.conv)
            .arg(&weights.dt)
            .arg(&weights.a)
            .arg(&weights.norm);
        launch
            .arg(state.history.on_gpu_mut())
            .arg(state.recurrent.on_gpu_mut())
            .arg(y);
        launch
            .arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
            .arg(&inputs.strides[0])
            .arg(&inputs.strides[1])
            .arg(&self.eps);
        let null: u64 = 0;
        let kept = steps.as_ref().map_or(0, |_| tokens - 1);
        match steps {
            Some(steps) => launch.arg(&mut steps.history).arg(&mut steps.recurrent),
            None => launch.arg(&null).arg(&null),
        };
        let floats = (2 + kept) * sizes.recurrent() + tokens * (sizes.projected() + sizes.output());
        self.gpu
            .timed(c"delta_scan", floats * size_of::<f32>(), || {
                // SAFETY: a block reads its head's part of each row of `inputs` and the weights,
                // and writes its own history, matrix and outputs.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
    }

    /// The tokens of `inputs` in chunks: each chunk's parts at once, then each head's chunks in
    /// order.
    fn walk(
        &self,
        (prep, walk, shared): (&Function, &Function, u32),
        weights: &DeltaWeights,
        inputs: &Inputs,
        state: &mut DeltaState,
        y: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        let (sizes, tokens) = (self.sizes, inputs.tokens);
        let chunks = tokens.div_ceil(CHUNK);
        let (dim, keyed, valued) = (sizes.head_dim, sizes.key_heads, sizes.value_heads);
        // SAFETY: the prep writes every chunk's images, matrices and scalars, which the walk reads.
        let (mut images, mut matrices, mut scalars, mut ends) = unsafe {
            (
                self.gpu
                    .unwritten::<f16>(chunks * keyed * 3 * CHUNK * dim)?,
                self.gpu
                    .unwritten::<f16>(chunks * valued * 3 * CHUNK * CHUNK)?,
                self.gpu.unwritten::<f32>(chunks * valued * CHUNK * 4)?,
                self.gpu.unwritten::<f32>(chunks * valued * 2)?,
            )
        };
        let made = images.len() + matrices.len() + 2 * (scalars.len() + ends.len());
        let [key_heads, value_heads, tokens_in] = [keyed, valued, tokens].map(int);
        let mut prep = self.gpu.launcher(prep);
        prep.arg(&inputs.channels).arg(inputs.gates);
        prep.arg(&weights.conv).arg(&weights.dt).arg(&weights.a);
        prep.arg(state.history.on_gpu());
        prep.arg(&mut images)
            .arg(&mut matrices)
            .arg(&mut scalars)
            .arg(&mut ends);
        prep.arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
            .arg(&inputs.strides[0])
            .arg(&self.eps);
        let config = LaunchConfig {
            grid_dim: (count(chunks), count(keyed), 1),
            block_dim: (count(2 * dim), 1, 1),
            shared_mem_bytes: 0,
        };
        let bytes = tokens * 2 * keyed * dim * size_of::<f32>() + made * size_of::<f16>();
        self.gpu.timed(c"delta_prep", bytes, || {
            // SAFETY: a block reads its chunk's rows and the history, and writes its chunk's parts.
            unsafe { prep.launch(config) }?;
            Ok(())
        })?;
        let mut walk = self.gpu.launcher(walk);
        walk.arg(&inputs.channels).arg(&inputs.output);
        walk.arg(&weights.conv).arg(&weights.norm);
        walk.arg(&images).arg(&matrices).arg(&scalars).arg(&ends);
        walk.arg(state.history.on_gpu_mut())
            .arg(state.recurrent.on_gpu_mut())
            .arg(y);
        walk.arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
            .arg(&inputs.strides[0])
            .arg(&inputs.strides[1])
            .arg(&self.eps);
        let config = LaunchConfig {
            grid_dim: (count(valued), 1, 1),
            block_dim: (count(2 * dim), 1, 1),
            shared_mem_bytes: shared,
        };
        let floats = 2 * sizes.recurrent() + tokens * 3 * sizes.output();
        let bytes = floats * size_of::<f32>() + made * size_of::<f16>();
        self.gpu.timed(c"delta_chunks", bytes, || {
            // SAFETY: a block reads its head's value and gate channels and its key head's parts,
            // and writes its own history, matrix and outputs.
            unsafe { walk.launch(config) }?;
            Ok(())
        })
    }
}

/// `n` as the kernels take sizes.
fn int(n: usize) -> i32 {
    i32::try_from(n).expect("sizes fit in i32")
}

/// `n` as a launch counts blocks and threads.
fn count(n: usize) -> u32 {
    u32::try_from(n).expect("counts fit in u32")
}
