//! The gated delta net that mixes tokens in most layers of Qwen3-Next, Qwen3.5 and Qwen4: a causal
//! convolution of each channel, then per value head a matrix that each token decays, updates by
//! the delta rule and reads with its query.

#[cfg(test)]
mod tests;

use crate::gpu::{Architecture, Buffer, Bytes, Gpu, GpuError, Modules};
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use half::f16;
use std::mem;

/// The kernels of `kernels/delta.cuh`, compiled from `kernels/<architecture>/delta.cu` by the build
/// script.
const DELTA: Modules = Modules {
    ampere: include_bytes!(concat!(env!("OUT_DIR"), "/ampere/delta.fatbin")),
    turing: include_bytes!(concat!(env!("OUT_DIR"), "/turing/delta.fatbin")),
};

/// The head widths and taps the kernels are built for, with each one's kernel.
const SCANS: [(usize, usize, &str); 2] = [(16, 4, "delta_scan_16"), (128, 4, "delta_scan_128")];

/// Groups a head's rows split into between a block's threads, the kernels' `ROW_GROUPS`.
const ROW_GROUPS: usize = 4;

/// The head width and taps the chunked form is built for, and its two kernels.
const CHUNKED: (usize, usize, &str, &str) = (128, 4, "delta_prep_128", "delta_chunks_128");

/// Tokens of a chunk, the kernels' `CHUNK`.
const CHUNK: usize = 32;

/// Shared memory of a block of the chunked form's walk, the kernels' `CHUNKS_BYTES<128>`.
const CHUNKS_SHARED: u32 = 86_048;

/// Calls of this many tokens or more take the chunked form where the GPU has it; the two forms
/// measure alike near 20 tokens.
const CHUNKED_FROM: usize = 24;

// The chunked form takes the history from the call's last `taps - 1` rows.
const _: () = assert!(CHUNKED_FROM >= CHUNKED.1);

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

    /// GPU memory a sequence's state takes.
    #[must_use]
    pub fn state_bytes(&self) -> Bytes {
        Bytes((self.history() + self.recurrent()) * size_of::<f32>())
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

/// A sequence's state at one layer, in host memory.
#[derive(Clone, Debug)]
pub struct SavedDelta {
    history: Vec<f32>,
    recurrent: Vec<f32>,
}

impl SavedDelta {
    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        Bytes((self.history.len() + self.recurrent.len()) * size_of::<f32>())
    }
}

/// A sequence's state at one layer, in GPU memory that outlasts passes.
#[derive(Debug)]
pub struct DeltaState {
    /// Per value head, by tap, the inputs of its query, key and value channels, oldest first.
    history: Buffer<f32>,
    /// Per value head, its matrix, a row a key dimension.
    recurrent: Buffer<f32>,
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
}

/// A delta net's kernels on a GPU.
#[derive(Debug)]
pub struct Delta<'g> {
    gpu: &'g Gpu,
    sizes: DeltaSizes,
    eps: f32,
    /// Runs a call's tokens in order, a block a value head.
    scan: CudaFunction,
    /// Runs a call's tokens in chunks on the tensor cores, where the GPU's module has them.
    chunked: Option<Chunked>,
}

/// The chunked form's kernels.
#[derive(Debug)]
struct Chunked {
    /// Works out each chunk's normalized keys and queries, and its matrices and scalars by value
    /// head, a block a chunk and key head.
    prep: CudaFunction,
    /// Walks each value head's chunks in order, a block a value head.
    walk: CudaFunction,
}

impl<'g> Delta<'g> {
    /// The kernels for `sizes`, on `gpu`, normalizing with `eps`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel takes `sizes`, [`GpuError::Driver`] when CUDA cannot
    /// load them.
    pub fn new(gpu: &'g Gpu, sizes: DeltaSizes, eps: f32) -> Result<Self, GpuError> {
        let built = SCANS.iter().find(|&&(dim, taps, _)| {
            (dim, taps) == (sizes.head_dim, sizes.taps)
                && sizes.key_heads > 0
                && sizes.value_heads.is_multiple_of(sizes.key_heads)
        });
        let Some(&(.., name)) = built else {
            return Err(GpuError::Shape(format!("delta net of {sizes:?}")));
        };
        let module = gpu.module(&DELTA)?;
        let (dim, taps, prep, walk) = CHUNKED;
        // Only the Ampere module holds the kernels on the tensor cores.
        let chunked = if gpu.architecture() == Architecture::Ampere
            && (sizes.head_dim, sizes.taps) == (dim, taps)
        {
            let walk = module.load_function(walk)?;
            walk.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                CHUNKS_SHARED.cast_signed(),
            )?;
            let prep = module.load_function(prep)?;
            Some(Chunked { prep, walk })
        } else {
            None
        };
        Ok(Self {
            gpu,
            sizes,
            eps,
            scan: module.load_function(name)?,
            chunked,
        })
    }

    /// The sizes it runs.
    #[must_use]
    pub fn sizes(&self) -> DeltaSizes {
        self.sizes
    }

    /// A new sequence's state: zeros.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn state(&self) -> Result<DeltaState, GpuError> {
        Ok(DeltaState {
            history: self.gpu.lasting_zeros(self.sizes.history())?,
            recurrent: self.gpu.lasting_zeros(self.sizes.recurrent())?,
        })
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
            mem::swap(&mut steps.history, &mut state.history);
            mem::swap(&mut steps.recurrent, &mut state.recurrent);
            return Ok(());
        }
        let (history, recurrent) = (self.sizes.history(), self.sizes.recurrent());
        let step = kept - 1;
        let gpu = self.gpu;
        let from = steps.history.slice(step * history..(step + 1) * history);
        gpu.copy_into(&from, &mut state.history.slice_mut(..))?;
        let from = steps
            .recurrent
            .slice(step * recurrent..(step + 1) * recurrent);
        gpu.copy_into(&from, &mut state.recurrent.slice_mut(..))
    }

    /// A copy of `state` in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn save(&self, state: &DeltaState) -> Result<SavedDelta, GpuError> {
        Ok(SavedDelta {
            history: self.gpu.download(&state.history)?,
            recurrent: self.gpu.download(&state.recurrent)?,
        })
    }

    /// The state `saved` holds, on the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: &SavedDelta) -> Result<DeltaState, GpuError> {
        let gpu = self.gpu;
        Ok(DeltaState {
            history: gpu.lasting_upload(&saved.history, saved.history.len())?,
            recurrent: gpu.lasting_upload(&saved.recurrent, saved.recurrent.len())?,
        })
    }

    /// Copies `from` into `to`, behind the work queued so far.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub fn copy_state(&self, from: &DeltaState, to: &mut DeltaState) -> Result<(), GpuError> {
        let gpu = self.gpu;
        gpu.copy_into(&from.history.slice(..), &mut to.history.slice_mut(..))?;
        gpu.copy_into(&from.recurrent.slice(..), &mut to.recurrent.slice_mut(..))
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
        projected: &CudaSlice<f32>,
        gates: &CudaSlice<f32>,
        tokens: usize,
        state: &mut DeltaState,
        steps: Option<&mut DeltaSteps>,
    ) -> Result<Buffer<f32>, GpuError> {
        let sizes = self.sizes;
        assert!(tokens > 0, "a token");
        assert_eq!(projected.len(), tokens * sizes.projected(), "projections");
        assert_eq!(gates.len(), tokens * sizes.gates(), "gates");
        // SAFETY: either form writes every token's every output.
        let mut y = unsafe { self.gpu.unwritten(tokens * sizes.output()) }?;
        let inputs = (projected, gates, tokens);
        match (&self.chunked, steps) {
            (Some(chunked), None) if tokens >= CHUNKED_FROM => {
                self.walk(chunked, weights, inputs, state, &mut y)?;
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
        (projected, gates, tokens): (&CudaSlice<f32>, &CudaSlice<f32>, usize),
        state: &mut DeltaState,
        steps: Option<&mut DeltaSteps>,
        y: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        let sizes = self.sizes;
        let config = LaunchConfig {
            grid_dim: (count(sizes.value_heads), 1, 1),
            block_dim: (count(ROW_GROUPS * sizes.head_dim), 1, 1),
            shared_mem_bytes: 0,
        };
        let [key_heads, value_heads, tokens_in] =
            [sizes.key_heads, sizes.value_heads, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.scan);
        launch.arg(projected).arg(gates);
        launch
            .arg(&weights.conv)
            .arg(&weights.dt)
            .arg(&weights.a)
            .arg(&weights.norm);
        launch
            .arg(&mut state.history)
            .arg(&mut state.recurrent)
            .arg(y);
        launch
            .arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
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
                // SAFETY: a block reads its head's part of each row of `projected`, `gates` and
                // the weights, and writes its own history, matrix and outputs.
                unsafe { launch.launch(config) }?;
                Ok(())
            })
    }

    /// The tokens of `inputs` in chunks: each chunk's parts at once, then each head's chunks in
    /// order.
    fn walk(
        &self,
        kernels: &Chunked,
        weights: &DeltaWeights,
        (projected, gates, tokens): (&CudaSlice<f32>, &CudaSlice<f32>, usize),
        state: &mut DeltaState,
        y: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        let sizes = self.sizes;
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
        let mut prep = self.gpu.launcher(&kernels.prep);
        prep.arg(projected).arg(gates);
        prep.arg(&weights.conv).arg(&weights.dt).arg(&weights.a);
        prep.arg(&state.history);
        prep.arg(&mut images)
            .arg(&mut matrices)
            .arg(&mut scalars)
            .arg(&mut ends);
        prep.arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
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
        let mut walk = self.gpu.launcher(&kernels.walk);
        walk.arg(projected).arg(&weights.conv).arg(&weights.norm);
        walk.arg(&images).arg(&matrices).arg(&scalars).arg(&ends);
        walk.arg(&mut state.history)
            .arg(&mut state.recurrent)
            .arg(y);
        walk.arg(&key_heads)
            .arg(&value_heads)
            .arg(&tokens_in)
            .arg(&self.eps);
        let config = LaunchConfig {
            grid_dim: (count(valued), 1, 1),
            block_dim: (count(2 * dim), 1, 1),
            shared_mem_bytes: CHUNKS_SHARED,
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
