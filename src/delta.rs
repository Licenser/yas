//! The gated delta net that mixes tokens in most layers of Qwen3-Next, Qwen3.5, Qwen4 and Mistral 5:
//! a causal convolution of each channel, then per value head a matrix that each token decays, updates
//! by the delta rule, once or several times, and reads with its query.

#[cfg(test)]
mod tests;

use crate::backend::{DeltaChunks, DeltaMany, DeltaNet, DeltaWalk};
use crate::gpu::{
    Buffer, Bytes, Choice, DeviceRepr, Forms, Function, Gpu, GpuError, INT8_GROUP, LaunchConfig,
    Queue, Slice, View, Way, int8_row_bytes,
};
use crate::products::Written;
use crate::quant::Rounding;
use crate::sequence::{Part, STEP, Walk};
use crate::tokens::TokenCount;
use half::f16;
use std::mem;

/// The taps the kernels are built for.
const TAPS: usize = 4;

/// Most tokens whose changes a state is taken through again, the kernels' `REPLAYED`.
const REPLAYED: usize = 15;

/// Most tokens of the call before that a scan has room to take a state through again, the kernels'
/// `SCANNED_BACK`.
const SCANNED_BACK: TokenCount = TokenCount(7);

/// Queries and keys of a chunk, the kernels' `CHUNK_ROWS`.
const CHUNK_ROWS: usize = 64;

/// Columns whose sum of squares a split walk's blocks post together, as the kernels' `Posted`.
const POSTED_COLUMNS: usize = 16;

/// The sizes of a layer's delta net.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSizes {
    /// Width of every query and key head, the rows of a value head's matrix.
    pub key_dim: usize,
    /// Width of every value head, the columns of its matrix.
    pub value_dim: usize,
    /// Query and key heads.
    pub key_heads: usize,
    /// Value heads, a multiple of the key heads; value head `h` reads key head `h % key_heads`.
    pub value_heads: usize,
    /// How many keys, each with a value, a token updates a matrix by, one after another.
    pub updates: usize,
    /// Taps of the convolution, the last the token's own.
    pub taps: usize,
}

/// How a delta net computes what its sizes leave open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaRules {
    pub gate: OutputGate,
    /// Added to the squares of a query or key that is brought to unit length.
    pub key_eps: f32,
    /// Added to the mean square of an output that is normed.
    pub eps: f32,
    /// The least logarithm of a token's decay, `-inf` for none.
    pub least_decay: f32,
}

/// When a net gates its outputs, and by what.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputGate {
    /// By a sigmoid, once they are normed by weights all heads share.
    Last,
    /// By a `SiLU`, before each head is normed by weights of its own.
    First,
}

impl DeltaSizes {
    /// Channels the convolution mixes: the query, key and value heads.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.kinds().into_iter().sum()
    }

    /// A token's query, key and value channels, the heads of an update after those of the one before.
    #[must_use]
    pub fn kinds(&self) -> [usize; 3] {
        let keys = self.key_heads * self.key_dim;
        [keys, self.updates * keys, self.updates * self.output()]
    }

    /// Channels a value head reads: a query, its keys and its values.
    fn own(&self) -> usize {
        self.key_dim + self.change_of_matrix()
    }

    /// Floats of a token's change to a value head's matrix but the decay: its keys, and what each
    /// column gains along each.
    fn change_of_matrix(&self) -> usize {
        self.updates * (self.key_dim + self.value_dim)
    }

    /// Floats of a token's projection: the convolved channels, then the output's gate.
    #[must_use]
    pub fn projected(&self) -> usize {
        self.channels() + self.output()
    }

    /// Floats of a token's gates: each value head's beta, an update's after another's, then each
    /// head's decay.
    #[must_use]
    pub fn gates(&self) -> usize {
        (self.updates + 1) * self.value_heads
    }

    /// Floats of a token's output.
    #[must_use]
    pub fn output(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Floats of the convolution's history: per value head, the last `taps - 1` inputs of its
    /// channels.
    fn history(&self) -> usize {
        self.value_heads * (self.taps - 1) * self.own()
    }

    /// Floats of the value heads' matrices.
    fn recurrent(&self) -> usize {
        self.value_heads * self.key_dim * self.value_dim
    }

    /// GPU memory of the net's state.
    pub(crate) fn state_bytes(&self) -> usize {
        (self.history() + self.recurrent()) * size_of::<f32>()
    }

    /// Floats of what a token changes: per value head, the inputs of its channels, its keys, what
    /// each column of the matrix gains along each key, and the decay.
    fn change(&self) -> usize {
        self.value_heads * (self.own() + self.change_of_matrix() + 1)
    }

    /// GPU memory of the [`DeltaSteps`] of a call of up to `tokens` tokens.
    pub(crate) fn steps_bytes(&self, tokens: usize) -> usize {
        self.state_bytes() + tokens.saturating_sub(1) * self.change() * size_of::<f32>()
    }

    /// Tokens of a chunk, the kernels' `CHUNK`.
    fn chunk_tokens(&self) -> usize {
        CHUNK_ROWS / (1 + self.updates)
    }

    /// Updates of a chunk, the kernels' `STEPS`.
    fn chunk_updates(&self) -> usize {
        self.updates * self.chunk_tokens()
    }

    /// Rows a token has of a chunk's images, and of its matrices at a value head: two for each
    /// update, and one for its query.
    fn chunk_rows(&self) -> usize {
        2 * self.updates + 1
    }

    /// GPU memory a call takes for a token: its projection, gates and outputs, and its part of a
    /// chunk's images, matrices and scalars.
    pub(crate) fn token_bytes(&self) -> usize {
        let scalars = 4 * self.updates * self.value_heads;
        let floats = self.projected() + self.gates() + self.output() + scalars;
        let halves = self.chunk_rows()
            * (self.key_heads * self.key_dim + self.value_heads * self.chunk_updates());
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
    /// The query, key and value channels and the output's gate, each in rows of its own.
    Each([&'a Slice<f32>; 4]),
}

/// What the kernels read of a call's tokens, a row a token.
struct Inputs<'a> {
    /// The query, key and value channels and the output's gate, and the floats from a row of each to
    /// its next.
    rows: [View<'a, f32>; 4],
    strides: [i32; 4],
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
        let [queries, keys, values] = sizes.kinds();
        // Where each kind of channel starts in a row of them all.
        let starts = [0, queries, queries + keys];
        let (rows, strides) = match projected {
            Projected::Together(rows) => {
                assert_eq!(rows.len(), tokens * sizes.projected(), "projections");
                let [q, k, v] = starts.map(|at| rows.slice(at..));
                ([q, k, v, rows.slice(channels..)], [sizes.projected(); 4])
            }
            Projected::Apart([rows, outputs]) => {
                assert_eq!(rows.len(), tokens * channels, "channels");
                assert_eq!(outputs.len(), tokens * output, "output gates");
                let [q, k, v] = starts.map(|at| rows.slice(at..));
                let strides = [channels, channels, channels, output];
                ([q, k, v, outputs.slice(..)], strides)
            }
            Projected::Each(each) => {
                let widths = [queries, keys, values, output];
                let held = each.iter().zip(widths);
                assert!(
                    held.clone()
                        .all(|(rows, width)| rows.len() == tokens * width),
                    "projections"
                );
                (each.map(|rows| rows.slice(..)), widths)
            }
        };
        assert_eq!(gates.len(), tokens * sizes.gates(), "gates");
        Self {
            rows,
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
    /// The output's norm: `value_dim` floats that every value head shares, or as many for each where
    /// the net gates first.
    pub norm: Buffer<f32>,
}

/// A sequence's state at one layer.
#[derive(Debug)]
pub struct DeltaState {
    /// Per value head, by tap, the inputs of its query, key and value channels, oldest first.
    history: Part<f32>,
    /// Per value head, its matrix, a row a key dimension, or where a token updates it by three keys as
    /// the kernels' `matrix_at` has it.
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

/// What takes a sequence back at one layer inside its last call, in GPU memory that outlasts
/// passes: the state before the call, and what each of its tokens but the last changed.
#[derive(Debug)]
pub struct DeltaSteps {
    /// Room for a call of this many tokens.
    tokens: usize,
    history: Buffer<f32>,
    recurrent: Buffer<f32>,
    changes: Buffer<f32>,
    /// The tokens kept of its last call, after which the state is yet to stand; none where it stands
    /// there or behind the whole call.
    behind: TokenCount,
}

impl DeltaSteps {
    /// Itself for a call that can be taken `back` inside, or that is to take the state back first.
    pub fn for_call(&mut self, back: bool) -> Option<&mut Self> {
        (back || self.is_behind()).then_some(self)
    }

    /// Whether the state beside it is yet to be taken back.
    fn is_behind(&self) -> bool {
        self.behind > TokenCount(0)
    }

    /// Readies `all`, the steps beside states that `walk` is shown: states it replaces are behind no
    /// more.
    ///
    /// # Panics
    ///
    /// When it copies states that are yet to be taken back, which [`Delta::settle`] does.
    pub(crate) fn walked<'s>(all: impl Iterator<Item = &'s mut Self>, walk: &Walk) {
        for steps in all {
            if walk.replaces_states() {
                steps.behind = TokenCount(0);
            }
            assert!(
                !steps.is_behind() || !walk.copies_states(),
                "states taken back before a copy"
            );
        }
    }

    /// GPU memory they take.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        let floats = self.history.len() + self.recurrent.len() + self.changes.len();
        Bytes(floats * size_of::<f32>())
    }
}

/// The addresses of a layer's [`DeltaSteps`], which the kernels take its state back from, and of its
/// [`DeltaState`], where it goes; laid out as the kernels' `ReplayedLayer`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ReplayedLayer {
    history: u64,
    recurrent: u64,
    changes: u64,
    next_history: u64,
    next_recurrent: u64,
}

// SAFETY: addresses, which the kernels read as they lie.
unsafe impl DeviceRepr for ReplayedLayer {}

/// A delta net's kernels on a GPU.
#[derive(Debug)]
pub struct Delta<'g> {
    gpu: &'g Gpu,
    sizes: DeltaSizes,
    rules: DeltaRules,
    /// Groups a head's rows split into between a block's threads, as the kernels were built.
    groups: usize,
    /// Runs a call's tokens in order, a block a value head.
    scan: Function,
    /// The same for up to [`STEP`] tokens, a cluster of blocks a value head.
    scan_in_cluster: Option<Function>,
    /// Takes layers' states through the changes of a call's first tokens, a block a value head.
    replay: Function,
    /// Most tokens whose changes a scan takes a state through again before its own.
    scans_back: TokenCount,
    /// How it runs many tokens, where not a token at a time.
    chunks: Option<Chunks>,
}

/// The kernels that run many tokens of a delta net in chunks, loaded onto its GPU.
#[derive(Debug)]
struct Chunks {
    prep: Function,
    walk: Function,
    /// The walk's launch.
    blocks: LaunchConfig,
    /// Where the blocks of a walk that splits the value heads post their columns' sums of squares, two
    /// chunks' of them, with numbers of chunks that go on from call to call.
    sums: Option<Buffer<u64>>,
    /// The fewest tokens it runs so.
    from: usize,
}

impl Chunks {
    /// Those of `form` on `gpu` for a net of `sizes`, the value heads split where the GPU is sure to run all
    /// the blocks of that at once.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them or the GPU not hold the sums.
    fn new(gpu: &Gpu, sizes: DeltaSizes, form: &DeltaChunks) -> Result<Self, GpuError> {
        let split = &form.split;
        let function = gpu.function_sharing(split.kernel, split.shared)?;
        let at_once = !gpu.holds_back_blocks()
            && split.blocks(sizes) <= gpu.blocks_at_once(&function, split.threads);
        Self::by(gpu, sizes, form, at_once)
    }

    /// Those of `form`, with the value heads `split` or whole.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them or the GPU not hold the sums.
    fn by(gpu: &Gpu, sizes: DeltaSizes, form: &DeltaChunks, split: bool) -> Result<Self, GpuError> {
        debug_assert!(form.from >= TAPS, "a history from the call's last rows");
        let walk = if split { &form.split } else { &form.whole };
        let sums = 2 * sizes.chunk_tokens() * sizes.output() / POSTED_COLUMNS;
        Ok(Self {
            prep: gpu.function(form.prep)?,
            walk: gpu.function_sharing(walk.kernel, walk.shared)?,
            blocks: LaunchConfig {
                grid_dim: (walk.blocks(sizes), 1, 1),
                block_dim: (walk.threads, 1, 1),
                shared_mem_bytes: walk.shared,
            },
            sums: split.then(|| gpu.lasting_zeros(sums)).transpose()?,
            from: form.from,
        })
    }
}

impl DeltaWalk {
    /// The blocks of a launch over the value heads of `sizes`.
    fn blocks(&self, sizes: DeltaSizes) -> u32 {
        count(sizes.output() / self.columns)
    }
}

impl<'g> Delta<'g> {
    /// The kernels for `sizes` by `rules`, on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel takes the sizes and rules, [`GpuError::Driver`] when CUDA cannot
    /// load them.
    pub fn new(gpu: &'g Gpu, sizes: DeltaSizes, rules: DeltaRules) -> Result<Self, GpuError> {
        let scans = gpu.backend().delta().load(|entry| gpu.function(entry))?;
        let heads = sizes.key_heads > 0 && sizes.value_heads.is_multiple_of(sizes.key_heads);
        let DeltaSizes {
            key_dim,
            value_dim,
            updates,
            ..
        } = sizes;
        let clustered = gpu.backend().clustered();
        let net_of = (key_dim, value_dim, updates, rules.gate);
        let (net, groups, scan, replay, in_cluster) = match net_of {
            (16, 16, 1, OutputGate::Last) => {
                let (scan, replay) = (scans.delta_scan_16, scans.delta_replay_16);
                (DeltaNet::Small, 4, scan, replay, None)
            }
            (128, 128, 1, OutputGate::Last) => {
                let (scan, replay) = (scans.delta_scan_128, scans.delta_replay_128);
                let in_cluster = clustered.map(|kernels| kernels.delta_scan_128);
                (DeltaNet::Once, 4, scan, replay, in_cluster)
            }
            (128, 64, 3, OutputGate::First) => {
                let (scan, replay) = (scans.delta_scan_128_64_3, scans.delta_replay_128_64_3);
                let in_cluster = clustered.map(|kernels| kernels.delta_scan_128_64_3);
                (DeltaNet::Thrice, 8, scan, replay, in_cluster)
            }
            _ => {
                return Err(GpuError::Shape(format!(
                    "a delta net of {sizes:?}, {rules:?}"
                )));
            }
        };
        GpuError::unless(
            heads && sizes.taps == TAPS,
            format!("a delta net of {sizes:?}"),
        )?;
        let scans_back = gpu.backend().delta_scans_back(net);
        debug_assert!(scans_back <= SCANNED_BACK, "room in the kernels");
        let chunks = match gpu.backend().delta_many(net) {
            DeltaMany::Chunks(form) => Some(Chunks::new(gpu, sizes, &form)?),
            DeltaMany::Steps => None,
        };
        Ok(Self {
            gpu,
            sizes,
            rules,
            groups,
            scan,
            scan_in_cluster: in_cluster.map(|entry| gpu.function(entry)).transpose()?,
            replay,
            scans_back,
            chunks,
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
    ///
    /// # Panics
    ///
    /// When `tokens` is 0 or all but the last are more than the kernels replay.
    pub fn steps(&self, tokens: usize) -> Result<DeltaSteps, GpuError> {
        assert!(
            (1..=REPLAYED + 1).contains(&tokens),
            "tokens the kernels replay"
        );
        let sizes = self.sizes;
        Ok(DeltaSteps {
            tokens,
            history: self.gpu.lasting_zeros(sizes.history())?,
            recurrent: self.gpu.lasting_zeros(sizes.recurrent())?,
            changes: self.gpu.lasting_zeros((tokens - 1) * sizes.change())?,
            behind: TokenCount(0),
        })
    }

    /// Has the state of each layer of `back` stand after the first `kept` tokens of its last call, which
    /// kept the steps beside it, for the next call: its scan takes the state back where it goes that
    /// far, else this does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `kept` is 0 or more than the steps tell of.
    pub fn go_back<'s>(
        &self,
        back: impl IntoIterator<Item = (&'s mut DeltaSteps, &'s mut DeltaState)>,
        kept: TokenCount,
    ) -> Result<(), GpuError> {
        let back = back.into_iter().map(|(steps, state)| {
            assert!(
                kept > TokenCount(0) && kept < TokenCount::of(steps.tokens),
                "a token kept and one dropped"
            );
            steps.behind = kept;
            (steps, state)
        });
        if kept > self.scans_back {
            return self.settle(back);
        }
        back.for_each(drop);
        Ok(())
    }

    /// Takes the states of `layers` back that are yet to be, for what reads them but a call.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn settle<'s>(
        &self,
        layers: impl IntoIterator<Item = (&'s mut DeltaSteps, &'s mut DeltaState)>,
    ) -> Result<(), GpuError> {
        let behind = |(steps, _): &(&mut DeltaSteps, &mut DeltaState)| steps.is_behind();
        let mut layers: Vec<_> = layers.into_iter().filter(behind).collect();
        let Some(kept) = layers.first().map(|(steps, _)| steps.behind) else {
            return Ok(());
        };
        let back = layers.iter_mut();
        let back = back.map(|(steps, state)| (&**steps, &mut **state));
        self.take_back(back, kept.0 as usize)?;
        for (steps, _) in layers {
            steps.behind = TokenCount(0);
        }
        Ok(())
    }

    /// Takes the state of each layer of `back` back to after the first `kept` tokens of its last call,
    /// which kept the steps beside it, all layers in one launch.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `kept` is 0 or more than the steps tell of.
    pub fn take_back<'s>(
        &self,
        back: impl IntoIterator<Item = (&'s DeltaSteps, &'s mut DeltaState)>,
        kept: usize,
    ) -> Result<(), GpuError> {
        // SAFETY: the states and their steps are a sequence's, which the work's queue alone uses, and
        // the thread that takes a sequence back is the only one on its GPU.
        unsafe { self.gpu.unshared(|queue| self.replay_on(queue, back, kept)) }
    }

    /// [`Delta::take_back`], on the GPU whose queue of work is `queue`.
    fn replay_on<'s>(
        &self,
        queue: &Queue,
        back: impl IntoIterator<Item = (&'s DeltaSteps, &'s mut DeltaState)>,
        kept: usize,
    ) -> Result<(), GpuError> {
        let layer = |(steps, state): (&DeltaSteps, &mut DeltaState)| {
            assert!(
                kept > 0 && kept < steps.tokens,
                "a token kept and one dropped"
            );
            ReplayedLayer {
                history: steps.history.device_ptr(queue).0,
                recurrent: steps.recurrent.device_ptr(queue).0,
                changes: steps.changes.device_ptr(queue).0,
                next_history: state.history.on_gpu_mut().device_ptr_mut(queue).0,
                next_recurrent: state.recurrent.on_gpu_mut().device_ptr_mut(queue).0,
            }
        };
        let layers: Vec<ReplayedLayer> = back.into_iter().map(layer).collect();
        if layers.is_empty() {
            return Ok(());
        }
        let sizes = self.sizes;
        let on_gpu = self.gpu.upload(&layers)?;
        let [value_heads, replayed] = [sizes.value_heads, kept].map(int);
        let mut launch = self.gpu.launcher(&self.replay);
        launch.arg(&on_gpu).arg(&value_heads).arg(&replayed);
        let mut config = self.heads();
        config.grid_dim.1 = count(layers.len());
        let floats = 2 * (sizes.history() + sizes.recurrent()) + kept * sizes.change();
        let bytes = layers.len() * floats * size_of::<f32>();
        self.gpu.timed(c"delta_replay", bytes, || {
            // SAFETY: a block reads its head's part of its layer's steps and writes that of the
            // layer's state, at the addresses `layers` holds.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The outputs of `tokens` tokens of a sequence in order, a row a token, from their rows of
    /// `projected` and `gates`, carrying `state` from the token before the first to the last; what
    /// takes it back inside the call goes to `steps` where given. The outputs come as the next product
    /// `reads` them where the call's kernels write them so: in f16, or with their int8 rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the outputs or do the work.
    ///
    /// # Panics
    ///
    /// When `tokens` is 0, the inputs are not `tokens` rows, or `steps` has no room for them.
    pub(crate) fn forward(
        &self,
        weights: &DeltaWeights,
        projected: Projected,
        gates: &Slice<f32>,
        tokens: usize,
        (state, steps): (&mut DeltaState, Option<&mut DeltaSteps>),
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let sizes = self.sizes;
        assert!(tokens > 0, "a token");
        let inputs = &Inputs::new(sizes, projected, gates, tokens);
        let outputs = tokens * sizes.output();
        let steps = match steps {
            Some(steps) if steps.is_behind() && tokens > steps.tokens => {
                // TODO: take all layers back in one launch ahead of a long pass.
                self.settle([(steps, &mut *state)])?;
                None
            }
            steps => steps,
        };
        let chunks = (self.chunks.as_ref()).filter(|chunks| tokens >= chunks.from);
        match (chunks, steps) {
            (Some(chunks), None) => {
                // TODO: write int8 rows too, which a launch of its own rounds for up to 1,023 tokens.
                let halves = reads == Forms::HALVES;
                // SAFETY: the walk writes every token's every output.
                let mut y = unsafe { Written::unwritten(self.gpu, outputs, halves) }?;
                self.walk(chunks, weights, inputs, state, &mut y)?;
                Ok(y)
            }
            (_, steps) => {
                assert!(
                    steps.as_ref().is_none_or(|s| tokens <= s.tokens),
                    "room for the steps"
                );
                // A block rounds the groups of its head alone.
                let rounds = reads.int8.find(Rounding::Plain).is_some()
                    && sizes.value_dim.is_multiple_of(INT8_GROUP);
                // SAFETY: the scan writes every token's every output.
                let mut y = unsafe { self.gpu.unwritten(outputs) }?;
                // SAFETY: the scan writes every byte of every token's row.
                let rows = rounds.then(|| unsafe {
                    (self.gpu).unwritten::<u8>(tokens * int8_row_bytes(sizes.output()))
                });
                let mut rows = rows.transpose()?;
                self.scan(weights, inputs, state, steps, &mut y, rows.as_mut())?;
                Ok(match rows {
                    Some(rows) => Written::Rounded(y, rows),
                    None => Written::Floats(y),
                })
            }
        }
    }

    /// A launch of a block for each value head's matrix, a thread for a row group of a column.
    fn heads(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (count(self.sizes.value_heads), 1, 1),
            block_dim: (count(self.groups * self.sizes.value_dim), 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// As [`Self::heads`], a cluster of `blocks` blocks for each matrix.
    fn heads_in_clusters(&self, blocks: u32) -> LaunchConfig {
        let heads = self.heads();
        LaunchConfig {
            grid_dim: (blocks, heads.grid_dim.0, 1),
            block_dim: (heads.block_dim.0 / blocks, 1, 1),
            ..heads
        }
    }

    /// How the first scan of `tokens` tokens runs: in clusters where a block a value head leaves
    /// multiprocessors idle.
    fn begun(&self, tokens: usize) -> Way {
        let idle = count(self.sizes.value_heads) < self.gpu.multiprocessors();
        match &self.scan_in_cluster {
            Some(_) if idle && tokens <= STEP => Way::InCluster,
            _ => Way::Spread,
        }
    }

    /// The tokens of `inputs` a token at a time, the outputs to `y` and in int8 to `rows` where given.
    /// What takes the state back inside them goes to `steps` where given: the new state goes to the
    /// buffers of the one before the last call, and the two trade places. A state that is behind its
    /// steps is taken back first.
    fn scan(
        &self,
        weights: &DeltaWeights,
        inputs: &Inputs,
        state: &mut DeltaState,
        steps: Option<&mut DeltaSteps>,
        y: &mut Buffer<f32>,
        rows: Option<&mut Buffer<u8>>,
    ) -> Result<(), GpuError> {
        let (sizes, tokens) = (self.sizes, inputs.tokens);
        let choice = Choice::DeltaSteps {
            rows: count(sizes.key_dim),
            columns: count(sizes.value_dim),
            heads: count(sizes.value_heads),
        };
        let clustered = (self.scan_in_cluster.as_ref()).filter(|_| tokens <= STEP);
        let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
        let work = |way| {
            let clustered = clustered.filter(|_| way == Way::InCluster);
            self.scan_by(clustered, weights, inputs, state, steps, (y, rows))
        };
        self.gpu
            .choose(choice, tokens, self.begun(tokens), runs, work)
    }

    /// [`Self::scan`] by the kernel `clustered` in clusters of blocks, or by the one with a block a
    /// value head.
    fn scan_by(
        &self,
        clustered: Option<&Function>,
        weights: &DeltaWeights,
        inputs: &Inputs,
        state: &mut DeltaState,
        mut steps: Option<&mut DeltaSteps>,
        (y, rows): (&mut Buffer<f32>, Option<&mut Buffer<u8>>),
    ) -> Result<(), GpuError> {
        let (sizes, tokens) = (self.sizes, inputs.tokens);
        let (mut launch, blocks) = match clustered {
            Some(function) => {
                let blocks = self.gpu.cluster(count(sizes.value_dim / INT8_GROUP));
                let launch = self.gpu.clustered_launcher(function, blocks);
                (launch, self.heads_in_clusters(blocks))
            }
            None => (self.gpu.launcher(&self.scan), self.heads()),
        };
        let [key_heads, value_heads, tokens_in] =
            [sizes.key_heads, sizes.value_heads, tokens].map(int);
        for rows in &inputs.rows {
            launch.arg(rows);
        }
        launch.arg(inputs.gates);
        launch
            .arg(&weights.conv)
            .arg(&weights.dt)
            .arg(&weights.a)
            .arg(&weights.norm);
        // A state behind its steps starts from theirs, and the new one goes to its own buffers.
        let behind = steps.as_ref().map_or(0, |steps| steps.behind.0 as usize);
        if let Some(steps) = steps.as_deref_mut().filter(|_| behind > 0) {
            mem::swap(&mut steps.history, state.history.on_gpu_mut());
            mem::swap(&mut steps.recurrent, state.recurrent.on_gpu_mut());
        }
        launch
            .arg(state.history.on_gpu_mut())
            .arg(state.recurrent.on_gpu_mut())
            .arg(y);
        launch.arg(&key_heads).arg(&value_heads).arg(&tokens_in);
        for stride in &inputs.strides {
            launch.arg(stride);
        }
        let DeltaRules {
            key_eps,
            eps,
            least_decay,
            ..
        } = &self.rules;
        launch.arg(key_eps).arg(eps).arg(least_decay);
        let null: u64 = 0;
        let changed = steps.as_ref().map_or(0, |_| tokens - 1) * sizes.change();
        match steps.as_deref_mut() {
            Some(steps) => launch
                .arg(&mut steps.history)
                .arg(&mut steps.recurrent)
                .arg(&mut steps.changes),
            None => launch.arg(&null).arg(&null).arg(&null),
        };
        match rows {
            Some(rows) => launch.arg(rows),
            None => launch.arg(&null),
        };
        let taken_back = int(behind);
        launch.arg(&taken_back);
        let states = if behind > 0 && tokens > 1 { 3 } else { 2 };
        let changed = changed + behind * sizes.change();
        let floats =
            states * sizes.recurrent() + changed + tokens * (sizes.projected() + sizes.output());
        self.gpu
            .timed(c"delta_scan", floats * size_of::<f32>(), || {
                // SAFETY: a block, or a cluster, reads its head's part of each row of `inputs` and the
                // weights, and writes its own history, matrix, changes, outputs and their int8 groups.
                unsafe { launch.launch(blocks) }?;
                Ok(())
            })?;
        if let Some(steps) = steps {
            steps.behind = TokenCount(0);
            mem::swap(&mut steps.history, state.history.on_gpu_mut());
            mem::swap(&mut steps.recurrent, state.recurrent.on_gpu_mut());
        }
        Ok(())
    }

    /// The tokens of `inputs` in chunks: each chunk's parts at once, then the value heads through the
    /// chunks in order.
    fn walk(
        &self,
        by: &Chunks,
        weights: &DeltaWeights,
        inputs: &Inputs,
        state: &mut DeltaState,
        y: &mut Written,
    ) -> Result<(), GpuError> {
        let (sizes, tokens) = (self.sizes, inputs.tokens);
        let (chunks, steps) = (tokens.div_ceil(sizes.chunk_tokens()), sizes.chunk_updates());
        let rows = chunks * sizes.chunk_tokens() * sizes.chunk_rows();
        let (dim, keyed, valued) = (sizes.key_dim, sizes.key_heads, sizes.value_heads);
        // SAFETY: the prep writes every chunk's images, matrices and scalars, which the walk reads.
        let (mut images, mut matrices, mut scalars, mut ends) = unsafe {
            (
                self.gpu.unwritten::<f16>(rows * keyed * dim)?,
                self.gpu.unwritten::<f16>(rows * valued * steps)?,
                self.gpu.unwritten::<f32>(chunks * valued * steps * 4)?,
                self.gpu.unwritten::<f32>(chunks * valued * 2)?,
            )
        };
        let made = images.len() + matrices.len() + 2 * (scalars.len() + ends.len());
        let [key_heads, value_heads, tokens_in] = [keyed, valued, tokens].map(int);
        let mut prep = self.gpu.launcher(&by.prep);
        prep.arg(&inputs.rows[0]).arg(&inputs.rows[1]);
        prep.arg(inputs.gates);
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
            .arg(&inputs.strides[1])
            .arg(&self.rules.key_eps)
            .arg(&self.rules.least_decay);
        let config = LaunchConfig {
            grid_dim: (count(chunks), count(keyed), 1),
            block_dim: (count(2 * dim), 1, 1),
            shared_mem_bytes: 0,
        };
        let read = tokens * (1 + sizes.updates) * keyed * dim;
        let bytes = read * size_of::<f32>() + made * size_of::<f16>();
        self.gpu.timed(c"delta_prep", bytes, || {
            // SAFETY: a block reads its chunk's rows and the history, and writes its chunk's parts.
            unsafe { prep.launch(config) }?;
            Ok(())
        })?;
        let queue = y.queue();
        let (y_at, written) = y.argument(&queue);
        let mut walk = self.gpu.launcher(&by.walk);
        for rows in &inputs.rows {
            walk.arg(rows);
        }
        walk.arg(&weights.conv).arg(&weights.norm);
        walk.arg(&images).arg(&matrices).arg(&scalars).arg(&ends);
        walk.arg(state.history.on_gpu_mut())
            .arg(state.recurrent.on_gpu_mut())
            .arg(&y_at);
        walk.arg(&key_heads).arg(&value_heads).arg(&tokens_in);
        for stride in &inputs.strides {
            walk.arg(stride);
        }
        walk.arg(&self.rules.eps);
        if let Some(sums) = &by.sums {
            walk.arg(sums);
        }
        let floats = 2 * sizes.recurrent() + tokens * (2 + sizes.updates) * sizes.output();
        let bytes = floats * size_of::<f32>() + made * size_of::<f16>();
        self.gpu.timed(c"delta_chunks", bytes, || {
            // SAFETY: a block reads its columns' value and gate channels and its key head's parts, and
            // writes its own columns of the history, the matrix and the outputs; blocks that wait for
            // each other's sums all run at once, and the GPU's work queue keeps two launches apart.
            unsafe {
                match by.sums {
                    Some(_) => walk.launch_cooperative(by.blocks),
                    None => walk.launch(by.blocks),
                }
            }?;
            Ok(())
        })?;
        drop(written);
        Ok(())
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
