//! A Mistral 5 model: its weights on a GPU, its experts among the places, a sequence's state, and the
//! pass that turns tokens into the next token's logits.

#[cfg(test)]
mod tests;

use super::attention::Kernels;
use super::config::{Config, ConfigError};
use super::layers::{Block, LayerError, LayerState, Plain, Reader, Trunk};
use super::memory;
use super::moe::{FEW, Started};
use super::streams::Read;
use crate::attention::{AttentionKernels, GROUP_DIM};
use crate::delta::Delta;
use crate::experts;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::placement::{Cut, plan_weights};
use crate::experts::places::{Blocks, Held, Lending, Places};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Bytes, Gpu, GpuError};
use crate::index::IndexKernels;
use crate::lookup::{self, LookedUp};
use crate::matrix::Matrix;
use crate::pass::family::{Family, Runs};
use crate::pass::length::Lengths;
use crate::pass::reach::{self, Keeps, Reach};
use crate::pass::{self, Graphs, Layers};
use crate::probes;
use crate::rows::{MOST_STREAMS, RowKernels};
use crate::sequence::{self, Parts, Walk};
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors};
use crate::threads::crew;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::ops::Range;
use std::sync::Arc;

/// Why a Mistral 5 model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error("the model needs a GPU")]
    NoGpu,
    #[error(transparent)]
    Read(#[from] ReadError),
}

impl From<LayerError> for LoadError {
    fn from(error: LayerError) -> Self {
        match error {
            LayerError::Tensor(error) => Self::Tensor(error),
            LayerError::Gpu(error) => Self::Gpu(error),
        }
    }
}

/// A Mistral 5 model, its weights on one GPU, its routed experts where its places put them.
pub struct Model<'a> {
    config: Config,
    /// What passes and sequences have of the GPU's memory together.
    room: Bytes,
    gpu: &'a Gpu,
    kernels: Kernels<'a>,
    delta: Delta<'a>,
    embedding: Matrix<'a>,
    trunk: Trunk<'a>,
    /// Where its routed experts lie, and those of the networks beside it.
    places: Arc<Places<'a>>,
    head: Read,
    output: Weights<'a>,
    /// The places of a few tokens' picks in their order.
    order: Buffer<u32>,
    /// Each block's work up to its routes, captured.
    graphs: Graphs,
}

/// What a conversation remembers on the GPU.
pub struct Remembered {
    layers: Vec<LayerState>,
    notes: (),
}

impl Parts for Remembered {
    type Notes = ();

    const BACK: usize = 1;

    fn notes(&self) -> &() {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut () {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        self.layers
            .iter_mut()
            .try_for_each(|layer| layer.walk(next, walk))
    }
}

/// What a conversation carries from pass to pass.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory.
pub type Saved = sequence::Saved<()>;

/// The GPU memory that the longest pass of the model `config` describes and its sequence take.
pub(crate) fn room(config: &Config) -> Bytes {
    memory::lengths(config).room()
}

impl<'a> Model<'a> {
    /// The model `config` describes in `gguf`: its weights read onto the first GPU of `places`, and its
    /// experts among `places`, which it places with those of every network that joined them before.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, or no GPU can
    /// hold them.
    pub fn load_among(
        gguf: &'a Gguf,
        config: Config,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        let gpu = places.first().ok_or(LoadError::NoGpu)?;
        let delta = Delta::new(gpu, config.delta, config.delta_rules)?;
        let tensors = &Tensors::new(gguf);
        let reader = Reader {
            tensors,
            config: &config,
            gpu,
        };
        let trunk = reader.trunk()?;
        let head = reader.read("hc_head_read.weight", "output_norm.weight")?;
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let mut model = Self {
            kernels: Self::kernels(gpu, &config)?,
            delta,
            output: tensors.weights("output.weight", config.dim, embedding.rows())?,
            embedding,
            head,
            order: gpu.upload(&order(FEW * config.moe.used))?,
            graphs: Graphs::new(trunk.blocks.len()),
            trunk,
            places,
            gpu,
            room: Bytes(0),
            config,
        };
        model.place(gguf)?;
        model.room = gpu.available()?;
        Ok(model)
    }

    /// The kernels on `gpu`, once they take the sizes of `config`.
    fn kernels(gpu: &'a Gpu, config: &Config) -> Result<Kernels<'a>, GpuError> {
        let (heads, indexer) = (config.attention, &config.indexer);
        let widths = [config.dim, config.moe.latent, indexer.head_dim];
        GpuError::unless(
            widths.iter().all(|width| width.is_multiple_of(32)),
            format_args!("rows {widths:?} wide"),
        )?;
        GpuError::unless(
            heads.dim == GROUP_DIM,
            format_args!("attention of {heads:?}"),
        )?;
        GpuError::unless(
            config.streams <= MOST_STREAMS,
            format_args!("{} residual streams", config.streams),
        )?;
        RowKernels::routes(config.moe.experts, config.moe.used)?;
        Ok(Kernels {
            rows: RowKernels::new(gpu)?,
            attention: AttentionKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
        })
    }

    /// Reads every matrix to its place in one pass over the files: the experts' where the places put
    /// them beside room for a context, the others onto the GPU.
    fn place(&mut self, gguf: &'a Gguf) -> Result<(), LoadError> {
        let (gpu, places) = (self.gpu, Arc::clone(&self.places));
        let runs: Vec<Runs> = (0..self.trunk.blocks.len())
            .map(|row| self.runs(row))
            .collect();
        for (row, block) in self.trunk.blocks.iter_mut().enumerate() {
            places.join(gguf, row, &mut block.moe.routed, runs[row]);
        }
        let config = self.config.clone();
        let mut plan = Plan::new(gguf);
        // The weights every token needs take their memory before the experts measure theirs.
        let dense = plan_weights(&mut plan, Some(gpu), self.weights_mut(), Cut::Columns)?;
        let lengths = memory::lengths(&config);
        let blocks = Blocks {
            gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up: 0,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
        };
        let placing = places.place(gguf, &mut plan, Some(blocks))?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        Ok(())
    }

    /// Every matrix but the routed experts'.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        self.trunk.weights_mut().chain([&mut self.output])
    }

    /// Where its routed experts lie, and those of the networks beside it.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        &self.places
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The GPU that runs it.
    pub(crate) const fn gpu(&self) -> &Gpu {
        self.gpu
    }

    /// The most tokens a sequence holds, prompt and answer together: the model's context, or as many
    /// as the GPU has room for the rows of beside a pass of one.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        TokenCount::of(self.lengths().context(self.config.context))
    }

    /// Lends the experts what a step of a new conversation leaves of the GPU's memory, filled with copies of the
    /// hottest; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn fill_unused(&self) -> Result<ExpertCount, GpuError> {
        let (lengths, mut sequence) = (self.lengths(), self.sequence());
        let lending = Lending {
            room: None,
            unused: &mut |beside| lengths.free_beside(self.gpu, &mut sequence, beside),
        };
        self.places.fill_unused(lending)
    }

    /// How long its passes are.
    fn lengths(&self) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
        memory::lengths(&self.config).within(self.room)
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let state =
            |layer: &super::config::Layer| LayerState::new(&self.config, &self.delta, layer.mixer);
        let held = Remembered {
            layers: self.config.layers.iter().map(state).collect(),
            notes: (),
        };
        Sequence::new(held, self.context())
    }

    /// GPU memory lacking for `sequence` to read the positions `reads`, once the experts gave back
    /// what they were lent of it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    pub fn lacks(
        &self,
        sequence: &mut Sequence,
        reads: &Range<Position>,
    ) -> Result<Bytes, GpuError> {
        let lengths = self.lengths();
        let left = (reads.end.0 - reads.start.0) as usize;
        let next = lengths.longest(reads.start.0 as usize, left);
        lengths.lacks((self.gpu, &self.places), sequence, reads, next)
    }

    /// The sequence `saved` holds, on the GPU; `saved` stays its copy in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: Saved) -> Result<Sequence, GpuError> {
        let mut sequence = self.sequence();
        self.lacks(&mut sequence, &(saved.next()..saved.next()))?;
        sequence.load(Some(self.gpu), saved)?;
        Ok(sequence)
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, in as long passes as fit;
    /// the next token's logits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When the tokens take the sequence past [`Model::context`].
    pub fn forward(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<f32>, GpuError> {
        let mut rows = self.forward_rows(tokens, sequence, false)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, as [`Model::forward`]
    /// does; the logits after each of them, a row of the vocabulary each.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_each(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut rest = tokens;
        while !rest.is_empty() {
            let (pass, after) = self.next_pass(rest, sequence);
            logits.extend(self.forward_rows(pass, sequence, true)?);
            rest = after;
        }
        Ok(logits)
    }

    /// The tokens of the next pass that reads `tokens` after those of `sequence`, and those after
    /// them.
    fn next_pass<'t>(
        &self,
        tokens: &'t [TokenId],
        sequence: &Sequence,
    ) -> (&'t [TokenId], &'t [TokenId]) {
        let held = sequence.next().0 as usize;
        let next = self.lengths().longest(held, tokens.len());
        assert!(
            next > 0 || tokens.is_empty(),
            "the sequence fits the context"
        );
        tokens.split_at(next)
    }

    /// Runs `tokens` in as long passes as fit; the logits after the last token, or after each token of
    /// the last pass where `each`, a vector a row.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        each: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        probes::forward_start(tokens.len(), sequence.next());
        let few = tokens.len() <= FEW;
        if !few {
            self.gpu.free_spare();
        }
        let (mut last, mut rest) = self.next_pass(tokens, sequence);
        while !rest.is_empty() {
            let mut held = self.hold(last.len(), sequence)?;
            let reaches = self.reaches(each, last.len(), rest.len());
            self.pass(last, sequence, &mut held, &reaches, false)?;
            held.end()?;
            (last, rest) = self.next_pass(rest, sequence);
        }
        let mut held = self.hold(last.len(), sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { self.gpu.untracked() });
        let reaches = self.reaches(each, last.len(), 0);
        let streams = self.pass(last, sequence, &mut held, &reaches, few)?;
        probes::head_start();
        let rows = if each { last.len() } else { 1 };
        let last = (self.gpu).suffix(&streams, (last.len() - rows) * self.head.width())?;
        let int8 = self.output.takes_int8(self.gpu, rows);
        let x = self.head.of(&self.kernels.rows, &last, int8)?;
        let logits = self.output.apply_on_gpu(self.gpu, x.tokens())?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = self.gpu.queue_download(&*logits)?;
        held.end()?;
        let logits = logits.read()?;
        let each = logits.len() / rows;
        let logits = crew().map(logits.chunks_exact(each).collect(), <[f32]>::to_vec);
        probes::head_done();
        probes::forward_done(tokens.len());
        Ok(logits)
    }

    /// Starts a pass of `tokens` tokens of `sequence`, and readies the experts where the GPU picks
    /// among them.
    fn hold(&self, tokens: usize, sequence: &mut Sequence) -> Result<Held<'_, 'a>, GpuError> {
        let (lengths, blocks) = (self.lengths(), &self.trunk.blocks);
        let lending = Lending {
            room: sequence.stays(tokens),
            unused: &mut |beside| lengths.free_beside(self.gpu, sequence, beside),
        };
        let mut held =
            (self.places).pass(Some(self.gpu), 0..blocks.len(), tokens, Some(lending))?;
        if tokens <= FEW {
            held.ready(blocks.iter().map(|block| &block.moe.routed))?;
        }
        Ok(held)
    }

    /// By layer, how many of a pass of `tokens` tokens, `ahead` more of the forward after them, run
    /// through it to give the logits after the last token, or after `each` one.
    fn reaches(&self, each: bool, tokens: usize, ahead: usize) -> Vec<Reach> {
        let rows = if each {
            reach::Rows::Each
        } else {
            reach::Rows::Last
        };
        reach::reaches(&self.keeps(), rows, tokens, ahead)
    }

    /// What each layer leaves for later tokens, which read every token's state or rows.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.config.layers.len()]
    }

    /// Runs one pass of `tokens`, at least one, as `reaches` says by layer, its experts where `held` has
    /// them, each block's work up to its routes captured into its graph where the forward is of a `few`
    /// tokens; the streams of all of them.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        held: &mut Held<'_, 'a>,
        reaches: &[Reach],
        few: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, rows, count) = (self.gpu, &self.kernels.rows, tokens.len());
        sequence.begin(Some(gpu), tokens, false)?;
        let start = sequence.next().0 as usize;
        let streams = lookup::streams_on_gpu(rows, &self.embedding, tokens, self.config.streams)?;
        // Uploaded before a graph captures the work that reads them.
        rows.ones(count)?;
        let captures = few && gpu.captures();
        let mut graphs = captures.then(|| self.graphs.of(count));
        let mut pass = Pass {
            model: self,
            reaches,
            start,
            states: &mut sequence.parts_mut().layers,
            streams,
        };
        let mut none = LookedUp::new(gpu, held.lane(), []);
        pass::run(gpu, &mut pass, &mut none, held, graphs.as_deref_mut())?;
        for layer in &self.trunk.last {
            pass.run_plain(layer)?;
        }
        let streams = pass.streams;
        sequence.read_to(Position::after(start + count));
        Ok(streams)
    }
}

/// The places of `picks` picks in their order.
fn order(picks: usize) -> Vec<u32> {
    let place = |pick| u32::try_from(pick).expect("a few tokens' picks fit in u32");
    (0..picks).map(place).collect()
}

/// A block queued up to its routes: the routed experts' work, and the shared expert's output.
struct Waiting<'g> {
    routed: Started<'g>,
    shared: Buffer<f32>,
}

/// A pass through the blocks of `model`.
struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    /// By layer, how many of its tokens run through it.
    reaches: &'p [Reach],
    /// Where it starts.
    start: usize,
    /// By layer, the sequence's state.
    states: &'p mut Vec<LayerState>,
    streams: Buffer<f32>,
}

impl<'a> Pass<'_, 'a> {
    /// Runs the mixer of `mixed`.
    fn mix(&mut self, mixed: &super::layers::Mixed<'a>) -> Result<(), GpuError> {
        let (model, state) = (self.model, &mut self.states[mixed.number]);
        let (kernels, delta, config) = (&model.kernels, &model.delta, &model.config);
        mixed.run(kernels, delta, config, state, &mut self.streams, self.start)
    }

    /// Runs a layer without experts, its mixer alone where nothing reads what it gives.
    fn run_plain(&mut self, layer: &Plain<'a>) -> Result<(), GpuError> {
        self.mix(&layer.mixed)?;
        if self.reaches[layer.mixed.number].experts == 0 {
            return Ok(());
        }
        layer.run_dense(&self.model.kernels, &mut self.streams)
    }

    /// Runs the mixer of `block` and then its shared expert, whose outputs it gives.
    fn mix_and_share(&mut self, block: &Block<'a>) -> Result<Buffer<f32>, GpuError> {
        self.mix(&block.mixed)?;
        let (moe, rows) = (&block.moe, &self.model.kernels.rows);
        let tokens = self.streams.len() / self.model.head.width();
        probes::moe_start(block.mixed.number, tokens);
        let int8 = moe.shared.takes_int8(rows.gpu, tokens);
        let x = moe.read_shared.of(rows, &self.streams, int8)?;
        moe.shared.alone_on_gpu(rows, x.tokens())
    }

    /// Runs the rest of `block` after the work `waiting`: what its experts give goes to the streams.
    fn gather(
        &mut self,
        block: &Block<'a>,
        waiting: Waiting<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let (model, Waiting { routed, shared }) = (self.model, waiting);
        let rows = &model.kernels.rows;
        let mut update = block.moe.finish(rows, held, routed, &model.order)?;
        rows.add(&mut update, &shared)?;
        let width = model.config.dim;
        block.write.to(rows, &mut self.streams, &update, width)?;
        probes::moe_done(block.mixed.number);
        Ok(())
    }
}

impl Family for Model<'_> {
    /// A row of experts is a block's, whose layer has a number of its own among those without experts.
    fn runs(&self, row: usize) -> Runs {
        let layer = self.trunk.blocks[row].mixed.number;
        Runs::of(&self.keeps(), reach::Rows::Last, layer)
    }
}

impl<'a> Layers<'a> for Pass<'_, 'a> {
    /// What is left of a block, nothing where it waits for no routes.
    type Started = Option<Waiting<'a>>;

    fn count(&self) -> usize {
        self.model.trunk.blocks.len()
    }

    fn moe(&self, block: usize) -> &experts::Moe<'a> {
        &self.model.trunk.blocks[block].moe.routed
    }

    fn reach(&self, block: usize) -> Reach {
        self.reaches[self.model.trunk.blocks[block].mixed.number]
    }

    fn ready(&mut self, _: usize, _: &mut LookedUp) -> Result<(), GpuError> {
        Ok(())
    }

    /// The routed experts read the streams before the mixer, so a few tokens' picks run beside it.
    fn start(
        &mut self,
        block: usize,
        _: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError> {
        let block = &self.model.trunk.blocks[block];
        for layer in &block.before {
            self.run_plain(layer)?;
        }
        let (moe, rows) = (&block.moe, &self.model.kernels.rows);
        let tokens = self.streams.len() / self.model.head.width();
        let int8 = moe.down.takes_int8(rows.gpu, tokens);
        let x = moe.read.of(rows, &self.streams, int8)?;
        let (routed, shared) = if held.picks_here(&moe.routed, tokens) {
            let picks = || moe.start(rows, held, &x);
            rows.gpu.beside(picks, || self.mix_and_share(block))?
        } else {
            (moe.start(rows, held, &x)?, self.mix_and_share(block)?)
        };
        let waiting = Waiting { routed, shared };
        if waiting.routed.waits() {
            return Ok(Some(waiting));
        }
        self.gather(block, waiting, held)?;
        Ok(None)
    }

    fn finish(
        &mut self,
        block: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let block = &self.model.trunk.blocks[block];
        match started {
            Some(waiting) => self.gather(block, waiting, held),
            None => Ok(()),
        }
    }

    fn keep(&mut self, block: usize) -> Result<(), GpuError> {
        let block = &self.model.trunk.blocks[block];
        for layer in &block.before {
            self.run_plain(layer)?;
        }
        self.mix(&block.mixed)
    }
}
