//! A Mistral 5 model: its weights on a GPU, its experts among the places, a sequence's state, and the
//! pass that turns tokens into the next token's logits.

#[cfg(test)]
mod tests;

use super::attention::Kernels;
use super::by_head::ByHead;
use super::config::{Config, ConfigError, Mixer};
use super::layers::{Block, LayerError, LayerState, Mixed, Next, Plain, Reader, Streams, Trunk};
use super::memory;
use super::moe::{FEW, Started};
use super::streams::{Read, TokenStreams};
use crate::attention::{AttentionKernels, GROUP_DIM};
use crate::delta::{Delta, DeltaState, DeltaSteps};
use crate::drafting::behind;
use crate::drafting::next_token::{self, NextNotes, NextRows};
use crate::drafting::rough_head::{ROUGH_IDS, RoughHead};
use crate::experts;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::placement::{Cut, plan_weights};
use crate::experts::places::{Blocks, Held, Lending, Places};
use crate::gpu::{Buffer, Bytes, Formed, Forms, Gpu, GpuError, Slice, TokenFloats, View};
use crate::index::IndexKernels;
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::lookup::{self, LookedUp};
use crate::lora::Loras;
use crate::matrix::Matrix;
use crate::model_files::ModelFiles;
use crate::pass::family::{Family, Runs};
use crate::pass::length::{Lengths, passes};
use crate::pass::reach::{self, Keeps, Reach};
use crate::pass::{self, Foretold, Graphs, Layers};
use crate::payoff;
use crate::probes;
use crate::rows::{Lifted, Likeliest, MOST_STREAMS, RowKernels};
use crate::sequence::{self, Parts, Walk};
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::iter;
use std::ops::Range;
use std::slice;
use std::sync::Arc;
use std::time::Duration;
use yas_plan::model::LayerType;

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
    /// The tokens of the pass that the GPU was to keep room for.
    pass: usize,
    /// What passes and sequences have of the GPU's memory together.
    room: Bytes,
    gpu: &'a Gpu,
    kernels: Kernels<'a>,
    delta: Delta<'a>,
    embedding: Matrix<'a>,
    trunk: Trunk<'a>,
    next: Option<Next<'a>>,
    /// Where its routed experts lie, and those of the networks beside it.
    places: Arc<Places<'a>>,
    head: Read,
    output: Weights<'a>,
    /// The output's first rows for the head of its next-token layer's drafts.
    rough: Option<RoughHead>,
    /// Each block's work up to its routes, captured.
    graphs: Graphs,
}

/// What a conversation remembers on the GPU.
pub struct Remembered {
    layers: Vec<LayerState>,
    /// Each layer's room for the steps of a pass that can be taken back, for its delta net.
    steps: Vec<Option<DeltaSteps>>,
    /// The next-token layer's part, where the model has the layer.
    next: Option<Box<NextState>>,
    notes: NextNotes,
}

/// A sequence's part of the next-token layer.
struct NextState {
    layer: LayerState,
    /// The trunk's rows it has yet to read.
    rows: NextRows,
}

impl Remembered {
    /// Each delta net's state, and the steps of its last pass where it has room for them.
    fn deltas(&mut self) -> impl Iterator<Item = (&mut DeltaSteps, &mut DeltaState)> {
        let layers = self.layers.iter_mut().zip(&mut self.steps);
        layers.filter_map(|(state, steps)| match (state, steps) {
            (LayerState::Delta(state), Some(steps)) => Some((steps, state)),
            _ => None,
        })
    }
}

impl Parts for Remembered {
    type Notes = NextNotes;

    const BACK: usize = FEW;

    fn notes(&self) -> &NextNotes {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut NextNotes {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        DeltaSteps::walked(self.steps.iter_mut().flatten(), walk);
        for layer in &mut self.layers {
            layer.walk(next, walk)?;
        }
        if let Some(state) = &mut self.next {
            state.layer.walk(self.notes.read(), walk)?;
            state.rows.walk(next, walk)?;
        }
        Ok(())
    }

    fn beside(&self) -> Bytes {
        let steps = self.steps.iter().flatten().map(|steps| steps.bytes().0);
        let next = self.next.as_ref().map_or(0, |next| next.rows.beside().0);
        Bytes(steps.sum::<usize>() + next)
    }
}

/// What a conversation carries from pass to pass.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory.
pub type Saved = sequence::Saved<NextNotes>;

/// The GPU memory that the longest pass of the model `config` describes and its sequence take, with
/// drafts.
pub(crate) fn room(config: &Config) -> Bytes {
    memory::lengths(config, true, *passes(config.context).end()).room()
}

impl<'a> Model<'a> {
    /// The model `config` describes in `files`, changed by `loras`: its weights read onto the first GPU
    /// of `places`, those of its next-token layer too where `drafts` and the model has one, and its
    /// experts among `places`, which it places with those of every network that joined them before.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, it cannot take
    /// on the LoRAs, or no GPU can hold it.
    pub fn load_among(
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        config: Config,
        drafts: bool,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        let gpu = places.layers_on().ok_or(LoadError::NoGpu)?;
        let delta = Delta::new(gpu, config.delta, config.delta_rules)?;
        let tensors = &Tensors::new(files).with_loras(loras);
        let reader = Reader {
            tensors,
            config: &config,
            gpu,
            streams: Streams::Residual,
        };
        let trunk = reader.trunk()?;
        let alone = Reader {
            streams: Streams::Single,
            ..reader
        };
        let next = (config.next && drafts).then(|| alone.next()).transpose()?;
        let head = reader.read("hc_head_read.weight", "output_norm.weight")?;
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let mut model = Self {
            kernels: Self::kernels(gpu, &config)?,
            delta,
            rough: None,
            output: tensors.weights("output.weight", config.dim, embedding.rows())?,
            embedding,
            head,
            graphs: Graphs::new(trunk.blocks.len()),
            trunk,
            next,
            places,
            gpu,
            pass: 0,
            room: Bytes(0),
            config,
        };
        tensors.check_loras()?;
        model.place(files)?;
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
            by_head: ByHead::new(&config.delta),
        })
    }

    /// Reads every matrix to its place in one pass over the files: the experts' where the places put
    /// them beside room for a context, the others onto the GPU.
    fn place(&mut self, files: &'a ModelFiles) -> Result<(), LoadError> {
        let (gpu, places) = (self.gpu, Arc::clone(&self.places));
        // The next-token layer's row follows the trunk's.
        let rows = 0..self.trunk.blocks.len() + usize::from(self.next.is_some());
        let runs: Vec<Runs> = rows.map(|row| self.runs(row)).collect();
        let next = self.next.iter_mut().map(|next| &mut next.layer);
        for (row, block) in self.trunk.blocks.iter_mut().chain(next).enumerate() {
            places.join(files, row, &mut block.moe.routed, runs[row]);
        }
        let (config, drafts) = (self.config.clone(), self.next.is_some());
        let mut plan = Plan::new(files);
        // The weights every token needs take their memory before the experts measure theirs.
        if self.next.is_some() {
            self.rough = RoughHead::or_exact(gpu, &self.output, ROUGH_IDS)?;
        }
        let dense = plan_weights(&mut plan, Some(gpu), self.weights_mut(), Cut::Columns)?;
        let room = |pass| memory::lengths(&config, drafts, pass).room();
        let pass = places.longest_pass(gpu, passes(config.context), room, plan.in_memory())?;
        let lengths = memory::lengths(&config, drafts, pass);
        let blocks = Blocks {
            gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up: 0,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
            foresees: true,
        };
        let placing = places.place(files, &mut plan, Some(blocks))?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        self.pass = pass;
        Ok(())
    }

    /// Every matrix but the routed experts'.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let next = self.next.iter_mut();
        let next = next.flat_map(|next| iter::once(&mut next.pair).chain(next.layer.weights_mut()));
        (self.trunk.weights_mut())
            .chain(next)
            .chain([&mut self.output])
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

    /// What its passes of a few tokens captured.
    pub(crate) const fn captured(&self) -> &Graphs {
        &self.graphs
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
        memory::lengths(&self.config, self.next.is_some(), self.pass).within(self.room)
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let state = |mixer| LayerState::new(&self.config, &self.delta, mixer);
        let layers = self.config.layers.iter().map(|layer| state(layer.mixer));
        let held = Remembered {
            layers: layers.collect(),
            steps: Vec::new(),
            next: self.next.as_ref().map(|_| {
                Box::new(NextState {
                    layer: state(Mixer::Attention),
                    rows: NextRows::new(self.config.dim),
                })
            }),
            notes: NextNotes::new(self.rough.as_ref()),
        };
        Sequence::new(held, self.context()).on(Some(self.gpu))
    }

    /// Whether it has the next-token layer, which drafts the token after the next.
    #[must_use]
    pub fn drafts(&self) -> bool {
        self.next.is_some()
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
        let next = lengths.even(reads.start.0 as usize, left);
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

    /// Runs `tokens` through the model after the sequence's earlier tokens, in as few passes as fit;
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
        let logits = self.forward_for(tokens, sequence, Needs::All)?;
        Ok(logits.into_all())
    }

    /// [`Model::forward`], the logits as far as `needs` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_for(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        needs: Needs,
    ) -> Result<Logits, GpuError> {
        let mut rows = self.forward_rows(tokens, sequence, false, needs)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, as [`Model::forward`]
    /// does; the logits after each of them, as far as `needs` says.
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
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut rest = tokens;
        while !rest.is_empty() {
            let (pass, after) = self.next_pass(rest, sequence)?;
            logits.extend(self.forward_rows(pass, sequence, true, needs)?);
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
    ) -> Result<(&'t [TokenId], &'t [TokenId]), GpuError> {
        let lengths = self.lengths();
        let next = lengths.next_pass((self.gpu, &self.places), sequence, tokens.len())?;
        assert!(
            next > 0 || tokens.is_empty(),
            "the sequence fits the context"
        );
        Ok(tokens.split_at(next))
    }

    /// Runs `tokens` in as few passes as fit; the logits after the last token, or after each token of
    /// the last pass where `each`, as far as `needs` says.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        each: bool,
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        probes::forward_start(tokens.len(), sequence.next());
        let few = tokens.len() <= FEW;
        if !few {
            self.gpu.free_spare();
        }
        let (mut last, mut rest) = self.next_pass(tokens, sequence)?;
        while !rest.is_empty() {
            let mut held = self.hold(self.rows(), last.len(), sequence)?;
            let reaches = self.reaches(each, last.len(), rest.len());
            let streams = self.pass(last, sequence, &mut held, &reaches, false, false)?;
            self.keep_for_next(last, &streams, None, sequence, false)?;
            held.end()?;
            (last, rest) = self.next_pass(rest, sequence)?;
        }
        let mut held = self.hold(self.rows(), last.len(), sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { self.gpu.untracked() });
        // A pass whose every row the caller reads can be taken back after its first token.
        let back = each && few && last.len() > 1;
        let reaches = self.reaches(each, last.len(), 0);
        let streams = self.pass(last, sequence, &mut held, &reaches, back, few)?;
        probes::head_start();
        let rows = if each { last.len() } else { 1 };
        let read = (self.gpu).suffix(&streams, (last.len() - rows) * self.head.width())?;
        let whole = rows == last.len();
        let kept = if whole { Forms::FLOATS } else { Forms::NONE };
        let forms = self.output.reads(self.gpu, rows) | kept;
        let x = self.head.of(&self.kernels.rows, &read, forms)?;
        let logits = self.output.apply_on_gpu(self.gpu, x.tokens())?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = (self.kernels.rows).queue_logits(&logits, rows, needs)?;
        // Queued behind the logits, as only later tokens wait for it.
        let normed = whole.then(|| x.floats());
        self.keep_for_next(last, &streams, normed, sequence, back)?;
        held.end()?;
        let logits = logits.read()?;
        probes::head_done();
        probes::forward_done(tokens.len());
        Ok(logits)
    }

    /// The rows of its blocks in a profile, the next-token layer's the last.
    fn rows(&self) -> Range<usize> {
        0..self.trunk.blocks.len() + usize::from(self.next.is_some())
    }

    /// Starts a pass of `tokens` tokens of `sequence` through the blocks of `rows`, and readies their
    /// experts where the GPU picks among them.
    fn hold(
        &self,
        rows: Range<usize>,
        tokens: usize,
        sequence: &mut Sequence,
    ) -> Result<Held<'_, 'a>, GpuError> {
        let lengths = self.lengths();
        let lending = Lending {
            room: sequence.stays(tokens),
            unused: &mut |beside| lengths.free_beside(self.gpu, sequence, beside),
        };
        let mut held = (self.places).pass(Some(self.gpu), rows.clone(), tokens, Some(lending))?;
        if tokens <= FEW {
            let next = self.next.iter().map(|next| &next.layer);
            let blocks = self.trunk.blocks.iter().chain(next);
            let blocks = blocks.skip(rows.start).take(rows.len());
            held.ready(blocks.map(|block| &block.moe.routed))?;
        }
        Ok(held)
    }

    /// By layer, how many of a pass of `tokens` tokens, `ahead` more of the forward after them, run
    /// through it to give what is read after the last layer, `each` one's logits asked for or not.
    fn reaches(&self, each: bool, tokens: usize, ahead: usize) -> Vec<Reach> {
        let rows = reach::Rows::read_after(each, self.drafts());
        reach::reaches(&self.keeps(), rows, tokens, ahead)
    }

    /// What each layer leaves for later tokens, which read every token's state or rows.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.config.layers.len()]
    }

    /// Runs one pass of `tokens`, at least one, as `reaches` says by layer, which can be taken `back`
    /// inside, its experts where `held` has them, each block's work up to its routes captured into its
    /// graph where the forward is of a `few` tokens; the streams of all of them.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        held: &mut Held<'_, 'a>,
        reaches: &[Reach],
        back: bool,
        few: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, rows, count) = (self.gpu, &self.kernels.rows, tokens.len());
        self.catch_up(sequence)?;
        sequence.begin(Some(gpu), tokens, back)?;
        let start = sequence.next().0 as usize;
        let given = sequence.given().clone();
        let entering = given.over(sequence.next(), tokens);
        let Remembered { layers, steps, .. } = sequence.parts_mut();
        if back {
            self.make_steps(steps)?;
        }
        let streams = lookup::streams_on_gpu(rows, &self.embedding, entering, self.config.streams)?;
        // Uploaded before a graph captures the work that reads them.
        rows.ones(count)?;
        if self.trunk.by_head {
            self.kernels.by_head.order(gpu, count)?;
        }
        let captures = few && gpu.captures();
        let mut graphs = captures.then(|| self.graphs.of(count));
        let mut pass = Pass {
            model: self,
            first: 0,
            reaches,
            start,
            states: layers,
            steps,
            back,
            streams: TokenStreams::new(streams, self.head.width()),
        };
        let mut none = LookedUp::new(gpu, held.lane(), []);
        pass::run(gpu, &mut pass, &mut none, held, graphs.as_deref_mut())?;
        for layer in &self.trunk.last {
            pass.run_plain(layer)?;
        }
        // TODO: leave the last write to the launch of the read that the head makes.
        let streams = pass.streams.settled(rows)?;
        sequence.read_to(Position::after(start + count));
        Ok(streams)
    }

    /// The next-token layer's drafts after `token`, the trunk's next, with their chances among
    /// the ids its head reads: up to `most`, as far as a step of `plan` goes by the chances'
    /// product; and the time the drafts after the first took.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn draft(
        &self,
        sequence: &mut Sequence,
        token: TokenId,
        most: usize,
        plan: &payoff::Plan,
    ) -> Result<(Vec<Likeliest>, Duration), GpuError> {
        let Some(next) = self.next.as_ref().filter(|_| most > 0) else {
            return Ok((Vec::new(), Duration::ZERO));
        };
        self.catch_up(sequence)?;
        let row = self.trunk.blocks.len();
        let at = sequence.next().0 as usize;
        sequence.make_room(Some(self.gpu), Position::after(at + most))?;
        let count = sequence.parts().notes.waiting() + 1;
        // TODO: enter the layer before each draft, as `pass::run` does, to tell the executor that it runs again.
        let mut held = self.hold(row..row + 1, 1, sequence)?;
        let given = sequence.given().clone();
        let Remembered {
            next: state, notes, ..
        } = sequence.parts_mut();
        let Some(NextState { layer, rows }) = state.as_deref_mut() else {
            return Ok((Vec::new(), Duration::ZERO));
        };
        // SAFETY: a few tokens' layer reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (count <= FEW).then(|| unsafe { self.gpu.untracked() });
        let drafts = rows.draft(
            &self.kernels.rows,
            notes,
            token,
            most,
            plan,
            &self.output,
            self.rough.as_ref(),
            |read, kept| self.next_row(next, layer, &given, read, kept, &mut held),
            |row| {
                let int8 = self.output.takes_int8(self.gpu, 1);
                let rounded = int8.then(|| self.gpu.rounded_to_int8(row, row.len()));
                let floats = self.gpu.suffix(row, 0)?;
                Ok(TokenFloats::new(floats, rounded.transpose()?))
            },
        )?;
        held.end()?;
        Ok(drafts)
    }

    /// Gives each delta net room in `steps`, where they have none yet, for those of any pass that
    /// can be taken back inside.
    fn make_steps(&self, steps: &mut Vec<Option<DeltaSteps>>) -> Result<(), GpuError> {
        if steps.is_empty() {
            *steps = (self.config.layers.iter())
                .map(|layer| match layer.mixer {
                    Mixer::Delta => self.delta.steps(FEW).map(Some),
                    Mixer::Attention => Ok(None),
                })
                .collect::<Result<_, _>>()?;
        }
        Ok(())
    }

    /// Takes `sequence` back to `to` within its last pass, as if it had read only the tokens
    /// before; whether it stands there, which needs a pass of a few tokens with every row read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the states back; the sequence is then of no
    /// use.
    pub fn cut(&self, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        let Some(kept) = sequence.cut(Some(self.gpu), to)? else {
            return Ok(to == sequence.next());
        };
        let held = sequence.parts_mut();
        (self.delta).go_back(held.deltas(), TokenCount::of(kept.len()))?;
        held.notes.passed(&kept);
        Ok(true)
    }

    /// Has the delta nets' states stand where `sequence` does, for what reads them but a pass.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work; the sequence is then of no use.
    pub fn settle_states(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        self.delta.settle(sequence.parts_mut().deltas())
    }

    /// Has the next-token layer read what it has yet to of the trunk's rows that `sequence` keeps,
    /// where that is a few tokens or more; the last pass then stays read.
    fn catch_up(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        sequence.settle();
        let given = sequence.given().clone();
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_deref_mut()) else {
            return Ok(());
        };
        let NextState { layer, rows } = state;
        rows.catch_up(self.gpu, notes, |read, kept| {
            let streams = self.next_streams(next, &given, read, kept)?;
            self.keep_next(next, layer, streams, read.start)
        })
    }

    /// Keeps the rows of a trunk pass over `tokens` for the next-token layer, read from its `streams`
    /// where they are not `normed` yet; the layer catches up on what it has yet to read once that is
    /// a few tokens or more, but for a pass that can be taken `back` with the next.
    fn keep_for_next(
        &self,
        tokens: &[TokenId],
        streams: &Slice<f32>,
        normed: Option<&Slice<f32>>,
        sequence: &mut Sequence,
        back: bool,
    ) -> Result<(), GpuError> {
        let given = sequence.given().clone();
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_deref_mut()) else {
            return Ok(());
        };
        let read;
        let normed = if let Some(normed) = normed {
            normed
        } else {
            read = self.head.of(&self.kernels.rows, streams, Forms::FLOATS)?;
            read.floats()
        };
        let NextState { layer, rows } = state;
        rows.keep(self.gpu, notes, tokens, normed, back, |read, kept| {
            let streams = self.next_streams(next, &given, read, kept)?;
            self.keep_next(next, layer, streams, read.start)
        })
    }

    /// The streams from which the next-token layer reads the tokens of `read`, each made of its
    /// embedding and its row of the trunk's in `kept`.
    fn next_streams(
        &self,
        next: &Next<'a>,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, rows, count) = (self.gpu, &self.kernels.rows, read.tokens.len());
        let entering = given.over(Position::after(read.start), &read.tokens);
        let embedded = lookup::embeddings_on_gpu(gpu, &self.embedding, entering)?;
        let int8 = next.pair.takes_int8(gpu, count);
        let norms = [&*next.enorm, &*next.hnorm];
        let paired = rows.next_rows(&embedded, kept, norms, self.config.norm_eps, int8)?;
        next.pair.apply_on_gpu(gpu, paired.tokens())
    }

    /// Has the next-token layer take in what its later reads need of the tokens from position `start`
    /// on, which it reads from `streams`.
    fn keep_next(
        &self,
        next: &Next<'a>,
        state: &mut LayerState,
        streams: Buffer<f32>,
        start: usize,
    ) -> Result<(), GpuError> {
        let mut streams = TokenStreams::new(streams, next.head.width());
        let (kernels, mixed) = (&self.kernels, &next.layer.mixed);
        let state = (state, None);
        mixed.keep(
            kernels,
            &self.delta,
            &self.config,
            state,
            &mut streams,
            start,
        )
    }

    /// Has the next-token layer read the tokens of `read`, each beside its row of the trunk's in
    /// `kept`; its row after the last of them, normed for the head.
    fn next_row(
        &self,
        next: &Next<'a>,
        state: &mut LayerState,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, rows, width) = (self.gpu, &self.kernels.rows, next.head.width());
        // TODO: capture a later draft's launches while the one before is awaited: 357 us for 392 with Mistral 5 Nano (A40).
        let streams = self.next_streams(next, given, read, kept)?;
        // TODO: read the tokens before the last in the last one's launches.
        let (before, last) = next_token::split_last(gpu, streams, width)?;
        if let Some(before) = before {
            self.keep_next(next, state, before, read.start)?;
        }
        let every = Reach {
            tokens: 1,
            experts: 1,
        };
        let mut pass = Pass {
            model: self,
            first: next.layer.mixed.number,
            reaches: &[every],
            start: read.start + read.tokens.len() - 1,
            states: slice::from_mut(state),
            steps: &mut [],
            back: false,
            streams: TokenStreams::new(last, width),
        };
        if let Some(waiting) = pass.start_block(&next.layer, held)? {
            pass.gather(&next.layer, waiting, held)?;
        }
        let normed = pass.streams.read(rows, &next.head, Forms::FLOATS)?;
        Ok(normed.into_floats())
    }
}

/// A block queued up to its routes: the routed experts' work, and the shared expert's output.
struct Waiting<'g> {
    routed: Started<'g>,
    shared: Buffer<f32>,
}

/// A pass through the blocks of `model`.
struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    /// The number of the first layer it runs.
    first: usize,
    /// By layer from the first, how many of its tokens run through it.
    reaches: &'p [Reach],
    /// Where it starts.
    start: usize,
    /// By layer from the first, the sequence's state.
    states: &'p mut [LayerState],
    /// By layer from the first, the room for a delta net's steps.
    steps: &'p mut [Option<DeltaSteps>],
    /// Whether it can be taken back inside.
    back: bool,
    streams: TokenStreams<'p>,
}

impl<'p, 'a> Pass<'p, 'a> {
    /// Runs the mixer of `mixed`, on `x` where the streams are read for it already.
    fn mix(&mut self, mixed: &'p Mixed<'a>, x: Option<Formed>) -> Result<(), GpuError> {
        let (model, at) = (self.model, mixed.number - self.first);
        let (kernels, delta, config) = (&model.kernels, &model.delta, &model.config);
        let steps = self.steps.get_mut(at).and_then(Option::as_mut);
        let steps = steps.and_then(|steps| steps.for_call(self.back));
        let state = (&mut self.states[at], steps);
        let streams = (&mut self.streams, x);
        mixed.run(kernels, delta, config, state, streams, self.start)
    }

    /// Runs the mixer of `mixed` as far as later passes read it, where nothing reads what it gives.
    fn keep_mixed(&mut self, mixed: &'p Mixed<'a>) -> Result<(), GpuError> {
        let (model, at) = (self.model, mixed.number - self.first);
        let (kernels, delta, config) = (&model.kernels, &model.delta, &model.config);
        let steps = self.steps.get_mut(at).and_then(Option::as_mut);
        let state = (&mut self.states[at], steps);
        mixed.keep(kernels, delta, config, state, &mut self.streams, self.start)
    }

    /// Runs a layer without experts, what later passes read of it alone where nothing reads what it gives.
    fn run_plain(&mut self, layer: &'p Plain<'a>) -> Result<(), GpuError> {
        if self.reaches[layer.mixed.number - self.first].experts == 0 {
            return self.keep_mixed(&layer.mixed);
        }
        self.mix(&layer.mixed, None)?;
        layer.run_dense(&self.model.kernels, &mut self.streams)
    }

    /// Runs the mixer of `block`, on `x` as [`Pass::mix`], then the shared expert, whose outputs it gives.
    fn mix_and_share(
        &mut self,
        block: &'p Block<'a>,
        x: Option<Formed>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (moe, rows) = (&block.moe, &self.model.kernels.rows);
        let forms = moe.shared.reads(rows.gpu, self.tokens());
        let x = self.mix_and_read(block, x, forms)?;
        moe.shared.alone_on_gpu(rows, x.tokens())
    }

    /// Runs the mixer of `block`, on `x` as [`Pass::mix`], and gives what its shared expert reads after
    /// it, in `forms`.
    fn mix_and_read(
        &mut self,
        block: &'p Block<'a>,
        x: Option<Formed>,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        self.mix(&block.mixed, x)?;
        probes::moe_start(block.mixed.number, self.tokens());
        let rows = &self.model.kernels.rows;
        self.streams.read(rows, &block.moe.read_shared, forms)
    }

    /// How many tokens it runs.
    fn tokens(&self) -> usize {
        self.streams.tokens()
    }

    /// Runs `block` up to its routes, and the rest of it where it waits for none.
    fn start_block(
        &mut self,
        block: &'p Block<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Option<Waiting<'a>>, GpuError> {
        for layer in &block.before {
            self.run_plain(layer)?;
        }
        let (moe, model, tokens) = (&block.moe, self.model, self.tokens());
        let rows = &model.kernels.rows;
        let forms = moe.reads(rows.gpu, tokens);
        let (routed, shared) = if let Some(read) = &moe.read {
            // The routed experts read the streams before the mixer writes, so they can run beside it.
            let mixed = &block.mixed;
            let (x, next) = if self.streams.waits() {
                // The launch that makes the write reads for the mixer too.
                let next = mixed.reads(rows.gpu, &model.config, self.start, tokens);
                let reads = [(read, forms), (&mixed.read, next)];
                let [x, next] = self.streams.each_read(rows, reads)?;
                (x, Some(next))
            } else {
                // The mixer's read is a launch of its own, which runs beside the experts' first product.
                (self.streams.read(rows, read, forms)?, None)
            };
            if held.picks_here(&moe.routed, tokens) {
                let down = (moe.shared.down().matrix_on(rows.gpu))
                    .expect("a shared expert on the GPU of its layer");
                let experts = (moe.routed.count(), moe.routed.router().used());
                let routed = || moe.start(rows, held, &x);
                let both = rows.gpu.in_blocks_beside(down, experts, tokens, || {
                    (rows.gpu).beside(routed, || self.mix_and_share(block, next))
                })?;
                // The next routers read the streams once the mixer wrote them.
                drop(held.picks_sent());
                both
            } else {
                let routed = moe.start(rows, held, &x)?;
                drop(x);
                (routed, self.mix_and_share(block, next)?)
            }
        } else {
            let forms = forms | moe.shared.reads(rows.gpu, tokens);
            let x = self.mix_and_read(block, None, forms)?;
            let routed = moe.start(rows, held, &x)?;
            (routed, moe.shared.alone_on_gpu(rows, x.tokens())?)
        };
        let waiting = Waiting { routed, shared };
        if waiting.routed.waits() {
            return Ok(Some(waiting));
        }
        self.gather(block, waiting, held)?;
        Ok(None)
    }

    /// Runs the rest of `block` after the work `waiting`: what its experts give goes to the streams.
    fn gather(
        &mut self,
        block: &'p Block<'a>,
        waiting: Waiting<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let (model, Waiting { routed, shared }) = (self.model, waiting);
        let rows = &model.kernels.rows;
        let update = block.moe.finish(rows, held, routed)?;
        self.streams
            .write(rows, update, Some(shared), &block.write)?;
        probes::moe_done(block.mixed.number);
        Ok(())
    }
}

impl Family for Model<'_> {
    /// A row of experts is a block's, whose layer has a number of its own among those without experts. The next-token
    /// layer's, after them, runs again for each draft, and on no token as a prompt is read.
    fn runs(&self, row: usize) -> Runs {
        let Some(block) = self.trunk.blocks.get(row) else {
            return Runs {
                steps: LayerType::Looped,
                reads: TokenCount(0),
            };
        };
        let rows = reach::Rows::read_after(false, self.drafts());
        Runs::of(&self.keeps(), rows, block.mixed.number)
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
        self.reaches[self.model.trunk.blocks[block].mixed.number - self.first]
    }

    fn within_a_fork(&self) -> bool {
        false
    }

    fn ready(&mut self, _: usize, _: &mut LookedUp) -> Result<(), GpuError> {
        Ok(())
    }

    fn start(
        &mut self,
        block: usize,
        after: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError> {
        // A block that waits for its routes writes to the streams after this one's work is captured.
        // TODO: join this one's writes then too: the waiting block must write where this one read.
        let ahead = after.is_some_and(Option::is_some);
        self.streams.write_at_once(ahead);
        self.start_block(&self.model.trunk.blocks[block], held)
    }

    fn foresee(
        &mut self,
        block: usize,
        lifted: Option<&Lifted>,
    ) -> Result<Option<Foretold>, GpuError> {
        let moe = &self.model.trunk.blocks[block].moe;
        let (rows, router) = (&self.model.kernels.rows, moe.routed.router());
        let read = moe.read.as_ref().unwrap_or(&moe.read_shared);
        let forms = router.reads(rows.gpu, self.tokens()) | Forms::FLOATS;
        let x = self.streams.read(rows, read, forms)?;
        router.pick_on_gpu(rows, x.tokens(), lifted).map(Some)
    }

    fn finish(
        &mut self,
        block: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let block = &self.model.trunk.blocks[block];
        if let Some(waiting) = started {
            self.gather(block, waiting, held)?;
        }
        // The work captured ahead is launched next, so what is queued from here on runs in its order.
        self.streams.write_at_once(false);
        Ok(())
    }

    fn keep(&mut self, block: usize) -> Result<(), GpuError> {
        let block = &self.model.trunk.blocks[block];
        for layer in &block.before {
            self.run_plain(layer)?;
        }
        self.keep_mixed(&block.mixed)
    }
}
