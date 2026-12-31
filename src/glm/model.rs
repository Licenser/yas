//! The GLM-5.4 model: runs a conversation's tokens through its layers, some of them twice, and gives the logits of the
//! token after them.

mod gpu;
mod next;
#[cfg(test)]
mod tests;

use self::gpu::OnGpu;
use super::attention::{Attention, Picks, Run};
use super::config::{Config, LayerRun};
use super::gate::Gate;
use super::load::{Next, Reader};
use super::memory::{self, Remembered, Saved, Sequence};
use crate::drafting::next_token::NextNotes;
use crate::drafting::rough_head::{ROUGH_IDS, RoughHead};
use crate::experts::placement::{Cut, plan_weights};
use crate::experts::places::{Held, Lending, Places};
use crate::experts::{Expert, Moe};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::logits::{Logits, Needs};
use crate::lookup;
use crate::lora::Loras;
use crate::matrix::Resident;
use crate::model_files::ModelFiles;
use crate::ops::rms_norm;
use crate::pass::Graphs;
use crate::pass::family::{Family, Runs};
use crate::pass::length::{Lengths, passes};
use crate::pass::reach::{Keeps, Reach, Rows, reaches};
use crate::probes;
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::ops::Range;
use std::sync::Arc;
use yas_plan::model::LayerType;

/// Why a GLM-5.4 model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// The most tokens a pass takes.
const PASS: usize = 8192;

/// The GPU memory that the longest pass of the model `config` describes and its conversation take.
pub(crate) fn room(config: &Config) -> Bytes {
    memory::lengths(config, *passes(config.context).end()).room()
}

/// A GLM-5.4 model: its layers on the first of its places' GPUs, or in memory without one, and its routed experts where
/// the places put them.
pub struct Model<'a> {
    config: Config,
    embedding: Resident,
    /// The layers of the trunk, and the next-token layer after them, where it has one.
    layers: Vec<Layer<'a>>,
    next: Option<Next<'a>>,
    /// That of each round of the layers that run twice.
    gates: Vec<Gate>,
    /// The norm before the logits, and what gives them.
    norm: Vec<f32>,
    head: Weights<'a>,
    /// The head's first rows in 2 bits, which name the likeliest ids of a draft.
    rough: Option<RoughHead>,
    places: Arc<Places<'a>>,
    on_gpu: Option<OnGpu<'a>>,
}

/// A layer: attention, then a network or experts.
#[derive(Debug)]
pub(super) struct Layer<'a> {
    pub attention_norm: Vec<f32>,
    pub attention: Attention<'a>,
    pub feed_norm: Vec<f32>,
    pub feed: Feed<'a>,
}

/// What a layer runs after its attention.
#[derive(Debug)]
pub(super) enum Feed<'a> {
    Dense(Expert<'a>),
    Routed {
        moe: Moe<'a>,
        /// The experts as the layer's second run in a pass picks them, where it has one.
        again: Option<Moe<'a>>,
        /// The expert that every token runs through beside those picked for it.
        shared: Expert<'a>,
    },
}

impl<'a> Layer<'a> {
    /// Its experts, and those of its second run in a pass.
    ///
    /// # Panics
    ///
    /// When it has none.
    fn experts_mut(&mut self) -> (&mut Moe<'a>, &mut Option<Moe<'a>>) {
        match &mut self.feed {
            Feed::Routed { moe, again, .. } => (moe, again),
            Feed::Dense(_) => unreachable!("a layer with experts"),
        }
    }

    /// The matrices every token is multiplied with.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let (network, moe) = match &mut self.feed {
            Feed::Dense(network) => (network, None),
            Feed::Routed { moe, shared, .. } => (shared, Some(moe.weights_mut())),
        };
        (self.attention.weights_mut())
            .chain(network.weights_mut())
            .chain(moe.into_iter().flatten())
    }

    /// Runs the tokens of `x`, which stand from `start` on, as far as `reach` says, its experts where `held` has them.
    fn forward(
        &self,
        x: &mut [f32],
        start: Position,
        run: Run<Picks>,
        reach: Reach,
        eps: f32,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let again = run.again;
        let mut out = vec![0.0; x.len()];
        let input = normed(x, &self.attention_norm, eps);
        self.attention.forward(&input, start, run, &mut out);
        add(&out, x);
        if reach.experts == 0 {
            return Ok(());
        }
        let input = normed(x, &self.feed_norm, eps);
        let network = match &self.feed {
            Feed::Dense(network) => network,
            Feed::Routed {
                moe,
                again: second,
                shared,
            } => {
                let second = second.as_ref().filter(|_| again);
                held.apply(second.unwrap_or(moe), &input, &input, &mut out)?;
                add(&out, x);
                shared
            }
        };
        let each = vec![1.0; x.len() / self.feed_norm.len()];
        network.apply(&input, &each, &mut out);
        add(&out, x);
        Ok(())
    }
}

/// Each row of `x`, as wide as `weight`, normed by it.
fn normed(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    let rows = x
        .chunks_exact(weight.len())
        .zip(out.chunks_exact_mut(weight.len()));
    for (x, out) in rows {
        rms_norm(x, weight, eps, out);
    }
    out
}

/// Adds `update` to `x`.
fn add(update: &[f32], x: &mut [f32]) {
    for (x, update) in x.iter_mut().zip(update) {
        *x += update;
    }
}

impl<'a> Model<'a> {
    /// The model in `files`, which `config` describes, changed by `loras`, its experts among `places`; with its next-token
    /// layer where it `drafts`, has one and runs on a GPU.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault, or when the weights cannot be read to their places.
    pub fn load_among(
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        mut config: Config,
        drafts: bool,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        // TODO: draft on the host too.
        config.next &= drafts && places.layers_on().is_some();
        let tensors = &Tensors::new(files).with_loras(loras);
        let reader = Reader {
            tensors,
            config: &config,
        };
        let (mut layers, mut next) = (reader.layers()?, reader.next()?);
        let gates = reader.gates()?;
        let norm = tensors.floats("output_norm.weight", &[config.dim])?;
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let mut head = tensors.weights("output.weight", config.dim, embedding.rows())?;
        tensors.check_loras()?;
        let runs = |again| {
            let rows = config.routed().enumerate();
            rows.filter(move |(_, run)| run.again == again)
        };
        for (row, run) in runs(false) {
            let (moe, _) = layers[run.layer].experts_mut();
            places.join(files, row, moe, config.runs(row));
        }
        if let Some(layer) = layers.last_mut().filter(|_| config.next) {
            let row = config.routed().count();
            places.join(files, row, layer.experts_mut().0, config.runs(row));
        }
        let gpu = places.layers_on();
        let on = |gpu| OnGpu::new(gpu, &config, &layers, &gates, &norm, next.as_ref());
        let mut on_gpu = gpu.map(on).transpose()?;
        let mut plan = Plan::new(files);
        let embedding = plan.memory(embedding);
        let pair = next.iter_mut().map(|next| &mut next.pair);
        let dense = layers.iter_mut().flat_map(Layer::weights_mut).chain(pair);
        // The weights every token needs take their memory before the experts measure theirs.
        let rough = gpu.filter(|_| config.next);
        let rough = rough.map(|gpu| RoughHead::of(gpu, &head, ROUGH_IDS));
        let rough = rough.transpose()?.flatten();
        let dense = plan_weights(&mut plan, gpu, dense.chain([&mut head]), Cut::Rows)?;
        if let Some(on_gpu) = &mut on_gpu {
            let room = |pass| memory::lengths(&config, pass).room();
            let passes = passes(config.context);
            on_gpu.pass = places.longest_pass(on_gpu.gpu, passes, room, plan.in_memory())?;
        }
        let blocks = on_gpu.as_ref().map(|on_gpu| on_gpu.blocks(&config));
        let placing = places.place(files, &mut plan, blocks)?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        if let Some(gpu) = gpu {
            for layer in &mut layers {
                layer.attention.ready_on(gpu)?;
            }
        }
        // A layer's weights are read before its second run shares them.
        for (row, run) in runs(true) {
            let (moe, again) = layers[run.layer].experts_mut();
            *again = Some(places.again(row, moe));
        }
        let Weights::Host(embedding) = read.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        if let Some(on_gpu) = &mut on_gpu {
            on_gpu.room = on_gpu.gpu.available()?;
        }
        Ok(Self {
            config,
            embedding,
            layers,
            next,
            gates,
            norm,
            head,
            rough,
            places,
            on_gpu,
        })
    }

    /// Where its routed experts lie.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        &self.places
    }

    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// The rows of its experts in the order of a pass, those of second runs among them, the next-token layer's the last.
    fn rows(&self) -> Range<usize> {
        0..self.config.routed().count() + usize::from(self.next.is_some())
    }

    /// A conversation that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let held = Remembered::new(&self.config, NextNotes::new(self.rough.as_ref()));
        Sequence::new(held, self.context()).on(self.gpu())
    }

    /// Whether it has the next-token layer, which drafts the token after the next.
    #[must_use]
    pub const fn drafts(&self) -> bool {
        self.next.is_some()
    }

    /// The GPU that runs its layers, if one does.
    #[must_use]
    pub(crate) fn gpu(&self) -> Option<&'a Gpu> {
        self.on_gpu.as_ref().map(|on_gpu| on_gpu.gpu)
    }

    /// What its passes of a few tokens captured, where a GPU runs them.
    pub(crate) fn captured(&self) -> Option<&Graphs> {
        self.on_gpu.as_ref().map(|on_gpu| &on_gpu.graphs)
    }

    /// How long its passes on the GPU of `on_gpu` are.
    fn lengths_on(
        &self,
        on_gpu: &OnGpu,
    ) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
        memory::lengths(&self.config, on_gpu.pass).within(on_gpu.room)
    }

    /// Lends the experts what a step of a new conversation leaves of the GPU's memory, filled with copies of the
    /// hottest; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn fill_unused(&self) -> Result<ExpertCount, GpuError> {
        let Some(on_gpu) = &self.on_gpu else {
            return Ok(ExpertCount(0));
        };
        let (lengths, mut sequence) = (self.lengths_on(on_gpu), self.sequence());
        let lending = Lending {
            room: None,
            unused: &mut |beside| lengths.free_beside(on_gpu.gpu, &mut sequence, beside),
        };
        self.places.fill_unused(lending)
    }

    /// GPU memory lacking for `sequence` to read the positions `reads`, once the experts gave back what they were lent
    /// of it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    pub fn lacks(
        &self,
        sequence: &mut Sequence,
        reads: &Range<Position>,
    ) -> Result<Bytes, GpuError> {
        let Some(on_gpu) = &self.on_gpu else {
            return Ok(Bytes(0));
        };
        let lengths = self.lengths_on(on_gpu);
        let left = (reads.end.0 - reads.start.0) as usize;
        let next = lengths.even(reads.start.0 as usize, left);
        lengths.lacks((on_gpu.gpu, &self.places), sequence, reads, next)
    }

    /// The conversation `saved` holds, back where the model runs it; `saved` stays its copy in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: Saved) -> Result<Sequence, GpuError> {
        let mut sequence = self.sequence();
        self.lacks(&mut sequence, &(saved.next()..saved.next()))?;
        sequence.load(self.gpu(), saved)?;
        Ok(sequence)
    }

    /// Takes `sequence` back to `to` within its last pass, as if it had read only the tokens before; whether it stands
    /// there, which needs a pass of a few tokens with every row read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the keys back; the sequence is then of no use.
    pub fn cut(&self, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        let Some(kept) = sequence.cut(self.gpu(), to)? else {
            return Ok(to == sequence.next());
        };
        if self.next.is_some() {
            sequence.parts_mut().notes.passed(&kept);
        }
        Ok(true)
    }

    /// The most tokens a conversation holds, prompt and answer together.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        let most = self.config.context;
        TokenCount::of(
            (self.on_gpu.as_ref()).map_or(most, |on_gpu| self.lengths_on(on_gpu).context(most)),
        )
    }

    /// How many tokens the model knows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.head.rows()
    }

    /// Runs `tokens` after those of `sequence`; the logits of the token after them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot run the experts it holds; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When there are no tokens, one is outside the vocabulary, or they take the sequence past [`Model::context`].
    pub fn forward(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<f32>, GpuError> {
        Ok(self.forward_for(tokens, sequence, Needs::All)?.into_all())
    }

    /// [`Model::forward`], the logits as far as `needs` says.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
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
        let mut logits = self.forward_rows(tokens, sequence, Rows::Last, needs)?;
        Ok(logits.pop().expect("those after the last token"))
    }

    /// [`Model::forward_for`] with the logits after each of `tokens`.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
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
        self.forward_rows(tokens, sequence, Rows::Each, needs)
    }

    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        assert!(!tokens.is_empty(), "a token to run");
        probes::forward_start(tokens.len(), sequence.next());
        if let Some(on_gpu) = &self.on_gpu {
            let logits = self.forward_on_gpu(on_gpu, tokens, sequence, rows, needs)?;
            probes::forward_done(tokens.len());
            return Ok(logits);
        }
        let mut logits = Vec::new();
        let mut ahead = tokens.len();
        for pass in tokens.chunks(PASS) {
            ahead -= pass.len();
            let x = self.run(pass, sequence, rows, ahead)?;
            if rows == Rows::Each || ahead == 0 {
                logits.extend(self.logits(&x[rows.first(pass.len()) * self.config.dim..]));
            }
        }
        probes::forward_done(tokens.len());
        Ok(logits)
    }

    /// Runs the pass `tokens`, `ahead` more of the prompt after them, through the layers, to read the logits of its
    /// `rows`; gives what the last layer leaves of each token.
    fn run(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        ahead: usize,
    ) -> Result<Vec<f32>, GpuError> {
        sequence.begin(None, tokens, rows == Rows::Each)?;
        let start = sequence.next();
        let mut x = lookup::embeddings(&self.embedding.matrix(), sequence.entering(tokens));
        let mut held = self.places.pass(None, self.rows(), tokens.len(), None)?;
        let mut picks = Picks::new(self.layers.len());
        // The tokens as they were before the round of layers that is under way.
        let mut before = Vec::new();
        let reaches = reaches(&self.config.keeps(), rows, tokens.len(), ahead);
        for (LayerRun { layer, again }, reach) in self.config.order().zip(reaches) {
            let looped = self.config.looped.as_ref();
            if looped.is_some_and(|looped| looped.begins(layer)) {
                before.clone_from(&x);
            }
            let run = Run {
                picked_by: self.config.picked_by(layer),
                again,
                rows: &mut sequence.parts_mut().layers[layer],
                picks: &mut picks,
            };
            let eps = self.config.norm_eps;
            self.layers[layer].forward(&mut x, start, run, reach, eps, &mut held)?;
            if looped.is_some_and(|looped| looped.ends(layer)) {
                self.gates[usize::from(again)].keep_shares(&before, &mut x);
            }
        }
        held.end()?;
        sequence.read_to(Position::after(start.0 as usize + tokens.len()));
        Ok(x)
    }

    /// The logits after each token of `x`.
    fn logits(&self, x: &[f32]) -> Vec<Logits> {
        let normed = normed(x, &self.norm, self.config.norm_eps);
        let mut logits = vec![0.0; normed.len() / self.config.dim * self.vocab()];
        self.head.apply(&normed, &mut logits);
        let rows = logits.chunks_exact(self.vocab());
        rows.map(|row| Logits::All(row.to_vec())).collect()
    }
}

impl Config {
    /// What each run of a layer in a pass leaves for later tokens: a key of every token.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.order().count()]
    }
}

impl Family for Config {
    /// A row is a run of a layer with experts, which come after the dense layers. The next-token layer's, after them,
    /// runs again for each draft, and on no token as a prompt is read.
    fn runs(&self, row: usize) -> Runs {
        if row == self.routed().count() {
            return Runs {
                steps: LayerType::Looped,
                reads: TokenCount(0),
            };
        }
        let dense = self.layers.iter().filter(|layer| !layer.routed).count();
        let rows = Rows::read_after(false, self.next);
        Runs::of(&self.keeps(), rows, dense + row)
    }
}
