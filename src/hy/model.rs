//! The Hy4.1 Flash model: runs a conversation's tokens through its layers, each token in several residual streams, and
//! gives the logits of the token after them.

mod gpu;
#[cfg(test)]
mod tests;

use self::gpu::OnGpu;
use super::attention::Attention;
use super::config::Config;
use super::load::Reader;
use super::memory::{self, LayerRows, Remembered, Saved, Sequence};
use crate::attention::at::Stands;
use crate::engram::{self, Engram};
use crate::experts::placement::{Cut, plan_weights};
use crate::experts::places::{Held, Lending, Places};
use crate::experts::{Expert, Moe};
use crate::gated_streams::GatedConnection;
use crate::gpu::{Buffer, Bytes, Gpu, GpuError, Tokens};
use crate::logits::{Logits, Needs};
use crate::lookup;
use crate::lookup::remembered::Lookups;
use crate::lora::Loras;
use crate::matrix::Resident;
use crate::model_files::ModelFiles;
use crate::ngram::{Hashes, NgramHash};
use crate::ops::rms_norm;
use crate::pass::Graphs;
use crate::pass::family::{Family, Runs};
use crate::pass::length::{Lengths, passes};
use crate::pass::reach::{Keeps, Reach, Rows, reaches};
use crate::probes;
use crate::sequence::STEP;
use crate::settings::{ConfigError, Settings};
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::ops::Range;
use std::sync::Arc;

/// Why a Hy4.1 Flash model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// The most tokens a pass in memory takes.
const PASS: usize = 8192;

/// The GPU memory that the longest pass of the model `config` describes and its conversation take.
pub(crate) fn room(config: &Config) -> Bytes {
    memory::lengths(config, *passes(config.context).end()).room()
}

/// A Hy4.1 Flash model: its layers on the first of its places' GPUs, or in memory without one, and its routed experts
/// where the places put them.
pub struct Model<'a> {
    config: Config,
    embedding: Resident,
    ngrams: NgramHash,
    layers: Vec<Layer<'a>>,
    /// How the head reads the streams, its norm, and what gives the logits.
    last: GatedConnection<'a>,
    norm: Vec<f32>,
    head: Weights<'a>,
    places: Arc<Places<'a>>,
    on_gpu: Option<OnGpu<'a>>,
}

/// By layer that a drafter reads and by row, the keys that the token attended over.
pub type AttendedOver = Vec<Vec<Vec<Range<usize>>>>;

/// What a pass leaves for a drafter.
#[derive(Debug)]
pub enum Handout {
    Host {
        /// The rows that the head read, one after another.
        rows: Vec<f32>,
        picks: AttendedOver,
    },
    Gpu {
        rows: Buffer<f32>,
        /// By layer that the drafter reads, the groups that each row's token picked beside its own, where it did not attend
        /// over all.
        lists: Vec<Option<Buffer<u32>>>,
    },
}

/// What a pass left at one of its rows.
#[derive(Clone, Debug)]
pub struct Handed {
    pub out: Arc<Handout>,
    pub row: usize,
}

/// A layer: what its n-grams look up joins the streams, then attention and a network or experts run.
#[derive(Debug)]
pub(super) struct Layer<'a> {
    pub engram: Option<Engram<'a>>,
    pub around_attention: Sublayer<'a>,
    pub attention: Attention<'a>,
    pub around_feed: Sublayer<'a>,
    pub feed: Feed<'a>,
}

/// How a part of a layer reads a token's streams and adds to them.
#[derive(Debug)]
pub(super) struct Sublayer<'a> {
    pub connection: GatedConnection<'a>,
    /// The norms of what it reads and of what it gives.
    pub before: Vec<f32>,
    pub after: Vec<f32>,
}

/// What a layer runs after its attention.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "the model has one a layer, and all but one are of experts"
)]
pub(super) enum Feed<'a> {
    Dense(Expert<'a>),
    Experts {
        /// To the width of the routed experts, and back.
        down: Weights<'a>,
        routed: Moe<'a>,
        up: Weights<'a>,
        /// The expert that every token runs through beside those picked for it.
        shared: Expert<'a>,
    },
}

impl Sublayer<'_> {
    /// Adds to the `streams` of each token what `run` writes of what it reads of them.
    fn apply(
        &self,
        streams: &mut [f32],
        eps: f32,
        run: impl FnOnce(&[f32], &mut [f32]) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let gates = self.connection.gates(streams);
        let dim = self.before.len();
        let width = streams.len() / gates.len();
        let mut x = vec![0.0; gates.len() * dim];
        let mut out = x.clone();
        for ((gates, streams), x) in gates
            .iter()
            .zip(streams.chunks_exact(width))
            .zip(x.chunks_exact_mut(dim))
        {
            gates.read(streams, x);
        }
        norm(&mut x, &self.before, eps);
        run(&x, &mut out)?;
        norm(&mut out, &self.after, eps);
        for ((gates, streams), out) in gates
            .iter()
            .zip(streams.chunks_exact_mut(width))
            .zip(out.chunks_exact(dim))
        {
            gates.write(out, streams);
        }
        Ok(())
    }
}

impl<'a> Feed<'a> {
    /// The matrices every token is multiplied with.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let (network, around) = match self {
            Feed::Dense(network) => (network, None),
            Feed::Experts {
                down,
                routed,
                up,
                shared,
            } => (
                shared,
                Some([down, up].into_iter().chain(routed.weights_mut())),
            ),
        };
        network.weights_mut().chain(around.into_iter().flatten())
    }

    /// Writes what each token of `x` gets of it into `out`, its routed experts where `held` has them.
    fn forward(&self, x: &[f32], out: &mut [f32], held: &mut Held<'_, 'a>) -> Result<(), GpuError> {
        let each = |width: usize| vec![1.0; x.len() / width];
        match self {
            Feed::Dense(network) => network.apply(x, &each(network.down().rows()), out),
            Feed::Experts {
                down,
                routed,
                up,
                shared,
            } => {
                let dim = down.cols();
                let mut narrow = vec![0.0; x.len() / dim * down.rows()];
                down.apply(x, &mut narrow);
                let mut sums = vec![0.0; narrow.len()];
                held.apply(routed, x, &narrow, &mut sums)?;
                up.apply(&sums, out);
                let mut beside = vec![0.0; out.len()];
                shared.apply(x, &each(dim), &mut beside);
                for (out, beside) in out.iter_mut().zip(&beside) {
                    *out += beside;
                }
            }
        }
        Ok(())
    }
}

impl<'a> Layer<'a> {
    /// Its routed experts, where it has some.
    fn experts(&self) -> Option<&Moe<'a>> {
        match &self.feed {
            Feed::Experts { routed, .. } => Some(routed),
            Feed::Dense(_) => None,
        }
    }

    /// [`Layer::experts`], to place them.
    fn experts_mut(&mut self) -> Option<&mut Moe<'a>> {
        match &mut self.feed {
            Feed::Experts { routed, .. } => Some(routed),
            Feed::Dense(_) => None,
        }
    }

    /// The matrices every token is multiplied with.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        (self.engram.iter_mut().map(Engram::weights_mut))
            .chain([
                self.around_attention.connection.weights_mut(),
                self.around_feed.connection.weights_mut(),
            ])
            .chain(self.attention.weights_mut())
            .chain(self.feed.weights_mut())
    }

    /// Runs the tokens of `streams`, which stand as `stands` says, as far as `reach` says; gives the keys that each attended
    /// over where the layer picks them.
    fn forward(
        &self,
        streams: &mut [f32],
        (hashes, stands): (&Hashes, &Stands),
        rows: &mut LayerRows,
        reach: Reach,
        eps: f32,
        held: &mut Held<'_, 'a>,
    ) -> Result<Vec<Vec<Range<usize>>>, GpuError> {
        if let Some(engram) = &self.engram {
            engram.apply(hashes, streams);
        }
        let mut picks = Vec::new();
        (self.around_attention).apply(streams, eps, |x, out| {
            picks = self.attention.forward(x, stands, rows, out);
            Ok(())
        })?;
        if reach.experts > 0 {
            (self.around_feed).apply(streams, eps, |x, out| self.feed.forward(x, out, held))?;
        }
        Ok(picks)
    }
}

/// Norms each row of `rows`, as wide as `weight`, by it.
pub(super) fn norm(rows: &mut [f32], weight: &[f32], eps: f32) {
    let mut normed = vec![0.0; weight.len()];
    for row in rows.chunks_exact_mut(weight.len()) {
        rms_norm(row, weight, eps, &mut normed);
        row.copy_from_slice(&normed);
    }
}

impl<'a> Model<'a> {
    /// The model in `files`, which `config` describes, changed by `loras`, its experts among `places`.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the setting or tensor at fault, or when the weights cannot be read to their places.
    pub fn load_among(
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        config: Config,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        let tensors = &Tensors::new(files).with_loras(loras);
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let read = &Settings::new(files.metadata(), super::config::ARCHITECTURE, &[]);
        let engrams = config.layers.iter().filter(|layer| layer.engram).count();
        let tables = engram::load::hash_tables(read, &config.engram, engrams, embedding.rows())?;
        let silent = [config.engram.pad]
            .into_iter()
            .chain(config.picture)
            .collect();
        let ngrams = engram::load::ngram_hash(tables, &config.engram, None, silent);
        let reader = Reader {
            tensors,
            config: &config,
            ngrams: &ngrams,
        };
        let mut layers = reader.layers()?;
        let mut last = reader.head()?;
        let norm = tensors.floats("output_norm.weight", &[config.dim])?;
        let mut head = tensors.weights("output.weight", config.dim, embedding.rows())?;
        tensors.check_loras()?;
        if !files.stays_unread() {
            let engrams = layers.iter_mut().filter_map(|layer| layer.engram.as_mut());
            lookup::begin(files, engrams.map(Engram::table_mut));
        }
        for (row, moe) in layers.iter_mut().filter_map(Layer::experts_mut).enumerate() {
            places.join(files, row, moe, config.runs(row));
        }
        let gpu = places.layers_on();
        let on = |gpu| OnGpu::new(gpu, &config, &layers, &norm);
        let mut on_gpu = gpu.map(on).transpose()?;
        let engrams = layers.iter().filter_map(|layer| layer.engram.as_ref());
        let looked_up = engrams.map(Engram::width).max().unwrap_or(0);
        let mut plan = Plan::new(files);
        let embedding = plan.memory(embedding);
        let dense = layers.iter_mut().flat_map(Layer::weights_mut);
        let dense = dense.chain([last.weights_mut(), &mut head]);
        // The weights every token needs take their memory before the experts measure theirs.
        let dense = plan_weights(&mut plan, gpu, dense, Cut::Rows)?;
        if let Some(on_gpu) = &mut on_gpu {
            let room = |pass| memory::lengths(&config, pass).room();
            let passes = passes(config.context);
            on_gpu.pass = places.longest_pass(on_gpu.gpu, passes, room, plan.in_memory())?;
        }
        let blocks = (on_gpu.as_ref()).map(|on_gpu| on_gpu.blocks(&config, looked_up));
        let placing = places.place(files, &mut plan, blocks)?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        if let Some(gpu) = gpu {
            for layer in &mut layers {
                layer.attention.ready_on(gpu)?;
            }
        }
        let Weights::Host(embedding) = read.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        if !files.stays_unread() {
            let engrams = layers.iter_mut().filter_map(|layer| layer.engram.as_mut());
            lookup::settle(files, engrams.map(Engram::table_mut));
        }
        if let Some(on_gpu) = &mut on_gpu {
            on_gpu.room = on_gpu.gpu.available()?;
        }
        Ok(Self {
            config,
            embedding,
            ngrams,
            layers,
            last,
            norm,
            head,
            places,
            on_gpu,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// Where its routed experts lie.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        &self.places
    }

    /// The tables that its n-grams look rows up in.
    #[must_use]
    pub fn lookups(&self) -> Lookups<'_> {
        Lookups {
            hash: &self.ngrams,
            tables: self.engrams().map(Engram::table).collect(),
        }
    }

    /// Its layers' engrams.
    fn engrams(&self) -> impl Iterator<Item = &Engram<'a>> {
        self.layers.iter().filter_map(|layer| layer.engram.as_ref())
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

    /// The rows of its experts, a layer's each.
    fn rows(&self) -> Range<usize> {
        0..self.layers.len() - self.config.dense()
    }

    /// A conversation that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        Sequence::new(Remembered::new(&self.config), self.context()).on(self.gpu())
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
        (self.ngrams).follow(&kept, &mut sequence.parts_mut().lookback);
        Ok(true)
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
        let (mut logits, _) = self.forward_rows(tokens, sequence, Rows::Last, needs, &[])?;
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
        Ok(self
            .forward_rows(tokens, sequence, Rows::Each, needs, &[])?
            .0)
    }

    /// [`Model::forward_for`] with the logits after `rows` of `tokens`, a few where each is read, and what the pass leaves
    /// at them for a drafter that reads the layers `targets`.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
    ///
    /// # Panics
    ///
    /// As [`Model::forward`], and when `targets` is empty.
    pub(super) fn forward_handing(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        needs: Needs,
        targets: &[usize],
    ) -> Result<(Vec<Logits>, Arc<Handout>), GpuError> {
        assert!(rows == Rows::Last || tokens.len() <= STEP, "one pass");
        let (logits, out) = self.forward_rows(tokens, sequence, rows, needs, targets)?;
        Ok((logits, Arc::new(out.expect("layers that a drafter reads"))))
    }

    /// The logits after `rows` of `tokens`, and what the last pass leaves at them where a drafter reads the layers
    /// `targets`.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        needs: Needs,
        targets: &[usize],
    ) -> Result<(Vec<Logits>, Option<Handout>), GpuError> {
        assert!(!tokens.is_empty(), "a token to run");
        probes::forward_start(tokens.len(), sequence.next());
        if let Some(on_gpu) = &self.on_gpu {
            let passes =
                |sequence| self.forward_on_gpu(on_gpu, tokens, sequence, rows, needs, targets);
            let given = if self.engrams().any(Engram::on_disk) {
                let hashes = (self.ngrams).hash(tokens, &mut sequence.parts().lookback.clone());
                let lookups: Vec<_> = self.engrams().map(|e| e.lookup(&hashes)).collect();
                lookup::reading_ahead(&lookups, || passes(sequence))
            } else {
                passes(sequence)
            }?;
            probes::forward_done(tokens.len());
            return Ok(given);
        }
        let width = self.config.hyper.copies * self.config.dim;
        let (mut logits, mut out) = (Vec::new(), None);
        let mut ahead = tokens.len();
        for pass in tokens.chunks(PASS) {
            ahead -= pass.len();
            let (streams, mut picks) = self.run(pass, sequence, rows, ahead, targets)?;
            if rows == Rows::Each || ahead == 0 {
                let first = rows.first(pass.len());
                let read = self.head_rows(&streams[first * width..]);
                logits.extend(self.head_logits(&read).into_iter().map(Logits::All));
                if !targets.is_empty() {
                    for picks in &mut picks {
                        picks.drain(..first);
                    }
                    out = Some(Handout::Host { rows: read, picks });
                }
            }
        }
        probes::forward_done(tokens.len());
        Ok((logits, out))
    }

    /// Runs the pass `tokens`, `ahead` more of the prompt after them, through the layers, to read the logits of its
    /// `rows`; gives what the last layer leaves of each token's streams, and the keys that each token attended over in the
    /// layers `targets`.
    fn run(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        ahead: usize,
        targets: &[usize],
    ) -> Result<(Vec<f32>, AttendedOver), GpuError> {
        sequence.begin(None, tokens, rows == Rows::Each)?;
        let start = sequence.next();
        let stands = Stands::of(
            sequence.given(),
            start,
            tokens.len(),
            self.config.indexer.ratio,
        );
        let hashes = (self.ngrams).hash(tokens, &mut sequence.parts_mut().lookback);
        let x = lookup::embeddings(&self.embedding.matrix(), sequence.entering(tokens));
        let copies = self.config.hyper.copies;
        let mut streams: Vec<f32> = (x.chunks_exact(self.config.dim))
            .flat_map(|x| x.repeat(copies))
            .collect();
        let mut held = self.places.pass(None, self.rows(), tokens.len(), None)?;
        let reaches = reaches(&self.config.keeps(), rows, tokens.len(), ahead);
        let mut picks = Vec::new();
        for ((l, layer), reach) in self.layers.iter().enumerate().zip(reaches) {
            let rows = &mut sequence.parts_mut().layers[l];
            let eps = self.config.norm_eps;
            let taken = layer.forward(
                &mut streams,
                (&hashes, &stands),
                rows,
                reach,
                eps,
                &mut held,
            )?;
            if targets.contains(&l) {
                picks.push(taken);
            }
        }
        held.end()?;
        sequence.read_to(Position::after(start.0 as usize + tokens.len()));
        Ok((streams, picks))
    }

    /// The row that the head reads of each token's `streams`, normed.
    fn head_rows(&self, streams: &[f32]) -> Vec<f32> {
        let (dim, gates) = (self.config.dim, self.last.gates(streams));
        let mut x = vec![0.0; gates.len() * dim];
        let tokens = streams.chunks_exact(streams.len() / gates.len());
        for ((gates, streams), x) in gates.iter().zip(tokens).zip(x.chunks_exact_mut(dim)) {
            gates.read(streams, x);
        }
        norm(&mut x, &self.norm, self.config.norm_eps);
        x
    }

    /// The logits that the head gives for each of the normed `rows`.
    pub(super) fn head_logits(&self, rows: &[f32]) -> Vec<Vec<f32>> {
        let mut logits = vec![0.0; rows.len() / self.config.dim * self.vocab()];
        self.head.apply(rows, &mut logits);
        logits
            .chunks_exact(self.vocab())
            .map(<[f32]>::to_vec)
            .collect()
    }

    /// [`Model::head_logits`] on `gpu`, which runs its layers, one row's after another.
    pub(super) fn head_on_gpu(&self, gpu: &Gpu, rows: Tokens) -> Result<Buffer<f32>, GpuError> {
        self.head.apply_on_gpu(gpu, rows)
    }

    /// The rows that `tokens` enter as.
    pub(super) fn embedded(&self, tokens: &[TokenId]) -> Vec<f32> {
        lookup::embeddings(&self.embedding.matrix(), tokens.into())
    }
}

impl Config {
    /// How many layers without experts come first.
    #[must_use]
    pub fn dense(&self) -> usize {
        let dense =
            |layer: &&super::config::Layer| matches!(layer.feed, super::config::Feed::Dense { .. });
        self.layers.iter().take_while(dense).count()
    }

    /// What each layer leaves for later tokens: a key of every token.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.layers.len()]
    }
}

impl Family for Config {
    /// A row is a layer with experts, which come after the dense ones.
    fn runs(&self, row: usize) -> Runs {
        Runs::of(&self.keeps(), Rows::Last, self.dense() + row)
    }
}
