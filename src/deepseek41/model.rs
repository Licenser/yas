//! The DeepSeek-V4.1 model: runs a sequence's tokens through every block and gives each the
//! logits of the token after it.

pub mod draft;
#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, GpuHandoff, Handoff, Memory, Vectors, key_bytes};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::hyper::{HyperConnection, Mix, Step, collapse, expand_and_collapse};
use crate::deepseek41::kernels::{
    COEFFICIENTS, COPIES, Columns, Kernels, PART_KEYS, PARTS_BYTES, averaged,
};
use crate::deepseek41::load::{LoadError, Loader, Sublayer, mixes_for_sublayers};
use crate::engram::Engram;
use crate::experts::limits::{LENT_AHEAD, STEP_TOKENS};
use crate::experts::pictured::Pictured;
use crate::experts::placement::{Cut, place_routers, plan_weights};
use crate::experts::places::{Blocks, Held, Lending, Places, Settings};
use crate::experts::profile::Profile;
use crate::experts::{self, Early, Moe};
use crate::gpu::{
    Buffer, Bytes, Download, Gpu, GpuError, Slice, TokenFloats, Tokens, int8_row_bytes,
};
use crate::logits::{Logits, Needs};
use crate::lookup::given::Entering;
use crate::lookup::remembered::Lookups;
use crate::lookup::{self, LookedUp};
use crate::lora::Loras;
use crate::matrix::Resident;
use crate::model_files::ModelFiles;
use crate::ngram::{Hashes, Lookback, NgramHash};
use crate::ops::rms_norm;
use crate::pass::family::{Family, Runs};
use crate::pass::length::Lengths;
pub use crate::pass::reach::Rows;
use crate::pass::reach::{self, Keeps, Reach};
use crate::pass::{self, Graphs, Layers};
use crate::probes;
use crate::rows::{QueuedLogits, RowKernels};
use crate::sequence::{self, MARKS, Parts, STEP, Walk, window_slots};
use crate::stats::ExpertCount;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::Plan;
use std::iter;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

/// A DeepSeek-V4.1 model: the weights it multiplies read from its GGUF files once, into memory
/// or onto GPUs; its engram tables looked up in the files.
#[derive(Debug)]
pub struct Model<'a> {
    config: Config,
    embedding: Resident,
    blocks: Vec<Block<'a>>,
    norm: Vec<f32>,
    head: Weights<'a>,
    ngrams: Option<NgramHash>,
    /// What runs the blocks on the first GPU, when there is one.
    on_gpu: Option<OnGpu<'a>>,
    /// The most tokens a pass through the blocks takes.
    pass: usize,
    /// Where its routed experts lie, and those of the networks beside it.
    places: Arc<Places<'a>>,
}

/// The kernels that keep each token's residual streams on a GPU between the blocks, and the
/// weights of the norms the streams collapse by there.
#[derive(Debug)]
struct OnGpu<'a> {
    kernels: Kernels<'a>,
    /// Per block, the attention's norm and the experts'.
    norms: Vec<[Buffer<f32>; 2]>,
    /// Per block, the norms and sinks inside attention.
    attention: Vec<Vectors>,
    /// The norm before the head.
    norm: Buffer<f32>,
    eps: f32,
    /// Each block's work up to its routes, captured.
    graphs: Graphs,
    /// What passes and sequences have of the GPU's memory together.
    room: Bytes,
}

impl<'a> OnGpu<'a> {
    /// What `blocks` run with on the GPU of `kernels`, which holds their weights: their norms and the
    /// head's `norm` copied to it, and the memory left there.
    fn new(
        kernels: Kernels<'a>,
        blocks: &[Block],
        norm: &[f32],
        eps: f32,
    ) -> Result<Self, GpuError> {
        let gpu = kernels.gpu;
        let norms = (blocks.iter())
            .map(|b| Ok([gpu.upload(&b.attention_norm)?, gpu.upload(&b.moe_norm)?]))
            .collect::<Result<_, GpuError>>()?;
        let attention = (blocks.iter())
            .map(|b| b.attention.vectors(gpu))
            .collect::<Result<_, GpuError>>()?;
        Ok(Self {
            kernels,
            norms,
            attention,
            norm: gpu.upload(norm)?,
            eps,
            graphs: Graphs::new(blocks.len()),
            room: gpu.available()?,
        })
    }
}

/// A sublayer's output, while it is still to be added to the streams, and its coefficients.
struct Pending {
    output: Option<Buffer<f32>>,
    coefficients: Buffer<f32>,
}

impl Pending {
    /// Adds the output, when it is still to be added, to `streams`; the next block reads them as
    /// they are then. `norm` is the next block's attention norm.
    fn add(
        &mut self,
        kernels: &Kernels,
        streams: &mut Slice<f32>,
        norm: &Slice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        if let Some(output) = self.output.take() {
            let c = &self.coefficients;
            expand_and_collapse(kernels, Some(&output), streams, c, norm, eps)?;
        }
        Ok(())
    }

    /// Leaves out its first `skip` tokens, of `dim` values each.
    fn skip(&mut self, gpu: &Gpu, skip: usize, dim: usize) -> Result<(), GpuError> {
        if let Some(output) = &mut self.output {
            *output = gpu.suffix(output, skip * dim)?;
        }
        self.coefficients = gpu.suffix(&self.coefficients, skip * COEFFICIENTS)?;
        Ok(())
    }
}

/// What a forward hands out: of the logits what `needs` names, and for its last `tokens` tokens each
/// of `layers`' input after its engram, averaged over the copies of the token's stream, as the
/// `DSpark` stages read them; and the compressed positions each of `picks` attended to, as the
/// `DFly2` stages read them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Taps<'t> {
    pub needs: Needs,
    pub layers: &'t [usize],
    pub picks: &'t [usize],
    pub tokens: usize,
    /// The GPU that the reader of `layers`' inputs queues its work on, when it reads on one.
    pub gpu: Option<&'t Gpu>,
}

/// A pass's tapped tokens' inputs to the tapped layers, the layers' one after another: a row of
/// `layers × dim` a token, where the pass left them.
#[derive(Debug)]
pub enum Hidden<'g> {
    Host(Vec<f32>),
    Gpu(&'g Gpu, Buffer<f32>),
}

impl Hidden<'_> {
    /// The rows in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hand them over.
    pub fn on_host(self) -> Result<Vec<f32>, GpuError> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::Gpu(gpu, rows) => gpu.download(&rows),
        }
    }

    /// The rows on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot hold or copy them.
    pub fn on_gpu(self, gpu: &Gpu) -> Result<Buffer<f32>, GpuError> {
        match self {
            Self::Gpu(on, rows) if ptr::eq(on, gpu) => Ok(rows),
            other => {
                let rows = other.on_host()?;
                gpu.upload_filled(rows.len(), |to| to.copy_from_slice(&rows))
            }
        }
    }
}

/// Takes what each pass of a forward taps of its layers' inputs, as soon as the pass's work is
/// queued.
pub type Reader<'r> = dyn FnMut(Hidden<'_>) + 'r;

/// What a tapped forward gives.
#[derive(Debug)]
pub struct Tapped {
    /// The logits after each of the tokens asked for.
    pub logits: Vec<Logits>,
    /// The rows the head read for those logits: the streams collapsed and normalized.
    pub normed: Vec<f32>,
    /// The tapped tokens' picks: a list a layer of [`Taps::picks`], a token after another.
    pub picks: Vec<Vec<Vec<usize>>>,
}

/// A pass's taps as it runs: the rows of its tapped tokens, which `reader` takes, and their picks
/// at each layer whose picks it hands out.
struct Tapping<'g, 't> {
    taps: Taps<'t>,
    reader: &'t mut Reader<'t>,
    hidden: Option<Hidden<'g>>,
    picks: Vec<Option<Vec<Vec<usize>>>>,
}

impl<'g, 't> Tapping<'g, 't> {
    /// `taps` for a pass whose last `tokens` they take, for `reader`.
    fn new(taps: Taps<'t>, tokens: usize, reader: &'t mut Reader<'t>) -> Self {
        Self {
            taps: Taps { tokens, ..taps },
            reader,
            hidden: None,
            picks: taps.picks.iter().map(|_| None).collect(),
        }
    }

    /// Whether the pass taps nothing.
    const fn is_empty(&self) -> bool {
        self.taps.tokens == 0 || (self.taps.layers.is_empty() && self.taps.picks.is_empty())
    }

    /// Which of the taps reads `layer`'s input, when one does.
    fn of(&self, layer: usize) -> Option<usize> {
        let tapped = (!self.is_empty()).then_some(self.taps.layers)?;
        tapped.iter().position(|tapped| *tapped == layer)
    }

    /// Whether the pass hands out no picks.
    const fn picks_none(&self) -> bool {
        self.is_empty() || self.taps.picks.is_empty()
    }

    /// Which of the taps hands out `layer`'s picks, when one does.
    fn picks_of(&self, layer: usize) -> Option<usize> {
        let tapped = (!self.is_empty()).then_some(self.taps.picks)?;
        tapped.iter().position(|tapped| *tapped == layer)
    }

    /// Takes tap `tap`'s picks from a list a token of the pass.
    fn take_picks(&mut self, tap: usize, picks: &[Vec<usize>]) {
        let taken = self.taps.tokens;
        assert!(taken <= picks.len(), "the layer runs the tapped tokens");
        self.picks[tap] = Some(picks[picks.len() - taken..].to_vec());
    }

    /// The tapped tokens' picks, a list a layer of `picks` for each token.
    fn token_picks(&mut self) -> Vec<Vec<Vec<usize>>> {
        let layers: Vec<Vec<Vec<usize>>> = (self.picks.iter_mut())
            .map(|p| p.take().expect("each layer whose picks are tapped runs"))
            .collect();
        (0..self.taps.tokens)
            .map(|token| layers.iter().map(|layer| layer[token].clone()).collect())
            .collect()
    }

    /// Where tap `tap` lies in a row of the taps, `dim` values each.
    const fn columns(&self, tap: usize, dim: usize) -> Columns {
        Columns {
            width: self.taps.layers.len() * dim,
            offset: tap * dim,
        }
    }

    /// Takes tap `tap` from the tokens' streams, `copies` copies of `dim` values a token.
    fn take(&mut self, tap: usize, streams: &[f32], copies: usize, dim: usize) {
        let taken = self.taps.tokens * copies * dim;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        let (at, tokens) = (self.columns(tap, dim), self.taps.tokens);
        let empty = || Hidden::Host(vec![0.0; tokens * at.width]);
        let Hidden::Host(rows) = self.hidden.get_or_insert_with(empty) else {
            panic!("the taps of a pass in one place");
        };
        let averages = averaged(&streams[streams.len() - taken..], copies, dim);
        for (row, average) in rows
            .chunks_exact_mut(at.width)
            .zip(averages.chunks_exact(dim))
        {
            row[at.offset..at.offset + dim].copy_from_slice(average);
        }
    }

    /// [`Tapping::take`] from streams on the GPU of `kernels`.
    fn take_on_gpu(
        &mut self,
        kernels: &Kernels<'g>,
        tap: usize,
        streams: &Slice<f32>,
        dim: usize,
    ) -> Result<(), GpuError> {
        let taken = self.taps.tokens * COPIES * dim;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        let at = self.columns(tap, dim);
        if self.hidden.is_none() {
            // SAFETY: each tap writes its columns, before the reader takes the rows.
            let rows = unsafe { kernels.gpu.unwritten(self.taps.tokens * at.width) }?;
            self.hidden = Some(Hidden::Gpu(kernels.gpu, rows));
        }
        let Some(Hidden::Gpu(_, rows)) = &mut self.hidden else {
            panic!("the taps of a pass in one place");
        };
        let streams = streams.slice(streams.len() - taken..);
        kernels.average_streams(&streams, dim, rows, at)
    }

    /// Hands the reader the tapped tokens' rows, unless it has them.
    fn hand_over(&mut self) {
        if let Some(hidden) = self.hidden.take() {
            (self.reader)(hidden);
        }
    }

    /// Hands the tapped rows over and ends the pass of `held` on `gpu`: a reader on `gpu` queues its
    /// work before the pass ends, one elsewhere waits for the rows and so gets them after.
    fn end(&mut self, held: Held<'_, 'g>, gpu: &Gpu) -> Result<(), GpuError> {
        if self.taps.gpu.is_some_and(|on| ptr::eq(on, gpu)) {
            self.hand_over();
        }
        held.end()?;
        self.hand_over();
        Ok(())
    }
}

/// Passes of up to this many tokens run untracked, through graphs and with the crew awake: a single
/// token's, and a step's with its drafts.
const UNTRACKED_TOKENS: usize = STEP_TOKENS;

/// GPU memory the buffers of a pass of `tokens` take beyond the weights on the GPU that runs the blocks
/// and the sequence's keys: what a layer holds in attention or in its experts, whichever takes more.
fn pass_bytes(config: &Config, tokens: usize) -> Bytes {
    let (a, m) = (&config.attention, &config.moe);
    let heads = a.heads * a.head_dim;
    // The streams, the last sublayer's output, the collapsed row and attention's output.
    let rows = (config.hyper.copies + 3) * config.dim + 2 * COEFFICIENTS;
    // The rotations, the low-rank query, the queries, the key, its list, the heads' outputs and
    // the output matrices' rows.
    let listed = a.window + config.indexer.top_k;
    let attention = a.rope_dim + a.q_rank + 2 * heads + a.head_dim + listed + 1;
    let output = a.out_groups * a.out_rank + heads / a.out_groups + a.out_rank;
    // An int8 row takes under two bytes a value, and the output matrix's input is the widest.
    let int8 = 2 * a.out_groups * a.out_rank;
    let attention = size_of::<f32>() * (attention + output) + int8;
    // The experts' input in int8 and the picks; in rows, all picks have room beside the sums of those elsewhere.
    let picks = |in_stq| experts::token_bytes(config.dim, m.hidden, m.used, in_stq);
    let in_rows = picks(false) + size_of::<f32>() * config.dim;
    let experts = int8_row_bytes(config.dim) + picks(m.in_stq).max(in_rows);
    let per_token = size_of::<f32>() * rows + attention.max(experts) + config.dense_in_tiles;
    let parts = a.heads * listed.div_ceil(PART_KEYS) * (a.head_dim + 2) * size_of::<f32>();
    let parts = (tokens * parts).min(PARTS_BYTES.max(parts));
    // The sequence's and its marks'.
    let slots = (1 + MARKS) * window_slots(a.window);
    let windows = slots * config.layers.len() * a.head_dim * size_of::<f32>();
    Bytes(tokens * per_token + parts + windows)
}

/// Tokens whose keys the first GPU keeps room for at the least, also beside short passes.
const LEAST_KEPT: usize = 4096;

/// How long passes of at most `most` tokens, and of no more than the context, are on the GPU that runs the blocks.
fn lengths(
    config: &Config,
    most: usize,
) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
    let pass = |tokens| pass_bytes(config, tokens);
    let [most, least] = [most, LEAST_KEPT].map(|tokens| tokens.min(config.context));
    Lengths::new(most, least, pass, |held| key_bytes(config, held))
}

/// The GPU memory that a pass of `most` tokens of the model `config` describes and its sequence take.
pub(crate) fn room(config: &Config, most: TokenCount) -> Bytes {
    lengths(config, most.0 as usize).room()
}

/// The most tokens a pass through the model's blocks takes, as the server runs it.
// TODO: longer where the card has room: 23,303 tokens 4% sooner in two than in three, short prompts 1.6% later by that room (A40).
pub const PASS: TokenCount = TokenCount(8192);

/// One layer: the engram's lookup where the layer has one, then attention and the experts, each
/// between hyper-connections.
#[derive(Debug)]
struct Block<'a> {
    layer: usize,
    engram: Option<Engram<'a>>,
    attention_hyper: HyperConnection<'a>,
    attention_norm: Vec<f32>,
    attention: Attention<'a>,
    moe_hyper: HyperConnection<'a>,
    moe_norm: Vec<f32>,
    moe: Moe<'a>,
}

impl<'a> Block<'a> {
    /// Layer `layer`, its weights still in the model's file, with the engram `ngrams` hashes for
    /// where the layer has one.
    fn load(
        loader: &Loader<'a>,
        layer: usize,
        ngrams: Option<&NgramHash>,
    ) -> Result<Self, LoadError> {
        let (attention_norm, moe_norm) = loader.norms(layer)?;
        Ok(Self {
            layer,
            engram: match ngrams {
                Some(ngrams) => loader.engram(layer, ngrams)?,
                None => None,
            },
            attention_hyper: loader.hyper(layer, Sublayer::Attention)?,
            attention_norm,
            attention: loader.attention(layer)?,
            moe_hyper: loader.hyper(layer, Sublayer::FeedForward)?,
            moe_norm,
            moe: loader.moe(layer)?,
        })
    }

    /// Copies the layer's mixers that the file holds in another type than f32 to `gpu` in f32.
    fn mixers_on(&mut self, gpu: &'a Gpu) -> Result<(), GpuError> {
        self.attention_hyper.floats_on(gpu)?;
        self.moe_hyper.floats_on(gpu)
    }

    /// The matrices the layer multiplies every token with.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let engram = self.engram.as_mut().map(Engram::weights_mut);
        let hypers = [
            self.attention_hyper.weights_mut(),
            self.moe_hyper.weights_mut(),
        ];
        (engram.into_iter().chain(hypers))
            .chain(self.attention.weights_mut())
            .chain(self.moe.weights_mut())
    }
}

/// What a sequence holds between its passes.
#[derive(Debug)]
pub struct Remembered {
    memory: Memory,
    lookback: Lookback,
}

impl Parts for Remembered {
    type Notes = Lookback;

    const BACK: usize = STEP;

    fn notes(&self) -> &Lookback {
        &self.lookback
    }

    fn notes_mut(&mut self) -> &mut Lookback {
        &mut self.lookback
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        self.memory.walk(next, walk)
    }
}

/// A conversation's tokens as the model keeps them.
pub type Sequence = sequence::Sequence<Remembered>;

/// A sequence in host memory, with its marks.
pub type Saved = sequence::Saved<Lookback>;

impl<'a> Model<'a> {
    /// The model in `files`, which `config` describes, alone on `gpus`, its experts placed by
    /// `profile`, as [`Model::load_among`].
    ///
    /// # Errors
    ///
    /// As [`Model::load_among`].
    pub fn load(
        files: &'a ModelFiles,
        config: Config,
        gpus: &'a [Gpu],
        pass: TokenCount,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let settings = Settings {
            profile,
            ..Settings::default()
        };
        let places = Places::new(gpus, settings)?;
        Self::load_among(files, None, config, pass, places)
    }

    /// The model in `files`, which `config` describes, changed by `loras`: the weights it multiplies on
    /// the first of `places`' GPUs where it has a kernel for them, and its experts among `places`,
    /// which it places with those of every network that joined them before. A pass through the blocks
    /// takes at most `pass` tokens, and the first GPU keeps room for one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault, or when the weights cannot be read to their
    /// places.
    pub fn load_among(
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        config: Config,
        pass: TokenCount,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        mixes_for_sublayers(files)?;
        let gpu = places.layers_on();
        let kernels = gpu.map(|gpu| Kernels::for_model(gpu, &config));
        let kernels = kernels.transpose()?;
        let loader = Loader::new(files, config.clone()).with_loras(loras);
        let ngrams = loader.ngram_hash()?;
        let mut blocks = (0..config.layers.len())
            .map(|layer| Block::load(&loader, layer, ngrams.as_ref()))
            .collect::<Result<Vec<_>, LoadError>>()?;
        if !files.stays_unread() {
            let engrams = blocks.iter_mut().filter_map(|block| block.engram.as_mut());
            lookup::begin(files, engrams.map(Engram::table_mut));
        }
        for block in &mut blocks {
            places.join(files, block.layer, &mut block.moe, config.runs(block.layer));
        }
        let (norm, mut head) = loader.head()?;
        let mut plan = Plan::new(files);
        let embedding = plan.memory(loader.embedding()?);
        loader.check_loras()?;
        let engrams = blocks.iter().filter_map(|block| block.engram.as_ref());
        let looked_up = engrams.map(Engram::width).max().unwrap_or(0);
        // The weights every token needs take their GPU memory before the experts measure theirs.
        if let Some(gpu) = gpu {
            let routers = blocks.iter_mut().map(|block| block.moe.router_mut());
            place_routers(files, gpu, routers, Cut::Rows)?;
            for block in &mut blocks {
                block.mixers_on(gpu)?;
            }
        }
        let dense = iter::once(&mut head).chain(blocks.iter_mut().flat_map(Block::weights_mut));
        let dense = plan_weights(&mut plan, gpu, dense, Cut::Rows)?;
        let pass = (pass.0 as usize).min(config.context).max(1);
        let runs = gpu.map(|gpu| {
            let lengths = lengths(&config, pass);
            Blocks {
                gpu,
                pass,
                dim: config.dim,
                looked_up,
                room: lengths.room(),
                unused: lengths.unused(1, LENT_AHEAD),
                foresees: false,
            }
        });
        let placing = places.place(files, &mut plan, runs)?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        let Weights::Host(embedding) = read.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        let on_gpu = kernels
            .map(|kernels| OnGpu::new(kernels, &blocks, &norm, config.norm_eps))
            .transpose()?;
        if !files.stays_unread() {
            let engrams = blocks.iter_mut().filter_map(|block| block.engram.as_mut());
            lookup::settle(files, engrams.map(Engram::table_mut));
        }
        Ok(Self {
            config,
            embedding,
            blocks,
            norm,
            head,
            ngrams,
            on_gpu,
            pass,
            places,
        })
    }

    /// Where its routed experts lie, and those of the networks beside it.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        &self.places
    }

    /// The tables its engrams look rows up in, where it has some.
    #[must_use]
    pub fn lookups(&self) -> Option<Lookups<'_>> {
        let engrams = self.blocks.iter().filter_map(|block| block.engram.as_ref());
        Some(Lookups {
            hash: self.ngrams.as_ref()?,
            tables: engrams.map(Engram::table).collect(),
        })
    }

    /// The rows of its layers in a profile.
    fn rows(&self) -> Range<usize> {
        0..self.blocks.len()
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let held = Remembered {
            memory: Memory::new(&self.config),
            lookback: Lookback::default(),
        };
        Sequence::new(held, self.context()).on(self.gpu())
    }

    /// Lends the experts what a step of a new conversation leaves of the memory of the GPU that runs the
    /// blocks, filled with copies of the hottest; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn fill_unused(&self) -> Result<ExpertCount, GpuError> {
        let Some((gpu, lengths)) = self.gpu().zip(self.lengths()) else {
            return Ok(ExpertCount(0));
        };
        let mut sequence = self.sequence();
        let lending = Lending {
            room: None,
            unused: &mut |beside| lengths.free_beside(gpu, &mut sequence, beside),
        };
        self.places.fill_unused(lending)
    }

    /// The most tokens a sequence holds, prompt and answer together: the model's context, or as many
    /// as the GPU that runs the blocks has room for the keys of beside a pass of one.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        let most = self.config.context;
        let most = self.lengths().map_or(most, |lengths| lengths.context(most));
        TokenCount::of(most)
    }

    /// Takes `sequence` back to `to` inside its last pass, as [`sequence::Sequence::cut`] does, and
    /// gives whether it stands there, the sequence left as it is when it does not.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the keys back; the sequence is then of no use.
    pub fn cut(&self, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        let Some(kept) = sequence.cut(self.gpu(), to)? else {
            return Ok(to == sequence.next());
        };
        if let Some(ngrams) = &self.ngrams {
            ngrams.follow(&kept, &mut sequence.parts_mut().lookback);
        }
        Ok(true)
    }

    /// The sequence `saved` holds, its keys on the GPU that runs the blocks where one does; `saved`
    /// stays its copy in host memory.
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

    /// GPU memory lacking for `sequence` to read the positions `reads`, none on the host, once the
    /// experts gave back what they were lent of it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    pub fn lacks(
        &self,
        sequence: &mut Sequence,
        reads: &Range<Position>,
    ) -> Result<Bytes, GpuError> {
        let Some((gpu, lengths)) = self.gpu().zip(self.lengths()) else {
            return Ok(Bytes(0));
        };
        let left = (reads.end.0 - reads.start.0) as usize;
        let next = lengths.even(reads.start.0 as usize, left);
        lengths.lacks((gpu, &self.places), sequence, reads, next)
    }

    /// What its passes of a few tokens captured, where a GPU runs them.
    pub(crate) fn captured(&self) -> Option<&Graphs> {
        self.on_gpu.as_ref().map(|on_gpu| &on_gpu.graphs)
    }

    /// The GPU that runs the blocks, when one does.
    pub(crate) fn gpu(&self) -> Option<&Gpu> {
        self.on_gpu.as_ref().map(|on_gpu| on_gpu.kernels.gpu)
    }

    /// How long its passes are on the GPU that runs the blocks, when one does.
    fn lengths(&self) -> Option<Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes>> {
        let on_gpu = self.on_gpu.as_ref()?;
        Some(lengths(&self.config, self.pass).within(on_gpu.room))
    }

    /// The tokens of the next pass of `sequence`, `left` to feed: on a GPU, an even share among the fewest passes that
    /// fit beside the keys they leave.
    fn next_pass(&self, sequence: &Sequence, left: usize) -> usize {
        let tokens = match self.gpu().zip(self.lengths()) {
            Some((gpu, lengths)) => (lengths.next_pass((gpu, &self.places), sequence, left))
                .expect("the GPU tells its memory"),
            None => self.pass.min(left),
        };
        assert!(tokens > 0, "the sequence fits the model's context");
        tokens
    }

    /// How many tokens the model knows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.head.rows()
    }

    /// Runs `tokens` through the blocks on the host, `ahead` more of the prompt after them, into
    /// `tapping`; gives what the head reads of the `rows` tokens, and their logits, once the prompt is
    /// read.
    fn run(
        &self,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Result<Read, GpuError> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = self.embedded(sequence.entering(tokens));
        let mut pre = first_alone(tokens.len(), copies);
        let mut handoff = Handoff::new(tokens.len());
        let start = sequence.next();
        let mut held = (self.places).pass(None, self.rows(), tokens.len(), None)?;
        held.show(Pictured::among(tokens, self.config.picture));
        for block in &self.blocks {
            if let Some(engram) = &block.engram {
                probes::ngrams_start(block.layer, tokens.len());
                engram.apply(hashes.expect("a model with an engram hashes"), &mut stream);
                probes::ngrams_done(block.layer);
            }
            if let Some(tap) = tapping.of(block.layer) {
                tapping.take(tap, &stream, copies, dim);
            }
            pre = block.forward(
                &mut stream,
                &pre,
                start,
                &mut sequence.parts_mut().memory,
                &mut handoff,
                &self.config,
                &mut held,
            );
            if let Some(tap) = tapping.picks_of(block.layer) {
                tapping.take_picks(tap, handoff.picks());
            }
        }
        tapping.hand_over();
        if ahead > 0 {
            return Ok(Read::default());
        }
        probes::head_start();
        let first = rows.first(tokens.len());
        let stream = &stream[first * copies * dim..];
        let pre = &pre[first * copies..];
        let normed = collapsed(stream, pre, copies, &self.norm, self.config.norm_eps);
        self.read(normed, None)
    }

    /// Readies the GPU of `on_gpu`, the experts and `sequence` for a pass of `tokens` that gives the
    /// logits of the `rows` tokens.
    fn begin_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
    ) -> Result<Held<'_, 'a>, GpuError> {
        let gpu = on_gpu.kernels.gpu;
        if tokens.len() > UNTRACKED_TOKENS {
            gpu.free_spare();
        }
        let lengths = self.lengths().expect("the GPU's lengths");
        let lending = Lending {
            room: sequence.stays(tokens.len()),
            unused: &mut |beside| lengths.free_beside(gpu, sequence, beside),
        };
        let mut held = (self.places).pass(Some(gpu), self.rows(), tokens.len(), Some(lending))?;
        held.show(Pictured::among(tokens, self.config.picture));
        sequence.begin(Some(gpu), tokens, rows == Rows::Each)?;
        Ok(held)
    }

    /// [`Model::run`] with the streams on the GPU of `on_gpu`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's tokens and what it hands out"
    )]
    fn run_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping<'a, '_>,
    ) -> Result<Read, GpuError> {
        let gpu = on_gpu.kernels.gpu;
        let mut held = self.begin_on_gpu(on_gpu, tokens, sequence, rows)?;
        let start = sequence.next();
        let streams = self.streams_on_gpu(&on_gpu.kernels, sequence.entering(tokens))?;
        let last = Pending {
            output: None,
            coefficients: gpu.upload(&first_alone(tokens.len(), COEFFICIENTS))?,
        };
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (tokens.len() <= UNTRACKED_TOKENS).then(|| unsafe { gpu.untracked() });
        let lookups = self.blocks.iter().map(|block| {
            let engram = block.engram.as_ref()?;
            Some(engram.lookup(hashes.expect("a model with an engram hashes")))
        });
        let mut looked_up = LookedUp::new(gpu, held.lane(), lookups);
        let keeps: Vec<Keeps> = (self.config.layers.iter())
            .map(|layer| keeps(&self.config, layer))
            .collect();
        let reaches = reach::reaches(&keeps, rows, tokens.len(), ahead);
        let captures = Self::captures(gpu, tokens.len(), &reaches, tapping);
        let mut graphs = captures.then(|| on_gpu.graphs.of(tokens.len()));
        let mut pass = Pass {
            model: self,
            on_gpu,
            reaches,
            tokens: tokens.len(),
            kept: tokens.len(),
            start,
            memory: &mut sequence.parts_mut().memory,
            tapping,
            streams,
            last,
            handoff: GpuHandoff::new(tokens.len()),
        };
        let graphs = graphs.as_deref_mut();
        pass::run(gpu, &mut pass, &mut looked_up, &mut held, graphs)?;
        if ahead > 0 {
            tapping.end(held, gpu)?;
            return Ok(Read::default());
        }
        probes::head_start();
        // The head runs while the host takes in the last picks and the reader what is tapped.
        let first = rows.first(pass.kept);
        let normed = self.collapse_on_gpu(on_gpu, &pass.last, &mut pass.streams, first)?;
        let queued = self.head_on_gpu(&on_gpu.kernels.rows, &normed, tapping.taps.needs)?;
        tapping.end(held, gpu)?;
        self.read(queued.normed.values()?, queued.logits)
    }

    /// Queues the copies of the rows `normed` to the host and, with the head on the GPU of
    /// `kernels`, of their logits as far as `needs` says.
    fn head_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        normed: &Slice<f32>,
        needs: Needs,
    ) -> Result<Queued<'g>, GpuError> {
        let gpu = kernels.gpu;
        let rows = normed.len() / self.config.dim;
        let logits = || {
            let logits = self.head.apply_on_gpu(gpu, normed)?;
            kernels.queue_logits(&logits, rows, needs)
        };
        Ok(Queued {
            logits: self.head.is_on(gpu).then(logits).transpose()?,
            normed: gpu.queue_download(normed)?,
        })
    }

    /// The rows `normed` of a pass and their logits: those `queued`, or else multiplied here.
    fn read(&self, normed: Vec<f32>, queued: Option<QueuedLogits>) -> Result<Read, GpuError> {
        let logits = if let Some(queued) = queued {
            queued.read()?
        } else {
            let mut logits = vec![0.0; normed.len() / self.config.dim * self.vocab()];
            self.head.apply(&normed, &mut logits);
            let rows = logits.chunks_exact(self.vocab());
            rows.map(|row| Logits::All(row.to_vec())).collect()
        };
        Ok(Read { normed, logits })
    }

    /// The rows of `streams` from token `first` on, `last` added to them, collapsed and normalized
    /// for the head on the GPU of `on_gpu`.
    fn collapse_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        last: &Pending,
        streams: &mut Slice<f32>,
        first: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let kernels = &on_gpu.kernels;
        let (output, c) = (last.output.as_deref(), &last.coefficients);
        let x = expand_and_collapse(kernels, output, streams, c, &on_gpu.norm, on_gpu.eps)?;
        match first {
            0 => Ok(x),
            _ => kernels.gpu.suffix(&x, first * self.config.dim),
        }
    }

    /// Whether a pass of `tokens` tokens on `gpu` that run through the blocks as `reaches` says
    /// captures each block's work up to its routes into a graph.
    fn captures(gpu: &Gpu, tokens: usize, reaches: &[Reach], tapping: &Tapping) -> bool {
        // Picks are read between two blocks, where the next block's capture has replaced them; a
        // block's capture runs every token of the pass, so each block must reach them all.
        tokens <= UNTRACKED_TOKENS
            && reaches.iter().all(|reach| reach.experts == tokens)
            && tapping.picks_none()
            && gpu.captures()
    }

    /// On the GPU of `kernels`, the row that each of `tokens` enters as in each copy of its stream.
    fn streams_on_gpu(&self, kernels: &Kernels, tokens: Entering) -> Result<Buffer<f32>, GpuError> {
        let copies = self.config.hyper.copies;
        lookup::streams_on_gpu(&kernels.rows, &self.embedding.matrix(), tokens, copies)
    }

    /// The row that each of `tokens` enters as, in each copy of its stream.
    fn embedded(&self, tokens: Entering) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let rows = self.embeddings(tokens);
        let mut stream = vec![0.0; rows.len() * copies];
        for (row, copies) in rows
            .chunks_exact(dim)
            .zip(stream.chunks_exact_mut(copies * dim))
        {
            for copy in copies.chunks_exact_mut(dim) {
                copy.copy_from_slice(row);
            }
        }
        stream
    }

    /// The row that each of `tokens` enters as, one after another.
    fn embeddings(&self, tokens: Entering) -> Vec<f32> {
        lookup::embeddings(&self.embedding.matrix(), tokens)
    }

    /// Feeds `tokens` to `sequence` and gives the logits of the token after the last of them.
    ///
    /// # Panics
    ///
    /// When `tokens` is empty, a token is outside the vocabulary, `sequence` is not of this model,
    /// or the tokens take it past [`Model::context`].
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        (self.forward_for(tokens, sequence, Needs::All)).into_all()
    }

    /// [`Model::forward`], the logits as far as `needs` says.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_for(&self, tokens: &[TokenId], sequence: &mut Sequence, needs: Needs) -> Logits {
        let taps = Taps {
            needs,
            ..Taps::default()
        };
        let mut tapped = self.forward_tapped(tokens, sequence, Rows::Last, taps, &mut |_| ());
        tapped.logits.pop().expect("those after the last token")
    }

    /// Feeds `tokens` to `sequence` and gives the logits after each of them, a row of
    /// [`Model::vocab`] values a token.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_each(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        let tapped =
            self.forward_tapped(tokens, sequence, Rows::Each, Taps::default(), &mut |_| ());
        (tapped.logits.iter().flat_map(Logits::all).copied()).collect()
    }

    /// Feeds `tokens` to `sequence` and gives the logits after the `rows` tokens, and what `taps`
    /// take; `reader` takes the tapped layers' inputs, pass by pass.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`], and when `taps` take more tokens than `tokens`, or a layer the model
    /// lacks or one that runs only the last tokens of a pass.
    pub fn forward_tapped(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        taps: Taps,
        reader: &mut Reader,
    ) -> Tapped {
        assert!(!tokens.is_empty(), "a chunk holds a token");
        assert!(taps.tokens <= tokens.len(), "taps of the chunk's tokens");
        probes::forward_start(tokens.len(), sequence.next());
        let mut passes = |sequence: &mut Sequence| {
            let (mut read, mut picks) = (Read::default(), Vec::new());
            let mut rest = tokens;
            while !rest.is_empty() {
                let (pass, after) = rest.split_at(self.next_pass(sequence, rest.len()));
                let taken = taps.tokens.saturating_sub(after.len()).min(pass.len());
                let mut tapping = Tapping::new(taps, taken, &mut *reader);
                match rows {
                    Rows::Last => {
                        read = self.pass(pass, sequence, after.len(), rows, &mut tapping);
                    }
                    Rows::Each => {
                        // Every block runs each token whose row the head reads.
                        let each = self.pass(pass, sequence, 0, rows, &mut tapping);
                        let rows = each.normed.len() / self.config.dim;
                        assert_eq!(rows, pass.len(), "a row a token");
                        read.append(each);
                    }
                }
                if !tapping.is_empty() {
                    picks.extend(tapping.token_picks());
                }
                rest = after;
            }
            (read, picks)
        };
        let engrams: Vec<&Engram> = self
            .blocks
            .iter()
            .filter_map(|b| b.engram.as_ref())
            .collect();
        let (Read { normed, logits }, picks) = match &self.ngrams {
            Some(ngrams) if engrams.iter().any(|engram| engram.on_disk()) => {
                let hashes = ngrams.hash(tokens, &mut sequence.parts().lookback.clone());
                let lookups: Vec<_> = engrams.iter().map(|e| e.lookup(&hashes)).collect();
                lookup::reading_ahead(&lookups, || passes(sequence))
            }
            _ => passes(sequence),
        };
        probes::head_done();
        probes::forward_done(tokens.len());
        Tapped {
            logits,
            normed,
            picks,
        }
    }

    /// The keys a draft reads at `layer` after the last token `sequence` holds: the layer's
    /// window, oldest first, then the compressed keys the layer reads at `picks`, as stored.
    ///
    /// # Panics
    ///
    /// When `sequence` holds no token or is not of this model, the model lacks `layer`, a pick is
    /// past the compressed keys, or the GPU cannot hand the keys over.
    #[must_use]
    pub fn keys_read(&self, sequence: &Sequence, layer: usize, picks: &[usize]) -> Vec<f32> {
        let block = (self.blocks.iter().find(|block| block.layer == layer)).expect("the layer");
        let last = Position(sequence.next().0.checked_sub(1).expect("a token held"));
        let memory = &sequence.parts().memory;
        let kernels = self.on_gpu.as_ref().map(|on_gpu| &on_gpu.kernels.rows);
        (block.attention.context(memory, last, picks, kernels)).expect("the GPU's keys")
    }

    /// Feeds `tokens` to `sequence` in one pass through the blocks, `ahead` more of the prompt
    /// after them, into `tapping`; gives what the head reads of the `rows` tokens, and their logits,
    /// once the prompt is read.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping<'a, '_>,
    ) -> Read {
        let mut lookback = sequence.parts().lookback.clone();
        let hashes = (self.ngrams.as_ref()).map(|ngrams| ngrams.hash(tokens, &mut lookback));
        let hashes = hashes.as_ref();
        let read = if let Some(on_gpu) = &self.on_gpu {
            (self.run_on_gpu(on_gpu, tokens, hashes, sequence, ahead, rows, tapping))
                .expect("the GPU runs the blocks")
        } else {
            (sequence.begin(None, tokens, rows == Rows::Each)).expect("the host holds the keys");
            (self.run(tokens, hashes, sequence, ahead, rows, tapping)).expect("no GPU has a part")
        };
        let fed = u32::try_from(tokens.len()).expect("passes fit in u32");
        sequence.parts_mut().lookback = lookback;
        sequence.read_to(Position(sequence.next().0 + fed));
        read
    }
}

impl<'a> Block<'a> {
    /// Runs the tokens of `stream` through attention, its copies collapsed by `pre`, then through
    /// the experts; gives the weights that collapse the copies for the next block.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's work and where its experts lie"
    )]
    fn forward(
        &self,
        stream: &mut [f32],
        pre: &[f32],
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
        config: &Config,
        held: &mut Held<'_, 'a>,
    ) -> Vec<f32> {
        let attend = |x: &[f32], out: &mut [f32]| {
            self.attention.forward(x, start, memory, handoff, out);
        };
        self.around(stream, pre, config, attend, held)
    }

    /// Runs the tokens of `stream` through `attend`, its copies collapsed by `pre`, then through
    /// the experts where `held` has them; gives the weights that collapse the copies for the next
    /// block.
    fn around(
        &self,
        stream: &mut [f32],
        pre: &[f32],
        config: &Config,
        attend: impl FnOnce(&[f32], &mut [f32]),
        held: &mut Held<'_, 'a>,
    ) -> Vec<f32> {
        let (copies, eps) = (config.hyper.copies, config.norm_eps);
        let tokens = stream.len() / (copies * config.dim);
        probes::mixer_start(c"attention", self.layer, tokens);
        let attention_mixes = self.attention_hyper.mix(stream);
        let x = collapsed(stream, pre, copies, &self.attention_norm, eps);
        let mut out = vec![0.0; x.len()];
        attend(&x, &mut out);
        expand(&attention_mixes, &out, stream);
        probes::mixer_done(self.layer);
        probes::moe_start(self.layer, tokens);
        let moe_mixes = self.moe_hyper.mix(stream);
        // The experts read the copies as attention's coefficients collapse them.
        let x = collapsed(stream, &pres(&attention_mixes), copies, &self.moe_norm, eps);
        let ran = held.apply(&self.moe, &x, &x, &mut out);
        ran.expect("the places run the experts");
        expand(&moe_mixes, &out, stream);
        probes::moe_done(self.layer);
        pres(&moe_mixes)
    }
}

/// A block's work queued up to its routes, and what the rest of the block reads of it.
struct Started<'g> {
    /// The experts' input.
    x: TokenFloats,
    /// The coefficients of the experts' hyper-connection.
    mixes: Buffer<f32>,
    experts: Early<'g>,
}

impl<'a> Block<'a> {
    /// [`Block::forward`] with `streams` on the GPU of `on_gpu`, after `output` of the block before
    /// is added to them by its `coefficients`, as far as it goes before its routes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's state and the pass's"
    )]
    fn start_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        streams: &mut Slice<f32>,
        output: Option<&Slice<f32>>,
        coefficients: &Slice<f32>,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
        held: &Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let (kernels, vectors) = (&on_gpu.kernels, &on_gpu.attention[self.layer]);
        let attend = |x: Tokens| {
            (self.attention).forward_on_gpu(kernels, vectors, x, start, memory, handoff)
        };
        self.start_around(on_gpu, streams, output, coefficients, attend, held)
    }

    /// [`Block::around`] with `streams` on the GPU of `on_gpu`, after `output` of the block before
    /// is added to them by its `coefficients`, as far as it goes before its routes.
    fn start_around(
        &self,
        on_gpu: &OnGpu<'a>,
        streams: &mut Slice<f32>,
        output: Option<&Slice<f32>>,
        coefficients: &Slice<f32>,
        attend: impl FnOnce(Tokens) -> Result<Buffer<f32>, GpuError>,
        held: &Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let attended = self.attend_around(on_gpu, streams, output, coefficients, attend)?;
        let (kernels, [_, weight]) = (&on_gpu.kernels, &on_gpu.norms[self.layer]);
        let tokens = streams.len() / (COPIES * weight.len());
        probes::moe_start(self.layer, tokens);
        // The experts read the copies as attention's coefficients collapse them.
        let step = Step {
            kernels,
            coefficients: &attended.coefficients,
            weight,
            eps: on_gpu.eps,
        };
        let output = attended.output.as_deref();
        let rounded = self.moe.reads_int8(kernels.gpu, tokens);
        // TODO: pick on the card by Held::start_picks, as the other models do.
        let start = |x: &TokenFloats| held.start(&self.moe, x.tokens(), x.tokens());
        let (x, mixes, experts) =
            step.mix_beside(output, streams, &self.moe_hyper, rounded, start)?;
        Ok(Started { x, mixes, experts })
    }

    /// Runs the tokens of `streams` through `attend` on the GPU of `on_gpu`, after `output` of the
    /// block before is added to them by its `coefficients`; gives its output and coefficients.
    fn attend_around(
        &self,
        on_gpu: &OnGpu<'a>,
        streams: &mut Slice<f32>,
        output: Option<&Slice<f32>>,
        coefficients: &Slice<f32>,
        attend: impl FnOnce(Tokens) -> Result<Buffer<f32>, GpuError>,
    ) -> Result<Pending, GpuError> {
        let (kernels, [weight, _]) = (&on_gpu.kernels, &on_gpu.norms[self.layer]);
        let hyper = &self.attention_hyper;
        // Attention's lane takes in its hyper-connection's mix, as on the host.
        let tokens = streams.len() / (COPIES * weight.len());
        probes::mixer_start(c"attention", self.layer, tokens);
        let step = Step {
            kernels,
            coefficients,
            weight,
            eps: on_gpu.eps,
        };
        let rounded = self.attention.reads_int8(kernels.gpu, tokens);
        let (_, coefficients, output) =
            step.mix_beside(output, streams, hyper, rounded, |x| attend(x.tokens()))?;
        probes::mixer_done(self.layer);
        Ok(Pending {
            output: Some(output),
            coefficients,
        })
    }

    /// The rest of the block after `started`, once its routes are back; gives the experts' output
    /// and coefficients.
    fn finish_on_gpu(
        &self,
        started: Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<Pending, GpuError> {
        let Started { x, mixes, experts } = started;
        let output = held.finish(&self.moe, x.tokens(), experts)?;
        probes::moe_done(self.layer);
        Ok(Pending {
            output: Some(output),
            coefficients: mixes,
        })
    }
}

/// A pass through the blocks of `model` on the GPU of `on_gpu`.
struct Pass<'p, 'a, 't> {
    model: &'p Model<'a>,
    on_gpu: &'p OnGpu<'a>,
    tokens: usize,
    /// By block, how many of them run through it.
    reaches: Vec<Reach>,
    /// The last tokens of the pass that still run.
    kept: usize,
    /// Where the pass starts.
    start: Position,
    memory: &'p mut Memory,
    tapping: &'p mut Tapping<'a, 't>,
    /// The kept tokens' streams, and what the block before has still to add to them.
    streams: Buffer<f32>,
    last: Pending,
    handoff: GpuHandoff,
}

impl Pass<'_, '_, '_> {
    /// Leaves out all but the last `tokens` tokens of those kept.
    fn keep_last(&mut self, tokens: usize) -> Result<(), GpuError> {
        let (gpu, dim) = (self.on_gpu.kernels.gpu, self.model.config.dim);
        let skip = self.kept - tokens;
        self.streams = gpu.suffix(&self.streams, skip * COPIES * dim)?;
        self.last.skip(gpu, skip, dim)?;
        self.handoff.keep_last(gpu, tokens)?;
        self.kept = tokens;
        Ok(())
    }

    /// The position of the first token kept.
    fn first(&self) -> Position {
        let skipped = u32::try_from(self.tokens - self.kept).expect("passes fit in u32");
        Position(self.start.0 + skipped)
    }

    /// Takes the tap of the picks of `layer`, whose attention is queued.
    fn take_picks(&mut self, layer: usize) -> Result<(), GpuError> {
        if let Some(tap) = self.tapping.picks_of(self.model.blocks[layer].layer) {
            let picks = self.handoff.picks(self.on_gpu.kernels.gpu)?;
            self.tapping.take_picks(tap, &picks);
        }
        Ok(())
    }
}

// TODO: tell the next layer's likely experts by `Layers::foresee`, once its picks are made on the card.
impl<'a> Layers<'a> for Pass<'_, 'a, '_> {
    type Started = Started<'a>;

    fn count(&self) -> usize {
        self.model.blocks.len()
    }

    fn moe(&self, layer: usize) -> &Moe<'a> {
        &self.model.blocks[layer].moe
    }

    fn reach(&self, layer: usize) -> Reach {
        self.reaches[layer]
    }

    /// Each sublayer runs beside the mix of its streams.
    fn within_a_fork(&self) -> bool {
        true
    }

    /// Leaves out the tokens that do not run through `layer`, and takes its taps and its engram's
    /// step on the streams of the others.
    fn ready(&mut self, layer: usize, looked_up: &mut LookedUp) -> Result<(), GpuError> {
        let (model, on_gpu) = (self.model, self.on_gpu);
        let (kernels, eps, [norm, _]) = (&on_gpu.kernels, on_gpu.eps, &on_gpu.norms[layer]);
        let block = &model.blocks[layer];
        let tokens = self.reaches[layer].tokens;
        if tokens < self.kept {
            self.keep_last(tokens)?;
        }
        if let Some(engram) = &block.engram {
            probes::ngrams_start(block.layer, self.tokens);
            self.last.add(kernels, &mut self.streams, norm, eps)?;
            let rows = looked_up.take(layer).expect("rows for each engram");
            engram.apply_on_gpu(&kernels.rows, &rows, None, &mut self.streams)?;
            probes::ngrams_done(block.layer);
        }
        if let Some(tap) = self.tapping.of(block.layer) {
            self.last.add(kernels, &mut self.streams, norm, eps)?;
            (self.tapping).take_on_gpu(kernels, tap, &self.streams, model.config.dim)?;
        }
        Ok(())
    }

    fn start(
        &mut self,
        layer: usize,
        after: Option<&Started<'a>>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let block = &self.model.blocks[layer];
        // An engram's step and a tap add the output to the streams ahead of their block.
        let added = || block.engram.is_some() || self.tapping.of(block.layer).is_some();
        let (output, coefficients) = match after {
            Some(after) if added() => (None, &after.mixes),
            Some(after) => {
                let output = after.experts.output();
                let output = output.expect("the shared expert of a few tokens");
                (Some(&**output), &after.mixes)
            }
            None => (self.last.output.as_deref(), &self.last.coefficients),
        };
        let start = self.first();
        block.start_on_gpu(
            self.on_gpu,
            &mut self.streams,
            output,
            coefficients,
            start,
            self.memory,
            &mut self.handoff,
            held,
        )
    }

    fn finish(
        &mut self,
        layer: usize,
        started: Started<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        self.last = self.model.blocks[layer].finish_on_gpu(started, held)?;
        self.take_picks(layer)
    }

    fn keep(&mut self, layer: usize) -> Result<(), GpuError> {
        let (block, on_gpu, start) = (&self.model.blocks[layer], self.on_gpu, self.first());
        let (kernels, vectors) = (&on_gpu.kernels, &on_gpu.attention[block.layer]);
        let (memory, handoff) = (&mut *self.memory, &mut self.handoff);
        let attend = |x: Tokens| {
            (block.attention).forward_on_gpu(kernels, vectors, x, start, memory, handoff)
        };
        let (output, coefficients) = (self.last.output.as_deref(), &self.last.coefficients);
        block.attend_around(on_gpu, &mut self.streams, output, coefficients, attend)?;
        self.take_picks(layer)
    }
}

impl Family for Config {
    fn runs(&self, layer: usize) -> Runs {
        let keeps: Vec<Keeps> = self.layers.iter().map(|layer| keeps(self, layer)).collect();
        Runs::of(&keeps, reach::Rows::Last, layer)
    }
}

/// What `layer` leaves for later tokens: one that compresses keeps every token's keys, and a lookup
/// is of every token; the others read a window of keys.
fn keeps(config: &Config, layer: &config::Layer) -> Keeps {
    let compresses = matches!(
        layer.attention,
        config::Attention::Compressed {
            compresses: true,
            ..
        }
    );
    if compresses || layer.engram {
        Keeps::All
    } else {
        Keeps::Window(config.attention.window)
    }
}

/// Weights for `tokens` tokens, `stride` a token, that read the first copy alone, as the first
/// attention does.
fn first_alone(tokens: usize, stride: usize) -> Vec<f32> {
    let mut weights = vec![0.0; tokens * stride];
    weights
        .iter_mut()
        .step_by(stride)
        .for_each(|weight| *weight = 1.0);
    weights
}

/// What the head reads of a pass, on its way to the host, as are the logits it gives on the GPU.
struct Queued<'g> {
    normed: Download<'g, f32>,
    logits: Option<QueuedLogits<'g>>,
}

/// What the head reads of a pass and gives for it.
#[derive(Debug, Default)]
struct Read {
    /// Rows collapsed and normalized.
    normed: Vec<f32>,
    /// The logits of each, once every token of the prompt is run.
    logits: Vec<Logits>,
}

impl Read {
    /// Puts the rows of the pass after behind its own.
    fn append(&mut self, after: Read) {
        if self.normed.is_empty() {
            *self = after;
        } else {
            self.normed.extend(after.normed);
            self.logits.extend(after.logits);
        }
    }
}

/// Each token's `pre` weights, in turn.
fn pres(mixes: &[Mix]) -> Vec<f32> {
    mixes.iter().flat_map(Mix::pre).copied().collect()
}

/// Each token's `copies` copies in `stream` collapsed by its weights in `pre`, then normalized by
/// `weight`.
fn collapsed(stream: &[f32], pre: &[f32], copies: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let dim = weight.len();
    let mut one = vec![0.0; dim];
    let mut out = vec![0.0; stream.len() / copies];
    let per_token = stream
        .chunks_exact(copies * dim)
        .zip(pre.chunks_exact(copies))
        .zip(out.chunks_exact_mut(dim));
    for ((token, pre), out) in per_token {
        collapse(token, pre, &mut one);
        rms_norm(&one, weight, eps, out);
    }
    out
}

/// Writes each token's new copies into `stream`: its sublayer output in `out` and its old copies,
/// mixed as `mixes` give.
fn expand(mixes: &[Mix], out: &[f32], stream: &mut [f32]) {
    let dim = out.len() / mixes.len();
    let width = stream.len() / mixes.len();
    let mut residual = vec![0.0; width];
    let per_token = mixes
        .iter()
        .zip(out.chunks_exact(dim))
        .zip(stream.chunks_exact_mut(width));
    for ((mix, x), copies) in per_token {
        residual.copy_from_slice(copies);
        mix.expand(x, &residual, copies);
    }
}
