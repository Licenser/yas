//! The DeepSeek-V4.1 model: runs a sequence's tokens through every block and gives each the
//! logits of the token after it.

pub mod draft;
#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, GpuHandoff, Handoff, Memory, Vectors, key_bytes};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::engram::Engram;
use crate::deepseek41::hyper::{HyperConnection, Mix, Step, collapse, expand_and_collapse};
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels, PART_KEYS, PARTS_BYTES};
use crate::deepseek41::load::{LoadError, Loader, Sublayer, mixes_for_sublayers};
use crate::experts::limits::{LENT_AHEAD, PREFETCH_TOKENS, STEP_TOKENS};
use crate::experts::placement::{Cut, plan_dense};
use crate::experts::places::{Blocks, Held, Lending, Places, Settings};
use crate::experts::profile::Profile;
use crate::experts::{Early, Moe};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Bytes, Download, Gpu, GpuError, Graph, Lane, TokenFloats, Tokens};
use crate::lookup;
use crate::matrix::{Matrix, Resident};
use crate::ngram::{Hashes, Lookback, NgramHash};
use crate::ops::rms_norm;
use crate::probes;
use crate::sequence::{self, MARKS, Parts, STEP, Walk};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, Readers};
use cudarc::driver::CudaSlice;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
    /// Per block, its work up to its routes for a pass of a few tokens, captured.
    graphs: Mutex<Vec<Graph>>,
}

impl<'a> OnGpu<'a> {
    /// What `blocks` run with on the GPU of `kernels`: their norms and the head's `norm` copied to
    /// it.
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
            graphs: Mutex::new(blocks.iter().map(|_| Graph::default()).collect()),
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
        streams: &mut CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        if let Some(output) = self.output.take() {
            let c = &self.coefficients;
            expand_and_collapse(kernels, Some(&output), streams, c, norm, eps)?;
        }
        Ok(())
    }

    /// Without its first `skip` tokens, of `dim` values each.
    fn without_first(self, gpu: &Gpu, skip: usize, dim: usize) -> Result<Self, GpuError> {
        Ok(Self {
            output: (self.output.map(|o| gpu.suffix(&o, skip * dim))).transpose()?,
            coefficients: gpu.suffix(&self.coefficients, skip * COEFFICIENTS)?,
        })
    }
}

/// What a forward hands out for its last `tokens` tokens: each of `layers`' input after its
/// engram, averaged over the copies of the token's stream, as the `DSpark` stages read them; and
/// the compressed positions each of `picks` attended to, as the `DFly2` stages read them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Taps<'t> {
    pub layers: &'t [usize],
    pub picks: &'t [usize],
    pub tokens: usize,
}

/// What a tapped forward gives.
#[derive(Debug)]
pub struct Tapped {
    /// The logits after the tokens asked for, a row of [`Model::vocab`] values a token.
    pub logits: Vec<f32>,
    /// The rows the head read for those logits: the streams collapsed and normalized.
    pub normed: Vec<f32>,
    /// The tapped tokens' inputs, the layers' one after another: a row of `layers × dim` a token.
    pub hidden: Vec<f32>,
    /// The tapped tokens' picks: a list a layer of [`Taps::picks`], a token after another.
    pub picks: Vec<Vec<Vec<usize>>>,
}

/// A pass's taps as it runs: the streams of its tapped tokens at each tapped layer, and their
/// picks at each layer whose picks it hands out.
struct Tapping<'t> {
    taps: Taps<'t>,
    streams: Vec<Option<Vec<f32>>>,
    on_gpu: Vec<(usize, Buffer<f32>)>,
    picks: Vec<Option<Vec<Vec<usize>>>>,
}

impl<'t> Tapping<'t> {
    /// `taps` for a pass whose last `tokens` they take.
    fn new(taps: Taps<'t>, tokens: usize) -> Self {
        Self {
            taps: Taps { tokens, ..taps },
            streams: taps.layers.iter().map(|_| None).collect(),
            on_gpu: Vec::new(),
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

    /// The layers whose inputs the pass taps.
    fn layers(&self) -> &'t [usize] {
        if self.is_empty() {
            &[]
        } else {
            self.taps.layers
        }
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

    /// Takes tap `tap` from the tokens' streams, `width` values a token.
    fn take(&mut self, tap: usize, streams: &[f32], width: usize) {
        let taken = self.taps.tokens * width;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        self.streams[tap] = Some(streams[streams.len() - taken..].to_vec());
    }

    /// [`Tapping::take`] from streams on `gpu`, which [`Tapping::download`] then brings over.
    fn take_on_gpu(
        &mut self,
        gpu: &Gpu,
        tap: usize,
        streams: &CudaSlice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        let taken = self.taps.tokens * width;
        assert!(taken <= streams.len(), "the layer runs the tapped tokens");
        self.on_gpu
            .push((tap, gpu.suffix(streams, streams.len() - taken)?));
        Ok(())
    }

    /// Brings the taps taken on `gpu` over.
    fn download(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        for (tap, streams) in self.on_gpu.drain(..) {
            self.streams[tap] = Some(gpu.download(&streams)?);
        }
        Ok(())
    }

    /// Each tapped token's row: its streams' `copies` copies of `dim` values averaged, at each
    /// tapped layer in turn.
    fn hidden(&mut self, copies: usize, dim: usize) -> Vec<f32> {
        let streams: Vec<Vec<f32>> = (self.streams.iter_mut())
            .map(Option::take)
            .map(|s| s.expect("each tapped layer runs"))
            .collect();
        let layers = streams.len();
        if layers == 0 {
            return Vec::new();
        }
        #[expect(clippy::cast_precision_loss, reason = "copies are few")]
        let count = copies as f32;
        let mut hidden = vec![0.0; self.taps.tokens * layers * dim];
        for (token, row) in hidden.chunks_exact_mut(layers * dim).enumerate() {
            for (tap, row) in streams.iter().zip(row.chunks_exact_mut(dim)) {
                let token = &tap[token * copies * dim..(token + 1) * copies * dim];
                for copy in token.chunks_exact(dim) {
                    row.iter_mut()
                        .zip(copy)
                        .for_each(|(row, value)| *row += value);
                }
                for value in row {
                    *value /= count;
                }
            }
        }
        hidden
    }
}

/// Passes of up to this many tokens run untracked, through graphs and with the crew awake: a single
/// token's, and a step's with its drafts.
const UNTRACKED_TOKENS: usize = STEP_TOKENS;

/// GPU memory a pass takes besides its tokens' buffers: the pool's chunks they leave part-used,
/// small buffers, and the streamed experts' copies in flight.
const PASS_SLACK: Bytes = Bytes::mib(512);

/// GPU memory a pass of `tokens` takes beyond the weights on the GPU that runs the blocks and the
/// sequence's keys: what a layer holds at its widest and attention's output matrix.
fn pass_bytes(config: &Config, tokens: usize) -> Bytes {
    let a = &config.attention;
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
    let per_token = size_of::<f32>() * (rows + attention + output) + int8;
    let parts = a.heads * listed.div_ceil(PART_KEYS) * (a.head_dim + 2) * size_of::<f32>();
    let parts = (tokens * parts).min(PARTS_BYTES.max(parts));
    // The sequence's and its marks', and the slots a step takes.
    let slots = (1 + MARKS) * a.window + STEP;
    let windows = slots * config.layers.len() * a.head_dim * size_of::<f32>();
    Bytes(tokens * per_token + parts + windows + PASS_SLACK.0)
}

/// Tokens whose keys the first GPU keeps room for at the least, also beside short passes.
const LEAST_KEPT: usize = 4096;

/// GPU memory the first GPU keeps for a pass and the sequence's keys: a pass of `pass` tokens, and
/// the keys of as many or of [`LEAST_KEPT`].
fn room(config: &Config, pass: usize) -> Bytes {
    Bytes(pass_bytes(config, pass).0 + key_bytes(config, pass.max(LEAST_KEPT)).0)
}

/// Whether a pass of `tokens`, after `held` tokens of a sequence, fits beside the keys it leaves in
/// the room for passes of `pass`.
fn fits(config: &Config, pass: usize, held: usize, tokens: usize) -> bool {
    let needs = pass_bytes(config, tokens).0 + key_bytes(config, held + tokens).0;
    needs <= room(config, pass).0
}

/// GPU memory that passes of fewer than [`PREFETCH_TOKENS`] tokens leave unused of the room for
/// passes of `pass`, while a sequence holds up to `tokens`.
fn unused(config: &Config, pass: usize, tokens: usize) -> Bytes {
    let needs = pass_bytes(config, PREFETCH_TOKENS - 1).0 + key_bytes(config, tokens).0;
    Bytes(room(config, pass).0.saturating_sub(needs))
}

/// The tokens of the next pass of a sequence on the GPU, `held` fed and `left` to feed: as many as
/// fit, at most `pass`; none when not even one does.
fn pass_tokens(config: &Config, pass: usize, held: usize, left: usize) -> usize {
    largest(pass.min(left), |tokens| fits(config, pass, held, tokens))
}

/// How many passes of as many tokens as fit read `left` tokens after `held`; none when a token
/// does not fit.
fn pass_count(config: &Config, pass: usize, mut held: usize, mut left: usize) -> Option<usize> {
    let mut count = 0;
    while left > 0 {
        let tokens = pass_tokens(config, pass, held, left);
        if tokens == 0 {
            return None;
        }
        held += tokens;
        left -= tokens;
        count += 1;
    }
    Some(count)
}

/// The tokens of the next pass of a sequence on the GPU, `held` fed and `left` to feed: an even
/// share among the fewest passes that read them, or all that fit where the rest needs as many
/// after it. A short pass costs about what a long one does.
fn even_pass_tokens(config: &Config, pass: usize, held: usize, left: usize) -> usize {
    let most = pass_tokens(config, pass, held, left);
    if most == left {
        return most;
    }
    let Some(count) = pass_count(config, pass, held, left) else {
        return most;
    };
    let share = left.div_ceil(count);
    // Later passes hold fewer tokens beside more keys: the share stands when they read the rest.
    let rest = pass_count(config, pass, held + share, left - share);
    if rest.is_some_and(|rest| rest < count) {
        share
    } else {
        most
    }
}

/// The most tokens a sequence on the GPU holds with room for passes of `pass`: at most `most`.
fn sequence_tokens(config: &Config, pass: usize, most: usize) -> usize {
    largest(most, |tokens| {
        tokens == 0 || fits(config, pass, tokens - 1, 1)
    })
}

/// The most tokens a pass through the model's blocks takes, as the server runs it.
pub const PASS: TokenCount = TokenCount(8192);

/// The most tokens a sequence of the model `config` describes holds when it runs on a GPU, passes
/// taking at most `pass`: the model's context, or fewer where the GPU keeps room for the keys of
/// fewer beside a pass of one.
#[must_use]
pub fn gpu_context(config: &Config, pass: TokenCount) -> TokenCount {
    let most = sequence_tokens(config, (pass.0 as usize).max(1), config.context);
    TokenCount(u32::try_from(most).unwrap_or(u32::MAX))
}

/// The largest count up to `most` that `fits`, which holds up to some count and fails after it.
fn largest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut fit, mut over) = (0, most + 1);
    while over - fit > 1 {
        let mid = fit + (over - fit) / 2;
        if fits(mid) {
            fit = mid;
        } else {
            over = mid;
        }
    }
    fit
}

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

/// The matrix of `weights`, which the loader leaves in the model's file.
fn mapped<'a>(weights: &Weights<'a>) -> Matrix<'a> {
    weights
        .mapped()
        .expect("the loader leaves the weights in the model's file")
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
    /// The model in `gguf`, which `config` describes, alone on `gpus`, its experts placed by
    /// `profile`, as [`Model::load_among`].
    ///
    /// # Errors
    ///
    /// As [`Model::load_among`].
    pub fn load(
        gguf: &'a Gguf,
        config: Config,
        gpus: &'a [Gpu],
        readers: Readers,
        pass: TokenCount,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let settings = Settings {
            profile,
            ..Settings::default()
        };
        let places = Places::new(gpus, settings)?;
        Self::load_among(gguf, config, readers, pass, places)
    }

    /// The model in `gguf`, which `config` describes: the weights it multiplies on the first of
    /// `places`' GPUs where it has a kernel for them, and its experts among `places`, which it
    /// places with those of every network that joined them before. `readers` read the files. A pass
    /// through the blocks takes at most `pass` tokens, and the first GPU keeps room for one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault, or when the weights cannot be read to their
    /// places.
    pub fn load_among(
        gguf: &'a Gguf,
        config: Config,
        readers: Readers,
        pass: TokenCount,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        mixes_for_sublayers(gguf)?;
        let gpu = places.first();
        let kernels = gpu.map(|gpu| Kernels::for_model(gpu, &config));
        let kernels = kernels.transpose()?;
        let loader = Loader::new(gguf, config.clone());
        let ngrams = loader.ngram_hash()?;
        let mut blocks = (0..config.layers.len())
            .map(|layer| Block::load(&loader, layer, ngrams.as_ref()))
            .collect::<Result<Vec<_>, LoadError>>()?;
        for block in &mut blocks {
            places.join(gguf, block.layer, &mut block.moe);
        }
        let (norm, mut head) = loader.head()?;
        let mut plan = Plan::new(gguf);
        let embedding = plan.memory(loader.embedding()?);
        let dense = blocks.iter_mut().flat_map(Block::weights_mut);
        // The weights every token needs take their GPU memory before the experts measure theirs.
        let dense = (std::iter::once(&mut head).chain(dense))
            .map(|weights| {
                let planned = plan_dense(&mut plan, gpu, mapped(weights), Cut::Rows)?;
                Ok((weights, planned))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let pass = pass.0 as usize;
        let runs = gpu.map(|gpu| Blocks {
            gpu,
            pass,
            room: room(&config, pass),
            unused: unused(&config, pass, LENT_AHEAD),
        });
        let placing = places.place(gguf, &mut plan, runs)?;
        let mut read = plan.read(readers)?;
        for (weights, planned) in dense {
            *weights = read.take(planned);
        }
        places.settle(placing, &mut read, readers)?;
        let Weights::Host(embedding) = read.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        let on_gpu = kernels
            .map(|kernels| OnGpu::new(kernels, &blocks, &norm, config.norm_eps))
            .transpose()?;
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

    /// The rows of its layers in a profile.
    fn rows(&self) -> Range<usize> {
        0..self.blocks.len()
    }

    /// A sequence that holds no tokens yet.
    ///
    /// # Panics
    ///
    /// When the context is longer than positions count.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let heads = self.blocks.first().map(|block| block.attention.heads());
        let halves = (self.on_gpu.as_ref().zip(heads))
            .is_some_and(|(on_gpu, heads)| on_gpu.kernels.in_tiles(heads));
        let held = Remembered {
            memory: Memory::new(&self.config, halves),
            lookback: Lookback::default(),
        };
        let most = u32::try_from(self.config.context).expect("positions fit in u32");
        Sequence::new(held, TokenCount(most))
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
        self.places.make_room(0, saved.next().0 as usize)?;
        let mut sequence = self.sequence();
        sequence.load(self.gpu(), saved)?;
        Ok(sequence)
    }

    /// GPU memory lacking for `sequence` to read the positions `reads`, none on the host: copies in
    /// memory that the passes lent go where they need it, then the GPU is asked.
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
        let left = (reads.end.0 - reads.start.0) as usize;
        let pass = if left == 0 {
            0
        } else {
            self.next_pass(reads.start, left)
        };
        let takes = pass_bytes(&self.config, pass);
        let needs = sequence.needs(reads, takes, pass < left);
        if needs > Bytes(0) {
            self.places.make_room(pass, reads.end.0 as usize)?;
        }
        on_gpu.kernels.gpu.lacks(needs)
    }

    /// The GPU that runs the blocks, when one does.
    pub(crate) fn gpu(&self) -> Option<&Gpu> {
        self.on_gpu.as_ref().map(|on_gpu| on_gpu.kernels.gpu)
    }

    /// The tokens of a sequence's next pass, from position `next` with `left` to feed: on a GPU,
    /// an even share among the fewest passes that fit beside the keys they leave.
    fn next_pass(&self, next: Position, left: usize) -> usize {
        let held = next.0 as usize;
        let tokens = match self.on_gpu {
            Some(_) => even_pass_tokens(&self.config, self.pass.max(1), held, left),
            None => self.pass.max(1).min(left),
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
    /// `tapping`; gives the `rows` tokens' streams collapsed and normalized for the head.
    fn run(
        &self,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = self.embedded(tokens);
        let mut pre = first_alone(tokens.len(), copies);
        let mut handoff = Handoff::new(tokens.len());
        let start = sequence.next();
        let held = self.places.pass(None, self.rows(), tokens.len(), None);
        let mut held = held.expect("places without a GPU");
        for block in &self.blocks {
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                engram.apply(hashes.expect("a model with an engram hashes"), &mut stream);
                probes::engram_done(block.layer);
            }
            if let Some(tap) = tapping.of(block.layer) {
                tapping.take(tap, &stream, copies * dim);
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
        head_start(ahead);
        let first = rows.first(tokens.len());
        let stream = &stream[first * copies * dim..];
        let pre = &pre[first * copies..];
        collapsed(stream, pre, copies, &self.norm, self.config.norm_eps)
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
        let lending = Lending {
            holds: sequence.next().0 as usize,
            unused: &mut |beside| self.unused_beside(gpu, sequence, beside),
        };
        let held = (self.places).pass(Some(gpu), self.rows(), tokens.len(), Some(lending))?;
        sequence.begin(Some(gpu), tokens, rows == Rows::Each)?;
        Ok(held)
    }

    /// What `sequence` and the others on `gpu` leave unused of the room for long passes, while it
    /// holds up to `beside` tokens.
    fn unused_beside(
        &self,
        gpu: &Gpu,
        sequence: &mut Sequence,
        beside: usize,
    ) -> Result<Bytes, GpuError> {
        let to = Position(u32::try_from(beside).expect("positions fit in u32"));
        let short = pass_bytes(&self.config, PREFETCH_TOKENS - 1);
        let needs = sequence.needs(&(sequence.next()..to), short, true);
        let left = Bytes(gpu.available()?.0.saturating_sub(needs.0));
        Ok(unused(&self.config, self.pass, beside).min(left))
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
        tapping: &mut Tapping,
    ) -> Result<Read, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let (dim, width) = (self.config.dim, self.config.hyper.copies * self.config.dim);
        let mut kept = tokens.len();
        let gpu = kernels.gpu;
        let mut held = self.begin_on_gpu(on_gpu, tokens, sequence, rows)?;
        let start = sequence.next().0;
        let mut streams = self.streams_on_gpu(kernels, tokens)?;
        let mut last = Pending {
            output: None,
            coefficients: gpu.upload(&first_alone(tokens.len(), COEFFICIENTS))?,
        };
        let mut handoff = GpuHandoff::new(tokens.len());
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (tokens.len() <= UNTRACKED_TOKENS).then(|| unsafe { gpu.untracked() });
        let mut looked_up = LookedUp::new(gpu, &self.blocks, hashes, held.lane());
        let captures = self.captures(gpu, tokens.len(), ahead, tapping);
        let mut layers = Layers::new(on_gpu, &self.blocks, captures, tapping.layers());
        for (i, (block, [attention_norm, _])) in self.blocks.iter().zip(&on_gpu.norms).enumerate() {
            let tail = reaching(&self.config, block.layer, ahead);
            if tail == 0 {
                held.end()?;
                return Ok(Read::default());
            }
            if tail < kept {
                let skip = kept - tail;
                streams = gpu.suffix(&streams, skip * width)?;
                last = last.without_first(gpu, skip, dim)?;
                handoff.keep_last(gpu, tail)?;
                kept = tail;
            }
            let skipped = u32::try_from(tokens.len() - kept).expect("passes fit in u32");
            looked_up.copy(i)?;
            // A large pass's streamed experts are copied a layer ahead, beside the work before them.
            held.copy_ahead(&block.moe, kept)?;
            let tap = tapping.of(block.layer);
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                last.add(kernels, &mut streams, attention_norm, eps)?;
                let hashes = hashes.expect("a model with an engram hashes");
                engram.apply_on_gpu(&kernels.rows, hashes, &*looked_up.take(i)?, &mut streams)?;
                probes::engram_done(block.layer);
            }
            if let Some(tap) = tap {
                last.add(kernels, &mut streams, attention_norm, eps)?;
                tapping.take_on_gpu(gpu, tap, &streams, width)?;
            }
            let started = layers.start(
                i,
                &mut streams,
                &last,
                Position(start + skipped),
                &mut sequence.parts_mut().memory,
                &mut handoff,
                &held,
            )?;
            last = block.finish_on_gpu(started, &mut held)?;
            if let Some(tap) = tapping.picks_of(block.layer) {
                tapping.take_picks(tap, &handoff.picks(gpu)?);
            }
            // The next engram's rows go over before the next layer's experts, which would hold them up.
            looked_up.copy(i + 1)?;
            // Queued after the layer's uploads, which would otherwise wait behind the copy.
            if let Some(following) = self.blocks.get(i + 1) {
                let reached = reaching(&self.config, following.layer, ahead).min(kept);
                held.copy_ahead(&following.moe, reached)?;
            }
        }
        head_start(ahead);
        // The head runs while the host takes in the last picks and what is tapped.
        let normed = self.collapse_on_gpu(on_gpu, &last, &mut streams, rows.first(kept))?;
        let queued = self.head_on_gpu(gpu, &normed, ahead)?;
        held.end()?;
        tapping.download(gpu)?;
        let read = self.read(queued.normed.values()?, queued.logits, ahead)?;
        gpu.report()?;
        Ok(read)
    }

    /// Queues the copies of the rows `normed` to the host and, with none of the prompt `ahead` and
    /// the head on `gpu`, of their logits.
    fn head_on_gpu<'g>(
        &self,
        gpu: &'g Gpu,
        normed: &CudaSlice<f32>,
        ahead: usize,
    ) -> Result<Queued<'g>, GpuError> {
        let logits = || gpu.queue_download(&*self.head.apply_on_gpu(gpu, normed)?);
        let here = ahead == 0 && self.head.is_on(gpu);
        Ok(Queued {
            logits: here.then(logits).transpose()?,
            normed: gpu.queue_download(normed)?,
        })
    }

    /// The rows `normed` of a pass and, with none of the prompt `ahead`, their logits: those
    /// `queued`, or else multiplied here.
    fn read(
        &self,
        normed: Vec<f32>,
        queued: Option<Download<f32>>,
        ahead: usize,
    ) -> Result<Read, GpuError> {
        let logits = match queued {
            Some(queued) => queued.values()?,
            None if ahead == 0 => {
                let mut logits = vec![0.0; normed.len() / self.config.dim * self.vocab()];
                self.head.apply(&normed, &mut logits);
                logits
            }
            None => Vec::new(),
        };
        Ok(Read { normed, logits })
    }

    /// The rows of `streams` from token `first` on, `last` added to them, collapsed and normalized
    /// for the head on the GPU of `on_gpu`.
    fn collapse_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        last: &Pending,
        streams: &mut CudaSlice<f32>,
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

    /// Whether a pass of `tokens` tokens on `gpu`, `ahead` more of the prompt after them, captures
    /// each block's work up to its routes into a graph.
    fn captures(&self, gpu: &Gpu, tokens: usize, ahead: usize, tapping: &Tapping) -> bool {
        // Picks are read between two blocks, where the next block's capture has replaced them; a
        // block's capture runs every token of the pass, so each block must reach them all.
        let reached = |block: &Block| reaching(&self.config, block.layer, ahead) >= tokens;
        tokens <= UNTRACKED_TOKENS
            && ahead == 0
            && self.blocks.iter().all(reached)
            && tapping.picks_none()
            && gpu.captures()
    }

    /// On the GPU of `kernels`, each of `tokens`' embedding in each copy of its stream.
    fn streams_on_gpu(
        &self,
        kernels: &Kernels,
        tokens: &[TokenId],
    ) -> Result<Buffer<f32>, GpuError> {
        let copies = self.config.hyper.copies;
        lookup::streams_on_gpu(&kernels.rows, &self.embedding.matrix(), tokens, copies)
    }

    /// Each of `tokens`' embedding, in each copy of its stream.
    fn embedded(&self, tokens: &[TokenId]) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let rows = self.embeddings(tokens);
        let mut stream = vec![0.0; tokens.len() * copies * dim];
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

    /// The embedding of each of `tokens`, one after another.
    fn embeddings(&self, tokens: &[TokenId]) -> Vec<f32> {
        lookup::embeddings(&self.embedding.matrix(), tokens)
    }

    /// Feeds `tokens` to `sequence` and gives the logits of the token after the last of them.
    ///
    /// # Panics
    ///
    /// When `tokens` is empty, a token is outside the vocabulary, `sequence` is not of this model,
    /// or the tokens take it past [`gpu_context`] on a GPU.
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        (self.forward_tapped(tokens, sequence, Rows::Last, Taps::default())).logits
    }

    /// Feeds `tokens` to `sequence` and gives the logits after each of them, a row of
    /// [`Model::vocab`] values a token.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_each(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        (self.forward_tapped(tokens, sequence, Rows::Each, Taps::default())).logits
    }

    /// Feeds `tokens` to `sequence` and gives the logits after the `rows` tokens, and what `taps`
    /// take.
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
    ) -> Tapped {
        assert!(!tokens.is_empty(), "a chunk holds a token");
        assert!(taps.tokens <= tokens.len(), "taps of the chunk's tokens");
        probes::forward_start(tokens.len(), sequence.next());
        let passes = |sequence: &mut Sequence| {
            let (mut read, mut hidden, mut picks) = (Read::default(), Vec::new(), Vec::new());
            let mut rest = tokens;
            while !rest.is_empty() {
                let (pass, after) = rest.split_at(self.next_pass(sequence.next(), rest.len()));
                let taken = taps.tokens.saturating_sub(after.len()).min(pass.len());
                let mut tapping = Tapping::new(taps, taken);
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
                    hidden.extend(tapping.hidden(self.config.hyper.copies, self.config.dim));
                    picks.extend(tapping.token_picks());
                }
                rest = after;
            }
            (read, hidden, picks)
        };
        let engrams: Vec<&Engram> = self
            .blocks
            .iter()
            .filter_map(|b| b.engram.as_ref())
            .collect();
        let (Read { normed, logits }, hidden, picks) = match &self.ngrams {
            Some(ngrams) if !engrams.is_empty() => {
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
            hidden,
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
    pub fn context(&self, sequence: &Sequence, layer: usize, picks: &[usize]) -> Vec<f32> {
        let block = (self.blocks.iter().find(|block| block.layer == layer)).expect("the layer");
        let last = Position(sequence.next().0.checked_sub(1).expect("a token held"));
        let memory = &sequence.parts().memory;
        let kernels = self.on_gpu.as_ref().map(|on_gpu| &on_gpu.kernels.rows);
        (block.attention.context(memory, last, picks, kernels)).expect("the GPU's keys")
    }

    /// Feeds `tokens` to `sequence` in one pass through the blocks, `ahead` more of the prompt
    /// after them, into `tapping`; gives the `rows` tokens' streams collapsed and normalized for
    /// the head, and with no more after them their logits.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        ahead: usize,
        rows: Rows,
        tapping: &mut Tapping,
    ) -> Read {
        let mut lookback = sequence.parts().lookback.clone();
        let hashes = (self.ngrams.as_ref()).map(|ngrams| ngrams.hash(tokens, &mut lookback));
        let hashes = hashes.as_ref();
        let read = if let Some(on_gpu) = &self.on_gpu {
            (self.run_on_gpu(on_gpu, tokens, hashes, sequence, ahead, rows, tapping))
                .expect("the GPU runs the blocks")
        } else {
            (sequence.begin(None, tokens, rows == Rows::Each)).expect("the host holds the keys");
            let normed = self.run(tokens, hashes, sequence, ahead, rows, tapping);
            (self.read(normed, None, ahead)).expect("nothing is on its way")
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
        probes::attention_start(self.layer, tokens);
        let attention_mixes = self.attention_hyper.mix(stream);
        let x = collapsed(stream, pre, copies, &self.attention_norm, eps);
        let mut out = vec![0.0; x.len()];
        attend(&x, &mut out);
        expand(&attention_mixes, &out, stream);
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        let moe_mixes = self.moe_hyper.mix(stream);
        // The experts read the copies as attention's coefficients collapse them.
        let x = collapsed(stream, &pres(&attention_mixes), copies, &self.moe_norm, eps);
        let ran = held.apply(&self.moe, &x, &mut out);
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
        streams: &mut CudaSlice<f32>,
        output: Option<&CudaSlice<f32>>,
        coefficients: &CudaSlice<f32>,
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
        streams: &mut CudaSlice<f32>,
        output: Option<&CudaSlice<f32>>,
        coefficients: &CudaSlice<f32>,
        attend: impl FnOnce(Tokens) -> Result<Buffer<f32>, GpuError>,
        held: &Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let [attention_norm, moe_norm] = &on_gpu.norms[self.layer];
        let next = &self.attention_hyper;
        // Attention's lane takes in its hyper-connection's mix, as on the host.
        let tokens = streams.len() / (COPIES * attention_norm.len());
        probes::attention_start(self.layer, tokens);
        let step = Step {
            kernels,
            coefficients,
            weight: attention_norm,
            eps,
        };
        let rounded = self.attention.reads_int8(kernels.gpu, tokens);
        let (_, attention_mixes, output) =
            step.mix_beside(output, streams, next, rounded, |x| attend(x.tokens()))?;
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        // The experts read the copies as attention's coefficients collapse them.
        let step = Step {
            coefficients: &attention_mixes,
            weight: moe_norm,
            ..step
        };
        let rounded = self.moe.reads_int8(kernels.gpu, tokens);
        let start = |x: &TokenFloats| held.start(&self.moe, x.tokens());
        let (x, mixes, experts) =
            step.mix_beside(Some(&output), streams, &self.moe_hyper, rounded, start)?;
        Ok(Started { x, mixes, experts })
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

/// A pass's blocks on the GPU of `on_gpu`, started in turn; where the pass captures, each block's work
/// up to its routes goes into its graph while the block before waits for its routes, and is
/// launched once that block's work is queued.
struct Layers<'p, 'a> {
    on_gpu: &'p OnGpu<'a>,
    blocks: &'p [Block<'a>],
    /// Each block's graph, where the pass captures.
    graphs: Option<MutexGuard<'p, Vec<Graph>>>,
    /// The next block's work up to its routes, captured into its graph.
    captured: Option<Started<'a>>,
    /// The layers whose input the pass taps, which the pass adds to the streams ahead of them.
    tapped: &'p [usize],
}

impl<'p, 'a> Layers<'p, 'a> {
    fn new(
        on_gpu: &'p OnGpu<'a>,
        blocks: &'p [Block<'a>],
        captures: bool,
        tapped: &'p [usize],
    ) -> Self {
        let graphs = (on_gpu.graphs.lock()).unwrap_or_else(PoisonError::into_inner);
        Self {
            on_gpu,
            blocks,
            graphs: captures.then_some(graphs),
            captured: None,
            tapped,
        }
    }

    /// Queues block `i` up to its routes on `streams`, after `last` is added to them, and captures
    /// the same work of the block after it when the pass captures.
    #[expect(
        clippy::too_many_arguments,
        reason = "the block's work and where its experts lie"
    )]
    fn start(
        &mut self,
        i: usize,
        streams: &mut CudaSlice<f32>,
        last: &Pending,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
        held: &Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let (on_gpu, block) = (self.on_gpu, &self.blocks[i]);
        let gpu = on_gpu.kernels.gpu;
        let started =
            if let (Some(started), Some(graphs)) = (self.captured.take(), &mut self.graphs) {
                gpu.launch(&mut graphs[i])?;
                started
            } else {
                let (output, c) = (last.output.as_deref(), &last.coefficients);
                block.start_on_gpu(on_gpu, streams, output, c, start, memory, handoff, held)?
            };
        if let (Some(graphs), Some(following)) = (&mut self.graphs, self.blocks.get(i + 1)) {
            // An engram's step and a tap add the output to the streams ahead of their block.
            let added = following.engram.is_some() || self.tapped.contains(&following.layer);
            let output = (!added)
                .then(|| (started.experts.output()).expect("a single token's shared expert"));
            let (output, c) = (output.map(|o| &**o), &started.mixes);
            let work =
                || following.start_on_gpu(on_gpu, streams, output, c, start, memory, handoff, held);
            self.captured = Some(gpu.capture(&mut graphs[i + 1], work)?);
        }
        Ok(started)
    }
}

/// How many of the prompt's last tokens, `ahead` of them after the pass, the block `layer` runs:
/// past the last block that compresses or looks up, tokens reach the end through windows.
fn reaching(config: &Config, layer: usize, ahead: usize) -> usize {
    let writes = |l: &config::Layer| {
        l.engram
            || matches!(
                l.attention,
                config::Attention::Compressed {
                    compresses: true,
                    ..
                }
            )
    };
    match config.layers.iter().rposition(writes) {
        Some(last) if layer > last => {
            (config.attention.window * (config.layers.len() - layer)).saturating_sub(ahead)
        }
        _ => usize::MAX,
    }
}

/// The rows each engram of a pass looks up, on the GPU, copied on `lane`: among the experts' copies
/// ahead of those of its layer and the layer before.
struct LookedUp<'m, 'b> {
    gpu: &'m Gpu,
    blocks: &'m [Block<'b>],
    hashes: Option<&'m Hashes>,
    lane: Lane,
    /// Each block's rows, once their copy is queued.
    rows: Vec<Option<Buffer<f32>>>,
}

impl<'m, 'b> LookedUp<'m, 'b> {
    fn new(gpu: &'m Gpu, blocks: &'m [Block<'b>], hashes: Option<&'m Hashes>, lane: Lane) -> Self {
        let rows = blocks.iter().map(|_| None).collect();
        Self {
            gpu,
            blocks,
            hashes,
            lane,
            rows,
        }
    }

    /// Queues the copy of block `i`'s rows, unless it is queued or the block has no engram.
    fn copy(&mut self, i: usize) -> Result<(), GpuError> {
        let engram = self.blocks.get(i).and_then(|block| block.engram.as_ref());
        if let (Some(engram), Some(hashes), Some(rows @ None)) =
            (engram, self.hashes, self.rows.get_mut(i))
        {
            *rows = Some(engram.lookup(hashes).on_gpu(self.gpu, self.lane)?);
        }
        Ok(())
    }

    /// Block `i`'s rows, their copy queued.
    fn take(&mut self, i: usize) -> Result<Buffer<f32>, GpuError> {
        self.copy(i)?;
        Ok(self.rows[i].take().expect("rows for each engram"))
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
    logits: Option<Download<'g, f32>>,
}

/// What the head reads of a pass and gives for it.
#[derive(Debug, Default)]
struct Read {
    /// Rows collapsed and normalized.
    normed: Vec<f32>,
    /// Their logits, once every token of the prompt is run.
    logits: Vec<f32>,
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

/// The tokens of a forward whose logits it gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Last,
    Each,
}

impl Rows {
    /// The first of these among `tokens` tokens.
    const fn first(self, tokens: usize) -> usize {
        match self {
            Self::Last => tokens - 1,
            Self::Each => 0,
        }
    }
}

/// Opens the head's lane in a forward's last pass, which has none of the prompt `ahead`: the head
/// reads that pass alone.
fn head_start(ahead: usize) {
    if ahead == 0 {
        probes::head_start();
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
