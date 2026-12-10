//! The DeepSeek-V4.1 model: runs a sequence's tokens through every block and gives each the
//! logits of the token after it.

#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, Handoff, Memory, Vectors};
use crate::deepseek41::config::Config;
use crate::deepseek41::engram::{Engram, Hashes, Lookback, NgramHash};
use crate::deepseek41::hyper::{HyperConnection, Mix, collapse, expand_and_collapse};
use crate::deepseek41::kernels::{COEFFICIENTS, Kernels};
use crate::deepseek41::load::{LoadError, Loader, Sublayer};
use crate::deepseek41::moe::Moe;
use crate::gguf::Gguf;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::matrix::{Matrix, Resident};
use crate::ops::rms_norm;
use crate::probes;
use crate::tokens::{Position, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, Planned, Readers};
use cudarc::driver::CudaSlice;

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
}

/// The kernels that keep each token's residual streams on a GPU between the blocks, and the
/// weights of the norms the streams collapse by there.
#[derive(Debug)]
struct OnGpu<'a> {
    kernels: Kernels<'a>,
    /// Per block, the attention's norm and the experts'.
    norms: Vec<[CudaSlice<f32>; 2]>,
    /// Per block, the norms and sinks inside attention.
    attention: Vec<Vectors>,
    /// The norm before the head.
    norm: CudaSlice<f32>,
    eps: f32,
}

impl<'a> OnGpu<'a> {
    /// The kernels on `gpu`, and the norms of `blocks` and the head's `norm` copied to it.
    fn new(gpu: &'a Gpu, blocks: &[Block], norm: &[f32], eps: f32) -> Result<Self, GpuError> {
        let norms = (blocks.iter())
            .map(|b| Ok([gpu.upload(&b.attention_norm)?, gpu.upload(&b.moe_norm)?]))
            .collect::<Result<_, GpuError>>()?;
        let attention = (blocks.iter())
            .map(|b| b.attention.vectors(gpu))
            .collect::<Result<_, GpuError>>()?;
        Ok(Self {
            kernels: Kernels::new(gpu)?,
            norms,
            attention,
            norm: gpu.upload(norm)?,
            eps,
        })
    }
}

/// A sublayer's output, while it is still to be added to the streams, and its coefficients.
struct Pending {
    output: Option<CudaSlice<f32>>,
    coefficients: CudaSlice<f32>,
}

/// GPU memory the routed experts leave free, for the tokens and products of each multiplication.
const SPARE: Bytes = Bytes(2 << 30);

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

    /// The matrices the layer multiplies every token with, and each routed expert's three.
    fn weights_mut(
        &mut self,
    ) -> (
        impl Iterator<Item = &mut Weights<'a>>,
        impl Iterator<Item = [&mut Weights<'a>; 3]>,
    ) {
        let (moe, routed) = self.moe.weights_mut();
        let engram = self.engram.as_mut().map(Engram::weights_mut);
        let hypers = [
            self.attention_hyper.weights_mut(),
            self.moe_hyper.weights_mut(),
        ];
        let always = (engram.into_iter().chain(hypers))
            .chain(self.attention.weights_mut())
            .chain(moe);
        (always, routed)
    }
}

/// The matrix of `weights`, which the loader leaves in the model's file.
fn mapped<'a>(weights: &Weights<'a>) -> Matrix<'a> {
    weights
        .mapped()
        .expect("the loader leaves the weights in the model's file")
}

/// Places `matrix` on `gpu` when it has a kernel for its type, else in memory.
fn plan_dense<'a>(
    plan: &mut Plan<'a>,
    gpu: Option<&'a Gpu>,
    matrix: Matrix<'a>,
) -> Result<Planned, GpuError> {
    match gpu {
        Some(gpu) if gpu.multiplies(matrix.kind()) => plan.gpu(gpu, matrix),
        _ => Ok(plan.memory(matrix)),
    }
}

/// Places `experts` on each GPU of `rooms` in turn, in order, each whose types it has kernels for
/// and that fits in what is left of its room; the rest in memory.
fn plan_experts<'a>(
    plan: &mut Plan<'a>,
    experts: &[[Matrix<'a>; 3]],
    rooms: &mut [(&'a Gpu, Bytes)],
) -> Result<Vec<[Planned; 3]>, GpuError> {
    let mut places: Vec<Option<[Planned; 3]>> = vec![None; experts.len()];
    for (gpu, room) in rooms {
        for (expert, place) in experts.iter().zip(&mut places) {
            let size = Bytes(expert.iter().map(|matrix| matrix.bytes().len()).sum());
            let fits = size <= *room && expert.iter().all(|matrix| gpu.multiplies(matrix.kind()));
            if place.is_none() && fits {
                let [gate, up, down] = *expert;
                *place = Some([
                    plan.gpu(gpu, gate)?,
                    plan.gpu(gpu, up)?,
                    plan.gpu(gpu, down)?,
                ]);
                room.0 -= size.0;
            }
        }
    }
    let rest = places.into_iter().zip(experts);
    Ok(rest
        .map(|(place, expert)| place.unwrap_or_else(|| expert.map(|matrix| plan.memory(matrix))))
        .collect())
}

/// What a sequence keeps between its chunks.
#[derive(Clone, Debug)]
pub struct Sequence {
    memory: Memory,
    lookback: Lookback,
    /// The position of the sequence's next token.
    next: Position,
}

impl<'a> Model<'a> {
    /// The model in `gguf`, which `config` describes: the weights it multiplies on the first of
    /// `gpus` where it has a kernel for them, then as many routed experts as fit on each of them in
    /// turn, from the first layer on; the rest in memory. `readers` read the files at once.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault, or when the weights cannot be read to their
    /// places.
    pub fn load(
        gguf: &'a Gguf,
        config: Config,
        gpus: &'a [Gpu],
        readers: Readers,
    ) -> Result<Self, LoadError> {
        let loader = Loader::new(gguf, config.clone());
        let ngrams = loader.ngram_hash()?;
        let mut blocks = (0..config.layers.len())
            .map(|layer| Block::load(&loader, layer, ngrams.as_ref()))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let (norm, mut head) = loader.head()?;
        let mut plan = Plan::new(gguf);
        let embedding = plan.memory(loader.embedding()?);
        let (mut dense, mut routed) = (vec![&mut head], Vec::new());
        for block in &mut blocks {
            let (always, experts) = block.weights_mut();
            dense.extend(always);
            routed.extend(experts);
        }
        // The weights every token needs take their GPU memory before the experts measure theirs.
        let mut planned = (dense.iter())
            .map(|weights| plan_dense(&mut plan, gpus.first(), mapped(weights)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut rooms = (gpus.iter())
            .map(|gpu| Ok((gpu, Bytes(gpu.free()?.0.saturating_sub(SPARE.0)))))
            .collect::<Result<Vec<_>, GpuError>>()?;
        let experts: Vec<[Matrix<'a>; 3]> = (routed.iter())
            .map(|expert| expert.each_ref().map(|weights| mapped(weights)))
            .collect();
        planned.extend(
            plan_experts(&mut plan, &experts, &mut rooms)?
                .into_iter()
                .flatten(),
        );
        let mut placed = plan.read(readers)?;
        for (weights, planned) in dense
            .into_iter()
            .chain(routed.into_iter().flatten())
            .zip(planned)
        {
            *weights = placed.take(planned);
        }
        let Weights::Host(embedding) = placed.take(embedding) else {
            unreachable!("the embedding is planned in memory");
        };
        let on_gpu = (gpus.first())
            .map(|gpu| OnGpu::new(gpu, &blocks, &norm, config.norm_eps))
            .transpose()?;
        Ok(Self {
            config,
            embedding,
            blocks,
            norm,
            head,
            ngrams,
            on_gpu,
        })
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        Sequence {
            memory: Memory::new(&self.config),
            lookback: Lookback::default(),
            next: Position(0),
        }
    }

    /// How many tokens the model knows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.head.rows()
    }

    /// Runs `tokens` through the blocks on the host; gives the last one's streams collapsed and
    /// normalized for the head.
    fn run(
        &self,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
    ) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = self.embedded(tokens);
        // The first attention reads the first copy alone.
        let mut pre = vec![0.0; tokens.len() * copies];
        pre.iter_mut()
            .step_by(copies)
            .for_each(|weight| *weight = 1.0);
        let mut handoff = Handoff::new(tokens.len());
        for block in &self.blocks {
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                engram.apply(hashes.expect("a model with an engram hashes"), &mut stream);
                probes::engram_done(block.layer);
            }
            pre = block.forward(
                &mut stream,
                &pre,
                sequence.next,
                &mut sequence.memory,
                &mut handoff,
                &self.config,
            );
        }
        probes::head_start();
        let last = tokens.len() - 1;
        let stream = &stream[last * copies * dim..];
        let pre = &pre[last * copies..];
        collapsed(stream, pre, copies, &self.norm, self.config.norm_eps)
    }

    /// [`Model::run`] with the streams on the GPU of `on_gpu`.
    fn run_on_gpu(
        &self,
        on_gpu: &OnGpu,
        tokens: &[TokenId],
        hashes: Option<&Hashes>,
        sequence: &mut Sequence,
    ) -> Result<Vec<f32>, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let gpu = kernels.gpu;
        let mut streams = gpu.upload(&self.embedded(tokens))?;
        // The first attention reads the first copy alone.
        let mut first = vec![0.0; tokens.len() * COEFFICIENTS];
        first
            .iter_mut()
            .step_by(COEFFICIENTS)
            .for_each(|weight| *weight = 1.0);
        let mut last = Pending {
            output: None,
            coefficients: gpu.upload(&first)?,
        };
        let mut handoff = Handoff::new(tokens.len());
        for (block, [attention_norm, _]) in self.blocks.iter().zip(&on_gpu.norms) {
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                if let Some(output) = last.output.take() {
                    let streams = &mut streams;
                    let c = &last.coefficients;
                    expand_and_collapse(kernels, Some(&output), streams, c, attention_norm, eps)?;
                }
                let hashes = hashes.expect("a model with an engram hashes");
                engram.apply_on_gpu(kernels, hashes, &mut streams)?;
                probes::engram_done(block.layer);
            }
            last = block.forward_on_gpu(
                on_gpu,
                &mut streams,
                &last,
                sequence.next,
                &mut sequence.memory,
                &mut handoff,
            )?;
        }
        probes::head_start();
        let Pending {
            output,
            coefficients,
        } = last;
        let (x, _) = expand_and_collapse(
            kernels,
            output.as_ref(),
            &mut streams,
            &coefficients,
            &on_gpu.norm,
            eps,
        )?;
        let mut x = gpu.download(&x)?;
        Ok(x.split_off((tokens.len() - 1) * self.config.dim))
    }

    /// Each of `tokens`' embedding, in each copy of its stream.
    fn embedded(&self, tokens: &[TokenId]) -> Vec<f32> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = vec![0.0; tokens.len() * copies * dim];
        for (token, copies) in tokens.iter().zip(stream.chunks_exact_mut(copies * dim)) {
            let (first, rest) = copies.split_at_mut(dim);
            self.embedding.matrix().row(token.0 as usize, first);
            for copy in rest.chunks_exact_mut(dim) {
                copy.copy_from_slice(first);
            }
        }
        stream
    }

    /// Feeds `tokens` to `sequence` and gives the logits of the token after the last of them.
    ///
    /// # Panics
    ///
    /// When `tokens` is empty, a token is outside the vocabulary, or `sequence` is not of this
    /// model.
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        assert!(!tokens.is_empty(), "a chunk holds a token");
        probes::forward_start(tokens.len(), sequence.next);
        let hashes = self
            .ngrams
            .as_ref()
            .map(|n| n.hash(tokens, &mut sequence.lookback));
        let x = match &self.on_gpu {
            Some(on_gpu) => self
                .run_on_gpu(on_gpu, tokens, hashes.as_ref(), sequence)
                .expect("the GPU runs the blocks"),
            None => self.run(tokens, hashes.as_ref(), sequence),
        };
        let mut logits = vec![0.0; self.vocab()];
        self.head.apply(&x, &mut logits);
        probes::head_done();
        let fed = u32::try_from(tokens.len()).expect("chunks fit in u32");
        sequence.next = Position(sequence.next.0 + fed);
        probes::forward_done(tokens.len());
        logits
    }
}

impl Block<'_> {
    /// Runs the tokens of `stream` through attention, its copies collapsed by `pre`, then through
    /// the experts; gives the weights that collapse the copies for the next block.
    fn forward(
        &self,
        stream: &mut [f32],
        pre: &[f32],
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
        config: &Config,
    ) -> Vec<f32> {
        let (copies, eps) = (config.hyper.copies, config.norm_eps);
        let tokens = stream.len() / (copies * config.dim);
        probes::attention_start(self.layer, tokens);
        let attention_mixes = self.attention_hyper.mix(stream);
        let x = collapsed(stream, pre, copies, &self.attention_norm, eps);
        let mut out = vec![0.0; x.len()];
        self.attention.forward(&x, start, memory, handoff, &mut out);
        expand(&attention_mixes, &out, stream);
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        let moe_mixes = self.moe_hyper.mix(stream);
        // The experts read the copies as attention's coefficients collapse them.
        let x = collapsed(stream, &pres(&attention_mixes), copies, &self.moe_norm, eps);
        self.moe.apply(&x, &mut out);
        expand(&moe_mixes, &out, stream);
        probes::moe_done(self.layer);
        pres(&moe_mixes)
    }
}

impl Block<'_> {
    /// [`Block::forward`] with `streams` on the GPU of `on_gpu`, after `last` is added to them;
    /// the experts still read and write the host's memory. Gives the experts' output and
    /// coefficients.
    fn forward_on_gpu(
        &self,
        on_gpu: &OnGpu,
        streams: &mut CudaSlice<f32>,
        last: &Pending,
        start: Position,
        memory: &mut Memory,
        handoff: &mut Handoff,
    ) -> Result<Pending, GpuError> {
        let (kernels, eps) = (&on_gpu.kernels, on_gpu.eps);
        let gpu = kernels.gpu;
        let [attention_norm, moe_norm] = &on_gpu.norms[self.layer];
        let (output, c) = (last.output.as_ref(), &last.coefficients);
        let (x, inverse_rms) =
            expand_and_collapse(kernels, output, streams, c, attention_norm, eps)?;
        let tokens = inverse_rms.len();
        probes::attention_start(self.layer, tokens);
        let attention_mixes = self
            .attention_hyper
            .mix_on_gpu(kernels, streams, &inverse_rms)?;
        let vectors = &on_gpu.attention[self.layer];
        let output =
            (self.attention).forward_on_gpu(kernels, vectors, &x, start, memory, handoff)?;
        probes::attention_done(self.layer);
        probes::moe_start(self.layer, tokens);
        // The experts read the copies as attention's coefficients collapse them.
        let (x, inverse_rms) = expand_and_collapse(
            kernels,
            Some(&output),
            streams,
            &attention_mixes,
            moe_norm,
            eps,
        )?;
        let moe_mixes = self.moe_hyper.mix_on_gpu(kernels, streams, &inverse_rms)?;
        let x = gpu.download(&x)?;
        let mut out = vec![0.0; x.len()];
        self.moe.apply(&x, &mut out);
        let output = gpu.upload(&out)?;
        probes::moe_done(self.layer);
        Ok(Pending {
            output: Some(output),
            coefficients: moe_mixes,
        })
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
