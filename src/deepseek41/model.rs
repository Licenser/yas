//! The DeepSeek-V4.1 model: runs a sequence's tokens through every block and gives each the
//! logits of the token after it.

#[cfg(test)]
mod tests;

use crate::deepseek41::attention::{Attention, Handoff, Memory};
use crate::deepseek41::config::Config;
use crate::deepseek41::engram::{Engram, Lookback, NgramHash};
use crate::deepseek41::hyper::{HyperConnection, Mix, collapse};
use crate::deepseek41::load::{LoadError, Loader, Sublayer};
use crate::deepseek41::moe::Moe;
use crate::gguf::Gguf;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::matrix::Resident;
use crate::ops::rms_norm;
use crate::probes;
use crate::tokens::{Position, TokenId};
use crate::weights::Weights;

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
}

/// The error of copying layer `layer`'s routed experts to a GPU.
fn experts_failed(layer: usize) -> impl FnOnce(GpuError) -> LoadError {
    move |source| LoadError::Gpu {
        name: format!("blk.{layer}.ffn_*_exps.weight"),
        source,
    }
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

/// What a sequence keeps between its chunks.
#[derive(Clone, Debug)]
pub struct Sequence {
    memory: Memory,
    lookback: Lookback,
    /// The position of the sequence's next token.
    next: Position,
}

impl<'a> Model<'a> {
    /// The model in `gguf`, which `config` describes, with the weights it multiplies on the first
    /// of `gpus`, then as many routed experts as fit on each of them in turn, from the first layer
    /// on; the rest of the routed experts in memory, a region per layer.
    ///
    /// # Errors
    ///
    /// [`LoadError`] naming the tensor at fault.
    pub fn load(gguf: &'a Gguf, config: Config, gpus: &'a [Gpu]) -> Result<Self, LoadError> {
        let mut model = Self::build(gguf, config, gpus.first())?;
        for gpu in gpus {
            let free = gpu.free().map_err(experts_failed(0))?;
            model.place_experts(gguf, &mut [(gpu, Bytes(free.0.saturating_sub(SPARE.0)))])?;
        }
        model.read_in_experts(gguf)?;
        Ok(model)
    }

    /// The model with the weights it multiplies on `gpu` where it has a kernel for them, else in
    /// memory; but for the routed experts, which stay in the model's file.
    fn build(gguf: &'a Gguf, config: Config, gpu: Option<&'a Gpu>) -> Result<Self, LoadError> {
        let loader = Loader::new(gguf, config.clone());
        let loader = match gpu {
            Some(gpu) => loader.onto(gpu),
            None => loader,
        };
        let ngrams = loader.ngram_hash()?;
        let block = |layer| {
            let (attention_norm, moe_norm) = loader.norms(layer)?;
            Ok(Block {
                layer,
                engram: match &ngrams {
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
        };
        let blocks = (0..config.layers.len())
            .map(block)
            .collect::<Result<_, LoadError>>()?;
        let (norm, head) = loader.head()?;
        Ok(Self {
            embedding: loader.embedding()?,
            blocks,
            norm,
            head,
            ngrams,
            config,
        })
    }

    /// Reads the routed experts still in the model's file into memory, a region per layer.
    fn read_in_experts(&mut self, gguf: &Gguf) -> Result<(), LoadError> {
        for block in &mut self.blocks {
            block
                .moe
                .read_in(gguf)
                .map_err(|source| LoadError::Memory {
                    name: format!("blk.{}.ffn_*_exps.weight", block.layer),
                    source,
                })?;
        }
        Ok(())
    }

    /// Reads the routed experts still in `gguf`'s files onto each GPU of `rooms` in turn, from the
    /// first layer on, while they fit in what is left of its room.
    fn place_experts(
        &mut self,
        gguf: &Gguf,
        rooms: &mut [(&'a Gpu, Bytes)],
    ) -> Result<(), LoadError> {
        for (gpu, room) in rooms {
            for block in &mut self.blocks {
                block
                    .moe
                    .place_experts(gguf, gpu, room)
                    .map_err(experts_failed(block.layer))?;
            }
        }
        Ok(())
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

    /// Feeds `tokens` to `sequence` and gives the logits of the token after the last of them.
    ///
    /// # Panics
    ///
    /// When `tokens` is empty, a token is outside the vocabulary, or `sequence` is not of this
    /// model.
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        let last = tokens.len().checked_sub(1).expect("a chunk holds a token");
        probes::forward_start(tokens.len(), sequence.next);
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let mut stream = vec![0.0; tokens.len() * copies * dim];
        for (token, copies) in tokens.iter().zip(stream.chunks_exact_mut(copies * dim)) {
            let (first, rest) = copies.split_at_mut(dim);
            self.embedding.matrix().row(token.0 as usize, first);
            for copy in rest.chunks_exact_mut(dim) {
                copy.copy_from_slice(first);
            }
        }
        let hashes = self
            .ngrams
            .as_ref()
            .map(|n| n.hash(tokens, &mut sequence.lookback));
        // The first attention reads the first copy alone.
        let mut pre = vec![0.0; tokens.len() * copies];
        pre.iter_mut()
            .step_by(copies)
            .for_each(|weight| *weight = 1.0);
        let mut handoff = Handoff::new(tokens.len());
        for block in &self.blocks {
            if let Some(engram) = &block.engram {
                probes::engram_start(block.layer, tokens.len());
                engram.apply(
                    hashes.as_ref().expect("a model with an engram hashes"),
                    &mut stream,
                );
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
        let stream = &stream[last * copies * dim..];
        let x = collapsed(
            stream,
            &pre[last * copies..],
            copies,
            &self.norm,
            self.config.norm_eps,
        );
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
