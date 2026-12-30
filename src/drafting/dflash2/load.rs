//! A `DFlash 2` drafter out of a model file.

use super::selector::Selector;
use super::{Convolution, Dflash2, Kept, Layer, PAIR};
use crate::attention::at::At;
use crate::attention::{AttentionKernels, Pairs, Prepare};
use crate::experts::Expert;
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::placement::{Cut, plan_weights};
use crate::gpu::{Bytes, Gpu, GpuError, Slice};
use crate::model_files::{Metadata, ModelFiles};
use crate::rows::RowKernels;
use crate::sequence::{STEP, Sequence, window_slots};
use crate::settings::{self, ConfigError};
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use half::f16;
use std::f32::consts::SQRT_2;

/// What a file of drafters calls their architecture, and the setting that this one has alone among them.
const ARCHITECTURE: &str = "dflash";
const OWN: &str = "dflash.selector_rank";

/// The rows of the backbone's last tokens that a convolution reads for a row: its own and the one before.
const KERNEL: usize = 2;

/// Why a drafter cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// A drafter's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub layers: usize,
    /// The tokens of a block: the one that the backbone's logits gave, then those it drafts.
    pub block: usize,
    /// The token that stands for one yet to be drafted.
    pub mask: TokenId,
    /// The backbone's layers whose inputs it reads.
    pub targets: Vec<usize>,
    /// How many of the last positions a layer attends over.
    pub window: usize,
    /// Whether a token of a block attends over none of those after it, and what is read of a target's input: the row
    /// that its first part reads where it is so, else the mean of the streams.
    pub causal: bool,
    pub dim: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    /// How many values of a row share a gate of a convolution.
    pub group: usize,
    pub rank: usize,
    /// How many of a row's likeliest tokens the selector picks among.
    pub candidates: usize,
}

impl Settings {
    /// Whether the file of `metadata` holds such a drafter.
    #[must_use]
    pub fn are_in(metadata: &Metadata) -> bool {
        metadata
            .str("general.architecture")
            .is_ok_and(|name| name == ARCHITECTURE)
            && metadata.get(OWN).is_some()
    }

    /// Those in `metadata`, for a backbone of `layers` layers with rows of `dim` values.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when one is missing or not one that yas runs.
    pub fn from_metadata(
        metadata: &Metadata,
        [layers, dim]: [usize; 2],
    ) -> Result<Self, ConfigError> {
        let read = &settings::Settings::new(metadata, ARCHITECTURE, &[]);
        let tokenizer = settings::Settings::new(metadata, "tokenizer.ggml", &[]);
        let settings = Self {
            layers: read.size("block_count")?,
            block: read.size("block_size")?,
            mask: TokenId(tokenizer.integer("mask_token_id")?),
            targets: read.sizes("target_layers")?,
            window: read.size("attention.sliding_window")?,
            causal: read.bool("attention.causal")?,
            dim: read.size("embedding_length")?,
            hidden: read.size("feed_forward_length")?,
            heads: read.size("attention.head_count")?,
            kv_heads: read.size("attention.head_count_kv")?,
            head_dim: read.size("attention.key_length")?,
            rope_base: read.float("rope.freq_base")?,
            eps: read.float("attention.layer_norm_rms_epsilon")?,
            group: read.size("conv_group_size")?,
            rank: read.size("selector_rank")?,
            candidates: read.size("selector_top_k")?,
        };
        let s = &settings;
        read.honoured("conv_kernel_size", settings::Settings::size, |rows| {
            rows == KERNEL
        })?;
        for (name, holds, reason) in [
            (
                "embedding_length",
                s.dim == dim,
                "must be the backbone's width",
            ),
            (
                "target_layers",
                s.targets.iter().all(|&layer| layer < layers),
                "must be layers of the backbone",
            ),
            (
                "attention.key_length",
                2 * s.head_dim == PAIR,
                "must be 128",
            ),
            (
                "attention.head_count_kv",
                s.kv_heads.is_multiple_of(2) && s.heads.is_multiple_of(s.kv_heads),
                "must be even and divide the heads",
            ),
            (
                "conv_group_size",
                s.group.is_multiple_of(4) && s.dim.is_multiple_of(s.group),
                "must be fours that divide the width",
            ),
            (
                "block_size",
                (2..=STEP).contains(&s.block),
                "must be 2 to 16",
            ),
        ] {
            read.check(name, holds, reason)?;
        }
        Ok(settings)
    }

    /// What a sequence keeps for it.
    pub(super) fn kept_bytes(&self) -> Bytes {
        let row = self.kv_heads * self.head_dim * size_of::<f16>();
        Bytes(2 * self.layers * window_slots(self.window) * row)
    }

    /// How a block's heads are prepared, the first of its tokens at position `first`.
    pub(super) fn prepare<'w>(&self, norm: Option<&'w Slice<f32>>, first: usize) -> Prepare<'w> {
        Prepare {
            norm,
            rope_dim: self.head_dim,
            rope_base: self.rope_base,
            pairs: Pairs::Halves,
            at: At::Line(first),
            eps: self.eps,
        }
    }
}

impl<'a> Dflash2<'a> {
    /// The drafter in `files` for a backbone of `layers` layers and `vocab` tokens with rows of `dim` values, on `gpu`,
    /// its selector's codebooks left in the file.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when its settings or tensors are not such a drafter's, or `gpu` cannot hold it.
    pub fn load(
        files: &'a ModelFiles,
        gpu: &'a Gpu,
        [layers, dim, vocab]: [usize; 3],
    ) -> Result<Self, LoadError> {
        let settings = Settings::from_metadata(files.metadata(), [layers, dim])?;
        let (s, tensors) = (&settings, &Tensors::new(files));
        let up = |name: &str, shape: &[usize]| -> Result<_, LoadError> {
            Ok(gpu.upload(&tensors.floats(name, shape)?)?)
        };
        let mut drafter = Self {
            gpu,
            rows: RowKernels::new(gpu)?,
            attention: AttentionKernels::new(gpu)?,
            context: tensors.weights("fc.weight", s.targets.len() * dim, dim)?,
            context_norm: up("enc.output_norm.weight", &[dim])?,
            layers: (0..s.layers)
                .map(|l| layer(tensors, s, l, gpu))
                .collect::<Result<_, _>>()?,
            norm: up("output_norm.weight", &[dim])?,
            selector: Selector {
                hidden: tensors.weights("selector_hidden.weight", dim, s.rank)?,
                before: tensors.matrix("selector_predecessor.weight", s.rank, vocab)?,
                after: tensors.matrix("selector_successor.weight", s.rank, vocab)?,
            },
            settings,
        };
        let mut plan = Plan::new(files);
        let placed = plan_weights(&mut plan, Some(gpu), drafter.weights_mut(), Cut::Rows)?;
        let mut read = plan.read()?;
        placed.settle(&mut read);
        Ok(drafter)
    }

    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let layers = self.layers.iter_mut().flat_map(|layer| {
            let gates = layer
                .convolutions
                .iter_mut()
                .map(|convolution| &mut convolution.gates);
            gates
                .chain(&mut layer.attention)
                .chain(layer.feed.weights_mut())
        });
        [&mut self.context, &mut self.selector.hidden]
            .into_iter()
            .chain(layers)
    }

    /// What it keeps of a sequence that holds nothing yet.
    #[must_use]
    pub fn memory(&self) -> Sequence<Kept> {
        Sequence::new(Kept::new(&self.settings), TokenCount(u32::MAX))
    }
}

/// Layer `l` of a drafter of `settings` in `tensors`, its matrices still in the file.
fn layer<'a>(
    tensors: &Tensors<'a>,
    settings: &Settings,
    l: usize,
    gpu: &Gpu,
) -> Result<Layer<'a>, LoadError> {
    let s = settings;
    let name = |part: &str| format!("blk.{l}.{part}");
    let (q, kv) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
    let norm = |part: &str, len| tensors.floats(&name(part), &[len]);
    let convolution = |part: &str| -> Result<_, LoadError> {
        let gates = 2 * KERNEL * (s.dim / s.group);
        let base = tensors.floats(&name(&format!("{part}_conv_base")), &[s.dim, KERNEL, 2])?;
        Ok(Convolution {
            base: gpu.upload(&base)?,
            gates: tensors.weights(&name(&format!("{part}_conv_proj.weight")), s.dim, gates)?,
            group: s.group,
        })
    };
    let weights = |part: &str, cols, rows| tensors.weights(&name(part), cols, rows);
    let mut q_norm = norm("attn_q_norm.weight", s.head_dim)?;
    // A pair of heads is twice as wide, and scores are divided by the root of the width.
    for weight in &mut q_norm {
        *weight *= SQRT_2;
    }
    let feed = Matrices::gated(
        weights("ffn_gate.weight", s.dim, s.hidden)?,
        weights("ffn_up.weight", s.dim, s.hidden)?,
        weights("ffn_down.weight", s.hidden, s.dim)?,
    );
    Ok(Layer {
        norms: [
            gpu.upload(&norm("attn_norm.weight", s.dim)?)?,
            gpu.upload(&norm("ffn_norm.weight", s.dim)?)?,
        ],
        convolutions: [convolution("attn")?, convolution("ffn")?],
        attention: [
            weights("attn_q.weight", s.dim, q)?,
            weights("attn_k.weight", s.dim, kv)?,
            weights("attn_v.weight", s.dim, kv)?,
            weights("attn_output.weight", q, s.dim)?,
        ],
        head_norms: [
            gpu.upload(&q_norm)?,
            gpu.upload(&norm("attn_k_norm.weight", s.head_dim)?)?,
        ],
        feed: Expert::new(feed, Activation::SwiGlu { limit: 0.0 }),
    })
}
