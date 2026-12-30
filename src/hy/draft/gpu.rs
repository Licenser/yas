//! Drafts of a block on the GPU that runs the model's layers.

use super::{Draft, DraftSettings, DraftWeights, Drafter, drafted};
use crate::attention::AttentionKernels;
use crate::attention::latent::LatentKernels;
use crate::gpu::{Buffer, Gpu, GpuError, INT8_GROUP, Slice, View};
use crate::hy::attention::gpu::{Constants, Kernels};
use crate::hy::memory::Sequence;
use crate::hy::model::{Handed, Handout, Model};
use crate::index::IndexKernels;
use crate::payoff::Plan as Payoff;
use crate::rows::{Norm, RowKernels, Squares};
use crate::tokens::TokenId;

/// What a drafter's stages run with on the GPU that holds their matrices.
#[derive(Debug)]
pub(super) struct OnGpu<'a> {
    kernels: Kernels<'a>,
    stages: Vec<StageOnGpu>,
    /// The norms of the first token's embedding and of the model's last row, one after the other.
    fusion: Buffer<f32>,
    /// The norm before the model's head.
    norm: Buffer<f32>,
    /// The norms of a block's row and of the embedding of the token before, one after the other.
    correction: Buffer<f32>,
    /// By draft, what its correction is scaled by.
    scales: Buffer<f32>,
}

/// The norms of a stage and what its attention adds.
#[derive(Debug)]
struct StageOnGpu {
    before: Buffer<f32>,
    constants: Constants,
    after: Buffer<f32>,
    feed: Buffer<f32>,
}

impl<'a> OnGpu<'a> {
    /// What the stages of `weights` run with on `gpu`.
    pub fn new(
        gpu: &'a Gpu,
        settings: &DraftSettings,
        weights: &DraftWeights,
    ) -> Result<Self, GpuError> {
        let (sizes, indexer) = (&settings.stages.attention, &settings.stages.indexer);
        let takes = crate::hy::attention::gpu::takes(sizes, indexer);
        GpuError::unless(takes, format_args!("attention of {sizes:?}, {indexer:?}"))?;
        let latent = LatentKernels::new(gpu)?;
        (settings.stages.layers.iter()).try_for_each(|stage| latent.takes(stage.heads))?;
        let stages = weights.stages.iter().map(|stage| {
            Ok(StageOnGpu {
                before: gpu.upload(&stage.before)?,
                constants: stage.attention.constants_on(gpu)?,
                after: gpu.upload(&stage.after)?,
                feed: gpu.upload(&stage.feed_norm)?,
            })
        });
        let (fusion, correction) = (&weights.fusion, &weights.correction);
        let both = |first: &[f32], second: &[f32]| gpu.upload(&[first, second].concat());
        Ok(Self {
            kernels: Kernels {
                rows: RowKernels::new(gpu)?,
                attention: AttentionKernels::new(gpu)?,
                latent,
                index: IndexKernels::new(gpu)?,
            },
            stages: stages.collect::<Result<_, GpuError>>()?,
            fusion: both(&fusion.embed_norm, &fusion.hidden_norm)?,
            norm: gpu.upload(&weights.norm)?,
            correction: both(&correction.hidden_norm, &correction.embed_norm)?,
            scales: gpu.upload(&correction.scales)?,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        self.kernels.rows.gpu
    }

    /// `first` and `second`, a row each, one after the other and normed by the halves of `norm`.
    fn joined(
        &self,
        first: &View<f32>,
        second: &View<f32>,
        norm: &Slice<f32>,
        eps: f32,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, dim) = (self.gpu(), first.len());
        // SAFETY: the copies write both halves.
        let mut joined = unsafe { gpu.unwritten::<f32>(2 * dim) }?;
        gpu.copy_into(first, &mut joined.slice_mut(..dim))?;
        gpu.copy_into(second, &mut joined.slice_mut(dim..))?;
        self.kernels
            .rows
            .norm_rows(&mut joined, &by(norm, dim, eps))?;
        Ok(joined)
    }
}

/// The norm of rows of `width` values by `weight`.
fn by(weight: &Slice<f32>, width: usize, eps: f32) -> Norm<'_> {
    Norm {
        weight,
        width,
        eps,
        squares: Squares::Floats,
    }
}

impl<'a> Drafter<'a> {
    /// [`Drafter::draft_from`] on the GPU of `on_gpu`.
    pub(super) fn draft_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        model: &Model,
        sequence: &mut Sequence,
        anchor: TokenId,
        handed: &Handed,
        plan: &Payoff,
    ) -> Result<Draft, GpuError> {
        let (w, config) = (&self.weights, &self.settings.stages);
        let (kernels, gpu) = (&on_gpu.kernels, on_gpu.gpu());
        let (rows, dim, eps) = (&kernels.rows, config.dim, config.norm_eps);
        let stands = self.stands(sequence).on(gpu, config.attention.in_turn)?;
        let (Handout::Gpu { rows: heads, lists }, row) = (&*handed.out, handed.row) else {
            unreachable!("a model on a GPU hands out rows there");
        };
        let mut x = model.embedded(&self.block(anchor));
        // TODO: fuse on the GPU, for a wait less a block.
        let embedding = gpu.upload(&x[..dim])?;
        let hidden = gpu.suffix(heads, row * dim)?;
        let joined = on_gpu.joined(
            &embedding.slice(..),
            &hidden.slice(..dim),
            &on_gpu.fusion,
            eps,
        )?;
        let fused = w.fusion.project.apply_on_gpu(gpu, &joined)?;
        w.fusion.add(&mut x, &gpu.download(&fused)?);
        let mut x = gpu.upload(&x)?;
        let int8 = dim.is_multiple_of(INT8_GROUP);
        let layers = &mut sequence.parts_mut().layers;
        for (s, (stage, on_gpu)) in w.stages.iter().zip(&on_gpu.stages).enumerate() {
            let picked = config.indexer.picked();
            let list = lists[s].as_ref();
            let list = list.map(|list| list.slice(row * picked..(row + 1) * picked));
            let kept = &mut layers[self.settings.targets[s]];
            let read = rows.normed_rows(&x, &by(&on_gpu.before, dim, eps), int8)?;
            let mut out = (stage.attention).over_on_gpu(
                kernels,
                &on_gpu.constants,
                read.tokens(),
                &stands,
                kept,
                list,
            )?;
            rows.norm_rows(&mut out, &by(&on_gpu.after, dim, eps))?;
            rows.add(&mut x, &out)?;
            let read = rows.normed_rows(&x, &by(&on_gpu.feed, dim, eps), int8)?;
            let fed = stage.feed.alone_on_gpu(rows, read.tokens())?;
            rows.add(&mut x, &fed)?;
        }
        let read = rows.normed_rows(&x, &by(&on_gpu.norm, dim, eps), int8)?;
        // TODO: find each draft by a rough copy of the head, as DeepSeek's drafter does.
        let mut logits = model.head_on_gpu(gpu, read.tokens())?;
        let (vocab, read) = (model.vocab(), read.floats());
        // TODO: read the confidence head on the GPU, for a copy less a block and one less a draft.
        let confidence = (w.confidence.as_ref())
            .map(|confidence| Ok::<_, GpuError>((confidence, gpu.download(read)?)))
            .transpose()?;
        drafted(plan, self.settings.drafts, |s, before| {
            let before = gpu.upload(&model.embedded(&[before.unwrap_or(anchor)]))?;
            let row = gpu.suffix(read, s * dim)?;
            let joined = on_gpu.joined(
                &row.slice(..dim),
                &before.slice(..),
                &on_gpu.correction,
                eps,
            )?;
            let c = &w.correction;
            let scale = on_gpu.scales.slice(s..=s);
            let low = c.network.weighed_on_gpu(rows, (&joined).into(), &scale)?;
            let change = c.out.apply_on_gpu(gpu, &low)?;
            let mut logits = logits.slice_mut(s * vocab..(s + 1) * vocab);
            let likeliest = rows.likeliest_with_chances(&mut logits, 1, Some(&change))?;
            let sure = match &confidence {
                Some((confidence, block)) => {
                    confidence.chance(&block[s * dim..][..dim], &gpu.download(&low)?)
                }
                None => likeliest[0].chance,
            };
            Ok((likeliest[0].token, sure))
        })
    }
}
