//! Drafting with a model's own next-token layer: from the trunk's row after a token and the token
//! that follows it, the layer makes a row of its own, which tells the token after that one.

use super::behind::{Behind, Read};
use super::head_ids::HeadIds;
use super::rough_head::{self, Named, RoughHead, Scored};
use crate::experts::STEP_TOKENS;
use crate::gpu::{Buffer, Bytes, Gpu, GpuError, GpuMatrix, Slice, TokenFloats, Tokens, View};
use crate::payoff::Plan;
use crate::rows::{Likeliest, RowKernels, candidates};
use crate::sequence::{Part, Walk};
use crate::tokens::TokenId;
use crate::weights::{LowRank, Weights};
use std::iter;
use std::time::{Duration, Instant};

/// The trunk's rows a sequence keeps for the next-token layer at most: fewer than a few tokens'
/// before the layer catches up, the one before them, and those of a pass of a few.
pub(crate) const KEPT: usize = 2 * STEP_TOKENS;

/// The ids a draft's head reads besides those its sequence has read: the vocabulary's first.
pub(crate) const FIRST_IDS: usize = 32_768;

/// What a conversation remembers of the next-token layer in host memory alone.
#[derive(Clone, Debug)]
pub struct NextNotes {
    /// What the layer has yet to read.
    behind: Behind,
    /// The ids that a draft's head reads.
    ids: HeadIds,
}

impl NextNotes {
    /// Those of a sequence that holds nothing yet, whose drafts' heads read the first ids that `rough`
    /// holds, or [`FIRST_IDS`] without one.
    #[must_use]
    pub fn new(rough: Option<&RoughHead>) -> Self {
        Self {
            behind: Behind::default(),
            ids: rough.map_or_else(|| HeadIds::new(FIRST_IDS), RoughHead::head_ids),
        }
    }

    /// How many tokens the layer has read.
    #[must_use]
    pub const fn read(&self) -> usize {
        self.behind.read()
    }

    /// How many tokens the trunk read that the layer has yet to read.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.behind.tokens().len()
    }

    /// Takes in a pass of the trunk over `tokens`, as [`Behind::passed`] does.
    pub fn passed(&mut self, tokens: &[TokenId]) {
        self.behind.passed(tokens);
        self.ids.read(tokens);
    }
}

/// `rows` of `width` floats apart: those before the last where there are any, and the last.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold or copy them.
pub fn split_last(
    gpu: &Gpu,
    rows: Buffer<f32>,
    width: usize,
) -> Result<(Option<Buffer<f32>>, Buffer<f32>), GpuError> {
    let first = rows.len() - width;
    if first == 0 {
        return Ok((None, rows));
    }
    // SAFETY: the copy writes every value.
    let mut before = unsafe { gpu.unwritten(first) }?;
    gpu.copy_into(&rows.slice(..first), &mut before.slice_mut(..))?;
    Ok((Some(before), gpu.suffix(&rows, first)?))
}

/// What a sequence keeps on the GPU for the next-token layer beside the layer's own state. The
/// layer reads the tokens of a [`Read`], each beside its row of the trunk's: by `keep` for what its
/// later reads need of them, by `block` for its row after the last of them too.
pub struct NextRows {
    /// The trunk's rows that the layer has yet to read, from the first in room for [`KEPT`].
    kept: Part<f32>,
    /// The floats of a row.
    width: usize,
    /// The output's rows of the ids past the first, gathered when a draft asks after those change.
    head: Option<LaterRows>,
}

/// The rows that a draft's head reads of the ids past the first; beside a [`RoughHead`] with room for
/// those of its candidates.
struct LaterRows {
    ids: HeadIds,
    /// The output's.
    output: GpuMatrix,
    /// Those of a change to the output.
    change: Option<GpuMatrix>,
}

impl LaterRows {
    /// Those of `ids` past the first, `room` more after them, of `output` and the rows of a `change`;
    /// none where there would be no row.
    fn gathered(
        gpu: &Gpu,
        ids: &HeadIds,
        room: usize,
        output: &GpuMatrix,
        change: Option<&GpuMatrix>,
    ) -> Result<Option<Self>, GpuError> {
        let runs: Vec<u32> = ids.later().iter().map(|token| token.0).collect();
        if runs.len() + room == 0 {
            return Ok(None);
        }
        let later: Vec<u32> = (runs.iter())
            .flat_map(|&start| start..start + ids.run())
            .collect();
        let of = |matrix| gpu.gathered_rows(matrix, &later, room);
        Ok(Some(Self {
            ids: ids.clone(),
            output: if output.is_in_stq() {
                gpu.gathered_runs(output, &runs)?
            } else {
                of(output)?
            },
            change: change.map(of).transpose()?,
        }))
    }
}

impl NextRows {
    /// Those of a sequence that holds nothing yet, for a trunk whose rows are `width` wide.
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            kept: Part::state(KEPT * width),
            width,
            head: None,
        }
    }

    /// Shows its part to `walk`, after the trunk read `next` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        walk.part(&mut self.kept, next)
    }

    /// The bytes of the head's rows, which no mark and no copy keeps.
    #[must_use]
    pub fn beside(&self) -> Bytes {
        let rows = self
            .head
            .iter()
            .flat_map(|head| iter::once(&head.output).chain(&head.change));
        Bytes(rows.map(|rows| rows.bytes().len()).sum())
    }

    /// Has the layer read what it has yet to of the rows kept, where that is a few tokens or more;
    /// the trunk's last pass then stays read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn catch_up(
        &mut self,
        gpu: &Gpu,
        notes: &mut NextNotes,
        keep: impl FnOnce(&Read, &View<f32>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        if notes.waiting() < STEP_TOKENS {
            return Ok(());
        }
        let width = self.width;
        let read = notes.behind.catch_up();
        let count = read.tokens.len();
        let kept = self.kept.on_gpu_mut();
        keep(&read, &kept.slice(..count * width))?;
        let (mut first, last) = kept.split_at_mut(count * width);
        gpu.copy_into(&last.slice(..width), &mut first.slice_mut(..width))
    }

    /// Keeps the `rows` of a trunk pass over `tokens` for the layer, which catches up on what it
    /// has yet to read once that is a few tokens or more, but for a pass that can be taken `back`
    /// with the next.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn keep(
        &mut self,
        gpu: &Gpu,
        notes: &mut NextNotes,
        tokens: &[TokenId],
        rows: &Slice<f32>,
        back: bool,
        keep: impl FnOnce(&Read, &View<f32>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let width = self.width;
        let before = notes.behind.rows();
        notes.passed(tokens);
        let held = notes.behind.rows();
        let kept = self.kept.on_gpu_mut();
        if back || notes.waiting() < STEP_TOKENS {
            let mut to = kept.slice_mut(before * width..held * width);
            return gpu.copy_into(&rows.slice(..), &mut to);
        }
        // SAFETY: the copies write every row.
        let mut all = unsafe { gpu.unwritten::<f32>(held * width) }?;
        gpu.copy_into(
            &kept.slice(..before * width),
            &mut all.slice_mut(..before * width),
        )?;
        gpu.copy_into(&rows.slice(..), &mut all.slice_mut(before * width..))?;
        let read = notes.behind.catch_up();
        let count = read.tokens.len();
        keep(&read, &all.slice(..count * width))?;
        gpu.copy_into(&all.slice(count * width..), &mut kept.slice_mut(..width))
    }

    /// The layer's drafts after `token`, the trunk's next, with their chances among the ids its head
    /// reads: up to `most`, as far as a step of `plan` goes by the chances' product; and the time
    /// the drafts after the first took. `head` gives what `output` reads of a row of the layer's;
    /// where there is a `rough` head, it names the ids whose rows of `output` tell the likeliest.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        kernels: &RowKernels,
        notes: &mut NextNotes,
        token: TokenId,
        most: usize,
        plan: &Plan,
        output: &Weights,
        rough: Option<&RoughHead>,
        mut block: impl FnMut(&Read, &View<f32>) -> Result<Buffer<f32>, GpuError>,
        head: impl Fn(&Slice<f32>) -> Result<TokenFloats, GpuError>,
    ) -> Result<(Vec<Likeliest>, Duration), GpuError> {
        let width = self.width;
        let mut drafts: Vec<Likeliest> = Vec::with_capacity(most);
        let read = notes.behind.read_with(token);
        let count = read.tokens.len();
        let at = read.start + count - 1;
        let mut latest = block(&read, &self.kept.on_gpu().slice(..count * width))?;
        let mut chance = 1.0;
        let mut first = None;
        loop {
            let x = head(&latest)?;
            let Some(drafted) = self.drafted(kernels, (output, rough), x.tokens(), &notes.ids)?
            else {
                break;
            };
            chance *= drafted.chance;
            drafts.push(drafted);
            first.get_or_insert_with(Instant::now);
            if drafts.len() == most || !plan.goes_on(drafts.len(), chance) {
                break;
            }
            // A later draft's rows of the layer stand until the layer reads their position again.
            let read = Read {
                start: at + drafts.len(),
                tokens: vec![drafted.token],
            };
            latest = block(&read, &latest.slice(..))?;
        }
        let further = first.map_or(Duration::ZERO, |first| first.elapsed());
        Ok((drafts, further))
    }

    /// The likeliest id after the head's row `x`, and its chance, over the rows of `ids` where
    /// `output` is on the GPU, else over every id, as where it is changed or in STQ or EXL3 without a `rough` head.
    fn drafted(
        &mut self,
        kernels: &RowKernels,
        (output, rough): (&Weights, Option<&RoughHead>),
        x: Tokens<'_>,
        ids: &HeadIds,
    ) -> Result<Option<Likeliest>, GpuError> {
        let gpu = kernels.gpu;
        let (weights, change) = output.change_on(gpu);
        let on_gpu = (weights.matrix_on(gpu)).filter(|output| output.rows() >= ids.first());
        let exact = rough.filter(|rough| rough.is_exact());
        if let Some((on_gpu, exact)) = on_gpu.zip(exact) {
            return self.drafted_exactly(kernels, (on_gpu, change, exact), x, ids);
        }
        let on_gpu = on_gpu.and_then(|output| Some((output, output.first_rows(ids.first())?)));
        let Some((on_gpu, first)) = on_gpu.filter(|_| change.is_none() || rough.is_some()) else {
            let mut logits = output.apply_on_gpu(gpu, x)?;
            let likeliest = kernels.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
            return Ok(likeliest.first().copied());
        };
        if !(self.head.as_ref()).is_some_and(|held| held.ids.shares(ids)) {
            let room = rough.map_or(0, |rough| candidates(rough.ids()));
            let changed = change.and_then(|change| change.rows_on(gpu));
            self.head = LaterRows::gathered(gpu, ids, room, on_gpu, changed)?;
        }
        if let (Some(rough), Some(later)) = (rough, &mut self.head) {
            let Scored { logits, change } = rough.score(kernels, change, x)?;
            let output = Named {
                first: &first,
                rows: &mut later.output,
                x,
            };
            let change = change.as_ref().map(|change| Named {
                first: &change.first,
                rows: later.change.as_mut().expect("rows of the change"),
                x: Tokens::Floats(&change.x),
            });
            let parts = iter::once(output).chain(change);
            let likeliest = rough_head::likeliest(kernels, &logits, parts)?;
            return Ok(Some(Likeliest {
                token: ids.id(likeliest.token.0 as usize),
                ..likeliest
            }));
        }
        // SAFETY: the products and copies write every logit.
        let mut logits = unsafe { gpu.unwritten::<f32>(ids.rows()) }?;
        let mut at = 0;
        let later = self.head.as_ref().map(|later| &later.output);
        for part in [Some(&first), later].into_iter().flatten() {
            // SAFETY: `apply` writes every product.
            let mut products = unsafe { gpu.unwritten::<f32>(part.rows()) }?;
            part.apply(gpu, x, &mut products)?;
            let mut to = logits.slice_mut(at..at + part.rows());
            gpu.copy_into(&products.slice(..), &mut to)?;
            at += part.rows();
        }
        let likeliest = kernels.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
        Ok(likeliest.first().map(|drafted| Likeliest {
            token: ids.id(drafted.token.0 as usize),
            ..*drafted
        }))
    }

    /// [`NextRows::drafted`] over the rows of `ids` with an `exact` head, of an `output` with the `change` to it.
    fn drafted_exactly(
        &mut self,
        kernels: &RowKernels,
        (output, change, exact): (&GpuMatrix, Option<&LowRank>, &RoughHead),
        x: Tokens<'_>,
        ids: &HeadIds,
    ) -> Result<Option<Likeliest>, GpuError> {
        let gpu = kernels.gpu;
        if !(self.head.as_ref()).is_some_and(|held| held.ids.shares(ids)) {
            let changed = change.and_then(|change| change.rows_on(gpu));
            self.head = LaterRows::gathered(gpu, ids, 0, output, changed)?;
        }
        let Scored { mut logits, change } = exact.score(kernels, change, x)?;
        if let Some(later) = &self.head {
            let mut products = rough_head::products(gpu, &later.output, x)?;
            if let Some((rows, change)) = later.change.as_ref().zip(change) {
                let added = rough_head::products(gpu, rows, Tokens::Floats(&change.x))?;
                kernels.add(&mut products, &added)?;
            }
            let first = logits.len();
            // SAFETY: the copies write every logit.
            let mut all = unsafe { gpu.unwritten::<f32>(first + products.len()) }?;
            gpu.copy_into(&logits.slice(..), &mut all.slice_mut(..first))?;
            gpu.copy_into(&products.slice(..), &mut all.slice_mut(first..))?;
            logits = all;
        }
        let likeliest = kernels.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
        Ok(likeliest.first().map(|drafted| Likeliest {
            token: ids.id(drafted.token.0 as usize),
            ..*drafted
        }))
    }
}

/// Declares `NextToken`, by which the `$model` whose sequences hold `$held` drafts with its own next-token
/// layer.
macro_rules! next_token {
    ($model:ident, $held:ident) => {
        /// The model's own next-token layer.
        #[derive(Clone, Copy, Debug)]
        pub struct NextToken;

        impl $crate::drafting::Drafts for NextToken {
            type Model<'m> = $model<'m>;
            type Held = $held;
            /// Its rows lie in the model's sequence.
            type Kept = ();
            /// The logits after each token.
            type Pass = Vec<$crate::logits::Logits>;

            fn memory(&self) -> $crate::sequence::Sequence<()> {
                $crate::sequence::Sequence::new((), $crate::tokens::TokenCount(u32::MAX))
            }

            fn gpu(&self) -> Option<&$crate::gpu::Gpu> {
                None
            }

            fn foreseen(&self, model: &$model<'_>) -> Option<::yas_plan::drafting::StepCosts> {
                model.places().foreseen()
            }

            fn read(
                &self,
                model: &$model<'_>,
                sequence: &mut $crate::sequence::Sequence<$held>,
                tokens: &[$crate::tokens::TokenId],
                _: &mut $crate::sequence::Sequence<()>,
            ) -> Result<Vec<f32>, $crate::gpu::GpuError> {
                model.forward(tokens, sequence)
            }

            fn draft(
                &self,
                model: &$model<'_>,
                sequence: &mut $crate::sequence::Sequence<$held>,
                token: $crate::tokens::TokenId,
                most: usize,
                plan: &$crate::payoff::Plan,
                _: &mut $crate::sequence::Sequence<()>,
            ) -> Result<Option<$crate::drafting::Made>, $crate::gpu::GpuError> {
                let (drafts, further) = model.draft(sequence, token, most, plan)?;
                let mut all = 1.0;
                let chances = drafts.iter().map(|drafted| {
                    all *= drafted.chance;
                    all
                });
                Ok(Some($crate::drafting::Made {
                    chances: chances.collect(),
                    tokens: drafts.iter().map(|drafted| drafted.token).collect(),
                    further,
                }))
            }

            fn pass(
                &self,
                model: &$model<'_>,
                sequence: &mut $crate::sequence::Sequence<$held>,
                tokens: &[$crate::tokens::TokenId],
                needs: $crate::logits::Needs,
            ) -> Result<Vec<$crate::logits::Logits>, $crate::gpu::GpuError> {
                model.forward_each(tokens, sequence, needs)
            }

            fn take(
                &self,
                pass: &mut Vec<$crate::logits::Logits>,
                row: usize,
                _: &mut $crate::sequence::Sequence<()>,
            ) -> $crate::logits::Logits {
                ::std::mem::take(&mut pass[row])
            }

            fn cut(
                &self,
                model: &$model<'_>,
                sequence: &mut $crate::sequence::Sequence<$held>,
                to: $crate::tokens::Position,
            ) -> Result<bool, $crate::gpu::GpuError> {
                model.cut(sequence, to)
            }
        }
    };
}
pub(crate) use next_token;
